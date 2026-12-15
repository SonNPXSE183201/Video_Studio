"""Đạo diễn hình ảnh: Story Bible, chia cảnh, phân tích cảnh bằng LLM, ghép prompt.

Kết quả LLM (meta) được cache; prompt được ghép lại mỗi lần chạy từ meta + Bible +
overrides, nên sửa Bible/overrides có hiệu lực ngay mà không phải gọi lại LLM.
"""
import json
import os
import re
from typing import Any, Callable, Dict, List, Optional

from core.character_registry import CharacterRegistry
from core.location_registry import LocationRegistry
from core.prop_registry import PropRegistry
from core.ollama_client import OllamaClient
from core.utils import fingerprint, log


class SceneDirector:
    VERSION = 7
    VALID_SHOTS = {"close_up", "medium_shot", "wide_shot", "action_shot", "over_shoulder", "insert"}
    VALID_POPULATIONS = {"none", "single", "pair", "group", "crowd"}
    VALID_TIMES = {"day", "night", "dawn", "dusk", "indoor"}

    def __init__(
        self,
        ollama: OllamaClient,
        characters: CharacterRegistry,
        locations: LocationRegistry,
        style: Dict[str, Any],
        art: Dict[str, Any],
        series: Dict[str, Any],
        cfg: Dict[str, Any],
        props: Optional[PropRegistry] = None,
    ):
        self.ollama = ollama
        self.chars = characters
        self.locs = locations
        self.style = style
        self.art = art
        self.series = series
        self.cfg = cfg
        self.props = props
        self.summary_path = str(cfg.get("chapter_summary_path") or os.path.join(
            os.path.dirname(os.path.abspath(characters.filepath)), "chapter_summaries.json"
        ))
        self._rolling_summary: Dict[str, Any] = {}
        self.batch_size = max(1, int(cfg.get("batch_size", 6)))
        self.max_visible = max(1, int(cfg.get("max_visible_characters", 2)))
        self.allow_crowds = bool(cfg.get("allow_crowds", False))

    # ----------------------------------------------------------- fingerprint
    def fingerprint(self, chapter_text: str) -> str:
        return fingerprint(
            self.VERSION,
            chapter_text,
            {k: self.style.get(k) for k in ("id", "world_en", "director_rules_en", "props_en", "location_rules_en")},
            self.series.get("era_en"),
            self.series.get("setting_en"),
            {k: self.cfg.get(k) for k in ("batch_size", "scene_target_chars", "scene_max_chars", "max_visible_characters", "allow_crowds")},
            self.ollama.model,
            getattr(self.ollama, "vision_model", ""),
        )

    def _world_brief(self) -> str:
        parts = [
            f"World: {self.series.get('setting_en') or self.style.get('world_en', '')}",
            f"Era: {self.series.get('era_en') or 'as implied by the genre'}",
            f"Rules: {self.style.get('director_rules_en', '')}",
            f"Typical props: {self.style.get('props_en', '')}",
            f"Clothing: {self.style.get('character_rules_en', '')}",
            f"Places: {self.style.get('location_rules_en', '')}",
        ]
        return "\n".join(p for p in parts if p.split(":", 1)[1].strip())

    # --------------------------------------------------------- story bible
    @staticmethod
    def _windows(paragraphs: List[str], max_chars: int) -> List[str]:
        windows, current = [], ""
        for paragraph in paragraphs:
            if current and len(current) + len(paragraph) + 1 > max_chars:
                windows.append(current)
                current = ""
            current = f"{current}\n{paragraph}".strip()
        if current:
            windows.append(current)
        return windows

    def discover_bible(self, paragraphs: List[str], chapter: int) -> None:
        system = (
            "You are the continuity editor of a film adaptation of a Vietnamese web novel. "
            "Build a persistent bible of people, places, and recurring story-critical props. Reuse an existing id when a name or "
            "alias matches; resolve titles and nicknames to one identity. Do not invent facts the "
            "text contradicts, but when appearance is unstated, propose a plausible look that "
            "fits the role and world (follow the world's apparent-age rules, not the literal age in years), then keep it stable. Track important objects and spirit beasts. "
            "Write visual descriptions in concise concrete English. Return strict JSON only.\n"
            + self._world_brief()
        )
        scan_chars = max(2000, int(self.cfg.get("character_scan_chars", 9000)))
        touched_chars, touched_locs, touched_props = set(), set(), set()
        for index, window in enumerate(self._windows(paragraphs, scan_chars), start=1):
            char_context_ids = self._relevant_character_ids(window, list(touched_chars))
            norm_window = self.chars._normalise(window)
            loc_context_ids = [loc_id for loc_id, data in self.locs.locations.items()
                               if any(self.chars._normalise(n) in norm_window for n in [data.get("name", ""), *data.get("aliases", [])] if n)]
            loc_context_ids.extend(loc_id for loc_id in touched_locs if loc_id not in loc_context_ids)
            prop_context_ids = []
            if self.props:
                prop_context_ids = [prop_id for prop_id, data in self.props.props.items()
                                    if any(self.chars._normalise(n) in norm_window for n in [data.get("name", ""), *data.get("aliases", [])] if n)]
                prop_context_ids.extend(prop_id for prop_id in touched_props if prop_id not in prop_context_ids)
            prompt = (
                f"CHAPTER {chapter}, PART {index}\n"
                f"ACTIVE/RETRIEVED CHARACTERS:\n{self.chars.build_llm_context(only_ids=char_context_ids) or '(none)'}\n\n"
                f"RETRIEVED LOCATIONS:\n{self.locs.build_llm_context(only_ids=loc_context_ids) or '(none)'}\n\n"
                f"RETRIEVED PROPS:\n{self.props.build_llm_context(only_ids=prop_context_ids) if self.props else '(none)'}\n\n"
                f"STORY TEXT:\n{window}\n\n"
                "Return:\n"
                '{"characters":[{"id":"existing_id_or_empty","canonical_name":"Vietnamese name",'
                '"aliases":["other names/titles"],"gender":"male|female|unknown",'
                '"role":"main|support|minor","age_en":"e.g. early 20s",'
                '"age_group":"child|teen|young|adult|elder|unknown",'
                '"appearance_en":"permanent face, hair, build, skin, distinctive marks",'
                '"outfit_en":"clothes in this part, matching the world and era","outfit_changed":true}],'
                '"locations":[{"id":"existing_id_or_empty","name":"Vietnamese place name",'
                '"aliases":[],"description_en":"stable visual description: architecture, '
                'materials, layout, light","state_en":"current condition, season, weather or empty"}],"props":[{"id":"existing_id_or_empty",'
                '"name":"Vietnamese prop","aliases":[],"category":"weapon|artifact|pill|talisman|spirit_beast|system_hud|jade_slip",'
                '"visual_en":"materials, glow, markings and scale","owner_char_id":"id or empty"}]}'
            )
            result = self.ollama.generate_json(prompt, system_prompt=system)
            if not isinstance(result, dict):
                log(f"Không quét được Bible phần {index}.", "Cảnh báo")
                continue
            for profile in result.get("characters") or []:
                if isinstance(profile, dict):
                    char_id = self.chars.upsert_from_analysis(profile, chapter)
                    if char_id:
                        touched_chars.add(char_id)
            for profile in result.get("locations") or []:
                if isinstance(profile, dict):
                    loc_id = self.locs.upsert(profile, chapter)
                    if loc_id:
                        touched_locs.add(loc_id)
            if self.props:
                for profile in result.get("props") or []:
                    if isinstance(profile, dict):
                        owner = profile.get("owner_char_id") or profile.get("owner")
                        if owner:
                            profile["owner_char_id"] = self.chars.resolve_character(owner) or str(owner)
                        prop_id = self.props.upsert(profile, chapter)
                        if prop_id:
                            touched_props.add(prop_id)
        self.chars.save()
        self.locs.save()
        if self.props:
            self.props.save()
        log(f"Bible chương {chapter}: {len(touched_chars)} nhân vật, {len(touched_locs)} địa điểm, {len(touched_props)} đạo cụ.", "Đạo diễn")

    # ---------------------------------------------------------- scene split
    @staticmethod
    def group_scenes(chunks: List[Dict[str, Any]], target_chars: int = 230, max_chars: int = 360) -> List[Dict[str, Any]]:
        scenes: List[Dict[str, Any]] = []
        current: List[Dict[str, Any]] = []
        length = 0

        def close() -> None:
            nonlocal current, length
            if current:
                scenes.append(
                    {
                        "index": len(scenes) + 1,
                        "chunk_ids": [c["id"] for c in current],
                        "text": " ".join(c["display"] for c in current),
                        "audio_chunks": current[:],
                    }
                )
            current, length = [], 0

        for chunk in chunks:
            size = len(chunk["display"])
            new_paragraph = bool(current) and chunk["para"] != current[-1]["para"]
            title_only = bool(current) and all(c.get("is_title") for c in current)
            prior = current[-1] if current else {}
            speaker_turn = bool(current) and (chunk.get("speaker_name") or chunk.get("speaker_id")) != (prior.get("speaker_name") or prior.get("speaker_id")) and (chunk.get("kind") == "dialogue" or prior.get("kind") == "dialogue")
            dialogue_turn = bool(current) and new_paragraph and chunk.get("kind") == "dialogue" and prior.get("kind") == "dialogue"
            speech_boundary = bool(current) and chunk.get("kind") != prior.get("kind") and (chunk.get("kind") == "dialogue" or prior.get("kind") == "dialogue")
            time_jump = bool(re.search(r"\b(?:vài ngày sau|ba ngày sau|hôm sau|sáng hôm sau|nửa nén hương sau|lúc này|cùng lúc đó|chớp mắt đã)\b", chunk.get("display", ""), re.I))
            place_shift = bool(re.search(r"\b(?:đến|tới|trở lại|rời khỏi|bước vào|đi vào)\s+(?:w+\s+){0,3}(?:điện|đường|sảnh|phòng|động phủ|tông|thành|núi|viện|lầu|cốc)\b", chunk.get("display", ""), re.I))
            hard_boundary = chunk.get("scene_break_before") or speaker_turn or dialogue_turn or speech_boundary or time_jump or place_shift
            if current and not title_only and (hard_boundary or length + size > max_chars or (new_paragraph and length >= target_chars)):
                close()
            current.append(chunk)
            length += size
        close()
        return scenes

    # ------------------------------------------------------------ directing
    def _system_prompt(self) -> str:
        crowd_rule = (
            "Crowds are allowed when essential."
            if self.allow_crowds
            else "Avoid crowds: show one representative subject or a wide environment shot."
        )
        return (
            "You are the director of photography adapting a Vietnamese web novel into a film. "
            "For each scene decide what the camera actually shows, grounded in the text and the "
            "world rules below.\n" + self._world_brief() + "\n"
            "Rules: identify the acting character from grammar, dialogue attribution and context. "
            "Show the person speaking or acting, not everyone mentioned. Prefer one focal character; "
            f"at most {self.max_visible} named characters. {crowd_rule} Places, objects and "
            "establishing shots use population_mode=none. Keep continuity: if the text does not "
            "change place, reuse the previous location_id and time_of_day. Use only character ids "
            "and location ids from the bible; for a new place leave location_id empty and describe "
            "it in location_en. Every *_en field must be concrete visible description (people, "
            "pose, expression, objects, materials, light), never style words, never abstract plot.\n"
            "FILM RULES: this is a movie, not a slideshow of portraits. Each scene must SHOW WHAT "
            "HAPPENS in its text: the event, the physical action and the important objects named in "
            "the text (e.g. counting banknotes from a rusty tin box on a wooden desk), not a person "
            "standing and posing. Characters are always doing something with their hands, body or "
            "with each other (handing over, pointing, arguing, walking, eating, writing, opening). "
            "Vary shots like an editor: wide establishing shot when the place changes, insert shot "
            "for key objects, medium shot for actions, close_up for emotion; alternate wide, medium and close-up across adjacent scenes. "
            "Dialogue: when a character speaks a quoted line, set speaker_id to that character and "
            "usually frame the speaker alone (population single, close_up or medium_shot) talking to "
            "someone off-screen; use a pair shot only for physical interaction. "
            "props_en: the concrete objects from the text that must be visible. "
            "action_beats_en: 2-4 short sequential physical actions inside this scene, each about 5 "
            "seconds, written for an animator (who moves which body part, how, toward whom/what); "
            "they continue each other in order. camera_motion_en: one camera move. "
            "motion_priority 0-3: 3 = strong action or emotion. Return strict JSON only."
        )

    def _relevant_character_ids(self, text: str, recent: List[str]) -> List[str]:
        ids = self.chars.identify_characters_in_text(text)
        lowered = self.chars._normalise(text)
        # Lexical retrieval catches descriptive aliases and relevant bible records
        # that are not among the most recently mentioned characters.
        for char_id, data in self.chars.characters.items():
            terms = [data.get("ten_chuan", ""), *data.get("ten_goi_khac", [])]
            if any(self.chars._normalise(term) and self.chars._normalise(term) in lowered for term in terms):
                if char_id not in ids:
                    ids.append(char_id)
        for char_id in recent:
            if char_id not in ids:
                ids.append(char_id)
        mains = [
            k for k, v in self.chars.characters.items()
            if any(t in str(v.get("vai_tro", "")).casefold() for t in ("main", "chính"))
        ]
        for char_id in mains:
            if char_id not in ids:
                ids.append(char_id)
        return ids

    def attribute_audio_chunks(self, chunks: List[Dict[str, Any]], chapter: int) -> List[Dict[str, Any]]:
        """Assign each audio chunk a speech kind and, where grounded, a character speaker."""
        unresolved = []
        for chunk in chunks:
            kind = chunk.get("kind") or ("dialogue" if chunk.get("dialogue") else "narration")
            if kind not in {"narration", "dialogue", "inner_thought", "system"}:
                kind = "narration"
            chunk["kind"] = kind
            name = chunk.get("speaker_name")
            speaker = self.chars.resolve_character(name) if name else None
            if kind == "system":
                speaker = None
            if speaker:
                chunk["speaker_id"] = speaker
            elif kind in {"dialogue", "inner_thought"}:
                unresolved.append(chunk)
            else:
                chunk["speaker_id"] = None
        if unresolved:
            active_text = " ".join(str(c.get("display", "")) for c in chunks)
            active_ids = self._relevant_character_ids(active_text, [])
            cast = self.chars.build_llm_context(only_ids=active_ids)
            payload = [{"chunk_id": c.get("id"), "text": c.get("display", ""), "kind": c["kind"]} for c in unresolved]
            prompt = (
                f"Chapter {chapter}. Attribute each dialogue/thought chunk to a known character.\n"
                f"CAST (id, name, aliases, gender, age group, role):\n{cast or '(unknown)'}\n"
                f"CHUNKS:\n{json.dumps(payload, ensure_ascii=False)}\n"
                "Use Vietnamese xưng hô: lão phu/lão hủ usually elderly male; lão thân elderly female; "
                "bổn tọa/bổn tôn often a senior; tiểu nữ/nô tỳ/thiếp feminine; tiểu tử/tại hạ/đệ tử often young male; "
                "ký chủ is commonly addressed by the system. Use adjacent turns, addressees, and explicit X nói: cues. "
                "Do not guess when unclear. Return JSON: {\"speakers\":[{\"chunk_id\":0,\"speaker_id\":\"known id or empty\","
                "\"gender\":\"male|female|unknown\",\"age_group\":\"child|teen|young|adult|elder|unknown\",\"confidence\":0.0}]}"
            )
            result = self.ollama.generate_json(prompt, system_prompt="You are a careful Vietnamese dialogue attribution editor. Return strict JSON only.")
            attributed = {str(x.get("chunk_id")): x for x in (result.get("speakers", []) if isinstance(result, dict) else []) if isinstance(x, dict)}
            for chunk in unresolved:
                item = attributed.get(str(chunk.get("id")), {})
                speaker = self.chars.resolve_character(item.get("speaker_id"))
                if speaker:
                    chunk["speaker_id"] = speaker
                    chunk["speaker_gender"] = self.chars.get_gender(speaker)
                    chunk["age_group"] = self.chars.get_age_group(speaker)
                else:
                    chunk["speaker_id"] = None
                    chunk["speaker_gender"] = str(item.get("gender") or "unknown")
                    chunk["age_group"] = str(item.get("age_group") or "unknown")
        for chunk in chunks:
            speaker = chunk.get("speaker_id")
            if speaker:
                chunk["speaker_gender"] = self.chars.get_gender(speaker)
                chunk["age_group"] = self.chars.get_age_group(speaker)
            else:
                chunk.setdefault("speaker_gender", "unknown")
                chunk.setdefault("age_group", "unknown")
        return chunks

    def _load_rolling_summary(self, chapter: int) -> None:
        try:
            with open(self.summary_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            self._rolling_summary = {}
            return
        entries = data.get("chapters", {}) if isinstance(data, dict) else {}
        eligible = []
        if isinstance(entries, dict):
            for key, value in entries.items():
                try:
                    number = int(key)
                except (TypeError, ValueError):
                    continue
                if number < chapter and isinstance(value, dict):
                    eligible.append((number, value))
        self._rolling_summary = max(eligible, key=lambda item: item[0])[1] if eligible else {}

    def _save_chapter_summary(self, scenes: List[Dict[str, Any]], chapter: int) -> None:
        source = "\n".join(f"- {s.get('text', '')}" for s in scenes)
        cast = sorted({cid for s in scenes for cid in s.get("meta", {}).get("visible_character_ids", [])})
        places = [s.get("meta", {}).get("location_id") for s in scenes if s.get("meta", {}).get("location_id")]
        prompt = (
            f"Summarize Chapter {chapter} for continuity into the next chapter. Keep 2-4 concise English sentences. "
            "Return JSON with summary_en and arc_state (character_positions, current_time, goals, relationships).\n"
            f"Active character ids: {cast}; last/current place ids: {places[-4:]}; scenes:\n{source[-12000:]}"
        )
        answer = self.ollama.generate_json(prompt, system_prompt="You maintain a factual series continuity summary. Return strict JSON only.")
        summary = answer if isinstance(answer, dict) else {
            "summary_en": " ".join(s.get("text", "") for s in scenes[-3:])[:1200],
            "arc_state": {"active_character_ids": cast, "current_location_id": places[-1] if places else None},
        }
        summary.update({"chapter": chapter, "active_character_ids": cast,
                        "current_location_id": places[-1] if places else None})
        try:
            with open(self.summary_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError):
            data = {"chapters": {}}
        if not isinstance(data, dict):
            data = {"chapters": {}}
        data.setdefault("chapters", {})[str(chapter)] = summary
        os.makedirs(os.path.dirname(self.summary_path) or ".", exist_ok=True)
        temp = self.summary_path + ".tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        os.replace(temp, self.summary_path)
        self._rolling_summary = summary

    def _ask_batch(self, batch: List[Dict[str, Any]], chapter: int, history: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
        text = " ".join(s["text"] for s in batch)
        recent_ids = [h["focus"] for h in history[-3:] if h.get("focus")]
        char_ids = self._relevant_character_ids(text, recent_ids)
        loc_ids = []
        for loc_id, data in self.locs.locations.items():
            if any(self.chars._normalise(name) in self.chars._normalise(text)
                   for name in [data.get("name", ""), *data.get("aliases", [])] if name):
                loc_ids.append(loc_id)
        for entry in history[-3:]:
            loc = entry.get("location_id")
            if loc and loc not in loc_ids:
                loc_ids.append(loc)
        prop_ids = []
        if self.props:
            for prop_id, data in self.props.props.items():
                if any(self.chars._normalise(name) in self.chars._normalise(text)
                       for name in [data.get("name", ""), *data.get("aliases", [])] if name):
                    prop_ids.append(prop_id)
        payload = [{"scene_index": s["index"], "text": s["text"]} for s in batch]
        rolling = self._rolling_summary.get("summary_en") or self._rolling_summary.get("summary") or "(no prior chapter summary)"
        prompt = (
            f"CHAPTER {chapter}\n"
            f"ROLLING SERIES CONTEXT:\n{rolling}\nARC STATE: {json.dumps(self._rolling_summary.get('arc_state', {}), ensure_ascii=False)}\n\n"
            f"ACTIVE AND RETRIEVED CHARACTER BIBLE:\n{self.chars.build_llm_context(only_ids=char_ids) or '(none)'}\n\n"
            f"RETRIEVED LOCATION BIBLE:\n{self.locs.build_llm_context(only_ids=loc_ids) or '(none)'}\n\n"
            f"RETRIEVED PROP BIBLE:\n{self.props.build_llm_context(only_ids=prop_ids) if self.props else '(none)'}\n\n"
            f"PREVIOUS SCENES: {json.dumps(history[-2:], ensure_ascii=False) if history else 'none'}\n\n"
            f"SCENES:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
            "Return one result per scene:\n"
            '{"scenes":[{"scene_index":1,"visual_type":"character|dialogue|action|environment|object|creature",'
            '"population_mode":"none|single|pair|group|crowd","visible_character_ids":["id"],'
            '"focus_character_id":"id or empty","subject_en":"who/what is seen and composition",'
            '"action_en":"the main visible action of this moment","expression_en":"facial expression or empty",'
            '"props_en":"key objects from the text, visible","speaker_id":"id of the character speaking a quoted line, or empty",'
            '"location_id":"bible id or empty","location_en":"visible environment",'
            '"time_of_day":"day|night|dawn|dusk|indoor","mood_en":"lighting mood",'
            '"shot_type":"close_up|medium_shot|wide_shot|action_shot|over_shoulder|insert",'
            '"action_beats_en":["beat 1","beat 2"],"motion_en":"ambient movement (cloth, smoke, light)",'
            '"camera_motion_en":"camera move","motion_priority":0}]}'
        )
        response = self.ollama.generate_json(prompt, system_prompt=self._system_prompt())
        parsed: Dict[int, Dict[str, Any]] = {}
        if isinstance(response, dict) and isinstance(response.get("scenes"), list):
            for item in response["scenes"]:
                if isinstance(item, dict):
                    try:
                        parsed[int(item.get("scene_index"))] = item
                    except (TypeError, ValueError):
                        continue
        return parsed

    def direct(self, scenes: List[Dict[str, Any]], chapter: int) -> List[Dict[str, Any]]:
        self._load_rolling_summary(chapter)
        results: List[Dict[str, Any]] = []
        history: List[Dict[str, Any]] = []
        previous: Dict[str, Any] = {}
        total = len(scenes)
        for start in range(0, total, self.batch_size):
            batch = scenes[start : start + self.batch_size]
            parsed = self._ask_batch(batch, chapter, history)
            missing = [s for s in batch if s["index"] not in parsed]
            if missing and len(batch) > 1:
                # Thử lại từng nửa nhỏ hơn trước khi chấp nhận fallback.
                half = max(1, len(missing) // 2)
                for part in (missing[:half], missing[half:]):
                    if part:
                        parsed.update(self._ask_batch(part, chapter, history))
            for scene in batch:
                raw = parsed.get(scene["index"])
                meta = self._validate(scene, raw or {}, previous)
                # Establishing, action and emotional coverage alternate in a readable
                # wide / medium / close rhythm across adjacent shots.
                shot = ("wide_shot", "medium_shot", "close_up")[(len(results)) % 3]
                meta["shot_type"] = shot
                meta["shot_size"] = shot
                meta["fallback"] = raw is None
                if raw is None:
                    log(f"Cảnh {scene['index']}: LLM không trả kết quả, dùng suy luận dự phòng.", "Cảnh báo")
                results.append({**scene, "meta": meta})
                for chunk in scene.get("audio_chunks", []):
                    chunk.setdefault("kind", "dialogue" if chunk.get("dialogue") else "narration")
                    speaker = self.chars.resolve_character(chunk.get("speaker_name")) if chunk.get("speaker_name") else None
                    if chunk.get("kind") in {"dialogue", "inner_thought"}:
                        if not speaker:
                            speaker = self.chars.resolve_character(chunk.get("speaker_id"))
                        if not speaker and isinstance(raw, dict):
                            speaker = self.chars.resolve_character(raw.get("speaker_id"))
                        if not speaker:
                            speaker = meta.get("speaker_id")
                    chunk["speaker_id"] = speaker
                    chunk["speaker_gender"] = self.chars.get_gender(speaker) if speaker else "unknown"
                    chunk["age_group"] = self.chars.get_age_group(speaker) if speaker else "unknown"
                previous = meta
                history.append(
                    {
                        "scene_index": scene["index"],
                        "focus": meta.get("focus_character_id"),
                        "location_id": meta.get("location_id"),
                        "subject": meta.get("subject_en", "")[:120],
                    }
                )
            log(f"Đã đạo diễn {min(start + self.batch_size, total)}/{total} cảnh", "Đạo diễn")
        self._save_chapter_summary(results, chapter)
        return results

    @staticmethod
    def _as_list(value: Any) -> List[Any]:
        if value is None:
            return []
        return value if isinstance(value, list) else [value]

    def _validate(self, scene: Dict[str, Any], ai: Dict[str, Any], previous: Dict[str, Any]) -> Dict[str, Any]:
        visual_type = str(ai.get("visual_type") or "").lower()
        population = str(ai.get("population_mode") or "").lower()
        population = population if population in self.VALID_POPULATIONS else ""

        visible: List[str] = []
        for raw in self._as_list(ai.get("visible_character_ids")):
            if isinstance(raw, dict):
                raw = raw.get("id") or raw.get("name")
            char_id = self.chars.resolve_character(raw)
            if char_id and char_id not in visible:
                visible.append(char_id)
        focus = self.chars.resolve_character(ai.get("focus_character_id"))
        if focus and focus not in visible:
            visible.insert(0, focus)
        if not visible and (not ai or visual_type in {"character", "dialogue", "action"}):
            visible = self.chars.identify_characters_in_text(scene["text"])[:1]

        if population == "none" or visual_type in {"environment", "object", "creature"}:
            visible, population = [], "none"
        elif population in {"group", "crowd"} and self.allow_crowds:
            visible = visible[: self.max_visible]
        else:
            visible = visible[: self.max_visible]
            population = {0: "none", 1: "single"}.get(len(visible), "pair")
            if population == "none" and ai.get("population_mode") == "single":
                population = "single"  # người không tên nhưng có mặt
        if focus not in visible:
            focus = visible[0] if visible else None
        # Người nói phải có mặt trong khung hình mới nhép miệng được.
        speaker = self.chars.resolve_character(ai.get("speaker_id"))
        if speaker and speaker not in visible:
            speaker = None

        beats: List[str] = []
        for raw in self._as_list(ai.get("action_beats_en")):
            text = str(raw.get("action") if isinstance(raw, dict) else raw or "").strip()
            if text:
                beats.append(text[:240])

        loc_id = self.locs.resolve(ai.get("location_id"))
        location_en = str(ai.get("location_en") or "").strip()
        if not loc_id and not location_en:
            loc_id = previous.get("location_id")
            location_en = previous.get("location_en", "")
        time_of_day = str(ai.get("time_of_day") or "").lower()
        if time_of_day not in self.VALID_TIMES:
            time_of_day = previous.get("time_of_day", "day")
        shot = str(ai.get("shot_type") or "medium_shot")
        shot = shot if shot in self.VALID_SHOTS else "medium_shot"
        try:
            priority = max(0, min(3, int(ai.get("motion_priority", 1))))
        except (TypeError, ValueError):
            priority = 1

        return {
            "visual_type": visual_type or "story_moment",
            "population_mode": population,
            "visible_character_ids": visible,
            "focus_character_id": focus,
            "subject_en": str(ai.get("subject_en") or "").strip(),
            "action_en": str(ai.get("action_en") or "").strip(),
            "expression_en": str(ai.get("expression_en") or "").strip(),
            "location_id": loc_id,
            "location_en": location_en,
            "time_of_day": time_of_day,
            "mood_en": str(ai.get("mood_en") or "").strip(),
            "shot_type": shot,
            "motion_en": str(ai.get("motion_en") or "").strip(),
            "camera_motion_en": str(ai.get("camera_motion_en") or "").strip(),
            "motion_priority": priority,
            "props_en": str(ai.get("props_en") or "").strip(),
            "speaker_id": speaker,
            "speaker_gender": self.chars.get_gender(speaker) if speaker else "unknown",
            "speaker_age_group": self.chars.get_age_group(speaker) if speaker else "unknown",
            "action_beats_en": beats[:4],
        }

    # ------------------------------------------------------- prompt compile
    def _guards(self, text: str, population: str = "pair") -> List[str]:
        lowered = text.casefold()
        found = []
        for guard in self.style.get("context_guards") or []:
            # Guard có thêm người (bàn họp, khách hàng...) chỉ dùng cho cảnh nhiều người,
            # tránh mâu thuẫn với cảnh 1 người / không người.
            if guard.get("people") and population in ("none", "single"):
                continue
            if guard.get("requires_person") and population == "none":
                continue
            try:
                if re.search(str(guard.get("pattern", "")), lowered):
                    found.append(str(guard.get("en", "")).strip())
            except re.error:
                continue
        return [g for g in found if g]

    def _population_phrase(self, population: str, ids: List[str]) -> str:
        if population == "none":
            return "no people, environment or object focus"
        if population == "single":
            gender = self.chars.get_gender(ids[0]) if ids else "unknown"
            noun = {"male": "man", "female": "woman"}.get(gender, "person")
            return f"exactly one {noun}, single subject"
        if population == "pair":
            return "exactly two different people, clearly separated, distinct faces"
        return "a small group of distinct people"

    def compile(
        self,
        directed: List[Dict[str, Any]],
        chapter: int,
        override_for: Optional[Callable[[int], Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        compiled = []
        for scene in directed:
            meta = dict(scene["meta"])
            override = override_for(scene["index"]) if override_for else {}
            if override.get("characters") is not None:
                ids = [cid for cid in (self.chars.resolve_character(c) for c in override["characters"]) if cid]
                meta["visible_character_ids"] = ids
                meta["population_mode"] = {0: "none", 1: "single"}.get(len(ids), "pair")
                meta["focus_character_id"] = ids[0] if ids else None
            for key in ("subject_en", "action_en", "location_en", "shot_type", "time_of_day", "mood_en", "motion_en"):
                if override.get(key):
                    meta[key] = override[key]
            if override.get("location_id"):
                meta["location_id"] = self.locs.resolve(override["location_id"]) or meta.get("location_id")

            ids = meta["visible_character_ids"]
            framing = (self.style.get("shot_framing") or {}).get(meta["shot_type"], "")
            # Cỡ cảnh đặt ĐẦU prompt để model ưu tiên bố cục (tránh mọi cảnh cùng trung cảnh chính diện).
            parts: List[str] = [framing] if framing else []
            parts.append(self._population_phrase(meta["population_mode"], ids))
            subject = meta.get("subject_en") or "a cinematic moment from the story"
            parts.append(subject)
            for key in ("action_en", "expression_en"):
                value = meta.get(key)
                if value and value.casefold() not in subject.casefold():
                    parts.append(value)
            if meta.get("props_en"):
                parts.append(f"clearly visible: {meta['props_en']}")
                if self.props:
                    text_norm = self.chars._normalise(scene["text"])
                    for prop in self.props.props.values():
                        names = [prop.get("name", ""), *prop.get("aliases", [])]
                        if any(self.chars._normalise(name) in text_norm for name in names if name) and prop.get("visual_en"):
                            parts.append(str(prop["visual_en"]))
            positions = ["on the left", "on the right"] if len(ids) == 2 else [""]
            for index, char_id in enumerate(ids):
                identity = self.chars.get_character_prompt(char_id, chapter)
                if identity:
                    where = positions[index] if index < len(positions) else ""
                    parts.append(f"{('person ' + where).strip()}: {identity}")
            location = self.locs.description(meta.get("location_id")) or meta.get("location_en", "")
            location_state = self.locs.state_at(meta.get("location_id"), chapter)
            if location:
                parts.append(f"setting: {location}")
            if location_state:
                parts.append(f"current location state: {location_state}")
            light = f"{meta.get('time_of_day', 'day')} lighting"
            if meta.get("mood_en"):
                light += f", {meta['mood_en']}"
            parts.append(light)
            parts.extend(self._guards(scene["text"], meta["population_mode"]))
            parts.append(self.series.get("era_en") or self.style.get("world_en", ""))
            if override.get("extra_en"):
                parts.append(str(override["extra_en"]))
            parts.append(self.art.get("positive", ""))
            positive = override.get("prompt") or ", ".join(p.strip() for p in parts if p and p.strip())

            negative = ", ".join(
                p.strip()
                for p in (
                    self.art.get("negative", ""),
                    self.style.get("negative", ""),
                    self.style.get("anatomy_negative", ""),
                    (self.style.get("population_negative") or {}).get(meta["population_mode"], ""),
                )
                if p and p.strip()
            )
            keep = "keep the exact faces, clothing, colors and setting of the first frame, no new people appear"
            ambient = meta.get("motion_en") or "natural body movement, breathing, hair and cloth moving"
            camera = meta.get("camera_motion_en") or "slow cinematic camera move"

            def motion_text(action: str) -> str:
                items = [self.art.get("motion_style", ""), self.style.get("motion_prefix_en", ""), subject,
                         action, ambient, camera, keep]
                return ". ".join(p.strip(" .") for p in items if p and p.strip())

            beats = [b for b in (meta.get("action_beats_en") or []) if b] or [meta.get("action_en", "")]
            motion_beats = [motion_text(b) for b in beats]
            motion_prompt = motion_beats[0]
            speaker = meta.get("speaker_id")
            speech_prompt = ""
            if speaker:
                who = {"male": "The man", "female": "The woman"}.get(self.chars.get_gender(speaker), "The person")
                speech_prompt = ". ".join(p for p in (
                    f"{who} is speaking, lips and jaw moving naturally with the words, natural head and hand gestures while talking",
                    meta.get("expression_en", ""), meta.get("action_en", ""), camera, keep,
                ) if p)
            motion_negative = ", ".join(
                p for p in (
                    self.style.get("motion_negative", ""),
                    (self.style.get("population_negative") or {}).get(meta["population_mode"], ""),
                ) if p
            )
            anchor_id = meta.get("focus_character_id") or (ids[0] if ids else None)
            refs: List[str] = []
            if anchor_id:
                face_ref = self.chars.get_reference_image(anchor_id)
                outfit_ref = self.chars.get_outfit_reference(anchor_id, chapter)
                if face_ref: refs.append(face_ref)
                if outfit_ref: refs.append(outfit_ref)
            location_ref = self.locs.get_reference_image(meta.get("location_id")) if meta.get("location_id") else None
            if location_ref: refs.append(location_ref)
            if self.props:
                text_norm = self.chars._normalise(scene["text"])
                for prop_id, prop in self.props.props.items():
                    names = [prop.get("name", ""), *prop.get("aliases", [])]
                    if any(self.chars._normalise(name) in text_norm for name in names if name):
                        ref = self.props.get_reference_image(prop_id)
                        if ref: refs.append(ref)
            if len(ids) > 1:
                other_id = next((cid for cid in ids if cid != anchor_id), None)
                other_ref = self.chars.get_reference_image(other_id) if other_id else None
                if other_ref: refs.append(other_ref)
            qa_refs = list(dict.fromkeys(refs))
            refs = qa_refs[:3]
            character_bible = "; ".join(
                f"{cid} ({self.chars.characters.get(cid, {}).get('ten_chuan', cid)}): {self.chars.characters.get(cid, {}).get('ngoai_hinh_en', '')}"
                for cid in ids
            )
            outfit_bible = "; ".join(
                f"{cid}: {self.chars.get_outfit(cid, chapter)}" for cid in ids if self.chars.get_outfit(cid, chapter)
            )
            location_bible = "; ".join(x for x in (location, location_state) if x)
            prop_bible_items = []
            if self.props:
                text_norm = self.chars._normalise(scene["text"])
                for prop in self.props.props.values():
                    names = [prop.get("name", ""), *prop.get("aliases", [])]
                    if any(self.chars._normalise(name) in text_norm for name in names if name) and prop.get("visual_en"):
                        prop_bible_items.append(f"{prop.get('name')}: {prop['visual_en']}")
            compiled.append(
                {
                    **scene,
                    "meta": meta,
                    "character_bible": character_bible,
                    "outfit_bible": outfit_bible,
                    "location_bible": location_bible,
                    "prop_bible": "; ".join(prop_bible_items),
                    "qa_reference_images": qa_refs,
                    "positive": positive,
                    "negative": negative,
                    "motion_prompt": motion_prompt,
                    "motion_beats": motion_beats,
                    "speech_prompt": speech_prompt,
                    "speaker_id": speaker,
                    "motion_negative": motion_negative,
                    "reference_images": refs,
                    "motion_override": override.get("motion"),
                    "seed": int(fingerprint(chapter, scene["index"]), 16) % 2_147_483_000 + 1,
                }
            )
        return compiled
