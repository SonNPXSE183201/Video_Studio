"""Đạo diễn hình ảnh (biên tập chi tiết cấp shot): Story Bible, chia cảnh/shot, phân tích bằng LLM, ghép prompt & refs.

Kết quả LLM (meta) được cache theo cảnh & shot; prompt và ảnh tham chiếu được ghép/làm mới
từ meta + Bible + overrides + ảnh casting nên sửa Bible/overrides hoặc sau khi casting có hiệu lực ngay.
"""
import copy
import json
import math
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.character_registry import CharacterRegistry
from core.location_registry import LocationRegistry
from core.ollama_client import OllamaClient
from core.prop_registry import PropRegistry
from core.utils import fingerprint, log


OUTFIT_CHANGE_RE = re.compile(
    r"\b(?:thay\s+(?:áo|quần|đồ|y\s*phục|trang\s*phục|bộ\s*đồ)|khoác\s+(?:lên|thêm)|mặc\s+(?:bộ|chiếc|áo)\s+mới|cởi\s+bỏ\s+áo)\b",
    re.IGNORECASE,
)

ANTI_DUPLICATE_NEGATIVE = "duplicate person, twins, clone, same face twice"


class SceneDirector:
    VERSION = 9
    VALID_SHOTS = {
        "establishing_wide",
        "close_up",
        "medium_shot",
        "wide_shot",
        "action_shot",
        "over_shoulder",
        "over_shoulder_reaction",
        "insert",
        "low_angle",
        "high_angle",
        "profile_shot",
        "three_quarter",
    }
    VALID_ANGLES = {"eye_level", "three_quarter", "low_angle", "high_angle", "profile"}
    CAMERA_ANGLES: Tuple[str, ...] = ("three_quarter", "low_angle", "high_angle", "profile", "eye_level")
    DIALOGUE_ANGLES: Tuple[str, ...] = ("three_quarter", "eye_level", "low_angle", "high_angle")
    CAMERA_MOVES: Tuple[str, ...] = (
        "slow cinematic push-in",
        "smooth lateral tracking pan",
        "subtle orbital arc around subject",
        "gentle crane tilt upward",
        "controlled pull-back revealing depth",
        "steady handheld follow",
    )
    POSE_VARIATIONS: Tuple[str, ...] = (
        "shifting weight forward with alert posture",
        "turning torso three-quarter with decisive hand gesture",
        "tilting head slightly with focused poised stance",
        "stepping sideways as robes and sleeves sweep smoothly",
    )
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
        self.shot_min_sec = float(cfg.get("shot_min_seconds", 2.5))
        self.shot_target_sec = float(cfg.get("shot_target_seconds", 4.0))
        self.shot_max_sec = float(cfg.get("shot_max_seconds", 5.0))
        self.enable_reaction_shots = bool(cfg.get("enable_reaction_shots", True))

    # ----------------------------------------------------------- fingerprint
    def fingerprint(self, chapter_text: str) -> str:
        return fingerprint(
            self.VERSION,
            chapter_text,
            {k: self.style.get(k) for k in ("id", "world_en", "director_rules_en", "props_en", "location_rules_en")},
            self.series.get("era_en"),
            self.series.get("setting_en"),
            {
                k: self.cfg.get(k)
                for k in (
                    "batch_size", "scene_target_chars", "scene_max_chars",
                    "shot_min_seconds", "shot_target_seconds", "shot_max_seconds",
                    "enable_reaction_shots", "max_visible_characters", "allow_crowds",
                )
            },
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
            "fits the role and world (follow the world's apparent-age and gender rules: male characters MUST look unmistakably masculine), "
            "then keep it stable. Track each character's exact outfit for this chapter and important objects/spirit beasts. "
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
                f"ACTIVE/RETRIEVED CHARACTERS:\n{self.chars.build_llm_context(only_ids=char_context_ids, chapter=chapter) or '(none)'}\n\n"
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

    # ---------------------------------------------------------- scene & shot split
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
            place_shift = bool(re.search(r"\b(?:đến|tới|trở lại|rời khỏi|bước vào|đi vào)\s+(?:\w+\s+){0,3}(?:điện|đường|sảnh|phòng|động phủ|tông|thành|núi|viện|lầu|cốc)\b", chunk.get("display", ""), re.I))
            hard_boundary = chunk.get("scene_break_before") or speaker_turn or dialogue_turn or speech_boundary or time_jump or place_shift
            if current and not title_only and (hard_boundary or length + size > max_chars or (new_paragraph and length >= target_chars)):
                close()
            current.append(chunk)
            length += size
        close()
        return scenes

    @staticmethod
    def estimate_chunk_seconds(chunk: Dict[str, Any]) -> float:
        text = str(chunk.get("display") or chunk.get("tts") or "")
        compact_len = len(re.sub(r"\s+", "", text))
        pause_s = float(chunk.get("pause_after_ms", 300)) / 1000.0
        return max(0.8, compact_len / 12.0 + pause_s)

    def plan_shots(self, scenes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Chia mỗi cảnh thành các shot 2-6s bám sát audio chunk (thoại riêng từng người nói, dẫn truyện theo hành động)."""
        planned: List[Dict[str, Any]] = []
        for scene in scenes:
            chunks = scene.get("audio_chunks") or []
            if not chunks:
                planned.append(
                    {
                        "index": len(planned) + 1,
                        "scene_index": scene["index"],
                        "shot_in_scene": 1,
                        "chunk_ids": list(scene.get("chunk_ids") or []),
                        "audio_chunks": [],
                        "text": scene.get("text", ""),
                        "shot_role": "narration",
                        "expected_speaker_id": None,
                        "estimated_sec": max(self.shot_min_sec, min(self.shot_max_sec, len(scene.get("text", "")) / 14.0)),
                    }
                )
                continue

            groups: List[List[Dict[str, Any]]] = []
            current: List[Dict[str, Any]] = []
            cur_sec = 0.0

            def flush() -> None:
                nonlocal current, cur_sec
                if current:
                    groups.append(current[:])
                current, cur_sec = [], 0.0

            for chunk in chunks:
                est = self.estimate_chunk_seconds(chunk)
                kind = chunk.get("kind") or ("dialogue" if chunk.get("dialogue") else "narration")
                spk = chunk.get("speaker_id") or chunk.get("speaker_name")
                if not current:
                    current.append(chunk)
                    cur_sec = est
                    continue
                prev = current[-1]
                prev_kind = prev.get("kind") or ("dialogue" if prev.get("dialogue") else "narration")
                prev_spk = prev.get("speaker_id") or prev.get("speaker_name")
                is_dlg = kind == "dialogue"
                prev_dlg = prev_kind == "dialogue"
                speaker_changed = (is_dlg or prev_dlg) and (spk != prev_spk or kind != prev_kind)
                new_para_dlg = is_dlg and prev_dlg and chunk.get("para") != prev.get("para")
                too_long = cur_sec + est > self.shot_max_sec
                # Giữ shot quanh 2-5s: nếu đã đạt ngưỡng mục tiêu hoặc đổi thoại/người nói -> cắt shot mới.
                if (
                    chunk.get("scene_break_before")
                    or speaker_changed
                    or new_para_dlg
                    or too_long
                    or (cur_sec >= self.shot_target_sec)
                    or (is_dlg and cur_sec >= self.shot_min_sec)
                ):
                    flush()
                current.append(chunk)
                cur_sec += est
            flush()

            for local_idx, grp in enumerate(groups, start=1):
                is_dialogue_shot = any((c.get("kind") or ("dialogue" if c.get("dialogue") else "narration")) == "dialogue" for c in grp)
                spk_id = None
                for c in grp:
                    cand = self.chars.resolve_character(c.get("speaker_id")) or (
                        self.chars.resolve_character(c.get("speaker_name")) if c.get("speaker_name") else None
                    )
                    if cand:
                        spk_id = cand
                        break
                planned.append(
                    {
                        "index": len(planned) + 1,
                        "scene_index": scene["index"],
                        "shot_in_scene": local_idx,
                        "chunk_ids": [c["id"] for c in grp],
                        "audio_chunks": grp[:],
                        "text": " ".join(c["display"] for c in grp),
                        "shot_role": "dialogue" if is_dialogue_shot else "narration",
                        "expected_speaker_id": spk_id if is_dialogue_shot else None,
                        "estimated_sec": round(sum(self.estimate_chunk_seconds(c) for c in grp), 2),
                    }
                )
        return planned

    # ------------------------------------------------------------ directing
    def _system_prompt(self) -> str:
        crowd_rule = (
            "Crowds are allowed when essential."
            if self.allow_crowds
            else "Avoid crowds: show one representative subject or a wide environment shot."
        )
        return (
            "You are the film director and shot editor adapting a Vietnamese web novel into a cinematic 3D film.\n"
            + self._world_brief() + "\n"
            "SHOT-LEVEL EDITING RULES:\n"
            "1. Each input item is ONE SHOT (2-5 seconds) aligned to exact audio lines. Depict literally what THIS shot's text says.\n"
            "2. DIALOGUE shots (shot_role=dialogue): frame the SPEAKER alone (population_mode=single, visible_character_ids=[speaker_id], "
            "shot_type=medium_shot or close_up) so lip-sync matches the speaker's face. Set speaker_id to the validated bible character speaking, "
            "and optionally set listener_id + add_reaction_shot=true if a listener reacts.\n"
            "3. NARRATION shots (shot_role=narration): alternate framing across establishing_wide, wide_shot, medium_shot, close_up, over_shoulder, "
            "action_shot, insert, low_angle, high_angle, profile_shot, or three_quarter to literally depict the sentence. Never produce a static posing portrait.\n"
            "3b. SHOT VARIETY: alternate framing within every scene (e.g. establishing_wide -> medium_shot -> close_up on speaker -> over_shoulder_reaction -> insert of a prop). "
            "NEVER give 3 consecutive shots the same shot_type + same character + same pose. Vary camera_angle (low_angle, high_angle, profile, three_quarter, eye_level) and camera_motion_en.\n"
            "4. CONTINUITY: carry the EXACT same location_id, time_of_day, and each character's bible outfit from the previous shot unless the text explicitly changes them. "
            "Record continuity_notes_en explicitly.\n"
            "5. FRAMING & PLACEMENT: specify left/right positions and facing/eyeline in positions_en/eyeline_en. "
            f"Prefer 1 focal character; at most {self.max_visible} named characters. {crowd_rule} "
            "Use population_mode=none for pure environment/object inserts.\n"
            "6. ENERGETIC CONCRETE MOTION: action_start_en -> action_end_en and action_en MUST describe a vivid concrete physical start-to-end movement "
            "with strong action verbs (e.g. 'lifts the girl off the floor and spins once as sleeves flare outward', 'slams tea cup onto table and leans forward'), "
            "props_state_en for props and their state, specific facial expression_en, and a concrete camera_motion_en. "
            "NEVER write generic lazy motion like 'breathing / hair moving'.\n"
            "7. Use ONLY character ids and location ids from the bible. Every *_en field must be concrete visible English, never style buzzwords. Return strict JSON only."
        )

    def _relevant_character_ids(self, text: str, recent: List[str]) -> List[str]:
        ids = self.chars.identify_characters_in_text(text)
        lowered = self.chars._normalise(text)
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
            cast = self.chars.build_llm_context(only_ids=active_ids, chapter=chapter)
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
        all_items = [sh for s in scenes for sh in (s.get("shots") or [s])]
        cast = sorted({cid for s in all_items for cid in (s.get("meta") or {}).get("visible_character_ids", [])})
        places = [(s.get("meta") or {}).get("location_id") for s in all_items if (s.get("meta") or {}).get("location_id")]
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
        for sh in batch:
            if sh.get("expected_speaker_id") and sh["expected_speaker_id"] not in recent_ids:
                recent_ids.append(sh["expected_speaker_id"])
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
        payload = [
            {
                "shot_index": s["index"],
                "scene_index": s.get("scene_index", s["index"]),
                "shot_role": s.get("shot_role", "narration"),
                "expected_speaker_id": s.get("expected_speaker_id") or "",
                "estimated_sec": s.get("estimated_sec", 4.0),
                "text": s["text"],
            }
            for s in batch
        ]
        rolling = self._rolling_summary.get("summary_en") or self._rolling_summary.get("summary") or "(no prior chapter summary)"
        prompt = (
            f"CHAPTER {chapter}\n"
            f"ROLLING SERIES CONTEXT:\n{rolling}\nARC STATE: {json.dumps(self._rolling_summary.get('arc_state', {}), ensure_ascii=False)}\n\n"
            f"ACTIVE AND RETRIEVED CHARACTER BIBLE (KEEP EXACT OUTFITS UNLESS TEXT CHANGES THEM):\n"
            f"{self.chars.build_llm_context(only_ids=char_ids, chapter=chapter) or '(none)'}\n\n"
            f"RETRIEVED LOCATION BIBLE:\n{self.locs.build_llm_context(only_ids=loc_ids) or '(none)'}\n\n"
            f"RETRIEVED PROP BIBLE:\n{self.props.build_llm_context(only_ids=prop_ids) if self.props else '(none)'}\n\n"
            f"PREVIOUS SHOTS (CARRY CONTINUITY): {json.dumps(history[-3:], ensure_ascii=False) if history else 'none'}\n\n"
            f"SHOTS:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
            "Return one detailed shot plan per item:\n"
            '{"shots":[{"shot_index":1,"scene_index":1,"visual_type":"dialogue|action|character|reaction|environment|object|creature",'
            '"population_mode":"none|single|pair|group|crowd","visible_character_ids":["id"],'
            '"focus_character_id":"id or empty","speaker_id":"id of speaking character or empty",'
            '"listener_id":"id of listener or empty","add_reaction_shot":false,'
            '"positions_en":"left/right placement and facing direction","eyeline_en":"where the subject looks",'
            '"outfits":{"id":"exact current outfit from bible"},"outfit_changed":false,'
            '"props_en":"key visible objects","props_state_en":"current state/action of those props",'
            '"subject_en":"concrete visual composition of the shot",'
            '"action_start_en":"concrete starting pose/motion","action_end_en":"concrete ending pose/motion",'
            '"action_en":"vivid start->end physical action with action verbs","expression_en":"specific facial expression",'
            '"location_id":"bible id or empty","location_en":"visible environment",'
            '"time_of_day":"day|night|dawn|dusk|indoor","mood_en":"lighting mood",'
            '"shot_type":"establishing_wide|close_up|medium_shot|wide_shot|action_shot|over_shoulder|over_shoulder_reaction|insert|low_angle|high_angle|profile_shot|three_quarter",'
            '"camera_angle":"eye_level|three_quarter|low_angle|high_angle|profile",'
            '"continuity_notes_en":"carried characters/outfits/location/time from previous shot",'
            '"action_beats_en":["concrete start->end movement 1","movement 2"],'
            '"motion_en":"energetic physical/cloth/environment dynamics (never generic breathing)",'
            '"camera_motion_en":"concrete camera move","motion_priority":2}]}'
        )
        response = self.ollama.generate_json(prompt, system_prompt=self._system_prompt())
        parsed: Dict[int, Dict[str, Any]] = {}
        if isinstance(response, dict):
            items = response.get("shots") if isinstance(response.get("shots"), list) else response.get("scenes")
            if isinstance(items, list):
                batch_by_scene = {s.get("scene_index", s["index"]): s["index"] for s in batch}
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    key_raw = item.get("shot_index")
                    if key_raw is None:
                        scene_raw = item.get("scene_index")
                        try:
                            key_raw = batch_by_scene.get(int(scene_raw), scene_raw)
                        except (TypeError, ValueError):
                            key_raw = None
                    try:
                        parsed[int(key_raw)] = item
                    except (TypeError, ValueError):
                        continue
        return parsed

    def direct(self, scenes: List[Dict[str, Any]], chapter: int) -> List[Dict[str, Any]]:
        self._load_rolling_summary(chapter)
        planned_shots = self.plan_shots(scenes)
        directed_shots: List[Dict[str, Any]] = []
        history: List[Dict[str, Any]] = []
        previous: Dict[str, Any] = {}
        active_outfits: Dict[str, str] = {}
        total = len(planned_shots)
        for start in range(0, total, self.batch_size):
            batch = planned_shots[start : start + self.batch_size]
            parsed = self._ask_batch(batch, chapter, history)
            missing = [s for s in batch if s["index"] not in parsed]
            if missing and len(batch) > 1:
                half = max(1, len(missing) // 2)
                for part in (missing[:half], missing[half:]):
                    if part:
                        parsed.update(self._ask_batch(part, chapter, history))
            for shot in batch:
                raw = parsed.get(shot["index"])
                meta = self._validate(shot, raw or {}, previous, chapter=chapter, active_outfits=active_outfits)
                meta["fallback"] = raw is None
                if raw is None:
                    log(f"Shot {shot['index']} (cảnh {shot.get('scene_index')}): LLM không trả kết quả, dùng suy luận dự phòng.", "Cảnh báo")
                directed_shot = {**shot, "meta": meta}
                directed_shots.append(directed_shot)
                for chunk in shot.get("audio_chunks", []):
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
                        "shot_index": shot["index"],
                        "scene_index": shot.get("scene_index"),
                        "shot_type": meta.get("shot_type"),
                        "focus": meta.get("focus_character_id"),
                        "visible": meta.get("visible_character_ids"),
                        "outfits": meta.get("outfits"),
                        "location_id": meta.get("location_id"),
                        "time_of_day": meta.get("time_of_day"),
                        "subject": meta.get("subject_en", "")[:120],
                    }
                )
            log(f"Đã đạo diễn {min(start + self.batch_size, total)}/{total} shot", "Đạo diễn")

        # Gom lại theo từng scene (giữ nguyên cấu trúc scenes.json + gắn trường "shots")
        by_scene: Dict[int, List[Dict[str, Any]]] = {}
        for sh in directed_shots:
            by_scene.setdefault(int(sh.get("scene_index", sh["index"])), []).append(sh)

        results: List[Dict[str, Any]] = []
        for scene in scenes:
            scene_shots = self.enforce_shot_variety(by_scene.get(int(scene["index"]), []))
            primary_meta = dict(scene_shots[0]["meta"]) if scene_shots else {}
            results.append({**scene, "meta": primary_meta, "shots": scene_shots})
        self._save_chapter_summary(results, chapter)
        return results

    @staticmethod
    def _as_list(value: Any) -> List[Any]:
        if value is None:
            return []
        return value if isinstance(value, list) else [value]

    def _resolve_outfit(
        self,
        char_id: str,
        chapter: int,
        text: str,
        ai: Dict[str, Any],
        active_outfits: Dict[str, str],
    ) -> str:
        """Giữ trang phục đồng nhất xuyên suốt các shot/cảnh theo Bible của chương, trừ khi truyện nói đổi đồ."""
        bible_outfit = self.chars.get_outfit(char_id, chapter).strip()
        ai_outfits = ai.get("outfits") if isinstance(ai.get("outfits"), dict) else {}
        ai_outfit = str(ai_outfits.get(char_id) or "").strip()
        explicit_change = bool(ai.get("outfit_changed")) or bool(OUTFIT_CHANGE_RE.search(text or ""))

        if explicit_change and ai_outfit:
            active_outfits[char_id] = ai_outfit
            return ai_outfit
        if bible_outfit:
            active_outfits[char_id] = bible_outfit
            return bible_outfit
        if char_id in active_outfits and active_outfits[char_id]:
            return active_outfits[char_id]
        if ai_outfit:
            active_outfits[char_id] = ai_outfit
            return ai_outfit
        return ""

    def _validate(
        self,
        shot: Dict[str, Any],
        ai: Dict[str, Any],
        previous: Dict[str, Any],
        chapter: int = 1,
        active_outfits: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        active_outfits = active_outfits if active_outfits is not None else {}
        shot_role = str(shot.get("shot_role") or "narration").lower()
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
        if not visible and (not ai or visual_type in {"character", "dialogue", "action", "reaction"}):
            visible = self.chars.identify_characters_in_text(shot["text"])[:1]

        # Xác thực speaker_id theo Story Bible.
        expected_speaker = self.chars.resolve_character(shot.get("expected_speaker_id"))
        ai_speaker = self.chars.resolve_character(ai.get("speaker_id"))
        speaker = expected_speaker or ai_speaker
        if shot_role == "dialogue" and not speaker:
            mentioned = self.chars.identify_characters_in_text(shot["text"])
            speaker = mentioned[0] if mentioned else (visible[0] if visible else None)

        # Luật shot thoại: luôn quay NGƯỜI NÓI (single, medium/close-up) để nhép miệng S2V khớp giọng.
        if shot_role == "dialogue" and speaker:
            visible = [speaker]
            focus = speaker
            population = "single"
            visual_type = "dialogue"
        elif population == "none" or visual_type in {"environment", "object", "creature"}:
            visible, population = [], "none"
            speaker = None
        elif population in {"group", "crowd"} and self.allow_crowds:
            visible = visible[: self.max_visible]
        else:
            visible = visible[: self.max_visible]
            population = {0: "none", 1: "single"}.get(len(visible), "pair")
            if population == "none" and ai.get("population_mode") == "single":
                population = "single"
        if focus not in visible:
            focus = visible[0] if visible else None
        if speaker and speaker not in visible:
            speaker = None

        listener = self.chars.resolve_character(ai.get("listener_id"))
        if listener == speaker:
            listener = None
        if not listener and shot_role == "dialogue" and speaker:
            prev_vis = previous.get("visible_character_ids") or []
            listener = next((cid for cid in prev_vis if cid != speaker), None)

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
        mood_en = str(ai.get("mood_en") or "").strip() or str(previous.get("mood_en") or "").strip()

        raw_shot_type = str(ai.get("shot_type") or "").strip()
        if shot_role == "dialogue" and speaker:
            if raw_shot_type in {"close_up", "medium_shot"}:
                shot_type = raw_shot_type
            else:
                shot_type = "close_up" if previous.get("shot_type") == "medium_shot" else "medium_shot"
        elif raw_shot_type in self.VALID_SHOTS:
            shot_type = raw_shot_type
        else:
            if population == "none":
                shot_type = "insert" if visual_type == "object" else "wide_shot"
            elif loc_id and loc_id != previous.get("location_id"):
                shot_type = "wide_shot"
            else:
                shot_type = "action_shot" if visual_type == "action" else "medium_shot"

        try:
            priority = max(0, min(3, int(ai.get("motion_priority", 2 if shot_role == "dialogue" else 1))))
        except (TypeError, ValueError):
            priority = 1

        outfits: Dict[str, str] = {}
        for cid in visible:
            outfit = self._resolve_outfit(cid, chapter, shot.get("text", ""), ai, active_outfits)
            if outfit:
                outfits[cid] = outfit

        positions_en = str(ai.get("positions_en") or "").strip()
        if not positions_en and len(visible) == 2:
            name_a = self.chars.characters.get(visible[0], {}).get("ten_chuan", visible[0])
            name_b = self.chars.characters.get(visible[1], {}).get("ten_chuan", visible[1])
            positions_en = f"{name_a} on the left facing right toward {name_b}, {name_b} on the right facing left"
        eyeline_en = str(ai.get("eyeline_en") or "").strip()
        if not eyeline_en and shot_role == "dialogue" and speaker and listener:
            l_name = self.chars.characters.get(listener, {}).get("ten_chuan", listener)
            eyeline_en = f"looking off-camera toward {l_name} while speaking"

        action_start_en = str(ai.get("action_start_en") or "").strip()
        action_end_en = str(ai.get("action_end_en") or "").strip()
        action_en = str(ai.get("action_en") or "").strip()
        if not action_en and (action_start_en or action_end_en):
            action_en = f"{action_start_en} -> {action_end_en}".strip(" ->")
        props_en = str(ai.get("props_en") or "").strip()
        props_state_en = str(ai.get("props_state_en") or "").strip()

        continuity_notes = str(ai.get("continuity_notes_en") or "").strip()
        if not continuity_notes and previous:
            c_parts = []
            if loc_id and loc_id == previous.get("location_id"):
                c_parts.append(f"same location ({loc_id})")
            if time_of_day == previous.get("time_of_day"):
                c_parts.append(f"same {time_of_day} lighting")
            kept_outfits = [f"{cid} keeps exact chapter outfit" for cid in visible if cid in outfits]
            if kept_outfits:
                c_parts.append("; ".join(kept_outfits))
            continuity_notes = ", ".join(c_parts)

        camera_angle = str(ai.get("camera_angle") or "").strip().lower()
        if camera_angle not in self.VALID_ANGLES:
            camera_angle = "three_quarter" if shot_role == "dialogue" else "eye_level"
        if shot_role == "dialogue" and speaker and camera_angle == "profile":
            camera_angle = "three_quarter"

        return {
            "visual_type": visual_type or ("dialogue" if shot_role == "dialogue" else "story_moment"),
            "shot_role": shot_role,
            "population_mode": population,
            "visible_character_ids": visible,
            "focus_character_id": focus,
            "speaker_id": speaker,
            "listener_id": listener,
            "add_reaction_shot": bool(ai.get("add_reaction_shot", False)),
            "speaker_gender": self.chars.get_gender(speaker) if speaker else "unknown",
            "speaker_age_group": self.chars.get_age_group(speaker) if speaker else "unknown",
            "positions_en": positions_en,
            "eyeline_en": eyeline_en,
            "outfits": outfits,
            "subject_en": str(ai.get("subject_en") or "").strip(),
            "action_start_en": action_start_en,
            "action_end_en": action_end_en,
            "action_en": action_en,
            "expression_en": str(ai.get("expression_en") or "").strip(),
            "props_en": props_en,
            "props_state_en": props_state_en,
            "location_id": loc_id,
            "location_en": location_en,
            "time_of_day": time_of_day,
            "mood_en": mood_en,
            "shot_type": shot_type,
            "shot_size": shot_type,
            "camera_angle": camera_angle,
            "continuity_notes_en": continuity_notes,
            "motion_en": str(ai.get("motion_en") or "").strip(),
            "camera_motion_en": str(ai.get("camera_motion_en") or "").strip(),
            "motion_priority": priority,
            "action_beats_en": beats[:4],
        }

    # ------------------------------------------------- timeline alignment, merging & variety
    @staticmethod
    def _is_mergeable_narration(shot: Dict[str, Any]) -> bool:
        meta = shot.get("meta") or {}
        if meta.get("external_director"):
            return False
        role = str(meta.get("shot_role") or shot.get("shot_role") or "narration").strip().lower()
        if role != "narration":
            return False
        if meta.get("speaker_id") or shot.get("speaker_id"):
            return False
        return True

    @staticmethod
    def _merge_key(shot: Dict[str, Any]) -> Tuple[Tuple[str, ...], str, str]:
        meta = shot.get("meta") or {}
        chars = tuple(sorted(str(c) for c in (meta.get("visible_character_ids") or []) if c))
        loc = str(meta.get("location_id") or meta.get("location_en") or "").strip().casefold()
        tod = str(meta.get("time_of_day") or "").strip().casefold()
        return (chars, loc, tod)

    @staticmethod
    def _merge_into(prev: Dict[str, Any], cur: Dict[str, Any]) -> None:
        prev["chunk_ids"] = list(prev.get("chunk_ids") or []) + list(cur.get("chunk_ids") or [])
        prev["audio_chunks"] = list(prev.get("audio_chunks") or []) + list(cur.get("audio_chunks") or [])
        prev["text"] = " ".join(p for p in (str(prev.get("text") or "").strip(), str(cur.get("text") or "").strip()) if p)
        if "start_ms" in prev and "end_ms" in cur:
            prev["end_ms"] = int(cur["end_ms"])
            prev["duration"] = max(0.6, (int(prev["end_ms"]) - int(prev["start_ms"])) / 1000.0)
        else:
            prev["duration"] = round(float(prev.get("duration") or 0.0) + float(cur.get("duration") or 0.0), 3)
        if "estimated_sec" in prev or "estimated_sec" in cur:
            prev["estimated_sec"] = round(float(prev.get("estimated_sec") or 0.0) + float(cur.get("estimated_sec") or 0.0), 2)

        pm = dict(prev.get("meta") or {})
        cm = dict(cur.get("meta") or {})
        beats = list(pm.get("action_beats_en") or [])
        if not beats and pm.get("action_en"):
            beats.append(str(pm["action_en"]))
        for b in cm.get("action_beats_en") or ([cm["action_en"]] if cm.get("action_en") else []):
            if b and b not in beats:
                beats.append(str(b))
        pm["action_beats_en"] = beats[:4]
        if cm.get("action_end_en"):
            pm["action_end_en"] = cm["action_end_en"]
        if cm.get("action_en") and not pm.get("action_en"):
            pm["action_en"] = cm["action_en"]
        if cm.get("props_en"):
            existing_props = str(pm.get("props_en") or "").strip()
            add_props = str(cm["props_en"]).strip()
            if add_props and add_props.casefold() not in existing_props.casefold():
                pm["props_en"] = f"{existing_props}, {add_props}".strip(", ")
        pm["motion_priority"] = max(int(pm.get("motion_priority", 1)), int(cm.get("motion_priority", 1)))
        prev["meta"] = pm

    @classmethod
    def merge_short_narration_shots(
        cls,
        shots: List[Dict[str, Any]],
        min_sec: float = 2.5,
        max_sec: float = 5.0,
    ) -> List[Dict[str, Any]]:
        """Gộp các shot dẫn truyện liên tiếp ngắn hơn `min_sec` nếu cùng nhân vật hiển thị và địa điểm.
        Shot thoại luôn giữ nguyên từng dòng thoại.
        """
        if len(shots) < 2:
            return list(shots)
        merged: List[Dict[str, Any]] = []
        for raw in shots:
            cur = copy.deepcopy(raw)
            if merged:
                prev = merged[-1]
                if (
                    cls._is_mergeable_narration(prev)
                    and cls._is_mergeable_narration(cur)
                    and cls._merge_key(prev) == cls._merge_key(cur)
                ):
                    prev_dur = float(prev.get("duration") or prev.get("estimated_sec") or 0.0)
                    cur_dur = float(cur.get("duration") or cur.get("estimated_sec") or 0.0)
                    if (prev_dur < min_sec or cur_dur < min_sec) and (prev_dur + cur_dur) <= max_sec + 1e-6:
                        cls._merge_into(prev, cur)
                        continue
            merged.append(cur)
        return merged

    @classmethod
    def enforce_shot_variety(cls, shots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Ép luân phiên góc máy / cỡ cảnh / chuyển động camera sau LLM:
        không bao giờ để 3 shot liên tiếp lặp cùng shot_type + cùng nhân vật + cùng tư thế.
        """
        if not shots:
            return []
        history: List[Dict[str, Any]] = []
        for idx, shot in enumerate(shots):
            meta = dict(shot.get("meta") or {})
            sc_idx = int(shot.get("scene_index", idx + 1))
            role = str(meta.get("shot_role") or shot.get("shot_role") or "narration").strip().lower()
            pop = str(meta.get("population_mode") or "none").strip().lower()
            speaker = meta.get("speaker_id") or shot.get("speaker_id")
            chars_key = tuple(sorted(str(c) for c in (meta.get("visible_character_ids") or []) if c))
            pose_key = str(
                meta.get("action_start_en") or meta.get("action_en") or meta.get("subject_en") or ""
            ).strip().casefold()[:60]
            stype = str(meta.get("shot_type") or "medium_shot").strip().lower()
            if stype not in cls.VALID_SHOTS:
                stype = "medium_shot"

            # Kịch bản đạo diễn ngoài đã được kiểm tra quy tắc đa dạng khung hình: giữ nguyên lựa chọn có chủ đích
            # (chỉ tự luân phiên khi shot bị tách tự động vì vượt shot_max_seconds).
            if meta.get("external_director") and not shot.get("sub_total"):
                angle = str(meta.get("camera_angle") or "eye_level").strip().lower()
                if angle not in cls.VALID_ANGLES:
                    angle = "eye_level"
                cam_move = str(meta.get("camera_motion_en") or "").strip() or cls.CAMERA_MOVES[idx % len(cls.CAMERA_MOVES)]
                meta["shot_type"] = stype
                meta["shot_size"] = stype
                meta["camera_angle"] = angle
                meta["camera_motion_en"] = cam_move
                shot["meta"] = meta
                history.append({
                    "scene": sc_idx,
                    "stype": stype,
                    "chars": chars_key,
                    "pose": pose_key,
                    "angle": angle,
                    "cam_move": cam_move,
                })
                continue

            if role == "dialogue" and speaker:
                pool = ["medium_shot", "close_up"]
                angle_pool = list(cls.DIALOGUE_ANGLES)
                if stype not in pool:
                    stype = "medium_shot"
            elif role == "reaction":
                pool = ["over_shoulder_reaction", "close_up", "medium_shot", "three_quarter"]
                angle_pool = list(cls.CAMERA_ANGLES)
            elif pop == "none":
                pool = ["establishing_wide", "wide_shot", "insert", "close_up"]
                angle_pool = list(cls.CAMERA_ANGLES)
            else:
                if meta.get("props_en"):
                    pool = [
                        "establishing_wide", "medium_shot", "close_up", "over_shoulder",
                        "insert", "action_shot", "low_angle", "high_angle", "profile_shot", "three_quarter",
                    ]
                else:
                    pool = [
                        "establishing_wide", "medium_shot", "close_up", "over_shoulder",
                        "action_shot", "three_quarter", "low_angle", "high_angle", "profile_shot",
                    ]
                angle_pool = list(cls.CAMERA_ANGLES)

            p1 = history[-1] if len(history) >= 1 else None
            p2 = history[-2] if len(history) >= 2 else None

            same_type_2 = bool(p1 and p2 and p1["stype"] == stype and p2["stype"] == stype)
            same_char_2 = bool(p1 and p2 and p1["chars"] == chars_key and p2["chars"] == chars_key)
            same_pose_2 = bool(p1 and p2 and pose_key and p1["pose"] == pose_key and p2["pose"] == pose_key)
            same_full_prev = bool(
                p1 and p1["scene"] == sc_idx and p1["stype"] == stype
                and p1["chars"] == chars_key and pose_key and p1["pose"] == pose_key
            )

            # Luôn phá vỡ chuỗi 3 shot trùng shot_type, hoặc 2 shot liên tiếp trong cùng cảnh trùng cả shot_type + nhân vật + tư thế.
            if same_type_2 or same_full_prev:
                avoid = {p1["stype"]} if p1 else set()
                if p2 and len(pool) > 2:
                    avoid.add(p2["stype"])
                start_pos = (pool.index(stype) + 1) if stype in pool else (idx % len(pool))
                rotated = None
                for offset in range(len(pool)):
                    cand = pool[(start_pos + offset) % len(pool)]
                    if cand not in avoid:
                        rotated = cand
                        break
                if rotated:
                    stype = rotated

            if (same_char_2 and same_pose_2) or same_full_prev:
                pose_cue = cls.POSE_VARIATIONS[idx % len(cls.POSE_VARIATIONS)]
                if pose_cue.casefold() not in str(meta.get("action_start_en") or "").casefold():
                    meta["action_start_en"] = (
                        f"{meta['action_start_en']}, {pose_cue}" if meta.get("action_start_en") else pose_cue
                    )
                if pose_cue.casefold() not in str(meta.get("positions_en") or "").casefold():
                    meta["positions_en"] = (
                        f"{meta['positions_en']}; {pose_cue}" if meta.get("positions_en") else pose_cue
                    )
                pose_key = str(meta.get("action_start_en") or "").strip().casefold()[:60]

            # Luân phiên góc máy (low_angle, high_angle, profile, three_quarter, eye_level).
            angle = str(meta.get("camera_angle") or "").strip().lower()
            prev_angle = p1["angle"] if p1 else ""
            prev2_angle = p2["angle"] if p2 else ""
            if angle not in angle_pool or (p1 and angle == prev_angle and (p1["scene"] == sc_idx or angle == prev2_angle)):
                avoid_angles = {prev_angle} if prev_angle else set()
                if prev2_angle and len(angle_pool) > 2:
                    avoid_angles.add(prev2_angle)
                start_a = (angle_pool.index(angle) + 1) if angle in angle_pool else (idx % len(angle_pool))
                for offset in range(len(angle_pool)):
                    cand_a = angle_pool[(start_a + offset) % len(angle_pool)]
                    if cand_a not in avoid_angles:
                        angle = cand_a
                        break

            # Luân phiên chuyển động camera.
            cam_move = str(meta.get("camera_motion_en") or "").strip()
            prev_move = p1["cam_move"] if p1 else ""
            prev2_move = p2["cam_move"] if p2 else ""
            if not cam_move or (
                p1 and cam_move.casefold() == prev_move.casefold()
                and (p1["scene"] == sc_idx or cam_move.casefold() == prev2_move.casefold())
            ):
                avoid_moves = {prev_move.casefold()} if prev_move else set()
                if prev2_move:
                    avoid_moves.add(prev2_move.casefold())
                for offset in range(len(cls.CAMERA_MOVES)):
                    cand_m = cls.CAMERA_MOVES[(idx + offset) % len(cls.CAMERA_MOVES)]
                    if cand_m.casefold() not in avoid_moves:
                        cam_move = cand_m
                        break

            meta["shot_type"] = stype
            meta["shot_size"] = stype
            meta["camera_angle"] = angle
            meta["camera_motion_en"] = cam_move
            shot["meta"] = meta
            history.append({
                "scene": sc_idx,
                "stype": stype,
                "chars": chars_key,
                "pose": pose_key,
                "angle": angle,
                "cam_move": cam_move,
            })
        return shots

    @staticmethod
    def flatten_shots(directed_scenes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Trải phẳng danh sách cảnh thành danh sách shot (hỗ trợ cả dữ liệu cảnh cũ chưa có trường shots)."""
        shots: List[Dict[str, Any]] = []
        for scene in directed_scenes:
            sub = scene.get("shots")
            if isinstance(sub, list) and sub:
                for sh in sub:
                    item = copy.deepcopy(sh)
                    item.setdefault("scene_index", scene["index"])
                    shots.append(item)
            else:
                item = copy.deepcopy(scene)
                item.setdefault("scene_index", scene["index"])
                item.setdefault("shot_in_scene", 1)
                shots.append(item)
        for idx, sh in enumerate(shots, start=1):
            sh["index"] = idx
        return shots

    def _make_reaction_subshot(
        self,
        base_shot: Dict[str, Any],
        listener_id: str,
        chapter: int,
        start_ms: int,
        end_ms: int,
    ) -> Dict[str, Any]:
        sub = copy.deepcopy(base_shot)
        meta = dict(sub.get("meta") or {})
        listener_name = self.chars.characters.get(listener_id, {}).get("ten_chuan", listener_id)
        speaker_id = meta.get("speaker_id")
        speaker_name = self.chars.characters.get(speaker_id, {}).get("ten_chuan", speaker_id) if speaker_id else "the speaker"
        outfit = self.chars.get_outfit(listener_id, chapter)
        meta.update(
            {
                "visual_type": "reaction",
                "shot_role": "reaction",
                "population_mode": "single",
                "visible_character_ids": [listener_id],
                "focus_character_id": listener_id,
                "speaker_id": None,
                "listener_id": None,
                "add_reaction_shot": False,
                "shot_type": "close_up",
                "shot_size": "close_up",
                "outfits": {listener_id: outfit} if outfit else {},
                "subject_en": f"reaction close-up of {listener_name} listening attentively to {speaker_name}",
                "eyeline_en": f"looking intently off-screen toward {speaker_name}",
                "action_start_en": f"{listener_name} listens with focused eyes",
                "action_end_en": f"{listener_name} reacts with a clear shift in expression and slight head turn",
                "action_en": f"{listener_name} reacts emotionally while listening, brows shifting and head tilting sharply",
                "expression_en": "attentive emotional reaction, expressive eyes and subtle jaw tension",
                "action_beats_en": [
                    f"{listener_name} reacts immediately with shifted gaze, furrowed brow, and subtle head nod toward {speaker_name}"
                ],
                "camera_motion_en": "slow dramatic push-in toward face",
                "continuity_notes_en": f"reaction cut in same location ({meta.get('location_id') or meta.get('location_en', '')}), same {meta.get('time_of_day', 'day')} lighting",
            }
        )
        sub["meta"] = meta
        sub["shot_role"] = "reaction"
        sub["start_ms"] = int(start_ms)
        sub["end_ms"] = int(end_ms)
        sub["duration"] = max(0.6, (end_ms - start_ms) / 1000.0)
        return sub

    def align_shots_to_timeline(
        self,
        directed_scenes: List[Dict[str, Any]],
        timeline: Dict[str, Any],
        chapter: int,
        max_shot_sec: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Căn mốc thời gian thực của từng shot theo timeline audio và tách mọi shot > max_shot_sec (mặc định 5s) thành nhiều keyframe."""
        shots = self.flatten_shots(directed_scenes)
        if not shots:
            return []
        limit_sec = float(self.shot_max_sec if max_shot_sec is None else max_shot_sec)
        starts = {c["id"]: int(c["start_ms"]) for c in (timeline or {}).get("chunks", [])}
        total_ms = int((timeline or {}).get("total_duration_ms", 0))
        silent_starts = {w["shot_index"]: w["start_ms"] for w in (timeline or {}).get("silent_shots", [])}

        raw_starts: List[Optional[int]] = []
        for sh in shots:
            ids = [cid for cid in (sh.get("chunk_ids") or []) if cid in starts]
            raw_starts.append(starts[ids[0]] if ids else silent_starts.get(sh["index"]))
        for i, val in enumerate(raw_starts):
            if val is None:
                raw_starts[i] = raw_starts[i - 1] if i else 0
        raw_starts[0] = 0

        timed: List[Dict[str, Any]] = []
        for i, sh in enumerate(shots):
            s_ms = int(raw_starts[i] or 0)
            e_ms = int(raw_starts[i + 1]) if i + 1 < len(shots) else total_ms
            if e_ms <= s_ms:
                e_ms = s_ms + 600
            sh["start_ms"] = s_ms
            sh["end_ms"] = e_ms
            sh["duration"] = max(0.6, (e_ms - s_ms) / 1000.0)
            timed.append(sh)

        # Gộp các shot dẫn truyện liên tiếp ngắn hơn shot_min_seconds nếu cùng nhân vật & địa điểm (thoại giữ nguyên từng dòng).
        timed = self.merge_short_narration_shots(timed, min_sec=self.shot_min_sec, max_sec=limit_sec)

        aligned: List[Dict[str, Any]] = []
        for sh in timed:
            s_ms = int(sh["start_ms"])
            e_ms = int(sh["end_ms"])
            dur = (e_ms - s_ms) / 1000.0
            meta = sh.get("meta") or {}
            speaker = meta.get("speaker_id")
            listener = meta.get("listener_id")
            wants_reaction = (
                self.enable_reaction_shots
                and speaker
                and listener
                and listener != speaker
                and bool(meta.get("add_reaction_shot"))
                and dur >= max(3.6, self.shot_min_sec * 1.8)
            )

            if dur <= limit_sec and not wants_reaction:
                sh["start_ms"] = s_ms
                sh["end_ms"] = e_ms
                sh["duration"] = max(0.6, dur)
                aligned.append(sh)
                continue

            # Tách shot dài (> 5s) thành nhiều shot với keyframe mới thay vì nối dài 1 keyframe gây cứng/trôi.
            n_parts = max(2, math.ceil(dur / limit_sec - 1e-6)) if dur > limit_sec else 2
            beats = [b for b in (meta.get("action_beats_en") or []) if b]
            framing_cycle = self._split_framing_plan(meta.get("shot_type", "medium_shot"), bool(speaker), n_parts)

            if wants_reaction and n_parts == 2 and dur <= limit_sec:
                # Chia 62% người nói + 38% shot phản ứng người nghe.
                cut_ms = s_ms + int(round((e_ms - s_ms) * 0.62))
                spans = [(s_ms, cut_ms), (cut_ms, e_ms)]
            else:
                step = (e_ms - s_ms) / float(n_parts)
                spans = [
                    (s_ms + int(round(k * step)), e_ms if k == n_parts - 1 else s_ms + int(round((k + 1) * step)))
                    for k in range(n_parts)
                ]

            use_reaction_tail = bool(
                self.enable_reaction_shots
                and speaker
                and listener
                and listener != speaker
                and (wants_reaction or n_parts >= 2)
            )
            for k, (sub_s, sub_e) in enumerate(spans):
                if use_reaction_tail and k == len(spans) - 1:
                    aligned.append(self._make_reaction_subshot(sh, listener, chapter, sub_s, sub_e))
                    continue
                sub = copy.deepcopy(sh)
                sub_meta = dict(sub.get("meta") or {})
                new_shot_type = framing_cycle[min(k, len(framing_cycle) - 1)]
                sub_meta["shot_type"] = new_shot_type
                sub_meta["shot_size"] = new_shot_type
                if k < len(beats):
                    sub_meta["action_en"] = beats[k]
                    sub_meta["action_beats_en"] = [beats[k]]
                elif k == 0 and sub_meta.get("action_start_en"):
                    sub_meta["action_en"] = sub_meta["action_start_en"]
                elif k == len(spans) - 1 and sub_meta.get("action_end_en"):
                    sub_meta["action_en"] = sub_meta["action_end_en"]
                if k > 0:
                    note = sub_meta.get("continuity_notes_en", "")
                    suffix = f"continuation cut {k + 1}/{len(spans)} from previous shot, exact same characters, outfits and setting"
                    sub_meta["continuity_notes_en"] = f"{note}; {suffix}".strip("; ")
                sub["meta"] = sub_meta
                sub["start_ms"] = sub_s
                sub["end_ms"] = sub_e
                sub["duration"] = max(0.6, (sub_e - sub_s) / 1000.0)
                sub["sub_index"] = k
                sub["sub_total"] = len(spans)
                aligned.append(sub)

        # Ép đa dạng góc máy / cỡ cảnh sau gộp & tách shot, rồi đánh lại số thứ tự liên tục.
        aligned = self.enforce_shot_variety(aligned)
        per_scene: Dict[int, int] = {}
        for idx, sh in enumerate(aligned, start=1):
            sc_idx = int(sh.get("scene_index", idx))
            per_scene[sc_idx] = per_scene.get(sc_idx, 0) + 1
            sh["index"] = idx
            sh["shot_in_scene"] = per_scene[sc_idx]
        return aligned

    @staticmethod
    def _split_framing_plan(base_shot_type: str, is_dialogue: bool, n_parts: int) -> List[str]:
        if is_dialogue:
            seq = ["medium_shot", "close_up"] if base_shot_type != "close_up" else ["close_up", "medium_shot"]
        elif base_shot_type == "wide_shot":
            seq = ["wide_shot", "medium_shot", "close_up", "insert"]
        elif base_shot_type == "action_shot":
            seq = ["action_shot", "medium_shot", "close_up"]
        elif base_shot_type == "close_up":
            seq = ["close_up", "medium_shot", "insert"]
        else:
            seq = ["medium_shot", "close_up", "action_shot"]
        return [seq[i % len(seq)] for i in range(n_parts)]

    # ------------------------------------------------------- reference slots
    def _char_label(self, char_id: str) -> str:
        name = self.chars.characters.get(char_id, {}).get("ten_chuan") or char_id
        gender = self.chars.get_gender(char_id)
        noun = {"male": "man", "female": "woman"}.get(gender, "person")
        return f"{name} ({noun})"

    def resolve_references(self, item: Dict[str, Any], chapter: int) -> Dict[str, Any]:
        """Tính danh sách ảnh tham chiếu (tối đa 3 slot) và đúng vai trò từng slot sau casting.

        - Cảnh 1 người / người nói: slot 1 = mặt nhân vật, slot 2 = trang phục (nếu có), slot 3 = địa điểm/đạo cụ.
        - Cảnh 2 người (pair): slot 1 = mặt nhân vật A (trái), slot 2 = mặt nhân vật B (phải), slot 3 = địa điểm hoặc trang phục.
        - Nhân vật đã có ảnh mẫu không bao giờ bị bỏ quên khi xuất hiện hoặc nói thoại.
        """
        meta = item.get("meta") or {}
        ids = list(meta.get("visible_character_ids") or [])
        speaker_id = self.chars.resolve_character(meta.get("speaker_id") or item.get("speaker_id"))
        if speaker_id and meta.get("population_mode") != "none" and speaker_id not in ids:
            ids.insert(0, speaker_id)

        raw_slots: List[Tuple[str, str, str, Optional[str]]] = []

        def add_slot(path: Optional[str], role: str, kind: str, owner: Optional[str] = None) -> None:
            if path and os.path.exists(path):
                raw_slots.append((path, role, kind, owner))

        location_ref = self.locs.get_reference_image(meta.get("location_id")) if meta.get("location_id") else None
        prop_refs: List[Tuple[str, str]] = []
        if self.props:
            text_norm = self.chars._normalise(item.get("text", ""))
            explicit_prop_ids = set(str(pid).strip() for pid in (meta.get("prop_ids") or []) if str(pid).strip())
            for prop_id, prop in self.props.props.items():
                names = [prop.get("name", ""), *prop.get("aliases", [])]
                if prop_id in explicit_prop_ids or any(self.chars._normalise(name) in text_norm for name in names if name):
                    pref = self.props.get_reference_image(prop_id)
                    if pref:
                        prop_refs.append((pref, str(prop.get("name") or prop_id)))

        if len(ids) >= 2:
            # Pair / multi-character: slot 1 = char A (left), slot 2 = char B (right), slot 3 = location or outfit.
            positions = ["left", "right"]
            for idx, cid in enumerate(ids[:2]):
                side = positions[idx]
                face_ref = self.chars.get_reference_image(cid)
                add_slot(
                    face_ref,
                    f"{self._char_label(cid)} ({side}): preserve exact face, gender, and hairstyle",
                    "face",
                    cid,
                )
            add_slot(location_ref, "location and setting: preserve architecture and environment cues", "location")
            focus_order = [meta.get("focus_character_id")] + ids
            seen_focus = set()
            for cid in focus_order:
                if cid and cid not in seen_focus:
                    seen_focus.add(cid)
                    oref = self.chars.get_outfit_reference(cid, chapter)
                    add_slot(
                        oref,
                        f"exact outfit and accessories of {self._char_label(cid)}: preserve garment design and colors",
                        "outfit",
                        cid,
                    )
            for pref, pname in prop_refs:
                add_slot(pref, f"key prop {pname}: preserve design and details", "prop")
        elif len(ids) == 1:
            cid = ids[0]
            add_slot(
                self.chars.get_reference_image(cid),
                f"{self._char_label(cid)} identity and face: preserve exact face, gender, and hairstyle",
                "face",
                cid,
            )
            add_slot(
                self.chars.get_outfit_reference(cid, chapter),
                f"{self._char_label(cid)} exact outfit and accessories: preserve garment design and colors",
                "outfit",
                cid,
            )
            add_slot(location_ref, "location and setting: preserve architecture and environment cues", "location")
            for pref, pname in prop_refs:
                add_slot(pref, f"key prop {pname}: preserve design and details", "prop")
        else:
            add_slot(location_ref, "location and setting: preserve architecture and environment cues", "location")
            for pref, pname in prop_refs:
                add_slot(pref, f"key prop {pname}: preserve design and details", "prop")

        unique_slots: List[Tuple[str, str, str, Optional[str]]] = []
        seen_paths = set()
        for slot in raw_slots:
            key = os.path.normcase(os.path.abspath(slot[0]))
            if key not in seen_paths:
                seen_paths.add(key)
                unique_slots.append(slot)

        qa_refs = [s[0] for s in unique_slots]
        top3 = unique_slots[:3]
        refs = [s[0] for s in top3]
        roles = [f"picture {i + 1} = {s[1]}" for i, s in enumerate(top3)]

        pair_cue = ""
        if len(ids) >= 2 and len(top3) >= 2 and top3[0][2] == "face" and top3[1][2] == "face":
            name_a = self.chars.characters.get(top3[0][3] or "", {}).get("ten_chuan", top3[0][3])
            name_b = self.chars.characters.get(top3[1][3] or "", {}).get("ten_chuan", top3[1][3])
            pair_cue = f"picture 1 is {name_a} (left), picture 2 is {name_b} (right), they are different people"

        return {
            "reference_images": refs,
            "reference_roles": roles,
            "qa_reference_images": qa_refs,
            "pair_ref_cue": pair_cue,
        }

    def refresh_references(self, compiled: List[Dict[str, Any]], chapter: int) -> List[Dict[str, Any]]:
        """Làm mới reference_images / reference_roles sau khi casting để không nhân vật nào bị thiếu ảnh mẫu."""
        for item in compiled:
            resolved = self.resolve_references(item, chapter)
            item["reference_images"] = resolved["reference_images"]
            item["reference_roles"] = resolved["reference_roles"]
            item["qa_reference_images"] = resolved["qa_reference_images"]
            item["pair_ref_cue"] = resolved["pair_ref_cue"]
            pair_cue = resolved["pair_ref_cue"]
            if pair_cue and pair_cue.casefold() not in str(item.get("positive", "")).casefold():
                item["positive"] = f"{pair_cue}, {item['positive']}" if item.get("positive") else pair_cue
        return compiled

    # ------------------------------------------------------- prompt compile
    def _guards(self, text: str, population: str = "pair") -> List[str]:
        lowered = text.casefold()
        found = []
        for guard in self.style.get("context_guards") or []:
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
            return "no people at all, completely empty and deserted, uninhabited, environment and object focus only"
        if population == "single":
            gender = self.chars.get_gender(ids[0]) if ids else "unknown"
            noun = {"male": "man", "female": "woman"}.get(gender, "person")
            return f"exactly one {noun}, single subject"
        if population == "pair":
            return "exactly two different people, clearly separated, distinct faces, they are different people"
        return "a small group of distinct people"

    def _build_motion_text(
        self,
        meta: Dict[str, Any],
        subject: str,
        action: str,
        camera: str,
    ) -> str:
        keep = "keep exact faces, outfits, colors and setting of the first frame, no new people appear"
        start_act = meta.get("action_start_en", "").strip()
        end_act = meta.get("action_end_en", "").strip()
        concrete_action = action.strip()
        if start_act and end_act and start_act.casefold() not in concrete_action.casefold():
            concrete_action = f"starts with {start_act} and transitions smoothly into {end_act}"
        elif not concrete_action:
            concrete_action = "shifts posture decisively, gestures purposefully with hands and turns head"
        props_state = meta.get("props_state_en", "").strip()
        expr = meta.get("expression_en", "").strip()
        dynamic_env = meta.get("motion_en", "").strip()
        # Không dùng cụm rập khuôn "breathing / hair moving" làm motion chính.
        if not dynamic_env or dynamic_env.casefold() in {"natural body movement, breathing, hair and cloth moving", "subtle natural movement"}:
            dynamic_env = "energetic follow-through in sleeves, fabric folds and shifting posture, dynamic light play"
        items = [
            self.art.get("motion_style", ""),
            self.style.get("motion_prefix_en", ""),
            subject,
            concrete_action,
            f"expression: {expr}" if expr else "",
            f"props in motion: {props_state}" if props_state else "",
            dynamic_env,
            camera,
            keep,
        ]
        return ". ".join(p.strip(" .") for p in items if p and p.strip())

    def compile(
        self,
        directed: List[Dict[str, Any]],
        chapter: int,
        override_for: Optional[Callable[[int], Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        # Hỗ trợ cả danh sách cảnh (có trường shots) lẫn danh sách shot đã trải phẳng.
        items = self.flatten_shots(directed) if any(isinstance(d.get("shots"), list) and d.get("shots") for d in directed) else directed
        compiled = []
        for scene in items:
            meta = dict(scene.get("meta") or {})
            sc_idx = int(scene.get("scene_index", scene["index"]))
            override: Dict[str, Any] = override_for(sc_idx) or {} if override_for else {}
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

            ids = list(meta.get("visible_character_ids") or [])
            speaker = self.chars.resolve_character(meta.get("speaker_id"))
            if speaker and meta.get("population_mode") != "none" and speaker not in ids:
                ids.insert(0, speaker)
                meta["visible_character_ids"] = ids

            resolved_refs = self.resolve_references({**scene, "meta": meta}, chapter)
            framing_map = self.style.get("shot_framing") or {}
            framing = framing_map.get(meta.get("shot_type", "medium_shot"), "")
            if meta.get("population_mode", "none") == "none":
                # Cảnh không người: không dùng cỡ cảnh có chữ "figures/face" (model sẽ tự vẽ thêm người)
                framing = framing_map.get("empty_" + str(meta.get("shot_type", "wide_shot")), "") or framing_map.get(
                    "empty", "WIDE establishing shot of an empty deserted place, nobody present"
                )
            parts: List[str] = []
            if resolved_refs["pair_ref_cue"]:
                parts.append(resolved_refs["pair_ref_cue"])
            if framing:
                parts.append(framing)
            angle_key = str(meta.get("camera_angle") or "").strip().lower()
            angle_phrase = (self.style.get("camera_angles") or {}).get(angle_key, "")
            if angle_phrase and angle_key not in str(meta.get("shot_type", "")).lower():
                if angle_phrase.casefold() not in framing.casefold():
                    parts.append(angle_phrase)
            parts.append(self._population_phrase(meta.get("population_mode", "none"), ids))

            # Chuẩn bị nhân vật (ngoại hình + trang phục)
            positions = ["on the left", "on the right"] if len(ids) == 2 else [""]
            meta_outfits = dict(meta.get("outfits") or {})
            char_parts: List[str] = []
            for index, char_id in enumerate(ids):
                # Lấy ngoại hình (gồm masculine cues nếu nam) + trang phục rõ ràng cho MỖI nhân vật xuất hiện.
                base_identity = self.chars.get_character_prompt(char_id, chapter, include_outfit=False)
                outfit = str(meta_outfits.get(char_id) or self.chars.get_outfit(char_id, chapter) or "").strip()
                if outfit:
                    meta_outfits[char_id] = outfit
                label_name = self.chars.characters.get(char_id, {}).get("ten_chuan", char_id)
                where = positions[index] if index < len(positions) else ""
                prefix = f"person {where} ({label_name})".strip() if where else f"person ({label_name})"
                desc_bits = [base_identity] if base_identity else []
                if outfit:
                    desc_bits.append(outfit if outfit.casefold().startswith("wearing ") else f"wearing {outfit}")
                if desc_bits:
                    char_parts.append(f"{prefix}: {', '.join(desc_bits)}")
            meta["outfits"] = meta_outfits

            # Chuẩn bị đạo cụ + mô tả Bible của đạo cụ
            prop_parts: List[str] = []
            if meta.get("props_state_en"):
                prop_parts.append(f"props state: {meta['props_state_en']}")
            if meta.get("props_en"):
                prop_parts.append(f"clearly visible: {meta['props_en']}")
            if self.props and (meta.get("props_en") or meta.get("prop_ids")):
                text_norm = self.chars._normalise(scene.get("text", ""))
                explicit_prop_ids = set(str(pid).strip() for pid in (meta.get("prop_ids") or []) if str(pid).strip())
                seen_prop_vis = set()
                for prop_id, prop in self.props.props.items():
                    names = [prop.get("name", ""), *prop.get("aliases", [])]
                    matched = prop_id in explicit_prop_ids or any(
                        self.chars._normalise(name) in text_norm for name in names if name
                    )
                    vis = str(prop.get("visual_en") or "").strip()
                    if matched and vis and vis.casefold() not in seen_prop_vis:
                        seen_prop_vis.add(vis.casefold())
                        prop_parts.append(vis)

            location = self.locs.description(meta.get("location_id")) or meta.get("location_en", "")
            location_state = str(meta.get("location_state_en") or "").strip() or self.locs.state_at(meta.get("location_id"), chapter)

            if meta.get("schema_version") in (2, 3) and not override.get("subject_en"):
                # Schema v2/v3 ghép prompt từ các trường cấu trúc và visual_en ngắn.
                visual_en = str(meta.get("visual_en") or meta.get("subject_en") or "").strip()
                subject = visual_en
                parts.extend(char_parts)
                for key in ("positions_en", "eyeline_en"):
                    value = str(meta.get(key) or "").strip()
                    if value:
                        parts.append(value)
                action_val = str(meta.get("action_en") or "").strip()
                if not action_val:
                    a_start = str(meta.get("action_start_en") or "").strip()
                    a_end = str(meta.get("action_end_en") or "").strip()
                    action_val = f"{a_start} -> {a_end}".strip(" ->")
                if action_val:
                    parts.append(action_val)
                expr_val = str(meta.get("expression_en") or "").strip()
                if expr_val:
                    parts.append(expr_val)
                parts.extend(prop_parts)
                if location:
                    parts.append(f"setting: {location}")
                if location_state:
                    parts.append(f"current location state: {location_state}")
                if visual_en:
                    parts.append(visual_en)
                light = f"{meta.get('time_of_day', 'day')} lighting"
                mood_val = str(meta.get("mood_en") or "").strip()
                if mood_val and mood_val.casefold() != location_state.casefold():
                    light += f", {mood_val}"
                parts.append(light)
            else:
                subject = meta.get("subject_en") or "a cinematic moment from the story"
                parts.append(subject)
                for key in ("positions_en", "eyeline_en", "action_en", "expression_en"):
                    value = meta.get(key)
                    if value and value.casefold() not in subject.casefold():
                        parts.append(value)
                parts.extend(prop_parts)
                parts.extend(char_parts)
                if location:
                    parts.append(f"setting: {location}")
                if location_state:
                    parts.append(f"current location state: {location_state}")
                light = f"{meta.get('time_of_day', 'day')} lighting"
                if meta.get("mood_en"):
                    light += f", {meta['mood_en']}"
                parts.append(light)
            parts.extend(self._guards(scene.get("text", ""), meta.get("population_mode", "none")))
            parts.append(self.series.get("era_en") or self.style.get("world_en", ""))
            if override.get("extra_en"):
                parts.append(str(override["extra_en"]))
            parts.append(art_positive_for(self.art, meta.get("population_mode", "none")))
            positive = override.get("prompt") or ", ".join(p.strip() for p in parts if p and p.strip())

            gender_neg = self.chars.get_gender_negative(ids)
            neg_pieces = [
                self.art.get("negative", ""),
                self.style.get("negative", ""),
                self.style.get("anatomy_negative", ""),
                ANTI_DUPLICATE_NEGATIVE,
                gender_neg,
                (self.style.get("population_negative") or {}).get(meta.get("population_mode", "none"), ""),
            ]
            seen_neg = set()
            dedup_neg = []
            for chunk_neg in neg_pieces:
                for tok in str(chunk_neg or "").split(","):
                    t = tok.strip()
                    if t and t.casefold() not in seen_neg:
                        seen_neg.add(t.casefold())
                        dedup_neg.append(t)
            negative = ", ".join(dedup_neg)

            camera = meta.get("camera_motion_en") or "smooth cinematic push-in tracking the action"
            beats = [b for b in (meta.get("action_beats_en") or []) if b] or [meta.get("action_en", "")]
            motion_beats = [self._build_motion_text(meta, subject, b, camera) for b in beats]
            motion_prompt = motion_beats[0]

            speech_prompt = ""
            if speaker:
                who = {"male": "The man", "female": "The woman"}.get(self.chars.get_gender(speaker), "The person")
                speech_prompt = ". ".join(p for p in (
                    f"{who} is speaking expressively, lips and jaw articulating clearly in sync with the words, "
                    "natural animated brow and eye contact, emphatic head tilts and hand gestures while talking",
                    meta.get("expression_en", ""),
                    meta.get("action_en", ""),
                    camera,
                    "keep exact face, outfit, colors and setting of the first frame, no new people appear",
                ) if p)

            motion_negative = ", ".join(
                p for p in (
                    self.style.get("motion_negative", ""),
                    ANTI_DUPLICATE_NEGATIVE,
                    gender_neg,
                    (self.style.get("population_negative") or {}).get(meta.get("population_mode", "none"), ""),
                ) if p
            )

            character_bible = "; ".join(
                f"{cid} ({self.chars.characters.get(cid, {}).get('ten_chuan', cid)}, {self.chars.get_gender(cid)}): "
                f"{self.chars.characters.get(cid, {}).get('ngoai_hinh_en', '')}"
                for cid in ids
            )
            outfit_bible = "; ".join(
                f"{cid}: {meta_outfits.get(cid) or self.chars.get_outfit(cid, chapter)}"
                for cid in ids
                if (meta_outfits.get(cid) or self.chars.get_outfit(cid, chapter))
            )
            location_bible = "; ".join(x for x in (location, location_state) if x)
            prop_bible_items = []
            if self.props:
                text_norm = self.chars._normalise(scene.get("text", ""))
                for prop in self.props.props.values():
                    names = [prop.get("name", ""), *prop.get("aliases", [])]
                    if any(self.chars._normalise(name) in text_norm for name in names if name) and prop.get("visual_en"):
                        prop_bible_items.append(f"{prop.get('name')}: {prop['visual_en']}")

            compiled.append(
                {
                    **scene,
                    "scene_index": sc_idx,
                    "shot_in_scene": int(scene.get("shot_in_scene", 1)),
                    "meta": meta,
                    "character_bible": character_bible,
                    "outfit_bible": outfit_bible,
                    "location_bible": location_bible,
                    "prop_bible": "; ".join(prop_bible_items),
                    "qa_reference_images": resolved_refs["qa_reference_images"],
                    "reference_images": resolved_refs["reference_images"],
                    "reference_roles": resolved_refs["reference_roles"],
                    "pair_ref_cue": resolved_refs["pair_ref_cue"],
                    "positive": positive,
                    "negative": negative,
                    "motion_prompt": motion_prompt,
                    "motion_beats": motion_beats,
                    "speech_prompt": speech_prompt,
                    "speaker_id": speaker,
                    "motion_negative": motion_negative,
                    "motion_override": override.get("motion") if override.get("motion") is not None else meta.get("motion_override"),
                    "seed": int(fingerprint(chapter, sc_idx, scene["index"]), 16) % 2_147_483_000 + 1,
                }
            )
        return compiled


_PEOPLE_STYLE_WORDS = ("skin", "eyes", "eye ", "hair", "hanfu", "brocade", "face", "character", "makeup", "body")


def art_positive_for(art, population_mode):
    """Đuôi phong cách vẽ; cảnh không người bỏ các cụm mô tả người (da, mắt, tóc, hanfu...).

    Qwen-Image-Edit chạy Lightning (cfg ~1) gần như bỏ qua negative prompt, nên chỉ cần
    positive nhắc "skin shading, detailed eyes, hanfu" là model tự vẽ thêm một người lạ.
    """
    positive = str((art or {}).get("positive", "") or "")
    if str(population_mode or "none") != "none":
        return positive
    if (art or {}).get("positive_empty"):
        return str(art["positive_empty"])
    kept = [t.strip() for t in positive.split(",")
            if t.strip() and not any(w in t.lower() for w in _PEOPLE_STYLE_WORDS)]
    return ", ".join(kept)
