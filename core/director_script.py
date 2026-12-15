"""Loader, validator, converter và tạo prompt pack cho kịch bản đạo diễn ngoài (`Chuong_XXXX.director.json`)."""
from collections import Counter
from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from core.character_registry import CharacterRegistry
from core.location_registry import LocationRegistry
from core.prop_registry import PropRegistry
from core.scene_director import OUTFIT_CHANGE_RE, SceneDirector
from core.text_processor import (
    DEFAULT_PAUSES,
    TITLE_RE,
    _speech_metadata,
    _split_long,
    chapter_title,
    clean_paragraphs,
    end_pause_kind,
    split_sentences,
)
from core.utils import format_duration, read_json
from core.vi_normalizer import normalize_for_tts

SCHEMA_VERSION = 1

VALID_KINDS = ("narration", "dialogue", "inner_thought", "system_voice", "action")
VALID_POPULATION_MODES = ("none", "single", "pair")
VALID_SHOT_TYPES = (
    "wide_shot",
    "medium_shot",
    "close_up",
    "over_shoulder",
    "insert",
    "low_angle",
    "high_angle",
    "profile",
)
VALID_MOTION_MODES = ("wan", "still")
VALID_TIMES = ("day", "night", "dawn", "dusk", "indoor")
SPECIAL_SPEAKERS = ("narrator", "system")

SHOT_TYPE_TO_DIRECTOR: Dict[str, str] = {
    "wide_shot": "wide_shot",
    "medium_shot": "medium_shot",
    "close_up": "close_up",
    "over_shoulder": "over_shoulder",
    "insert": "insert",
    "low_angle": "low_angle",
    "high_angle": "high_angle",
    "profile": "profile_shot",
}

SHOT_TYPE_TO_ANGLE: Dict[str, str] = {
    "wide_shot": "eye_level",
    "medium_shot": "three_quarter",
    "close_up": "three_quarter",
    "over_shoulder": "three_quarter",
    "insert": "eye_level",
    "low_angle": "low_angle",
    "high_angle": "high_angle",
    "profile": "profile",
}

POPULATION_EXPECTED_COUNT: Dict[str, int] = {
    "none": 0,
    "single": 1,
    "pair": 2,
}


@dataclass
class DirectorScriptResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    data: Optional[Dict[str, Any]] = None
    stats: Dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ text utils
def cleaned_chapter_paragraphs(raw_text: str) -> List[str]:
    """Trả về danh sách đoạn văn đã làm sạch (loại bỏ sentinel `__SCENE_BREAK__`)."""
    return [p for p in clean_paragraphs(raw_text) if p != "__SCENE_BREAK__"]


def cleaned_chapter_text(paragraphs: List[str]) -> str:
    """Ghép các đoạn văn đã làm sạch (bỏ `__SCENE_BREAK__`) thành văn bản chương chuẩn."""
    return "\n".join(p for p in paragraphs if p != "__SCENE_BREAK__")


def clean_for_match(text: str) -> str:
    """Làm sạch bằng đúng quy tắc `text_processor.clean_paragraphs` rồi chuẩn hóa khoảng trắng."""
    paras = [p for p in clean_paragraphs(str(text or "")) if p != "__SCENE_BREAK__"]
    return re.sub(r"\s+", " ", " ".join(paras)).strip()


def _snippet(text: str, start: int = 0, length: int = 64) -> str:
    s = text[start : start + length]
    if start + length < len(text):
        s += "…"
    return s


def _match_contiguous_spans(
    parts: List[Tuple[str, str]],
    target_text: str,
    container_label: str,
) -> Optional[str]:
    """Kiểm tra ghép liên tiếp `parts` (label, raw_text) khớp chính xác `target_text` (bỏ qua chuẩn hóa khoảng trắng)."""
    target = clean_for_match(target_text)
    if not target:
        return f"{container_label} không có nội dung văn bản để đối chiếu."

    pos = 0
    n = len(target)
    for idx, (label, raw_part) in enumerate(parts):
        part = clean_for_match(raw_part)
        if not part:
            return f"{label}: trường 'text' rỗng sau khi làm sạch."
        # Bỏ qua dấu cách phân tách giữa các đoạn/câu.
        while pos < n and target[pos] == " ":
            pos += 1
        if pos >= n:
            return (
                f"{label}: thừa văn bản so với {container_label} "
                f"(bắt đầu từ «{_snippet(part)}»)."
            )
        if target.startswith(part, pos):
            pos += len(part)
            # Đảm bảo không cắt ngang giữa một từ (trừ khi đã hết hoặc ký tự tiếp là khoảng trắng/dấu câu).
            if pos < n and idx + 1 < len(parts):
                prev_ch = part[-1]
                next_ch = target[pos]
                if prev_ch.isalnum() and next_ch.isalnum():
                    return (
                        f"{label}: cắt ngang giữa từ tại vị trí ~{pos} "
                        f"(«{_snippet(target, max(0, pos - 12), 32)}»)."
                    )
            continue

        # Tìm điểm sai lệch đầu tiên bên trong phần này để báo lỗi chính xác.
        common = 0
        limit = min(len(part), n - pos)
        while common < limit and part[common] == target[pos + common]:
            common += 1
        abs_pos = pos + common
        return (
            f"{label}: văn bản không khớp liên tiếp với {container_label} tại vị trí ký tự {abs_pos}: "
            f"gốc có «{_snippet(target, abs_pos)}», kịch bản có «{_snippet(part, common)}»."
        )

    while pos < n and target[pos] == " ":
        pos += 1
    if pos < n:
        remaining = n - pos
        return (
            f"Tổng các phần con trong {container_label} bị thiếu {remaining} ký tự ở cuối "
            f"(bắt đầu từ «{_snippet(target, pos)}»)."
        )
    return None


# --------------------------------------------------------------- bible helpers
def resolve_outfit_value(
    chars: CharacterRegistry,
    char_id: str,
    raw_value: Any,
    chapter: int,
) -> str:
    """Giải mã giá trị trang phục: nếu trùng `outfit_id` hoặc khóa giai đoạn trong Bible thì lấy mô tả tiếng Anh."""
    text = str(raw_value or "").strip()
    if not text:
        return ""
    record = chars.characters.get(char_id) or {}
    for state in record.get("outfit_states") or []:
        if isinstance(state, dict) and str(state.get("outfit_id") or "").strip() == text:
            desc = str(state.get("description_en") or "").strip()
            if desc:
                return CharacterRegistry.clean_visual(desc)
    stages = record.get("trang_phuc_theo_giai_doan") or {}
    if isinstance(stages, dict) and text in stages and str(stages[text]).strip():
        return CharacterRegistry.clean_visual(str(stages[text]))
    return CharacterRegistry.clean_visual(text)


def infer_time_of_day(location_state_en: str, explicit: Optional[str] = None) -> str:
    """Suy ra `time_of_day` hợp lệ từ trường tường minh hoặc `location_state_en`."""
    if explicit and str(explicit).strip().lower() in VALID_TIMES:
        return str(explicit).strip().lower()
    low = str(location_state_en or "").casefold()
    if any(k in low for k in ("midnight", "moonlit", "moonlight", "starry", "night", "nocturnal")):
        return "night"
    if any(k in low for k in ("dawn", "sunrise", "daybreak", "early morning")):
        return "dawn"
    if any(k in low for k in ("dusk", "sunset", "twilight", "evening")):
        return "dusk"
    if any(k in low for k in ("indoor", "interior", "inside ", "dimly lit hall", "chamber", "cave")):
        return "indoor"
    return "day"


def _parse_props_en(
    raw_props: Any,
    props_registry: Optional[PropRegistry],
    shot_label: str,
    errors: List[str],
) -> Tuple[str, str]:
    """Chuẩn hóa `props_en` (chuỗi hoặc danh sách object/chuỗi) thành `(props_en, props_state_en)`."""
    if raw_props is None:
        return "", ""
    if isinstance(raw_props, str):
        cleaned = raw_props.strip()
        return cleaned, ""
    if isinstance(raw_props, list):
        names: List[str] = []
        states: List[str] = []
        for idx, item in enumerate(raw_props, start=1):
            if isinstance(item, str):
                text = item.strip()
                if text:
                    names.append(text)
            elif isinstance(item, dict):
                prop_id = str(item.get("prop_id") or item.get("id") or "").strip()
                if prop_id:
                    if props_registry is not None and prop_id not in props_registry.props:
                        errors.append(
                            f"{shot_label}: props_en[{idx}] tham chiếu prop_id '{prop_id}' không tồn tại trong Prop Bible."
                        )
                name_en = str(item.get("name_en") or item.get("name") or "").strip()
                if not name_en and prop_id and props_registry is not None:
                    prop_rec = props_registry.props.get(prop_id) or {}
                    name_en = str(prop_rec.get("visual_en") or prop_rec.get("name") or prop_id).strip()
                state_en = str(item.get("state_en") or item.get("state") or "").strip()
                if not name_en and not state_en:
                    errors.append(f"{shot_label}: props_en[{idx}] rỗng (cần name_en và/hoặc state_en).")
                    continue
                if name_en:
                    names.append(name_en)
                if state_en:
                    states.append(f"{name_en}: {state_en}" if name_en else state_en)
            else:
                errors.append(f"{shot_label}: props_en[{idx}] phải là chuỗi hoặc object.")
        return ", ".join(names), "; ".join(states)
    errors.append(f"{shot_label}: trường 'props_en' phải là chuỗi hoặc danh sách.")
    return "", ""


# ------------------------------------------------------------------ validator
def validate_director_script(
    data: Any,
    chapter_paragraphs: List[str],
    chapter: Optional[int],
    chars: CharacterRegistry,
    locs: LocationRegistry,
    props: Optional[PropRegistry] = None,
) -> DirectorScriptResult:
    """Kiểm tra toàn diện kịch bản đạo diễn ngoài v1 đối chiếu với Story Bible và văn bản chương."""
    errors: List[str] = []
    warnings: List[str] = []

    if not isinstance(data, dict):
        return DirectorScriptResult(
            ok=False,
            errors=["Gốc file kịch bản phải là một JSON object."],
        )

    # 1. Kiểm tra cấp chương
    version = data.get("schema_version")
    if version != SCHEMA_VERSION or isinstance(version, bool):
        errors.append(f"Trường 'schema_version' phải bằng {SCHEMA_VERSION} (nhận được: {version!r}).")

    ch_num = data.get("chapter")
    if not isinstance(ch_num, int) or isinstance(ch_num, bool) or ch_num < 1:
        errors.append(f"Trường 'chapter' phải là số nguyên >= 1 (nhận được: {ch_num!r}).")
    elif chapter is not None and ch_num != int(chapter):
        errors.append(f"Trường 'chapter' trong kịch bản ({ch_num}) không khớp số chương đang xử lý ({chapter}).")

    title = data.get("title")
    if not isinstance(title, str) or not title.strip():
        errors.append("Thiếu hoặc rỗng trường 'title' ở cấp chương.")

    summary_vi = data.get("summary_vi")
    if not isinstance(summary_vi, str) or not summary_vi.strip():
        errors.append("Thiếu hoặc rỗng trường 'summary_vi' ở cấp chương.")

    # characters_present
    chars_present: List[str] = []
    raw_chars_present = data.get("characters_present")
    if not isinstance(raw_chars_present, list):
        errors.append("Trường 'characters_present' phải là danh sách ID nhân vật trong Character Bible.")
    else:
        for cid in raw_chars_present:
            if not isinstance(cid, str) or not cid.strip():
                errors.append(f"Phần tử không hợp lệ trong 'characters_present': {cid!r}.")
                continue
            cid_s = cid.strip()
            if cid_s not in chars.characters:
                errors.append(
                    f"Nhân vật '{cid_s}' trong 'characters_present' không tồn tại trong Character Bible "
                    f"(các ID hiện có: {', '.join(sorted(chars.characters)) or '(trống)'})."
                )
            elif cid_s not in chars_present:
                chars_present.append(cid_s)

    # location_ids
    location_ids: List[str] = []
    raw_loc_ids = data.get("location_ids")
    if not isinstance(raw_loc_ids, list):
        errors.append("Trường 'location_ids' phải là danh sách ID địa điểm trong Location Bible.")
    else:
        for lid in raw_loc_ids:
            if not isinstance(lid, str) or not lid.strip():
                errors.append(f"Phần tử không hợp lệ trong 'location_ids': {lid!r}.")
                continue
            lid_s = lid.strip()
            if lid_s not in locs.locations:
                errors.append(
                    f"Địa điểm '{lid_s}' trong 'location_ids' không tồn tại trong Location Bible "
                    f"(các ID hiện có: {', '.join(sorted(locs.locations)) or '(trống)'})."
                )
            elif lid_s not in location_ids:
                location_ids.append(lid_s)

    # props_present (tùy chọn)
    if "props_present" in data and data["props_present"] is not None:
        if not isinstance(data["props_present"], list):
            errors.append("Trường 'props_present' phải là danh sách ID đạo cụ.")
        elif props is not None:
            for pid in data["props_present"]:
                if not isinstance(pid, str) or pid.strip() not in props.props:
                    errors.append(f"Đạo cụ '{pid}' trong 'props_present' không tồn tại trong Prop Bible.")

    # outfit_by_character
    resolved_chapter_outfits: Dict[str, str] = {}
    raw_obc = data.get("outfit_by_character")
    if not isinstance(raw_obc, dict):
        errors.append("Trường 'outfit_by_character' phải là JSON object ánh xạ char_id -> outfit_id hoặc mô tả tiếng Anh.")
    else:
        target_ch = ch_num if isinstance(ch_num, int) and not isinstance(ch_num, bool) else (chapter or 1)
        for cid, val in raw_obc.items():
            if not isinstance(cid, str) or cid not in chars.characters:
                errors.append(f"Khóa '{cid}' trong 'outfit_by_character' không tồn tại trong Character Bible.")
                continue
            if not isinstance(val, str) or not val.strip():
                errors.append(f"Trang phục của '{cid}' trong 'outfit_by_character' phải là chuỗi không rỗng.")
                continue
            resolved_chapter_outfits[cid] = resolve_outfit_value(chars, cid, val, target_ch)

    # 2. Kiểm tra danh sách scenes & shots
    scenes = data.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        errors.append("Trường 'scenes' phải là danh sách có ít nhất 1 cảnh.")
        return DirectorScriptResult(ok=False, errors=errors, warnings=warnings, data=data)

    chapter_text = cleaned_chapter_text(chapter_paragraphs)
    scene_parts: List[Tuple[str, str]] = []
    flat_shots_for_framing: List[Tuple[str, str]] = []  # (label, shot_type)

    kind_counts: Counter = Counter()
    shot_type_counts: Counter = Counter()
    pop_counts: Counter = Counter()
    motion_counts: Counter = Counter()
    lipsync_count = 0
    used_chars: set = set()
    used_locs: set = set()
    total_shots = 0
    est_seconds = 0.0
    target_ch = ch_num if isinstance(ch_num, int) and not isinstance(ch_num, bool) else (chapter or 1)

    for s_idx, scene in enumerate(scenes, start=1):
        s_label = f"Cảnh {s_idx}"
        if not isinstance(scene, dict):
            errors.append(f"{s_label}: phải là JSON object.")
            continue

        sc_num = scene.get("scene_index")
        if sc_num is not None:
            if not isinstance(sc_num, int) or isinstance(sc_num, bool) or sc_num != s_idx:
                errors.append(f"{s_label}: 'scene_index' phải đánh số liên tục ({s_idx}, nhận được {sc_num!r}).")

        sc_loc = scene.get("location_id")
        if sc_loc is not None and sc_loc != "":
            if not isinstance(sc_loc, str) or sc_loc.strip() not in locs.locations:
                errors.append(f"{s_label}: location_id '{sc_loc}' không tồn tại trong Location Bible.")

        sc_text = scene.get("text")
        if not isinstance(sc_text, str) or not sc_text.strip():
            errors.append(f"{s_label}: thiếu hoặc rỗng trường 'text'.")
            continue
        scene_parts.append((s_label, sc_text))

        shots = scene.get("shots")
        if not isinstance(shots, list) or not shots:
            errors.append(f"{s_label}: trường 'shots' phải là danh sách có ít nhất 1 shot.")
            continue

        shot_parts: List[Tuple[str, str]] = []
        for sh_idx, shot in enumerate(shots, start=1):
            total_shots += 1
            sh_label = f"Cảnh {s_idx}, shot {sh_idx}"
            if not isinstance(shot, dict):
                errors.append(f"{sh_label}: phải là JSON object.")
                continue

            sh_text = shot.get("text")
            if not isinstance(sh_text, str) or not sh_text.strip():
                errors.append(f"{sh_label}: thiếu hoặc rỗng trường 'text'.")
            else:
                shot_parts.append((sh_label, sh_text))
                cleaned_sh = clean_for_match(sh_text)
                if not re.search(r"\w", cleaned_sh):
                    errors.append(f"{sh_label}: trường 'text' không có từ đọc được cho TTS.")
                est_seconds += max(0.8, len(re.sub(r"\s+", "", cleaned_sh)) / 12.0 + 0.3)

            # kind
            kind = shot.get("kind")
            if not isinstance(kind, str) or kind not in VALID_KINDS:
                errors.append(
                    f"{sh_label}: 'kind' không hợp lệ ({kind!r}). Phải là một trong: {', '.join(VALID_KINDS)}."
                )
                kind = ""
            else:
                kind_counts[kind] += 1

            # speaker_id
            speaker_id = shot.get("speaker_id")
            if not isinstance(speaker_id, str) or not speaker_id.strip():
                errors.append(f"{sh_label}: thiếu hoặc rỗng trường 'speaker_id'.")
                speaker_id = ""
            else:
                speaker_id = speaker_id.strip()
                if speaker_id not in SPECIAL_SPEAKERS and speaker_id not in chars.characters:
                    errors.append(
                        f"{sh_label}: speaker_id '{speaker_id}' không tồn tại trong Character Bible "
                        "(và không phải 'narrator' hay 'system')."
                    )

            # visible_character_ids
            visible: List[str] = []
            raw_vis = shot.get("visible_character_ids")
            if not isinstance(raw_vis, list):
                errors.append(f"{sh_label}: 'visible_character_ids' phải là danh sách ID nhân vật.")
            else:
                if len(raw_vis) > 2:
                    errors.append(
                        f"{sh_label}: 'visible_character_ids' có {len(raw_vis)} nhân vật, vượt quá giới hạn tối đa 2."
                    )
                for cid in raw_vis:
                    if not isinstance(cid, str) or not cid.strip():
                        errors.append(f"{sh_label}: ID nhân vật không hợp lệ trong 'visible_character_ids': {cid!r}.")
                        continue
                    cid_s = cid.strip()
                    if cid_s not in chars.characters:
                        errors.append(
                            f"{sh_label}: nhân vật '{cid_s}' trong 'visible_character_ids' không tồn tại trong Character Bible."
                        )
                    elif cid_s in visible:
                        errors.append(f"{sh_label}: trùng lặp nhân vật '{cid_s}' trong 'visible_character_ids'.")
                    else:
                        visible.append(cid_s)
                        used_chars.add(cid_s)
                        if chars_present and cid_s not in chars_present:
                            warnings.append(
                                f"{sh_label}: nhân vật '{cid_s}' xuất hiện trên hình nhưng chưa liệt kê trong 'characters_present'."
                            )

            # population_mode
            pop = shot.get("population_mode")
            if not isinstance(pop, str) or pop not in VALID_POPULATION_MODES:
                errors.append(
                    f"{sh_label}: 'population_mode' không hợp lệ ({pop!r}). Phải là: none | single | pair."
                )
                pop = ""
            else:
                pop_counts[pop] += 1
                if isinstance(raw_vis, list) and len(raw_vis) != POPULATION_EXPECTED_COUNT[pop]:
                    errors.append(
                        f"{sh_label}: 'population_mode' là '{pop}' (cần {POPULATION_EXPECTED_COUNT[pop]} nhân vật) "
                        f"nhưng 'visible_character_ids' có {len(raw_vis)} nhân vật."
                    )

            # lipsync
            lipsync = shot.get("lipsync")
            if not isinstance(lipsync, bool):
                errors.append(f"{sh_label}: trường 'lipsync' phải là boolean (true/false).")
                lipsync = False
            elif lipsync:
                lipsync_count += 1

            # Luật speaker / inner_thought / system_voice / dialogue / lipsync
            if kind == "dialogue":
                if speaker_id in SPECIAL_SPEAKERS or speaker_id not in chars.characters:
                    errors.append(
                        f"{sh_label}: shot loại 'dialogue' bắt buộc 'speaker_id' là ID nhân vật thật trong Bible "
                        f"(nhận được: {speaker_id!r})."
                    )
                elif speaker_id not in visible:
                    errors.append(
                        f"{sh_label}: shot thoại ('dialogue') của '{speaker_id}' phải hiển thị người nói trong 'visible_character_ids'."
                    )
                if lipsync and (pop != "single" or visible != [speaker_id]):
                    errors.append(
                        f"{sh_label}: 'lipsync: true' chỉ dùng khi người nói xuất hiện một mình trên hình "
                        f"(population_mode='single' và visible_character_ids=['{speaker_id}'])."
                    )
            elif kind == "inner_thought":
                if speaker_id in SPECIAL_SPEAKERS or speaker_id not in chars.characters:
                    errors.append(
                        f"{sh_label}: shot suy nghĩ nội tâm ('inner_thought') bắt buộc 'speaker_id' là ID nhân vật đang nghĩ."
                    )
                if lipsync:
                    errors.append(f"{sh_label}: shot suy nghĩ nội tâm ('inner_thought') không được bật 'lipsync: true'.")
                if visible and speaker_id and speaker_id not in visible:
                    errors.append(
                        f"{sh_label}: shot suy nghĩ nội tâm của '{speaker_id}' chỉ được hiển thị chính người đang nghĩ "
                        f"hoặc cảnh chèn không người (population_mode='none'), không được vẽ người lạ ({visible})."
                    )
            elif kind == "system_voice":
                if speaker_id != "system":
                    errors.append(f"{sh_label}: shot giọng hệ thống ('system_voice') phải đặt 'speaker_id' là 'system'.")
                if lipsync:
                    errors.append(f"{sh_label}: shot giọng hệ thống ('system_voice') không được bật 'lipsync: true'.")
                if visible and chars_present:
                    strangers = [cid for cid in visible if cid not in chars_present]
                    if strangers:
                        errors.append(
                            f"{sh_label}: shot giọng hệ thống không được vẽ người lạ ngoài chương ({strangers})."
                        )
            elif kind in ("narration", "action"):
                if lipsync:
                    errors.append(f"{sh_label}: shot '{kind}' không được bật 'lipsync: true'.")
                if speaker_id == "system":
                    errors.append(f"{sh_label}: shot '{kind}' không nên đặt speaker_id='system' (hãy dùng 'narrator').")

            # outfits_en
            raw_outfits = shot.get("outfits_en")
            if not isinstance(raw_outfits, dict):
                errors.append(f"{sh_label}: thiếu hoặc sai kiểu trường 'outfits_en' (phải là JSON object).")
            else:
                for cid, ov in raw_outfits.items():
                    if cid not in chars.characters:
                        errors.append(f"{sh_label}: khóa '{cid}' trong 'outfits_en' không tồn tại trong Character Bible.")
                        continue
                    if not isinstance(ov, str) or not ov.strip():
                        errors.append(f"{sh_label}: trang phục của '{cid}' trong 'outfits_en' không được rỗng.")
                for cid in visible:
                    if cid not in raw_outfits or not str(raw_outfits.get(cid) or "").strip():
                        errors.append(
                            f"{sh_label}: nhân vật hiển thị '{cid}' bị thiếu mô tả trang phục trong 'outfits_en'."
                        )
                    else:
                        shot_outfit = resolve_outfit_value(chars, cid, raw_outfits[cid], target_ch)
                        chap_outfit = resolved_chapter_outfits.get(cid) or chars.get_outfit(cid, target_ch)
                        if (
                            chap_outfit
                            and shot_outfit.casefold() != chap_outfit.casefold()
                            and not bool(shot.get("outfit_changed"))
                            and not bool(OUTFIT_CHANGE_RE.search(str(sh_text or "")))
                        ):
                            warnings.append(
                                f"{sh_label}: trang phục của '{cid}' khác với 'outfit_by_character'/Bible "
                                "nhưng văn bản không nêu đổi đồ và chưa đánh dấu 'outfit_changed: true'."
                            )

            # positions_en, eyeline_en, expression_en
            for key in ("positions_en", "eyeline_en", "expression_en"):
                if key not in shot or not isinstance(shot.get(key), str):
                    errors.append(f"{sh_label}: thiếu hoặc sai kiểu trường '{key}' (phải là chuỗi).")

            # props_en
            if "props_en" not in shot:
                errors.append(f"{sh_label}: thiếu trường 'props_en' (dùng '' hoặc [] nếu không có đạo cụ).")
            else:
                _parse_props_en(shot.get("props_en"), props, sh_label, errors)

            # location_id & location_state_en
            loc_id = shot.get("location_id")
            if not isinstance(loc_id, str) or not loc_id.strip():
                errors.append(f"{sh_label}: thiếu hoặc rỗng trường 'location_id'.")
            else:
                loc_id_s = loc_id.strip()
                if loc_id_s not in locs.locations:
                    errors.append(
                        f"{sh_label}: location_id '{loc_id_s}' không tồn tại trong Location Bible "
                        f"(các ID hiện có: {', '.join(sorted(locs.locations)) or '(trống)'})."
                    )
                else:
                    used_locs.add(loc_id_s)
                    if location_ids and loc_id_s not in location_ids:
                        warnings.append(
                            f"{sh_label}: địa điểm '{loc_id_s}' chưa được khai báo trong 'location_ids' ở cấp chương."
                        )

            loc_state = shot.get("location_state_en")
            if not isinstance(loc_state, str) or not loc_state.strip():
                errors.append(f"{sh_label}: thiếu hoặc rỗng trường 'location_state_en' (thời điểm, thời tiết, ánh sáng).")

            # shot_type
            shot_type = shot.get("shot_type")
            if not isinstance(shot_type, str) or shot_type not in VALID_SHOT_TYPES:
                errors.append(
                    f"{sh_label}: 'shot_type' không hợp lệ ({shot_type!r}). Phải là một trong: {', '.join(VALID_SHOT_TYPES)}."
                )
            else:
                shot_type_counts[shot_type] += 1
                flat_shots_for_framing.append((sh_label, shot_type))

            # Cảnh có nhân vật cần positions/eyeline/expression rõ ràng
            if pop == "pair" and isinstance(shot.get("positions_en"), str) and not shot["positions_en"].strip():
                errors.append(f"{sh_label}: cảnh 2 người ('pair') bắt buộc ghi rõ vị trí trái/phải trong 'positions_en'.")
            elif pop == "single" and shot_type != "insert":
                if isinstance(shot.get("positions_en"), str) and not shot["positions_en"].strip():
                    warnings.append(f"{sh_label}: nên điền 'positions_en' cho nhân vật trong khung hình.")
                if isinstance(shot.get("eyeline_en"), str) and not shot["eyeline_en"].strip():
                    warnings.append(f"{sh_label}: nên điền 'eyeline_en' (hướng nhìn) cho nhân vật.")
                if isinstance(shot.get("expression_en"), str) and not shot["expression_en"].strip():
                    warnings.append(f"{sh_label}: nên điền 'expression_en' (biểu cảm khuôn mặt) cho nhân vật.")

            # Các trường tiếng Anh bắt buộc không rỗng
            for req_key in (
                "camera_motion_en",
                "action_start_en",
                "action_end_en",
                "image_prompt_en",
                "motion_prompt_en",
            ):
                val = shot.get(req_key)
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"{sh_label}: thiếu hoặc rỗng trường '{req_key}'.")

            # continuity_note
            if "continuity_note" not in shot or not isinstance(shot.get("continuity_note"), str):
                errors.append(f"{sh_label}: thiếu hoặc sai kiểu trường 'continuity_note' (phải là chuỗi).")

            # motion (tùy chọn)
            motion_val = shot.get("motion")
            if motion_val is not None:
                if not isinstance(motion_val, str) or motion_val not in VALID_MOTION_MODES:
                    errors.append(f"{sh_label}: trường 'motion' không hợp lệ ({motion_val!r}). Chỉ chấp nhận 'wan' hoặc 'still'.")
                else:
                    motion_counts[motion_val] += 1
            else:
                motion_counts["default"] += 1

        # Đối chiếu ghép các shot trong cảnh == scene.text
        if shot_parts:
            shot_err = _match_contiguous_spans(shot_parts, sc_text, f"trường 'text' của {s_label}")
            if shot_err:
                errors.append(shot_err)

    # Đối chiếu ghép các cảnh == văn bản chương đã làm sạch
    if scene_parts and chapter_text:
        chap_err = _match_contiguous_spans(scene_parts, chapter_text, "văn bản chương đã làm sạch")
        if chap_err:
            errors.append(chap_err)

    # Luật không lặp 3 shot_type giống hệt nhau liên tiếp
    for i in range(2, len(flat_shots_for_framing)):
        l0, t0 = flat_shots_for_framing[i - 2]
        l1, t1 = flat_shots_for_framing[i - 1]
        l2, t2 = flat_shots_for_framing[i]
        if t0 == t1 == t2:
            errors.append(
                f"Vi phạm luật luân phiên khung hình: 3 shot liên tiếp ({l0} -> {l1} -> {l2}) "
                f"đều dùng cùng shot_type='{t2}'."
            )

    stats = {
        "chapter": ch_num,
        "title": title if isinstance(title, str) else "",
        "scenes": len(scenes),
        "shots": total_shots,
        "avg_shots_per_scene": round(total_shots / max(1, len(scenes)), 2),
        "kinds": dict(kind_counts),
        "shot_types": dict(shot_type_counts),
        "population_modes": dict(pop_counts),
        "motion_modes": dict(motion_counts),
        "lipsync_shots": lipsync_count,
        "characters_used": sorted(used_chars),
        "locations_used": sorted(used_locs),
        "estimated_duration_sec": round(est_seconds, 1),
    }
    return DirectorScriptResult(
        ok=not errors,
        errors=errors,
        warnings=warnings,
        data=data,
        stats=stats,
    )


def load_and_validate_director_script(
    filepath: str,
    chapter_paragraphs: List[str],
    chapter: Optional[int],
    chars: CharacterRegistry,
    locs: LocationRegistry,
    props: Optional[PropRegistry] = None,
) -> DirectorScriptResult:
    """Đọc file JSON kịch bản đạo diễn ngoài và kiểm tra tính hợp lệ."""
    if not filepath or not os.path.isfile(filepath):
        return DirectorScriptResult(
            ok=False,
            errors=[f"Không tìm thấy file kịch bản đạo diễn: {filepath}"],
        )
    try:
        with open(filepath, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        return DirectorScriptResult(
            ok=False,
            errors=[f"Lỗi cú pháp JSON tại {filepath} (dòng {exc.lineno}, cột {exc.colno}): {exc.msg}"],
        )
    except OSError as exc:
        return DirectorScriptResult(
            ok=False,
            errors=[f"Không đọc được file {filepath}: {exc}"],
        )
    return validate_director_script(data, chapter_paragraphs, chapter, chars, locs, props)


# ------------------------------------------------------- convert to pipeline
def _paragraph_end_offsets(chapter_paragraphs: List[str]) -> Tuple[str, set]:
    """Tính vị trí kết thúc mỗi đoạn văn trong chuỗi chương chuẩn hóa để giữ nhịp nghỉ đoạn tự nhiên."""
    cleaned_paras = [clean_for_match(p) for p in chapter_paragraphs if p != "__SCENE_BREAK__"]
    cleaned_paras = [p for p in cleaned_paras if p]
    joined = " ".join(cleaned_paras)
    ends = set()
    cursor = 0
    for i, para in enumerate(cleaned_paras):
        if i > 0:
            cursor += 1  # dấu cách nối giữa các đoạn
        cursor += len(para)
        ends.add(cursor)
    return joined, ends


def _build_chunks_for_shot(
    shot_text: str,
    shot_kind: str,
    shot_speaker_id: Optional[str],
    chars: CharacterRegistry,
    max_chars: int,
    merge_sentences: bool,
    pause_table: Dict[str, int],
    glossary: Optional[Dict[str, str]],
    is_chapter_start: bool,
    ends_paragraph: bool,
    para_index_start: int,
) -> Tuple[List[Dict[str, Any]], int]:
    """Sinh các chunk TTS cho đúng 1 shot theo cùng quy tắc `core/text_processor.py`."""
    shot_paras = [p for p in clean_paragraphs(shot_text) if p != "__SCENE_BREAK__"]
    if not shot_paras:
        return [], para_index_start

    chunk_kind = {
        "dialogue": "dialogue",
        "inner_thought": "inner_thought",
        "system_voice": "system",
        "narration": "narration",
        "action": "narration",
    }.get(shot_kind, "narration")
    is_dlg_shot = shot_kind == "dialogue"
    audio_speaker = shot_speaker_id if shot_kind in ("dialogue", "inner_thought") else None
    spk_gender = chars.get_gender(audio_speaker) if audio_speaker else "unknown"
    spk_age = chars.get_age_group(audio_speaker) if audio_speaker else "unknown"

    shot_chunks: List[Dict[str, Any]] = []
    cur_para = para_index_start

    for local_p_idx, paragraph in enumerate(shot_paras):
        is_title = is_chapter_start and local_p_idx == 0 and bool(TITLE_RE.match(paragraph))
        pieces: List[str] = []
        for sentence in split_sentences(paragraph):
            pieces.extend(_split_long(sentence, max_chars))

        merged: List[str] = []
        for piece in pieces:
            if (
                merge_sentences
                and merged
                and not is_title
                and len(merged[-1]) + 1 + len(piece) <= max_chars
            ):
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)

        para_chunks: List[Dict[str, Any]] = []
        for piece in merged:
            speech = _speech_metadata(piece)
            display_text = speech["display"]
            tts_text = normalize_for_tts(speech["tts_source"], glossary)
            if end_pause_kind(piece) == "comma":
                tts_text = re.sub(r"[.,;:]$", "", tts_text) + ","
            if not re.search(r"\w", tts_text):
                target = para_chunks[-1] if para_chunks else (shot_chunks[-1] if shot_chunks else None)
                if target is not None:
                    target["pause_after_ms"] = max(
                        target["pause_after_ms"], pause_table["paragraph"] + pause_table["ellipsis"]
                    )
                continue
            para_chunks.append(
                {
                    "id": 0,  # sẽ đánh số toàn cục sau
                    "para": cur_para,
                    "display": display_text,
                    "tts": tts_text,
                    "pause_after_ms": pause_table[end_pause_kind(piece)],
                    "is_title": is_title,
                    "dialogue": is_dlg_shot,
                    "kind": chunk_kind,
                    "speaker_name": speech["speaker_name"],
                    "speaker_id": audio_speaker,
                    "speaker_gender": spk_gender,
                    "age_group": spk_age,
                    "scene_break_before": False,
                }
            )

        if para_chunks:
            is_last_local_para = local_p_idx == len(shot_paras) - 1
            if (not is_last_local_para) or ends_paragraph or is_title or is_dlg_shot:
                boundary = pause_table["paragraph"]
                if is_dlg_shot:
                    boundary = max(boundary, pause_table["dialogue"])
                if is_title:
                    boundary = pause_table["title"]
                para_chunks[-1]["pause_after_ms"] = max(para_chunks[-1]["pause_after_ms"], boundary)
        shot_chunks.extend(para_chunks)
        if not is_last_local_para or ends_paragraph:
            cur_para += 1

    return shot_chunks, cur_para


def convert_director_script(
    data: Dict[str, Any],
    chapter_paragraphs: List[str],
    chapter: int,
    chars: CharacterRegistry,
    locs: LocationRegistry,
    props: Optional[PropRegistry] = None,
    tts_cfg: Optional[Dict[str, Any]] = None,
    glossary: Optional[Dict[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Chuyển kịch bản đạo diễn ngoài đã hợp lệ sang `(directed_scenes, tts_chunks)` chuẩn pipeline."""
    tts_cfg = tts_cfg or {}
    max_chars = int(tts_cfg.get("max_chars", 160))
    merge_sentences = bool(tts_cfg.get("merge_sentences", True))
    pause_table = dict(DEFAULT_PAUSES)
    pause_table.update(tts_cfg.get("pauses_ms") or {})

    raw_obc = data.get("outfit_by_character") or {}
    chapter_outfits = {
        cid: resolve_outfit_value(chars, cid, val, chapter)
        for cid, val in raw_obc.items()
        if cid in chars.characters and str(val or "").strip()
    }

    joined_chapter, para_ends = _paragraph_end_offsets(chapter_paragraphs)
    cursor = 0

    all_chunks: List[Dict[str, Any]] = []
    directed_scenes: List[Dict[str, Any]] = []
    global_shot_index = 0
    para_counter = 0

    for s_idx, scene in enumerate(data.get("scenes") or [], start=1):
        scene_shots: List[Dict[str, Any]] = []
        scene_chunk_ids: List[int] = []
        scene_audio_chunks: List[Dict[str, Any]] = []

        for sh_in_scene, shot in enumerate(scene.get("shots") or [], start=1):
            global_shot_index += 1
            raw_text = str(shot.get("text") or "")
            cleaned_shot = clean_for_match(raw_text)

            # Xác định shot này có kết thúc đúng ranh giới đoạn văn chương không.
            while cursor < len(joined_chapter) and joined_chapter[cursor] == " ":
                cursor += 1
            if cleaned_shot and joined_chapter.startswith(cleaned_shot, cursor):
                cursor += len(cleaned_shot)
            ends_para = cursor in para_ends

            kind = str(shot.get("kind") or "narration")
            raw_speaker = str(shot.get("speaker_id") or "").strip()
            char_speaker = raw_speaker if raw_speaker in chars.characters else None

            shot_chunks, para_counter = _build_chunks_for_shot(
                shot_text=raw_text,
                shot_kind=kind,
                shot_speaker_id=char_speaker,
                chars=chars,
                max_chars=max_chars,
                merge_sentences=merge_sentences,
                pause_table=pause_table,
                glossary=glossary,
                is_chapter_start=(global_shot_index == 1),
                ends_paragraph=ends_para,
                para_index_start=para_counter,
            )
            for ch in shot_chunks:
                ch["id"] = len(all_chunks)
                all_chunks.append(ch)
            if sh_in_scene == 1 and s_idx > 1 and shot_chunks:
                shot_chunks[0]["scene_break_before"] = True

            visible = [str(c).strip() for c in (shot.get("visible_character_ids") or []) if str(c).strip() in chars.characters][:2]
            pop = str(shot.get("population_mode") or {0: "none", 1: "single"}.get(len(visible), "pair"))
            lipsync = bool(shot.get("lipsync", False))
            # Chỉ gán meta["speaker_id"] khi lipsync=True để S2V chỉ chạy đúng shot người nói thành tiếng trên màn hình.
            visual_speaker = char_speaker if (lipsync and kind == "dialogue" and char_speaker in visible) else None
            focus = visual_speaker or (char_speaker if char_speaker in visible else (visible[0] if visible else None))

            raw_outfits = shot.get("outfits_en") if isinstance(shot.get("outfits_en"), dict) else {}
            outfits: Dict[str, str] = {}
            for cid in visible:
                val = resolve_outfit_value(chars, cid, raw_outfits.get(cid), chapter)
                if not val:
                    val = chapter_outfits.get(cid) or chars.get_outfit(cid, chapter)
                if val:
                    outfits[cid] = val

            dummy_errors: List[str] = []
            props_en_str, props_state_from_list = _parse_props_en(shot.get("props_en"), props, "", dummy_errors)
            props_state_en = str(shot.get("props_state_en") or "").strip() or props_state_from_list

            loc_id = str(shot.get("location_id") or scene.get("location_id") or "").strip() or None
            if loc_id and loc_id not in locs.locations:
                loc_id = locs.resolve(loc_id)
            loc_state_en = str(shot.get("location_state_en") or "").strip()
            time_of_day = infer_time_of_day(loc_state_en, shot.get("time_of_day"))
            mood_en = str(shot.get("mood_en") or "").strip() or loc_state_en

            raw_shot_type = str(shot.get("shot_type") or "medium_shot").strip()
            mapped_shot_type = SHOT_TYPE_TO_DIRECTOR.get(raw_shot_type, "medium_shot")
            explicit_angle = str(shot.get("camera_angle") or "").strip().lower()
            camera_angle = (
                explicit_angle
                if explicit_angle in SceneDirector.VALID_ANGLES
                else SHOT_TYPE_TO_ANGLE.get(raw_shot_type, "eye_level")
            )

            action_start = str(shot.get("action_start_en") or "").strip()
            action_end = str(shot.get("action_end_en") or "").strip()
            action_en = f"{action_start} -> {action_end}".strip(" ->")
            motion_prompt_en = str(shot.get("motion_prompt_en") or "").strip()
            camera_motion_en = str(shot.get("camera_motion_en") or "").strip()

            motion_mode = shot.get("motion")
            if motion_mode == "wan":
                motion_override: Optional[bool] = True
            elif motion_mode == "still":
                motion_override = False
            else:
                motion_override = None

            visual_type = {
                "dialogue": "dialogue",
                "action": "action",
                "inner_thought": "character" if visible else "environment",
                "system_voice": "character" if visible else "object",
                "narration": "character" if visible else ("object" if raw_shot_type == "insert" else "environment"),
            }.get(kind, "story_moment")

            shot_role = "dialogue" if (kind == "dialogue" and lipsync) else "narration"

            meta: Dict[str, Any] = {
                "external_director": True,
                "director_kind": kind,
                "visual_type": visual_type,
                "shot_role": shot_role,
                "population_mode": pop,
                "visible_character_ids": visible,
                "focus_character_id": focus,
                "speaker_id": visual_speaker,
                "dialogue_speaker_id": char_speaker,
                "lipsync": lipsync,
                "listener_id": None,
                "add_reaction_shot": False,
                "speaker_gender": chars.get_gender(visual_speaker) if visual_speaker else "unknown",
                "speaker_age_group": chars.get_age_group(visual_speaker) if visual_speaker else "unknown",
                "positions_en": str(shot.get("positions_en") or "").strip(),
                "eyeline_en": str(shot.get("eyeline_en") or "").strip(),
                "outfits": outfits,
                "subject_en": str(shot.get("image_prompt_en") or "").strip(),
                "action_start_en": action_start,
                "action_end_en": action_end,
                "action_en": action_en,
                "expression_en": str(shot.get("expression_en") or "").strip(),
                "props_en": props_en_str,
                "props_state_en": props_state_en,
                "location_id": loc_id,
                "location_en": locs.description(loc_id) if loc_id else "",
                "location_state_en": loc_state_en,
                "time_of_day": time_of_day,
                "mood_en": mood_en,
                "shot_type": mapped_shot_type,
                "shot_size": mapped_shot_type,
                "camera_angle": camera_angle,
                "continuity_notes_en": str(shot.get("continuity_note") or "").strip(),
                "motion_en": motion_prompt_en,
                "camera_motion_en": camera_motion_en,
                "motion_priority": 2 if kind in ("dialogue", "action") else 1,
                "motion_override": motion_override,
                "action_beats_en": [action_en] if action_en else [],
                "fallback": False,
            }

            shot_chunk_ids = [c["id"] for c in shot_chunks]
            est_sec = round(sum(SceneDirector.estimate_chunk_seconds(c) for c in shot_chunks), 2) if shot_chunks else 2.5
            shot_obj: Dict[str, Any] = {
                "index": global_shot_index,
                "scene_index": s_idx,
                "shot_in_scene": sh_in_scene,
                "chunk_ids": shot_chunk_ids,
                "audio_chunks": shot_chunks[:],
                "text": " ".join(c["display"] for c in shot_chunks) or cleaned_shot,
                "shot_role": shot_role,
                "expected_speaker_id": visual_speaker,
                "estimated_sec": est_sec,
                "meta": meta,
            }
            scene_shots.append(shot_obj)
            scene_chunk_ids.extend(shot_chunk_ids)
            scene_audio_chunks.extend(shot_chunks)

        primary_meta = dict(scene_shots[0]["meta"]) if scene_shots else {}
        directed_scenes.append(
            {
                "index": s_idx,
                "chunk_ids": scene_chunk_ids,
                "text": " ".join(c["display"] for c in scene_audio_chunks) or clean_for_match(scene.get("text", "")),
                "audio_chunks": scene_audio_chunks,
                "meta": primary_meta,
                "shots": scene_shots,
            }
        )

    if all_chunks:
        all_chunks[-1]["pause_after_ms"] = max(all_chunks[-1]["pause_after_ms"], 800)

    return directed_scenes, all_chunks


# ----------------------------------------------------------- prompt pack & CLI
def _load_schema_doc(repo_root: str) -> str:
    doc_path = os.path.join(repo_root, "docs", "DIRECTOR_SCRIPT.md")
    if os.path.isfile(doc_path):
        try:
            with open(doc_path, "r", encoding="utf-8") as handle:
                return handle.read().strip()
        except OSError:
            pass
    return (
        "Schema version 1: chapter, title, summary_vi, characters_present, location_ids, "
        "outfit_by_character, scenes[].shots[] với text khớp nguyên văn."
    )


def build_director_pack(
    project: Any,
    chapter: int,
    chapter_path: str,
    style: Dict[str, Any],
    art: Dict[str, Any],
    series: Dict[str, Any],
    repo_root: str,
) -> Tuple[str, Dict[str, Any]]:
    """Tạo file prompt pack `projects/<slug>/director/Chuong_XXXX.prompt.md` cho LLM đạo diễn ngoài."""
    with open(chapter_path, "r", encoding="utf-8") as handle:
        raw_text = handle.read()
    paragraphs = cleaned_chapter_paragraphs(raw_text)
    if not paragraphs:
        raise RuntimeError(f"Chương {chapter} rỗng sau khi làm sạch ({chapter_path}).")

    title = chapter_title(paragraphs) or f"Chương {chapter}"
    cleaned_body = "\n\n".join(paragraphs)

    chars_data = read_json(project.characters_path, {}) or {}
    locs_data = read_json(project.locations_path, {}) or {}
    props_data = read_json(project.props_path, {}) or {}

    # Tóm tắt chương liền trước (nếu có) để giữ mạch liên tục
    prev_summary: Dict[str, Any] = {}
    summaries_file = os.path.join(project.bible_dir, "chapter_summaries.json")
    all_summaries = read_json(summaries_file, {}) or {}
    entries = all_summaries.get("chapters", {}) if isinstance(all_summaries, dict) else {}
    if isinstance(entries, dict):
        eligible = []
        for k, v in entries.items():
            try:
                num = int(k)
            except (TypeError, ValueError):
                continue
            if num < chapter and isinstance(v, dict):
                eligible.append((num, v))
        if eligible:
            prev_summary = max(eligible, key=lambda item: item[0])[1]

    schema_doc = _load_schema_doc(repo_root)
    target_filename = f"Chuong_{chapter:04d}.director.json"
    out_dir = getattr(project, "director_dir", os.path.join(project.root, "director"))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"Chuong_{chapter:04d}.prompt.md")

    sections: List[str] = [
        f"# Director Prompt Pack — {series.get('title') or project.slug} — Chương {chapter}",
        "",
        "## 1. Thông tin chương & phong cách",
        f"- **Dự án:** `{project.slug}` ({series.get('title') or project.slug})",
        f"- **Chương:** `{chapter}`",
        f"- **Tiêu đề:** `{title}`",
        f"- **File kịch bản đầu ra cần tạo:** `{target_filename}`",
        f"- **Thể loại (`genre`):** `{style.get('id') or series.get('genre', '')}` — {style.get('name', '')}",
        f"- **Phong cách vẽ (`art_style`):** `{series.get('art_style', 'donghua_3d')}` — {art.get('name', '')}",
        f"- **Thế giới (`world_en`):** {series.get('setting_en') or style.get('world_en', '')}",
        f"- **Thời đại (`era_en`):** {series.get('era_en') or '(theo thể loại)'}",
        "",
        "### Quy tắc thế giới & tạo hình từ Style Preset",
        f"- **Director rules:** {style.get('director_rules_en', '')}",
        f"- **Character rules:** {style.get('character_rules_en', '')}",
        f"- **Location rules:** {style.get('location_rules_en', '')}",
        f"- **Typical props:** {style.get('props_en', '')}",
        f"- **Art style positive:** {art.get('positive', '')}",
        f"- **Art style negative (tránh):** {art.get('negative', '')}",
        "",
    ]

    if prev_summary:
        sections.extend([
            "## 2. Tóm tắt chương trước (giữ mạch liên tục)",
            "```json",
            json.dumps(prev_summary, ensure_ascii=False, indent=2),
            "```",
            "",
        ])

    sections.extend([
        "## 3. Story Bible (chỉ dùng đúng ID có trong JSON bên dưới)",
        "",
        "### 3.1. Character Bible (`bible/characters.json`)",
        "```json",
        json.dumps(chars_data, ensure_ascii=False, indent=2),
        "```",
        "",
        "### 3.2. Location Bible (`bible/locations.json`)",
        "```json",
        json.dumps(locs_data, ensure_ascii=False, indent=2),
        "```",
        "",
        "### 3.3. Prop Bible (`bible/props.json`)",
        "```json",
        json.dumps(props_data, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 4. Văn bản chương đã làm sạch (BẮT BUỘC giữ nguyên văn 100%, không thêm/bớt từ)",
        "```text",
        cleaned_body,
        "```",
        "",
        "## 5. Schema v1 & Quy tắc Đạo diễn (`docs/DIRECTOR_SCRIPT.md`)",
        "",
        schema_doc,
        "",
    ])

    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(sections))

    info = {
        "path": out_path,
        "target_script": os.path.join(out_dir, target_filename),
        "chapter": chapter,
        "title": title,
        "paragraphs": len(paragraphs),
        "chars_len": len(cleaned_body),
        "bible_characters": len(chars_data),
        "bible_locations": len(locs_data),
        "bible_props": len(props_data),
    }
    return out_path, info


def format_director_report(filepath: str, result: DirectorScriptResult) -> str:
    """Định dạng kết quả kiểm tra & thống kê kịch bản đạo diễn bằng tiếng Việt."""
    lines: List[str] = []
    status = "OK — KỊCH BẢN HỢP LỆ" if result.ok else f"KHÔNG HỢP LỆ ({len(result.errors)} lỗi)"
    lines.append(f"[{'OK' if result.ok else 'XX'}] {status}")
    lines.append(f"File    : {filepath}")

    st = result.stats or {}
    if st:
        lines.append(f"Chương  : {st.get('chapter')} — {st.get('title')}")
        lines.append(
            f"Cảnh/Shot: {st.get('scenes', 0)} cảnh | {st.get('shots', 0)} shot "
            f"(TB {st.get('avg_shots_per_scene', 0):.2f} shot/cảnh) | "
            f"Ước lượng: ~{format_duration(st.get('estimated_duration_sec', 0))}"
        )
        if st.get("kinds"):
            k_str = ", ".join(f"{k}={v}" for k, v in sorted(st["kinds"].items()))
            lines.append(f"Loại shot: {k_str}")
        if st.get("shot_types"):
            t_str = ", ".join(f"{k}={v}" for k, v in sorted(st["shot_types"].items()))
            lines.append(f"Khung hình: {t_str}")
        if st.get("population_modes"):
            p_str = ", ".join(f"{k}={v}" for k, v in sorted(st["population_modes"].items()))
            lines.append(f"Số người : {p_str} | Nhép miệng (lipsync=true): {st.get('lipsync_shots', 0)}")
        if st.get("motion_modes"):
            m_str = ", ".join(f"{k}={v}" for k, v in sorted(st["motion_modes"].items()))
            lines.append(f"Motion   : {m_str}")
        lines.append(
            f"Bible dùng: {len(st.get('characters_used') or [])} nhân vật "
            f"({', '.join(st.get('characters_used') or []) or 'không'}), "
            f"{len(st.get('locations_used') or [])} địa điểm "
            f"({', '.join(st.get('locations_used') or []) or 'không'})"
        )

    if result.errors:
        lines.append("\nLỖI:")
        for err in result.errors:
            lines.append(f"  - {err}")
    if result.warnings:
        lines.append("\nCẢNH BÁO:")
        for warn in result.warnings:
            lines.append(f"  - {warn}")
    return "\n".join(lines)
