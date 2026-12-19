"""Loader, validator, converter và tạo prompt pack cho kịch bản đạo diễn ngoài (`Chuong_XXXX.director.json`)."""
from collections import Counter
from dataclasses import dataclass, field
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import unicodedata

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
from core.utils import format_duration, read_json, write_json
from core.vi_normalizer import normalize_for_tts

SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS = (1, 2, 3)
V2_MAX_VISUAL_WORDS = 35
V2_MAX_MOTION_WORDS = 25
V2_MAX_CONTINUITY_WORDS = 15
DEFAULT_MAX_MAIN_CHARS = 8
CHARS_PER_TOKEN = 3.5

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


def normalize_no_diacritics(text: str) -> str:
    """Chuẩn hóa chữ tiếng Việt không dấu (đ -> d, bỏ dấu thanh/mũ, chữ thường, gọn khoảng trắng)."""
    raw = str(text or "").replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", raw)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    norm = unicodedata.normalize("NFKC", stripped).casefold().strip()
    return re.sub(r"\s+", " ", norm)


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", str(text or "").strip()))


def estimate_tokens(chars: int) -> int:
    """Ước lượng số token xấp xỉ theo công thức chars / 3.5."""
    return int(round(max(0, int(chars)) / CHARS_PER_TOKEN))


def _shorten_text(text: str, max_chars: int = 240) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= max_chars:
        return s
    cut = s[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",; ")
    return (cut or s[: max_chars - 1]) + "…"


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
) -> Tuple[str, str, List[str]]:
    """Chuẩn hóa `props_en` (chuỗi hoặc danh sách object/chuỗi) thành `(props_en, props_state_en, prop_ids)`."""
    if raw_props is None:
        return "", "", []
    if isinstance(raw_props, str):
        cleaned = raw_props.strip()
        return cleaned, "", []
    if isinstance(raw_props, list):
        names: List[str] = []
        states: List[str] = []
        prop_ids: List[str] = []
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
                    elif prop_id not in prop_ids:
                        prop_ids.append(prop_id)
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
        return ", ".join(names), "; ".join(states), prop_ids
    errors.append(f"{shot_label}: trường 'props_en' phải là chuỗi hoặc danh sách.")
    return "", "", []


# ------------------------------------------------------------------ validator
MAX_CONSECUTIVE_EMPTY = 3
MAX_EMPTY_RATIO = 0.5


def _screenplay_lines(screenplay: dict) -> Dict[str, dict]:
    """Giữ thứ tự xuất hiện, kể cả khi ID dòng không theo thứ tự từ điển."""
    return {line["id"]: line for scene in screenplay["scenes"] for line in scene["lines"]}


def _action_duration(shot: dict, lines: List[dict]) -> float:
    if "duration_sec" in shot:
        return shot["duration_sec"]
    return sum(line["duration_sec"] for line in lines)


class _LineCoverage:
    """Theo dõi tham chiếu v3 xuyên qua ranh giới cảnh."""

    def __init__(self, screenplay: dict):
        self.lines = _screenplay_lines(screenplay)
        self.order = {lid: i for i, lid in enumerate(self.lines)}
        self.used: Set[str] = set()
        self.last = -1

    def check_shot(self, shot: dict, label: str, errors: List[str]) -> Tuple[str, float]:
        if "text" in shot:
            errors.append(f"{label}: v3 dùng line_ids, hãy bỏ shot.text.")
        ids = shot.get("line_ids")
        if not isinstance(ids, list) or not ids:
            errors.append(f"{label}: line_ids phải là danh sách không rỗng.")
            return "", 0.0
        lines = []
        for lid in ids:
            if not isinstance(lid, str) or lid not in self.lines:
                errors.append(f"{label}: ID dòng {lid!r} trong line_ids không tồn tại trong screenplay.")
                continue
            if lid in self.used:
                errors.append(f"{label}: trùng ID dòng {lid!r} trong line_ids.")
                continue
            if self.order[lid] < self.last:
                errors.append(f"{label}: line_ids sai thứ tự screenplay tại dòng {lid!r}.")
            self.last = max(self.last, self.order[lid])
            self.used.add(lid)
            lines.append(self.lines[lid])
        if not lines:
            return "", 0.0

        spoken = [line for line in lines if line["kind"] != "action"]
        seconds = 0.0
        for line in spoken or lines:
            if line["kind"] != shot.get("kind"):
                errors.append(f"{label}: kind phải là {line['kind']!r} theo dòng {line['id']}.")
            speaker = line.get("speaker_id", "narrator")
            if shot.get("speaker_id", "narrator") != speaker:
                errors.append(f"{label}: speaker_id phải là {speaker!r} theo dòng {line['id']}.")
            if spoken:
                text = clean_for_match(line["text_vi"])
                if not re.search(r"\w", text):
                    errors.append(f"{label}: dòng {line['id']} không có từ đọc được cho TTS.")
                seconds += SceneDirector.estimate_chunk_seconds({"display": text})
        if not spoken:
            duration = _action_duration(shot, lines)
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0.6:
                errors.append(f"{label}: duration_sec của shot action phải là số hữu hạn từ 0.6 giây.")
            else:
                seconds = duration
        return " ".join(line.get("text_vi") or line["visual_vi"] for line in lines), seconds

    def check_missing(self, errors: List[str]) -> None:
        missing = [lid for lid, line in self.lines.items() if line["kind"] != "action" and lid not in self.used]
        if missing:
            errors.append(f"Thiếu dòng có lời trong line_ids: {', '.join(missing)}.")


def validate_director_script(
    data: Any,
    chapter_paragraphs: List[str],
    chapter: Optional[int],
    chars: CharacterRegistry,
    locs: LocationRegistry,
    props: Optional[PropRegistry] = None,
    screenplay: Optional[dict] = None,
) -> DirectorScriptResult:
    """Đối chiếu với Bible và văn bản gốc (v1/v2) hoặc screenplay đã kiểm tra (v3)."""
    errors: List[str] = []
    warnings: List[str] = []

    if not isinstance(data, dict):
        return DirectorScriptResult(
            ok=False,
            errors=["Gốc file kịch bản phải là một JSON object."],
        )

    # 1. Kiểm tra cấp chương
    version = data.get("schema_version")
    if isinstance(version, bool) or version not in SUPPORTED_SCHEMA_VERSIONS:
        errors.append(
            f"Trường 'schema_version' phải thuộc {list(SUPPORTED_SCHEMA_VERSIONS)} (nhận được: {version!r})."
        )
    if screenplay is not None and version != 3:
        return DirectorScriptResult(False, ["director.source_mode=adapted yêu cầu schema_version: 3."])
    if version == 3 and not screenplay:
        return DirectorScriptResult(False, ["Schema v3 cần screenplay hợp lệ và director.source_mode=adapted."])
    coverage = _LineCoverage(screenplay) if version == 3 else None
    compact = version in (2, 3)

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

    chapter_text = "" if coverage else cleaned_chapter_text(chapter_paragraphs)
    scene_parts: List[Tuple[str, str]] = []
    flat_shots_for_framing: List[Tuple[str, str]] = []  # (label, shot_type)
    flat_pops: List[Tuple[str, str]] = []  # (label, population_mode)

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

    # Trạng thái kế thừa cho Schema v2/v3 (scene defaults -> shot overrides)
    running_loc_id = ""
    running_loc_state = ""
    running_time_of_day: Optional[str] = None
    running_outfits: Dict[str, str] = dict(resolved_chapter_outfits)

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
            else:
                running_loc_id = sc_loc.strip()
                used_locs.add(running_loc_id)
                if location_ids and running_loc_id not in location_ids:
                    warnings.append(
                        f"{s_label}: địa điểm '{running_loc_id}' chưa được khai báo trong 'location_ids' ở cấp chương."
                    )

        sc_loc_state = scene.get("location_state_en")
        if sc_loc_state is not None:
            if not isinstance(sc_loc_state, str):
                errors.append(f"{s_label}: trường 'location_state_en' phải là chuỗi.")
            elif sc_loc_state.strip():
                running_loc_state = sc_loc_state.strip()

        sc_tod = scene.get("time_of_day")
        if sc_tod is not None and sc_tod != "":
            if not isinstance(sc_tod, str) or sc_tod.strip().lower() not in VALID_TIMES:
                errors.append(
                    f"{s_label}: 'time_of_day' không hợp lệ ({sc_tod!r}). Phải là một trong: {', '.join(VALID_TIMES)}."
                )
            else:
                running_time_of_day = sc_tod.strip().lower()

        sc_outfits = scene.get("outfits_en")
        if sc_outfits is not None:
            if not isinstance(sc_outfits, dict):
                errors.append(f"{s_label}: trường 'outfits_en' phải là JSON object.")
            else:
                for cid, ov in sc_outfits.items():
                    if cid not in chars.characters:
                        errors.append(f"{s_label}: khóa '{cid}' trong 'outfits_en' không tồn tại trong Character Bible.")
                        continue
                    if not isinstance(ov, str) or not ov.strip():
                        errors.append(f"{s_label}: trang phục của '{cid}' trong 'outfits_en' không được rỗng.")
                        continue
                    running_outfits[cid] = resolve_outfit_value(chars, cid, ov, target_ch)

        sc_text = scene.get("text")
        if coverage is None:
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
            if coverage is not None:
                sh_text, seconds = coverage.check_shot(shot, sh_label, errors)
                est_seconds += seconds
            elif not isinstance(sh_text, str) or not sh_text.strip():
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
            speaker_id = shot.get("speaker_id", "narrator" if coverage and kind == "action" else None)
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
            if compact and pop is None and isinstance(raw_vis, list) and len(raw_vis) <= 2:
                pop = {0: "none", 1: "single", 2: "pair"}[len(raw_vis)]
            if not isinstance(pop, str) or pop not in VALID_POPULATION_MODES:
                errors.append(
                    f"{sh_label}: 'population_mode' không hợp lệ ({pop!r}). Phải là: none | single | pair."
                )
                pop = ""
            else:
                pop_counts[pop] += 1
                flat_pops.append((sh_label, pop))
                if isinstance(raw_vis, list) and len(raw_vis) != POPULATION_EXPECTED_COUNT[pop]:
                    errors.append(
                        f"{sh_label}: 'population_mode' là '{pop}' (cần {POPULATION_EXPECTED_COUNT[pop]} nhân vật) "
                        f"nhưng 'visible_character_ids' có {len(raw_vis)} nhân vật."
                    )

            # lipsync
            lipsync = shot.get("lipsync")
            if compact and lipsync is None:
                lipsync = False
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

            # outfits_en (v1: bắt buộc trên mỗi shot; v2: kế thừa từ scene/outfit_by_character/shot trước)
            raw_outfits = shot.get("outfits_en")
            if compact and raw_outfits is None:
                raw_outfits_dict: Dict[str, Any] = {}
            elif not isinstance(raw_outfits, dict):
                errors.append(f"{sh_label}: thiếu hoặc sai kiểu trường 'outfits_en' (phải là JSON object).")
                raw_outfits_dict = {}
            else:
                raw_outfits_dict = raw_outfits
                for cid, ov in raw_outfits_dict.items():
                    if cid not in chars.characters:
                        errors.append(f"{sh_label}: khóa '{cid}' trong 'outfits_en' không tồn tại trong Character Bible.")
                        continue
                    if not isinstance(ov, str) or not ov.strip():
                        errors.append(f"{sh_label}: trang phục của '{cid}' trong 'outfits_en' không được rỗng.")
                        continue
                    resolved_ov = resolve_outfit_value(chars, cid, ov, target_ch)
                    if compact:
                        running_outfits[cid] = resolved_ov
                        if bool(shot.get("outfit_changed")) or bool(OUTFIT_CHANGE_RE.search(str(sh_text or ""))):
                            resolved_chapter_outfits[cid] = resolved_ov

            for cid in visible:
                if not compact:
                    if isinstance(raw_outfits, dict) and (cid not in raw_outfits_dict or not str(raw_outfits_dict.get(cid) or "").strip()):
                        errors.append(
                            f"{sh_label}: nhân vật hiển thị '{cid}' bị thiếu mô tả trang phục trong 'outfits_en'."
                        )
                    elif isinstance(raw_outfits, dict):
                        shot_outfit = resolve_outfit_value(chars, cid, raw_outfits_dict[cid], target_ch)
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
                else:
                    eff_outfit = (
                        resolve_outfit_value(chars, cid, raw_outfits_dict[cid], target_ch)
                        if cid in raw_outfits_dict and isinstance(raw_outfits_dict.get(cid), str) and raw_outfits_dict[cid].strip()
                        else (running_outfits.get(cid) or resolved_chapter_outfits.get(cid) or chars.get_outfit(cid, target_ch))
                    )
                    if not eff_outfit:
                        errors.append(
                            f"{sh_label}: nhân vật hiển thị '{cid}' bị thiếu mô tả trang phục (không có trong shot/scene 'outfits_en', 'outfit_by_character' hay Bible)."
                        )
                    elif cid in raw_outfits_dict and isinstance(raw_outfits_dict.get(cid), str) and raw_outfits_dict[cid].strip():
                        chap_outfit = resolved_chapter_outfits.get(cid) or chars.get_outfit(cid, target_ch)
                        if (
                            chap_outfit
                            and eff_outfit.casefold() != chap_outfit.casefold()
                            and not bool(shot.get("outfit_changed"))
                            and not bool(OUTFIT_CHANGE_RE.search(str(sh_text or "")))
                        ):
                            warnings.append(
                                f"{sh_label}: trang phục của '{cid}' khác với 'outfit_by_character'/Bible "
                                "nhưng văn bản không nêu đổi đồ và chưa đánh dấu 'outfit_changed: true'."
                            )

            # positions_en, eyeline_en, expression_en (v2 cho phép bỏ trống khi không đổi / population_mode='none')
            for key in ("positions_en", "eyeline_en", "expression_en"):
                if compact and key not in shot:
                    continue
                if key not in shot or not isinstance(shot.get(key), str):
                    errors.append(f"{sh_label}: thiếu hoặc sai kiểu trường '{key}' (phải là chuỗi).")

            # props_en (v2 cho phép bỏ qua nếu shot không có đạo cụ)
            if "props_en" not in shot:
                if not compact:
                    errors.append(f"{sh_label}: thiếu trường 'props_en' (dùng '' hoặc [] nếu không có đạo cụ).")
            else:
                _parse_props_en(shot.get("props_en"), props, sh_label, errors)

            # location_id, location_state_en & time_of_day (v2 kế thừa từ scene / shot trước)
            raw_loc_id = shot.get("location_id")
            if compact and (raw_loc_id is None or raw_loc_id == ""):
                eff_loc_id = running_loc_id
                if not eff_loc_id:
                    errors.append(f"{sh_label}: thiếu 'location_id' (và không kế thừa được từ cảnh/shot trước).")
                else:
                    used_locs.add(eff_loc_id)
            else:
                if not isinstance(raw_loc_id, str) or not raw_loc_id.strip():
                    errors.append(f"{sh_label}: thiếu hoặc rỗng trường 'location_id'.")
                else:
                    loc_id_s = raw_loc_id.strip()
                    if loc_id_s not in locs.locations:
                        errors.append(
                            f"{sh_label}: location_id '{loc_id_s}' không tồn tại trong Location Bible "
                            f"(các ID hiện có: {', '.join(sorted(locs.locations)) or '(trống)'})."
                        )
                    else:
                        running_loc_id = loc_id_s
                        used_locs.add(loc_id_s)
                        if location_ids and loc_id_s not in location_ids:
                            warnings.append(
                                f"{sh_label}: địa điểm '{loc_id_s}' chưa được khai báo trong 'location_ids' ở cấp chương."
                            )

            raw_loc_state = shot.get("location_state_en")
            if compact and (raw_loc_state is None or raw_loc_state == ""):
                if not running_loc_state:
                    errors.append(
                        f"{sh_label}: thiếu 'location_state_en' (và không kế thừa được từ cảnh/shot trước)."
                    )
            else:
                if not isinstance(raw_loc_state, str) or not raw_loc_state.strip():
                    errors.append(f"{sh_label}: thiếu hoặc rỗng trường 'location_state_en' (thời điểm, thời tiết, ánh sáng).")
                else:
                    running_loc_state = raw_loc_state.strip()

            raw_tod = shot.get("time_of_day")
            if raw_tod is not None and raw_tod != "":
                if not isinstance(raw_tod, str) or raw_tod.strip().lower() not in VALID_TIMES:
                    errors.append(
                        f"{sh_label}: 'time_of_day' không hợp lệ ({raw_tod!r}). Phải là một trong: {', '.join(VALID_TIMES)}."
                    )
                else:
                    running_time_of_day = raw_tod.strip().lower()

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
            pos_val = shot.get("positions_en") if isinstance(shot.get("positions_en"), str) else ""
            eye_val = shot.get("eyeline_en") if isinstance(shot.get("eyeline_en"), str) else ""
            expr_val = shot.get("expression_en") if isinstance(shot.get("expression_en"), str) else ""
            if pop == "pair" and not pos_val.strip():
                errors.append(f"{sh_label}: cảnh 2 người ('pair') bắt buộc ghi rõ vị trí trái/phải trong 'positions_en'.")
            elif pop == "single" and shot_type != "insert":
                if not pos_val.strip():
                    warnings.append(f"{sh_label}: nên điền 'positions_en' cho nhân vật trong khung hình.")
                if not eye_val.strip():
                    warnings.append(f"{sh_label}: nên điền 'eyeline_en' (hướng nhìn) cho nhân vật.")
                if not expr_val.strip():
                    warnings.append(f"{sh_label}: nên điền 'expression_en' (biểu cảm khuôn mặt) cho nhân vật.")

            # Các trường tiếng Anh bắt buộc không rỗng
            req_keys = (
                ("camera_motion_en", "action_start_en", "action_end_en", "motion_prompt_en")
                if compact
                else ("camera_motion_en", "action_start_en", "action_end_en", "image_prompt_en", "motion_prompt_en")
            )
            for req_key in req_keys:
                val = shot.get(req_key)
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"{sh_label}: thiếu hoặc rỗng trường '{req_key}'.")

            if compact:
                has_vis = "visual_en" in shot
                has_img = "image_prompt_en" in shot
                if not has_vis and not has_img:
                    errors.append(f"{sh_label}: Schema v{version} yêu cầu trường 'visual_en' (ngắn <= {V2_MAX_VISUAL_WORDS} từ) hoặc 'image_prompt_en'.")
                else:
                    if has_vis:
                        vis_val = shot.get("visual_en")
                        if not isinstance(vis_val, str):
                            errors.append(f"{sh_label}: trường 'visual_en' phải là chuỗi.")
                        elif _word_count(vis_val) > V2_MAX_VISUAL_WORDS:
                            warnings.append(
                                f"{sh_label}: 'visual_en' dài {_word_count(vis_val)} từ (khuyến nghị <= {V2_MAX_VISUAL_WORDS} từ để tiết kiệm token)."
                            )
                    if has_img and shot.get("image_prompt_en") is not None and not isinstance(shot.get("image_prompt_en"), str):
                        errors.append(f"{sh_label}: trường 'image_prompt_en' phải là chuỗi.")
                mp_val = shot.get("motion_prompt_en")
                if isinstance(mp_val, str) and _word_count(mp_val) > V2_MAX_MOTION_WORDS:
                    warnings.append(
                        f"{sh_label}: 'motion_prompt_en' dài {_word_count(mp_val)} từ (khuyến nghị <= {V2_MAX_MOTION_WORDS} từ trong Schema v{version})."
                    )

            # continuity_note
            if compact:
                if "continuity_note" in shot:
                    cn_val = shot.get("continuity_note")
                    if not isinstance(cn_val, str):
                        errors.append(f"{sh_label}: sai kiểu trường 'continuity_note' (phải là chuỗi).")
                    elif _word_count(cn_val) > V2_MAX_CONTINUITY_WORDS:
                        warnings.append(
                            f"{sh_label}: 'continuity_note' dài {_word_count(cn_val)} từ (khuyến nghị <= {V2_MAX_CONTINUITY_WORDS} từ)."
                        )
            else:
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
    if coverage is not None:
        coverage.check_missing(errors)
    elif scene_parts and chapter_text:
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

    # Luật chống lặp cảnh trống: không quá MAX_CONSECUTIVE_EMPTY shot không người liên tiếp
    run: List[str] = []
    for lbl, pop in flat_pops + [("", "end")]:
        if pop == "none":
            run.append(lbl)
            continue
        if len(run) > MAX_CONSECUTIVE_EMPTY:
            errors.append(
                f"Quá nhiều shot không người liên tiếp ({len(run)} shot: {run[0]} -> {run[-1]}), tối đa "
                f"{MAX_CONSECUTIVE_EMPTY}. Chèn shot có nhân vật đang nói/nghĩ/hành động (single/pair) xen giữa."
            )
        run = []
    if flat_pops:
        empty_ratio = sum(1 for _, p in flat_pops if p == "none") / len(flat_pops)
        if empty_ratio > MAX_EMPTY_RATIO:
            errors.append(
                f"Tỷ lệ shot không người {empty_ratio:.0%} vượt mức {MAX_EMPTY_RATIO:.0%}: video sẽ lặp cảnh trống. "
                "Đoạn dẫn truyện về nhân vật phải vẽ nhân vật đó (population_mode single)."
            )

    stats = {
        "schema_version": version if version in SUPPORTED_SCHEMA_VERSIONS else None,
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
    screenplay: Optional[dict] = None,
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
    except (OSError, UnicodeError) as exc:
        return DirectorScriptResult(
            ok=False,
            errors=[f"Không đọc được file {filepath}: {exc}"],
        )
    return validate_director_script(data, chapter_paragraphs, chapter, chars, locs, props, screenplay)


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

        is_last_local_para = local_p_idx == len(shot_paras) - 1
        if para_chunks:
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
    screenplay: Optional[dict] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Chuyển kịch bản đã hợp lệ sang danh sách cảnh và chunk TTS chuẩn pipeline."""
    tts_cfg = tts_cfg or {}
    max_chars = int(tts_cfg.get("max_chars", 160))
    merge_sentences = bool(tts_cfg.get("merge_sentences", True))
    pause_table = dict(DEFAULT_PAUSES)
    pause_table.update(tts_cfg.get("pauses_ms") or {})

    version = int(data.get("schema_version") or 1)
    compact = version in (2, 3)
    if version == 3 and not screenplay:
        raise ValueError("Schema v3 cần screenplay hợp lệ.")
    line_map = _screenplay_lines(screenplay) if version == 3 else None
    last_spoken_id = None
    if line_map is not None:
        last_spoken_id = next((lid for lid in reversed(line_map) if line_map[lid]["kind"] != "action"), None)

    raw_obc = data.get("outfit_by_character") or {}
    chapter_outfits = {
        cid: resolve_outfit_value(chars, cid, val, chapter)
        for cid, val in raw_obc.items()
        if cid in chars.characters and str(val or "").strip()
    }

    joined_chapter, para_ends = _paragraph_end_offsets(chapter_paragraphs) if line_map is None else ("", set())
    cursor = 0

    all_chunks: List[Dict[str, Any]] = []
    directed_scenes: List[Dict[str, Any]] = []
    global_shot_index = 0
    para_counter = 0

    # Trạng thái kế thừa liên cảnh / liên shot cho Schema v2/v3
    running_loc_id: Optional[str] = None
    running_loc_state = ""
    running_time_of_day: Optional[str] = None
    running_outfits: Dict[str, str] = dict(chapter_outfits)

    for s_idx, scene in enumerate(data.get("scenes") or [], start=1):
        scene_shots: List[Dict[str, Any]] = []
        scene_chunk_ids: List[int] = []
        scene_audio_chunks: List[Dict[str, Any]] = []

        # Cập nhật mặc định cấp cảnh (scene defaults)
        sc_loc = str(scene.get("location_id") or "").strip()
        if sc_loc:
            running_loc_id = sc_loc if sc_loc in locs.locations else (locs.resolve(sc_loc) or sc_loc)
        sc_loc_state = str(scene.get("location_state_en") or "").strip()
        if sc_loc_state:
            running_loc_state = sc_loc_state
        sc_tod = str(scene.get("time_of_day") or "").strip().lower()
        if sc_tod in VALID_TIMES:
            running_time_of_day = sc_tod
        if isinstance(scene.get("outfits_en"), dict):
            for cid, ov in scene["outfits_en"].items():
                if cid in chars.characters and isinstance(ov, str) and ov.strip():
                    running_outfits[cid] = resolve_outfit_value(chars, cid, ov, chapter)

        for sh_in_scene, shot in enumerate(scene.get("shots") or [], start=1):
            global_shot_index += 1
            kind = str(shot.get("kind") or "narration")
            raw_speaker = str(shot.get("speaker_id") or "").strip()
            char_speaker = raw_speaker if raw_speaker in chars.characters else None

            if line_map is not None:
                lines = [line_map[lid] for lid in shot["line_ids"]]
                spoken = [line for line in lines if line["kind"] != "action"]
                cleaned_shot = ""
                ends_para = True
            else:
                raw_text = str(shot.get("text") or "")
                cleaned_shot = clean_for_match(raw_text)
                while cursor < len(joined_chapter) and joined_chapter[cursor] == " ":
                    cursor += 1
                if cleaned_shot and joined_chapter.startswith(cleaned_shot, cursor):
                    cursor += len(cleaned_shot)
                ends_para = cursor in para_ends
                spoken = [{"text_vi": raw_text, "kind": kind, "speaker_id": char_speaker}]

            shot_chunks = []
            for line in spoken:
                line_chunks, para_counter = _build_chunks_for_shot(
                    shot_text=line["text_vi"],
                    shot_kind=line["kind"],
                    shot_speaker_id=line["speaker_id"],
                    chars=chars,
                    max_chars=max_chars,
                    merge_sentences=merge_sentences,
                    pause_table=pause_table,
                    glossary=glossary,
                    is_chapter_start=(global_shot_index == 1 and not shot_chunks),
                    ends_paragraph=ends_para,
                    para_index_start=para_counter,
                )
                if line_map is not None:
                    if not line_chunks:
                        raise ValueError(
                            f"Dòng {line['id']} không tạo được chunk TTS từ text_vi. "
                            f"Hãy sửa screenplay hoặc chạy lại adapt-batch cho chương {chapter} với --force."
                        )
                    for chunk in line_chunks:
                        chunk.update(line_id=line["id"], kind=line["kind"], speaker_id=line["speaker_id"])
                    if line["id"] == last_spoken_id:
                        # Tính cả nhịp nghỉ cuối chương dù còn shot không lời phía sau.
                        last = line_chunks[-1]
                        last["pause_after_ms"] = max(last["pause_after_ms"], 800)
                shot_chunks.extend(line_chunks)
            for ch in shot_chunks:
                ch["id"] = len(all_chunks)
                all_chunks.append(ch)
            if (sh_in_scene == 1 or (line_map is not None and not scene_chunk_ids)) and s_idx > 1 and shot_chunks:
                shot_chunks[0]["scene_break_before"] = True

            visible = [str(c).strip() for c in (shot.get("visible_character_ids") or []) if str(c).strip() in chars.characters][:2]
            pop = str(shot.get("population_mode") or {0: "none", 1: "single"}.get(len(visible), "pair"))
            lipsync = bool(shot.get("lipsync", False))
            # Chỉ gán meta["speaker_id"] khi lipsync=True để S2V chỉ chạy đúng shot người nói thành tiếng trên màn hình.
            visual_speaker = char_speaker if (lipsync and kind == "dialogue" and char_speaker in visible) else None
            focus = visual_speaker or (char_speaker if char_speaker in visible else (visible[0] if visible else None))

            raw_outfits = shot.get("outfits_en") if isinstance(shot.get("outfits_en"), dict) else {}
            if compact:
                for cid, ov in raw_outfits.items():
                    if cid in chars.characters and isinstance(ov, str) and ov.strip():
                        running_outfits[cid] = resolve_outfit_value(chars, cid, ov, chapter)
            outfits: Dict[str, str] = {}
            for cid in visible:
                val = resolve_outfit_value(chars, cid, raw_outfits.get(cid), chapter)
                if not val:
                    val = running_outfits.get(cid) or chapter_outfits.get(cid) or chars.get_outfit(cid, chapter)
                if val:
                    outfits[cid] = val

            dummy_errors: List[str] = []
            props_en_str, props_state_from_list, prop_ids = _parse_props_en(
                shot.get("props_en"), props, "", dummy_errors
            )
            props_state_en = str(shot.get("props_state_en") or "").strip() or props_state_from_list

            shot_loc = str(shot.get("location_id") or "").strip()
            if shot_loc:
                loc_id: Optional[str] = shot_loc if shot_loc in locs.locations else (locs.resolve(shot_loc) or shot_loc)
                running_loc_id = loc_id
            elif compact:
                loc_id = running_loc_id
            else:
                loc_id = str(scene.get("location_id") or "").strip() or None
                if loc_id and loc_id not in locs.locations:
                    loc_id = locs.resolve(loc_id)

            shot_loc_state = str(shot.get("location_state_en") or "").strip()
            if shot_loc_state:
                loc_state_en = shot_loc_state
                running_loc_state = shot_loc_state
            elif compact:
                loc_state_en = running_loc_state
            else:
                loc_state_en = sc_loc_state

            shot_tod = str(shot.get("time_of_day") or "").strip().lower()
            if shot_tod in VALID_TIMES:
                explicit_tod: Optional[str] = shot_tod
                running_time_of_day = shot_tod
            elif compact:
                explicit_tod = running_time_of_day
            else:
                explicit_tod = sc_tod if sc_tod in VALID_TIMES else None
            time_of_day = infer_time_of_day(loc_state_en, explicit_tod)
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

            visual_en = str(shot.get("visual_en") or "").strip()
            image_prompt_en = str(shot.get("image_prompt_en") or "").strip()
            subject_en = image_prompt_en or visual_en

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
                "schema_version": version,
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
                "visual_en": visual_en,
                "subject_en": subject_en,
                "action_start_en": action_start,
                "action_end_en": action_end,
                "action_en": action_en,
                "expression_en": str(shot.get("expression_en") or "").strip(),
                "props_en": props_en_str,
                "props_state_en": props_state_en,
                "prop_ids": prop_ids,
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
            if line_map is not None:
                shot_obj["line_ids"] = shot["line_ids"]
                if not spoken:
                    seconds = _action_duration(shot, lines)
                    shot_obj.update(estimated_sec=seconds, duration_sec=seconds)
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

    if all_chunks and line_map is None:
        all_chunks[-1]["pause_after_ms"] = max(all_chunks[-1]["pause_after_ms"], 800)

    return directed_scenes, all_chunks


# ----------------------------------------------------------- end-state handoff
def _extract_props_for_state(
    raw_props: Any,
    props_registry: Optional[PropRegistry],
) -> Tuple[List[str], List[str]]:
    """Trả về `(prop_descriptions, prop_ids)` từ `shot.props_en` để lưu trạng thái cuối chương."""
    descs: List[str] = []
    pids: List[str] = []
    if isinstance(raw_props, str):
        text = raw_props.strip()
        if text:
            descs.append(text)
            if props_registry is not None:
                t_norm = CharacterRegistry._normalise(text)
                t_ascii = normalize_no_diacritics(text)
                for pid, rec in props_registry.props.items():
                    terms = [pid, rec.get("name", ""), *(rec.get("aliases") or []), rec.get("visual_en", "")]
                    for term in terms:
                        if _term_in_text(term, t_norm, t_ascii):
                            if pid not in pids:
                                pids.append(pid)
                            break
    elif isinstance(raw_props, list):
        for item in raw_props:
            if isinstance(item, str) and item.strip():
                descs.append(item.strip())
            elif isinstance(item, dict):
                pid = str(item.get("prop_id") or item.get("id") or "").strip()
                if pid and (props_registry is None or pid in props_registry.props) and pid not in pids:
                    pids.append(pid)
                name = str(item.get("name_en") or item.get("name") or "").strip()
                state = str(item.get("state_en") or item.get("state") or "").strip()
                if name and state:
                    descs.append(f"{name} ({state})")
                elif name or state:
                    descs.append(name or state)
    return descs, pids


def _build_ending_summary_vi(
    data: Dict[str, Any],
    last_loc_name: str,
    last_action_end_en: str,
) -> str:
    """Tạo tóm tắt 2–3 câu mô tả kết thúc chương từ `summary_vi` và các cảnh cuối."""
    sentences: List[str] = []
    chap_sum = re.sub(r"\s+", " ", str(data.get("summary_vi") or "")).strip()
    if chap_sum:
        if chap_sum[-1] not in ".!?…":
            chap_sum += "."
        sentences.append(chap_sum)

    scenes = data.get("scenes") or []
    tail_scenes = scenes[-2:] if len(scenes) >= 2 else scenes
    scene_notes: List[str] = []
    for sc in tail_scenes:
        if not isinstance(sc, dict):
            continue
        sc_sum = re.sub(r"\s+", " ", str(sc.get("summary_vi") or "")).strip()
        if sc_sum:
            if sc_sum[-1] not in ".!?…":
                sc_sum += "."
            if sc_sum not in sentences and sc_sum not in scene_notes:
                scene_notes.append(sc_sum)
    if scene_notes:
        sentences.extend(scene_notes[:2])
    elif scenes and isinstance(scenes[-1], dict):
        last_text = clean_for_match(str(scenes[-1].get("text") or ""))
        if last_text:
            excerpt = last_text[-220:].lstrip(" ,;:")
            if len(last_text) > 220:
                # Bắt đầu ở ranh giới từ cho gọn
                excerpt = excerpt.split(" ", 1)[-1] if " " in excerpt else excerpt
                excerpt = "…" + excerpt
            where = f" tại {last_loc_name}" if last_loc_name else ""
            closing = f"Cuối chương{where}: {excerpt}"
            if closing[-1] not in ".!?…":
                closing += "."
            sentences.append(closing)

    if len(sentences) < 2 and last_action_end_en:
        sentences.append(f"Trạng thái hành động kết thúc: {last_action_end_en.rstrip('.')}.")

    return " ".join(sentences[:3]).strip()


def extract_director_state(
    data: Dict[str, Any],
    chapter: int,
    chars: CharacterRegistry,
    locs: LocationRegistry,
    props: Optional[PropRegistry] = None,
) -> Dict[str, Any]:
    """Trích xuất trạng thái cuối chương (`Chuong_XXXX.state.json`) từ kịch bản đã hợp lệ để bàn giao chương sau."""
    target_ch = int(data.get("chapter") or chapter)
    raw_obc = data.get("outfit_by_character") or {}
    running_outfits_raw: Dict[str, str] = {
        cid: str(val).strip()
        for cid, val in raw_obc.items()
        if isinstance(cid, str) and cid in chars.characters and isinstance(val, str) and val.strip()
    }
    running_outfits_en: Dict[str, str] = {
        cid: resolve_outfit_value(chars, cid, val, target_ch)
        for cid, val in running_outfits_raw.items()
    }

    running_loc_id = ""
    running_loc_state = ""
    running_tod: Optional[str] = None
    last_mood_en = ""
    last_action_end = ""
    last_shot_chars: List[str] = []

    char_states: Dict[str, Dict[str, Any]] = {}
    for cid in data.get("characters_present") or []:
        if isinstance(cid, str) and cid in chars.characters:
            raw_ov = running_outfits_raw.get(cid, "")
            en_ov = running_outfits_en.get(cid) or chars.get_outfit(cid, target_ch)
            char_states[cid] = {
                "name": chars.characters[cid].get("ten_chuan", cid),
                "outfit_raw": raw_ov,
                "outfit_en": en_ov,
                "position_en": "",
                "holding_props": [],
                "holding_prop_ids": [],
            }

    scenes = data.get("scenes") or []
    last_scene_chars: List[str] = []
    last_scene_prop_ids: List[str] = []

    for s_idx, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            continue
        is_last_scene = s_idx == len(scenes)
        if is_last_scene:
            last_scene_chars = []
            last_scene_prop_ids = []

        sc_loc = str(scene.get("location_id") or "").strip()
        if sc_loc:
            running_loc_id = sc_loc if sc_loc in locs.locations else (locs.resolve(sc_loc) or sc_loc)
        sc_state = str(scene.get("location_state_en") or "").strip()
        if sc_state:
            running_loc_state = sc_state
        sc_tod = str(scene.get("time_of_day") or "").strip().lower()
        if sc_tod in VALID_TIMES:
            running_tod = sc_tod
        if isinstance(scene.get("outfits_en"), dict):
            for cid, ov in scene["outfits_en"].items():
                if cid in chars.characters and isinstance(ov, str) and ov.strip():
                    running_outfits_raw[cid] = ov.strip()
                    running_outfits_en[cid] = resolve_outfit_value(chars, cid, ov, target_ch)

        for shot in scene.get("shots") or []:
            if not isinstance(shot, dict):
                continue
            sh_loc = str(shot.get("location_id") or "").strip()
            if sh_loc:
                running_loc_id = sh_loc if sh_loc in locs.locations else (locs.resolve(sh_loc) or sh_loc)
            sh_state = str(shot.get("location_state_en") or "").strip()
            if sh_state:
                running_loc_state = sh_state
            sh_tod = str(shot.get("time_of_day") or "").strip().lower()
            if sh_tod in VALID_TIMES:
                running_tod = sh_tod
            last_mood_en = str(shot.get("mood_en") or "").strip() or running_loc_state
            last_action_end = str(shot.get("action_end_en") or "").strip()

            if isinstance(shot.get("outfits_en"), dict):
                for cid, ov in shot["outfits_en"].items():
                    if cid in chars.characters and isinstance(ov, str) and ov.strip():
                        running_outfits_raw[cid] = ov.strip()
                        running_outfits_en[cid] = resolve_outfit_value(chars, cid, ov, target_ch)

            visible = [
                str(c).strip()
                for c in (shot.get("visible_character_ids") or [])
                if str(c).strip() in chars.characters
            ]
            last_shot_chars = list(visible)

            pos_en = str(shot.get("positions_en") or "").strip()
            prop_descs, prop_ids = _extract_props_for_state(shot.get("props_en"), props)

            if is_last_scene:
                for cid in visible:
                    if cid not in last_scene_chars:
                        last_scene_chars.append(cid)
                spk = str(shot.get("speaker_id") or "").strip()
                if spk in chars.characters and spk not in last_scene_chars:
                    last_scene_chars.append(spk)
                for pid in prop_ids:
                    if pid not in last_scene_prop_ids:
                        last_scene_prop_ids.append(pid)

            for cid in visible:
                entry = char_states.setdefault(
                    cid,
                    {
                        "name": chars.characters[cid].get("ten_chuan", cid),
                        "outfit_raw": running_outfits_raw.get(cid, ""),
                        "outfit_en": running_outfits_en.get(cid) or chars.get_outfit(cid, target_ch),
                        "position_en": "",
                        "holding_props": [],
                        "holding_prop_ids": [],
                    },
                )
                if cid in running_outfits_raw:
                    entry["outfit_raw"] = running_outfits_raw[cid]
                if cid in running_outfits_en:
                    entry["outfit_en"] = running_outfits_en[cid]
                if pos_en:
                    entry["position_en"] = pos_en
                if prop_descs:
                    entry["holding_props"] = prop_descs
                if prop_ids:
                    entry["holding_prop_ids"] = prop_ids

    # Đảm bảo outfit cuối cùng được phản ánh cho mọi nhân vật có trong char_states
    for cid, entry in char_states.items():
        if cid in running_outfits_raw:
            entry["outfit_raw"] = running_outfits_raw[cid]
        if cid in running_outfits_en:
            entry["outfit_en"] = running_outfits_en[cid]

    present_chars = last_scene_chars or [
        cid for cid in (data.get("characters_present") or []) if isinstance(cid, str) and cid in chars.characters
    ]
    active_prop_ids: List[str] = []
    for pid in last_scene_prop_ids:
        if pid not in active_prop_ids:
            active_prop_ids.append(pid)
    for cid in present_chars:
        for pid in (char_states.get(cid) or {}).get("holding_prop_ids") or []:
            if pid not in active_prop_ids:
                active_prop_ids.append(pid)
    if not active_prop_ids:
        for pid in data.get("props_present") or []:
            if isinstance(pid, str) and pid.strip() and pid.strip() not in active_prop_ids:
                active_prop_ids.append(pid.strip())

    eff_tod = infer_time_of_day(running_loc_state, running_tod)
    loc_name = locs.locations.get(running_loc_id, {}).get("name", "") if running_loc_id else ""
    ending_summary = _build_ending_summary_vi(data, loc_name, last_action_end)

    return {
        "schema_version": 1,
        "chapter": target_ch,
        "title": str(data.get("title") or f"Chương {target_ch}"),
        "last_location": {
            "location_id": running_loc_id,
            "name": loc_name,
            "location_state_en": running_loc_state,
            "time_of_day": eff_tod,
            "lighting_en": last_mood_en or running_loc_state,
        },
        "present_characters": present_chars,
        "last_shot_characters": last_shot_chars,
        "characters": char_states,
        "active_prop_ids": active_prop_ids,
        "ending_summary_vi": ending_summary,
        "last_action_end_en": last_action_end,
    }


def save_director_state(
    project: Any,
    chapter: int,
    data: Dict[str, Any],
    chars: CharacterRegistry,
    locs: LocationRegistry,
    props: Optional[PropRegistry] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Trích xuất và lưu `projects/<slug>/director/Chuong_XXXX.state.json`."""
    state = extract_director_state(data, chapter, chars, locs, props)
    if hasattr(project, "director_state_path"):
        state_path = project.director_state_path(chapter)
    else:
        out_dir = getattr(project, "director_dir", os.path.join(project.root, "director"))
        state_path = os.path.join(out_dir, f"Chuong_{int(chapter):04d}.state.json")
    write_json(state_path, state)
    return state_path, state


def load_prev_director_state(project: Any, chapter: int) -> Optional[Dict[str, Any]]:
    """Đọc `Chuong_{chapter-1:04d}.state.json` nếu tồn tại và hợp lệ."""
    prev_ch = int(chapter) - 1
    if prev_ch < 1:
        return None
    if hasattr(project, "director_state_path"):
        path = project.director_state_path(prev_ch)
    else:
        out_dir = getattr(project, "director_dir", os.path.join(project.root, "director"))
        path = os.path.join(out_dir, f"Chuong_{prev_ch:04d}.state.json")
    if not os.path.isfile(path):
        return None
    data = read_json(path, None)
    return data if isinstance(data, dict) else None


# ------------------------------------------------------------------ slim bible
def _term_in_text(term: str, text_norm: str, text_ascii: str) -> bool:
    t_norm = CharacterRegistry._normalise(term)
    t_ascii = normalize_no_diacritics(term)
    if len(t_ascii) < 2:
        return False
    if t_norm and re.search(r"(?<!\w)" + re.escape(t_norm) + r"(?!\w)", text_norm):
        return True
    if t_ascii and re.search(r"(?<!\w)" + re.escape(t_ascii) + r"(?!\w)", text_ascii):
        return True
    return False


def _active_outfit_for_chapter(chars: CharacterRegistry, char_id: str, chapter: int) -> Tuple[str, str]:
    """Trả về `(outfit_id, description_en)` của trang phục có hiệu lực tại `chapter`."""
    states = chars.characters.get(char_id, {}).get("outfit_states") or []
    valid = [
        s
        for s in states
        if isinstance(s, dict)
        and int(s.get("valid_from_ch", 1)) <= chapter
        and (s.get("valid_to_ch") is None or int(s["valid_to_ch"]) >= chapter)
    ]
    if valid:
        st = valid[-1]
        return str(st.get("outfit_id") or "").strip(), str(st.get("description_en") or "").strip()
    return "", chars.get_outfit(char_id, chapter).strip()


def filter_slim_bible(
    chapter_text: str,
    chapter: int,
    chars: CharacterRegistry,
    locs: LocationRegistry,
    props: Optional[PropRegistry] = None,
    prev_state: Optional[Dict[str, Any]] = None,
    prev_summary: Optional[Dict[str, Any]] = None,
    max_main_characters: int = DEFAULT_MAX_MAIN_CHARS,
    screenplay: Optional[dict] = None,
) -> Dict[str, Any]:
    """Lọc Story Bible tinh gọn chỉ gồm nhân vật, địa điểm, đạo cụ liên quan đến chương này.

    Bao gồm:
    - Khớp tên chuẩn hoặc bí danh (có dấu lẫn không dấu tiếng Việt) trong văn bản chương;
    - Mang sang từ trạng thái cuối chương trước (`prev_state` / `prev_summary`);
    - Nhân vật vai chính (`role == "main"`, giới hạn tối đa `max_main_characters`).

    Mỗi mục ở dạng compact (chỉ trường cốt lõi + trang phục hiệu lực của chương, không xuất full JSON).
    """
    text_norm = CharacterRegistry._normalise(chapter_text)
    text_ascii = normalize_no_diacritics(chapter_text)

    # 1. ID mang sang từ chương trước
    carry_chars: List[str] = []
    carry_locs: List[str] = []
    carry_props: List[str] = []
    if screenplay is not None:
        for scene in screenplay["scenes"]:
            lid = scene.get("location_id")
            if isinstance(lid, str) and lid in locs.locations and lid not in carry_locs:
                carry_locs.append(lid)
            for line in scene["lines"]:
                cid = line.get("speaker_id")
                if cid in chars.characters and cid not in carry_chars:
                    carry_chars.append(cid)

    if isinstance(prev_state, dict):
        for cid in (
            list(prev_state.get("present_characters") or [])
            + list(prev_state.get("last_shot_characters") or [])
            + list((prev_state.get("characters") or {}).keys())
        ):
            if isinstance(cid, str) and cid in chars.characters and cid not in carry_chars:
                carry_chars.append(cid)
        last_loc_id = str((prev_state.get("last_location") or {}).get("location_id") or "").strip()
        if last_loc_id and last_loc_id in locs.locations and last_loc_id not in carry_locs:
            carry_locs.append(last_loc_id)
        if props is not None:
            raw_carry_props = list(prev_state.get("active_prop_ids") or [])
            for c_entry in (prev_state.get("characters") or {}).values():
                if isinstance(c_entry, dict):
                    raw_carry_props.extend(c_entry.get("holding_prop_ids") or [])
            for pid in raw_carry_props:
                if isinstance(pid, str) and pid in props.props and pid not in carry_props:
                    carry_props.append(pid)

    if isinstance(prev_summary, dict):
        for cid in prev_summary.get("active_character_ids") or []:
            if isinstance(cid, str) and cid in chars.characters and cid not in carry_chars:
                carry_chars.append(cid)
        prev_lid = str(prev_summary.get("current_location_id") or "").strip()
        if prev_lid and prev_lid in locs.locations and prev_lid not in carry_locs:
            carry_locs.append(prev_lid)

    # 2. Lọc nhân vật: khớp văn bản + mang sang + vai chính (có giới hạn)
    selected_char_ids: List[str] = []
    for cid, rec in chars.characters.items():
        terms = [rec.get("ten_chuan", ""), *(rec.get("ten_goi_khac") or [])]
        if any(_term_in_text(t, text_norm, text_ascii) for t in terms if t):
            selected_char_ids.append(cid)
    for cid in carry_chars:
        if cid not in selected_char_ids:
            selected_char_ids.append(cid)

    main_candidates = [
        (cid, rec)
        for cid, rec in chars.characters.items()
        if chars.get_role(cid) == "main"
    ]
    main_candidates.sort(
        key=lambda item: (
            -int(item[1].get("mentions") or 0),
            -int(item[1].get("last_seen_chapter") or 0),
            item[0],
        )
    )
    for cid, _ in main_candidates[: max(0, int(max_main_characters))]:
        if cid not in selected_char_ids:
            selected_char_ids.append(cid)

    slim_chars: List[Dict[str, Any]] = []
    for cid in selected_char_ids:
        rec = chars.characters[cid]
        outfit_id, outfit_en = _active_outfit_for_chapter(chars, cid, chapter)
        item: Dict[str, Any] = {
            "id": cid,
            "name": str(rec.get("ten_chuan") or cid),
            "aliases": [str(a) for a in (rec.get("ten_goi_khac") or []) if str(a).strip()],
            "gender": chars.get_gender(cid),
            "age_group": chars.get_age_group(cid),
            "role": chars.get_role(cid),
            "appearance_en": _shorten_text(rec.get("ngoai_hinh_en") or "", 220),
        }
        if outfit_id:
            item["outfit_id"] = outfit_id
        item["outfit_en"] = _shorten_text(outfit_en, 200)
        slim_chars.append(item)

    # 3. Lọc địa điểm: khớp văn bản + mang sang
    selected_loc_ids: List[str] = []
    for lid, rec in locs.locations.items():
        terms = [rec.get("name", ""), *(rec.get("aliases") or [])]
        if any(_term_in_text(t, text_norm, text_ascii) for t in terms if t):
            selected_loc_ids.append(lid)
    for lid in carry_locs:
        if lid not in selected_loc_ids:
            selected_loc_ids.append(lid)

    slim_locs: List[Dict[str, Any]] = []
    for lid in selected_loc_ids:
        rec = locs.locations[lid]
        entry: Dict[str, Any] = {
            "id": lid,
            "name": str(rec.get("name") or lid),
            "aliases": [str(a) for a in (rec.get("aliases") or []) if str(a).strip()],
            "description_en": _shorten_text(rec.get("description_en") or "", 220),
        }
        state_en = locs.state_at(lid, chapter)
        if state_en:
            entry["state_en"] = _shorten_text(state_en, 160)
        slim_locs.append(entry)

    # 4. Lọc đạo cụ: khớp văn bản + mang sang
    selected_prop_ids: List[str] = []
    slim_props: List[Dict[str, Any]] = []
    if props is not None:
        for pid, rec in props.props.items():
            terms = [rec.get("name", ""), *(rec.get("aliases") or [])]
            if any(_term_in_text(t, text_norm, text_ascii) for t in terms if t):
                selected_prop_ids.append(pid)
        for pid in carry_props:
            if pid not in selected_prop_ids:
                selected_prop_ids.append(pid)

        for pid in selected_prop_ids:
            rec = props.props[pid]
            p_entry: Dict[str, Any] = {
                "id": pid,
                "name": str(rec.get("name") or pid),
                "aliases": [str(a) for a in (rec.get("aliases") or []) if str(a).strip()],
                "category": str(rec.get("category") or "artifact"),
                "visual_en": _shorten_text(rec.get("visual_en") or "", 180),
            }
            owner = props.owner_at(pid, chapter)
            if owner:
                p_entry["owner"] = owner
            slim_props.append(p_entry)

    return {
        "characters": slim_chars,
        "locations": slim_locs,
        "props": slim_props,
        "character_ids": selected_char_ids,
        "location_ids": selected_loc_ids,
        "prop_ids": selected_prop_ids,
    }


def _format_compact_json_lines(items: List[Dict[str, Any]]) -> str:
    if not items:
        return "[]"
    return "[\n" + ",\n".join(json.dumps(it, ensure_ascii=False, separators=(",", ":")) for it in items) + "\n]"


def _compact_schema_reference(version: int = 2) -> str:
    """Luật nguồn riêng cho từng schema, cùng bộ luật hình ảnh."""
    scene_text = "`text`, "
    source_field = "`text` (khớp nguyên văn 100%)"
    source_rule = "Toàn vẹn văn bản 100%: ghép `scene.text` == văn bản chương; ghép `shot.text` == `scene.text`."
    if version == 3:
        scene_text = ""
        source_field = '`line_ids` (mảng ID dòng không rỗng, ví dụ ["s1l01"])'
        source_rule = (
            "Không ghi `text` ở cảnh hay shot. Dùng ID theo thứ tự dòng trong screenplay xuyên suốt chương. "
            "Không lặp ID, không tự tạo ID. Mỗi dòng có lời phải xuất hiện đúng một lần. "
            "Các dòng có lời trong một shot phải cùng `kind` và `speaker_id` với shot. "
            "Có thể gộp action vào shot có lời, chỉ minh họa visual_vi. Shot chỉ gồm action đặt "
            "`kind: action`, `speaker_id: narrator` nếu dòng không có người nói, `duration_sec` bằng tổng "
            "thời lượng các dòng action. Shot này không có TTS."
        )
    return (
        f"Xuất **JSON chuẩn Schema v{version} (`schema_version: {version}`)**, khuyến khích **minified JSON** (không thụt lề thừa) để tiết kiệm 35–45% token.\n\n"
        "### Root Object\n"
        f"- `schema_version`: `{version}`\n"
        "- `chapter`: số chương (`int`), `title`, `summary_vi` (2–4 câu tiếng Việt)\n"
        "- `characters_present`: `[char_id]`, `location_ids`: `[loc_id]`, `props_present`: `[prop_id]` (tùy chọn)\n"
        "- `outfit_by_character`: `{char_id: outfit_id_hoặc_mô_tả_EN}` (ưu tiên dùng `outfit_id` trong Slim Bible)\n"
        f"- `scenes`: danh sách cảnh (`scene_index`, {scene_text}mặc định cấp cảnh: `location_id`, `location_state_en`, `time_of_day`, `outfits_en`, `summary_vi`, `shots`)\n\n"
        "### Kế thừa mặc định cấp cảnh -> shot (chỉ ghi ở shot khi THAY ĐỔI)\n"
        "- Cảnh khai báo mặc định `location_id`, `location_state_en`, `time_of_day` (`day|night|dawn|dusk|indoor`), `outfits_en`.\n"
        "- Shot chỉ cần ghi lại các trường đó khi thay đổi (vd: đổi địa điểm, đổi ánh sáng, hoặc đổi trang phục kèm `outfit_changed: true`).\n"
        "- `outfits_en`, `props_en`, `lipsync` (mặc định `false`), `continuity_note` (mặc định `\"\"`), `positions_en`/`eyeline_en`/`expression_en` (khi `population_mode:\"none\"`) có thể bỏ qua nếu không dùng.\n\n"
        f"### Trường từng shot (v{version})\n"
        f"- Bắt buộc: {source_field}, `kind` (`narration|dialogue|inner_thought|system_voice|action`), `speaker_id` (`char_id|narrator|system`), `visible_character_ids` (tối đa 2), `population_mode` (`none|single|pair`), `shot_type` (`wide_shot|medium_shot|close_up|over_shoulder|insert|low_angle|high_angle|profile`), `camera_motion_en`, `action_start_en`, `action_end_en`, `visual_en`, `motion_prompt_en`.\n"
        "- Khi có nhân vật: `positions_en` (bắt buộc cho `pair`), `eyeline_en`, `expression_en`. Khi có đạo cụ: `props_en` (chuỗi hoặc `[{\"prop_id\",\"name_en\",\"state_en\"}]`).\n"
        "- **Giới hạn gọn để tiết kiệm token:**\n"
        f"  - `visual_en` (**<= {V2_MAX_VISUAL_WORDS} từ**): CHỈ ghi chi tiết thị giác riêng của shot chưa có trong các trường cấu trúc. KHÔNG lặp lại trang phục, vị trí, địa điểm, ánh sáng, ngoại hình hay style (`compile()` tự ghép đủ).\n"
        f"  - `motion_prompt_en` (**<= {V2_MAX_MOTION_WORDS} từ**): quán tính áo/tóc/môi trường sống động (cấm `subtle breathing`).\n"
        f"  - `continuity_note` (**<= {V2_MAX_CONTINUITY_WORDS} từ**): ghi ngắn nối hành động/trạng thái từ shot trước.\n"
        f"- `image_prompt_en`: tùy chọn (bỏ qua trong v{version}).\n\n"
        "### 9 Luật sắt bắt buộc\n"
        f"1. {source_rule}\n"
        "2. Chỉ dùng ID có trong Story Bible ở mục 3.\n"
        "3. `inner_thought` (`lipsync: false`, chỉ vẽ người nghĩ hoặc `[]`); `system_voice` (`speaker_id: \"system\"`, `lipsync: false`, cấm UI game).\n"
        "4. `dialogue`: `speaker_id` phải trong `visible_character_ids`; `lipsync: true` CHỈ khi `population_mode: \"single\"`.\n"
        "5. Không lặp 3 shot liên tiếp cùng `shot_type`; không lặp 2 shot liên tiếp cùng `shot_type` + tư thế.\n"
        "6. Đồng nhất trang phục theo `outfit_by_character` trừ khi truyện đổi đồ (`outfit_changed: true`).\n"
        "7. Tu sĩ trẻ 20–28 tuổi (trừ khi truyện tả già); nam giới nam tính rõ ràng.\n"
        "8. Liền mạch giữa các shot: `action_start_en` shot sau nối tiếp `action_end_en` shot trước; mỗi shot 2–5 giây (~25–70 ký tự tiếng Việt).\n"
        f"9. Chống lặp cảnh trống: tối đa {MAX_CONSECUTIVE_EMPTY} shot `population_mode: \"none\"` liên tiếp và tổng shot không người <= {int(MAX_EMPTY_RATIO*100)}%. Dẫn truyện kể về suy nghĩ/hành động của nhân vật thì vẽ nhân vật đó; shot trống phải đổi địa điểm/đạo cụ/góc máy khác nhau."
    )


# ----------------------------------------------------------- prompt pack & CLI
def _load_schema_doc(repo_root: str) -> str:
    doc_path = os.path.join(repo_root, "docs", "DIRECTOR_SCRIPT.md")
    if os.path.isfile(doc_path):
        try:
            with open(doc_path, "r", encoding="utf-8") as handle:
                return handle.read().strip()
        except OSError:
            pass
    return _compact_schema_reference()


def _trim_state_for_pack(state: Dict[str, Any], max_chars: int = 6000) -> Dict[str, Any]:
    """Đảm bảo state chương trước trong prompt pack gọn trong ~1–2k token (~6000 ký tự)."""
    raw = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    if len(raw) <= max_chars:
        return state
    trimmed = dict(state)
    present = set(trimmed.get("present_characters") or []) | set(trimmed.get("last_shot_characters") or [])
    chars_map = trimmed.get("characters") or {}
    if isinstance(chars_map, dict) and present:
        trimmed["characters"] = {k: v for k, v in chars_map.items() if k in present}
    return trimmed


def build_director_pack(
    project: Any,
    chapter: int,
    chapter_path: str,
    style: Dict[str, Any],
    art: Dict[str, Any],
    series: Dict[str, Any],
    repo_root: str,
    max_main_characters: int = DEFAULT_MAX_MAIN_CHARS,
    screenplay: Optional[dict] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Tạo prompt v2 từ chương gốc hoặc v3 từ screenplay đã kiểm tra."""
    with open(chapter_path, "r", encoding="utf-8") as handle:
        raw_text = handle.read()
    paragraphs = cleaned_chapter_paragraphs(raw_text)
    if not paragraphs:
        raise RuntimeError(f"Chương {chapter} rỗng sau khi làm sạch ({chapter_path}).")

    title = chapter_title(paragraphs) or f"Chương {chapter}"
    version = 3 if screenplay is not None else 2
    cleaned_body = (json.dumps(screenplay, ensure_ascii=False, separators=(",", ":"))
                    if screenplay is not None else "\n\n".join(paragraphs))

    chars_reg = CharacterRegistry(project.characters_path)
    locs_reg = LocationRegistry(project.locations_path)
    props_reg = PropRegistry(project.props_path)

    # Ưu tiên state cuối chương liền trước (Chuong_{N-1}.state.json); dự phòng chapter_summaries.json
    prev_state = load_prev_director_state(project, chapter)
    prev_summary: Dict[str, Any] = {}
    if not prev_state:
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

    slim = filter_slim_bible(
        chapter_text=cleaned_body,
        chapter=chapter,
        chars=chars_reg,
        locs=locs_reg,
        props=props_reg,
        prev_state=prev_state,
        prev_summary=prev_summary or None,
        max_main_characters=max_main_characters,
        screenplay=screenplay,
    )

    target_filename = f"Chuong_{chapter:04d}.director.json"
    out_dir = getattr(project, "director_dir", os.path.join(project.root, "director"))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"Chuong_{chapter:04d}.prompt.md")

    sections: List[str] = [
        f"# Director Prompt Pack — {series.get('title') or project.slug} — Chương {chapter}",
        "",
        "## 1. Thông tin chương & phong cách",
        f"- **Dự án:** `{project.slug}` ({series.get('title') or project.slug})",
        f"- **Chương:** `{chapter}` — `{title}`",
        f"- **Đầu ra:** `{target_filename}` (**Schema v{version}**, khuyến khích minified JSON)",
        f"- **Thể loại / Phong cách:** `{style.get('id') or series.get('genre', '')}` | `{series.get('art_style', 'donghua_3d')}`",
        f"- **Thế giới / Thời đại:** {series.get('setting_en') or style.get('world_en', '')} | {series.get('era_en') or '(theo thể loại)'}",
        f"- **Director rules:** {style.get('director_rules_en', '')}",
        f"- **Character rules:** {style.get('character_rules_en', '')}",
        f"- **Location rules:** {style.get('location_rules_en', '')}",
        f"- **Typical props:** {style.get('props_en', '')}",
        "",
    ]

    if prev_state:
        prev_ch = prev_state.get("chapter", chapter - 1)
        pack_state = _trim_state_for_pack(prev_state)
        sections.extend([
            f"## 2. Trạng thái cuối chương trước (`Chuong_{int(prev_ch):04d}.state.json` — BẮT BUỘC tiếp nối)",
            "Hãy tiếp nối trực tiếp từ trạng thái bên dưới (giữ nguyên địa điểm, thời điểm, ánh sáng, trang phục, vị trí và đạo cụ đang cầm của các nhân vật có mặt, trừ khi văn bản chương mới nêu rõ chuyển cảnh / bước nhảy thời gian / đổi đồ):",
            "```json",
            json.dumps(pack_state, ensure_ascii=False, separators=(",", ":")),
            "```",
            "",
        ])
    elif prev_summary:
        sections.extend([
            "## 2. Tóm tắt chương trước (giữ mạch liên tục)",
            "```json",
            json.dumps(prev_summary, ensure_ascii=False, separators=(",", ":")),
            "```",
            "",
        ])

    sections.extend([
        f"## 3. Slim Story Bible (đã lọc cho chương {chapter} — chỉ dùng đúng ID bên dưới)",
        "",
        f"### 3.1. Characters ({len(slim['characters'])}/{len(chars_reg.characters)})",
        "```json",
        _format_compact_json_lines(slim["characters"]),
        "```",
        "",
        f"### 3.2. Locations ({len(slim['locations'])}/{len(locs_reg.locations)})",
        "```json",
        _format_compact_json_lines(slim["locations"]),
        "```",
        "",
        f"### 3.3. Props ({len(slim['props'])}/{len(props_reg.props)})",
        "```json",
        _format_compact_json_lines(slim["props"]),
        "```",
        "",
        (f"## 4. Screenplay chuyển thể (Chuong_{chapter:04d}.screenplay.json)" if version == 3 else
         "## 4. Văn bản chương đã làm sạch (BẮT BUỘC giữ nguyên văn 100%, không thêm/bớt từ)"),
        "```json" if version == 3 else "```text",
        cleaned_body,
        "```",
        "",
        f"## 5. Tóm lược Schema v{version} & 9 Luật sắt (`docs/DIRECTOR_SCRIPT.md`)",
        "",
        _compact_schema_reference(version),
        "",
    ])

    pack_text = "\n".join(sections)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(pack_text)

    pack_chars = len(pack_text)
    est_tokens = estimate_tokens(pack_chars)
    info = {
        "path": out_path,
        "target_script": os.path.join(out_dir, target_filename),
        "chapter": chapter,
        "title": title,
        "paragraphs": len(paragraphs),
        "chars_len": len(cleaned_body),
        "pack_chars": pack_chars,
        "estimated_tokens": est_tokens,
        "bible_characters": len(slim["characters"]),
        "bible_characters_total": len(chars_reg.characters),
        "bible_locations": len(slim["locations"]),
        "bible_locations_total": len(locs_reg.locations),
        "bible_props": len(slim["props"]),
        "bible_props_total": len(props_reg.props),
        "has_prev_state": prev_state is not None,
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
        ver_tag = f" (Schema v{st['schema_version']})" if st.get("schema_version") else ""
        lines.append(f"Chương  : {st.get('chapter')} — {st.get('title')}{ver_tag}")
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
