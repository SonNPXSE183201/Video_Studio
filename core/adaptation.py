"""Kiểm tra phân tích sự kiện và kịch bản chuyển thể theo chương gốc."""
from dataclasses import dataclass, field
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.character_registry import CharacterRegistry
from core.director_script import (
    SPECIAL_SPEAKERS, VALID_KINDS, clean_for_match, cleaned_chapter_paragraphs,
)
from core.location_registry import LocationRegistry
from core.project import Project


BEAT_TYPES = ("setup", "conflict", "reveal", "action", "emotion", "system", "transition")
SCREENPLAY_DEFAULTS = {
    "min_ratio": 0.35,
    "max_ratio": 0.60,
    "max_line_chars": 220,
    "action_ratio": (0.10, 0.35),
    "max_minutes": 10,
    "chars_per_sec": 14,
}
IMPORTANT_BEAT_MIN = 4
MAX_SOURCE_BACKTRACK = 2
ACTION_DURATION_RANGE = (1.5, 8)


@dataclass
class AdaptResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    screenplay: Optional[dict] = None


def split_paragraphs_with_pid(raw_text: str) -> List[Dict[str, str]]:
    return [
        {"pid": f"p{i:03d}", "text": text}
        for i, text in enumerate(cleaned_chapter_paragraphs(raw_text), 1)
    ]


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _objects(items, label, errors, *, allow_empty=False):
    if not isinstance(items, list) or (not items and not allow_empty):
        requirement = "" if allow_empty else " có ít nhất một phần tử"
        errors.append(f"{label} phải là danh sách{requirement}.")
        return
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict):
            errors.append(f"{label}[{index}] phải là đối tượng JSON.")
            continue
        yield index, item


def _check_id(item, label, seen, errors):
    ident = item.get("id")
    if not _text(ident):
        errors.append(f"{label} thiếu id. Hãy đặt id duy nhất trong chương.")
        return label
    if ident in seen:
        errors.append(f"{label} trùng id '{ident}'. Hãy đổi sang id duy nhất trong chương.")
    seen.add(ident)
    return f"{label} ({ident})"


def _refs(values, field_name, known, label, errors):
    if not isinstance(values, list) or not values:
        errors.append(f"{label} cần {field_name} là danh sách chứa ít nhất một pid gốc.")
        return []
    valid = []
    for pid in values:
        if not _text(pid) or pid not in known:
            errors.append(f"{label} có {field_name} chứa {pid!r}. Hãy dùng pid có trong chương gốc.")
        else:
            valid.append(pid)
    return valid


def _matches(value, refs, sources):
    quote = clean_for_match(value) if _text(value) else ""
    return bool(quote) and any(quote in clean_for_match(sources[pid]) for pid in refs)


def validate_beats(data, paragraphs, bible_char_ids, bible_loc_ids) -> AdaptResult:
    """Đối chiếu beat và trích dẫn với các đoạn do code đánh số."""
    if not isinstance(data, dict):
        return AdaptResult(False, ["Hãy đặt beats và keep_quotes trong một đối tượng JSON."])
    errors, warnings = [], []
    sources = {p["pid"]: p["text"] for p in paragraphs}
    if "paragraphs" in data and data["paragraphs"] != paragraphs:
        errors.append("Hãy tạo lại paragraphs từ chương gốc, giữ nguyên pid và nội dung từng đoạn.")

    seen, covered = set(), set()
    for index, beat in _objects(data.get("beats"), "beats", errors):
        label = _check_id(beat, f"Beat {index}", seen, errors)
        covered.update(_refs(beat.get("pids"), "pids", sources, label, errors))
        if beat.get("type") not in BEAT_TYPES:
            errors.append(f"{label} cần type thuộc một trong các loại {', '.join(BEAT_TYPES)}.")
        importance = beat.get("importance")
        if type(importance) is not int or not 1 <= importance <= 5:
            errors.append(f"{label} cần importance là số nguyên từ 1 đến 5.")
        characters = beat.get("characters", [])
        if not isinstance(characters, list):
            errors.append(f"{label} cần characters là danh sách ID nhân vật trong Bible.")
        else:
            for cid in characters:
                if not _text(cid) or cid not in bible_char_ids:
                    errors.append(f"{label} có nhân vật {cid!r} chưa có trong Bible. Hãy sửa ID trong characters.")
        location = beat.get("location")
        if location is not None and (not _text(location) or location not in bible_loc_ids):
            warnings.append(f"{label} có location {location!r} lạ. Hãy kiểm tra Location Bible.")

    for pid in sources:
        if pid not in covered:
            warnings.append(f"Đoạn {pid} chưa thuộc beat nào. Hãy bổ sung vào pids của beat phù hợp.")

    for index, item in _objects(data.get("keep_quotes", []), "keep_quotes", errors, allow_empty=True):
        pid = item.get("pid")
        label = f"keep_quotes[{index}] ({pid})"
        if not _text(pid) or pid not in sources:
            errors.append(f"{label} cần pid có trong chương gốc.")
        elif not _matches(item.get("quote"), [pid], sources):
            errors.append(f"{label} cần chép nguyên văn câu trích từ đoạn {pid} vào quote.")

    stats = {"beats": len(seen), "paragraphs": len(sources), "uncovered_paragraphs": len(sources) - len(covered)}
    return AdaptResult(not errors, errors, warnings, stats)


def _check_action(line, label, errors) -> float:
    if "text_vi" in line:
        errors.append(f"{label} là action không lời. Hãy bỏ trường text_vi.")
    if not _text(line.get("visual_vi")):
        errors.append(f"{label} cần mô tả hành động trong visual_vi.")
    seconds = line.get("duration_sec")
    minimum, maximum = ACTION_DURATION_RANGE
    if type(seconds) not in (int, float) or not minimum <= seconds <= maximum:
        errors.append(f"{label} cần duration_sec từ {minimum} đến {maximum} giây.")
        return 0
    return seconds


def _check_speech(line, refs, sources, limit, label, errors) -> int:
    value = line.get("text_vi")
    if not _text(value):
        errors.append(f"{label} cần điền lời đọc vào text_vi.")
        return 0
    size = len(value.strip())
    if not re.search(r"\w", clean_for_match(value)):
        errors.append(
            f"{label} không có chữ nào đọc được cho TTS. Hãy bỏ dòng này hoặc đổi thành dòng action (không lời)."
        )
    if line["kind"] == "narration" and size > limit:
        errors.append(f"{label} có {size} ký tự. Hãy tách lời dẫn thành các dòng tối đa {limit} ký tự.")
    if line["kind"] == "system_voice" and line.get("verbatim") is not True:
        errors.append(
            f"{label} là lời hệ thống. Hãy đặt verbatim=true và chép nguyên văn (kể cả dấu 【】) từ đoạn gốc."
        )
    if line["kind"] in ("dialogue", "system_voice") and line.get("verbatim") is True:
        if refs and not _matches(value, refs, sources):
            errors.append(
                f"{label} có verbatim=true. Hãy chép nguyên văn text_vi từ một trong các đoạn "
                f"{', '.join(refs)} hoặc sửa source_refs."
            )
    return size


def validate_screenplay(sp, beats, paragraphs, bible_char_ids, cfg=None) -> AdaptResult:
    """Đếm ký tự lời đọc, không tính mô tả hình ảnh hoặc dấu xuống dòng giữa các đoạn."""
    if not isinstance(sp, dict):
        return AdaptResult(False, ["Hãy đặt scenes trong một đối tượng JSON ở gốc screenplay."])
    if cfg is None:
        cfg = {}
    elif isinstance(cfg, dict):
        cfg = cfg.get("adapt", cfg)
    if not isinstance(cfg, dict):
        return AdaptResult(False, ["Hãy đặt các ngưỡng adapt trong một đối tượng cấu hình."])
    config = {**SCREENPLAY_DEFAULTS, **cfg}
    min_ratio = config["min_ratio"]
    max_ratio = config["max_ratio"]
    max_chars = config["max_line_chars"]
    action_range = config["action_ratio"]
    max_minutes = config["max_minutes"]
    speed = config["chars_per_sec"]
    if not isinstance(action_range, (tuple, list)) or len(action_range) != 2:
        return AdaptResult(False, ["Hãy đặt action_ratio thành cặp tỷ lệ [tối thiểu, tối đa]."])
    thresholds = (
        ("min_ratio", min_ratio), ("max_ratio", max_ratio), ("max_line_chars", max_chars),
        ("max_minutes", max_minutes), ("chars_per_sec", speed),
        ("action_ratio", action_range[0]), ("action_ratio", action_range[1]),
    )
    for key, value in thresholds:
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            return AdaptResult(False, [f"Hãy đặt ngưỡng {key} thành số hữu hạn không âm."])
    if not speed:
        return AdaptResult(False, ["Hãy đặt chars_per_sec lớn hơn 0 để tính thời lượng."])
    if min_ratio > max_ratio or action_range[0] > action_range[1]:
        return AdaptResult(False, ["Hãy đặt tỷ lệ tối thiểu nhỏ hơn hoặc bằng tỷ lệ tối đa."])

    errors = []
    sources = {p["pid"]: p["text"] for p in paragraphs}
    positions = {pid: i for i, pid in enumerate(sources)}
    original_chars = sum(len(text) for text in sources.values())
    if not original_chars:
        return AdaptResult(False, ["Chương gốc rỗng. Hãy bổ sung văn bản trước khi chuyển thể."])
    beat_list = beats.get("beats") if isinstance(beats, dict) else beats
    important = {}
    for _, beat in _objects(beat_list, "beats", errors, allow_empty=True):
        priority = beat.get("importance")
        if type(priority) is int and priority >= IMPORTANT_BEAT_MIN:
            bid = beat.get("id")
            if _text(bid) and isinstance(beat.get("pids"), list):
                important[bid] = [pid for pid in beat["pids"] if _text(pid)]

    speakers = set(bible_char_ids).union(SPECIAL_SPEAKERS)
    line_ids, referenced = set(), set()
    previous_pid = None
    total = actions = spoken_chars = 0
    action_seconds = 0.0
    for i, scene in _objects(sp.get("scenes"), "scenes", errors):
        scene_label = f"Cảnh {scene.get('id') or i}"
        for j, line in _objects(scene.get("lines"), f"{scene_label}, trường lines", errors):
            label = _check_id(line, f"{scene_label}, dòng {j}", line_ids, errors)
            total += 1
            refs = _refs(line.get("source_refs"), "source_refs", sources, label, errors)
            if refs:
                referenced.update(refs)
                first = refs[0]
                if (previous_pid is not None
                        and positions[previous_pid] - positions[first] > MAX_SOURCE_BACKTRACK
                        and line.get("flashback") is not True):
                    errors.append(
                        f"{label} có source_refs lùi từ {previous_pid} về {first} quá {MAX_SOURCE_BACKTRACK} đoạn. "
                        "Hãy sắp lại dòng hoặc đặt flashback=true nếu đây là hồi tưởng."
                    )
                previous_pid = first

            kind = line.get("kind")
            if kind not in VALID_KINDS:
                errors.append(f"{label} cần kind thuộc một trong các loại {', '.join(VALID_KINDS)}.")
                continue
            speaker = line.get("speaker_id")
            if kind != "action" or "speaker_id" in line:
                if not _text(speaker) or speaker not in speakers:
                    errors.append(
                        f"{label} có speaker_id {speaker!r}. Hãy chọn ID trong Bible, narrator hoặc system."
                    )
            if kind == "action":
                actions += 1
                action_seconds += _check_action(line, label, errors)
            else:
                spoken_chars += _check_speech(line, refs, sources, max_chars, label, errors)

    # Chỉ source_refs của dòng mới chứng minh độ phủ, kể cả dòng action không lời.
    missing = 0
    for bid, pids in important.items():
        if referenced.isdisjoint(pids):
            missing += 1
            errors.append(
                f"Thiếu beat quan trọng {bid}. Hãy thêm dòng thể hiện beat với source_refs "
                f"trỏ tới ít nhất một đoạn trong {', '.join(pids)}."
            )

    ratio = spoken_chars / original_chars
    action_ratio = actions / total if total else 0
    minutes = (spoken_chars / speed + action_seconds) / 60
    if not min_ratio <= ratio <= max_ratio:
        direction = "Bổ sung" if ratio < min_ratio else "Rút gọn"
        errors.append(f"Tỷ lệ chữ {ratio:.2%}. {direction} lời đọc để đạt {min_ratio:.0%}–{max_ratio:.0%}.")
    if not action_range[0] <= action_ratio <= action_range[1]:
        direction = "Thêm" if action_ratio < action_range[0] else "Giảm"
        errors.append(
            f"Tỷ lệ dòng action {action_ratio:.2%}. {direction} dòng hành động không lời "
            f"để đạt {action_range[0]:.0%}–{action_range[1]:.0%}."
        )
    if minutes > max_minutes:
        errors.append(
            f"Thời lượng ước tính {minutes:.2f} phút vượt {max_minutes} phút. "
            "Hãy rút ngắn lời đọc hoặc thời lượng hành động."
        )
    stats = {
        "lines": total, "original_chars": original_chars, "screenplay_chars": spoken_chars,
        "ratio": ratio, "estimated_minutes": minutes, "action_ratio": action_ratio,
        "missing_important_beats": missing,
    }
    return AdaptResult(not errors, errors, stats=stats)


def adapt_output_path(project: Project, chapter: int, stage: str) -> Path:
    return Path(project.root) / "adapt" / f"Chuong_{chapter:04d}.{stage}.json"


def read_adapt_output(path: Path, chapter: int) -> tuple[Any, Optional[str]]:
    """Đọc kết quả của một tầng và trả lỗi tệp hoặc sai số chương nếu có."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        return None, f"Hãy sửa cú pháp JSON trong {path} ở dòng {exc.lineno}, cột {exc.colno}."
    except (OSError, UnicodeError) as exc:
        return None, f"Không đọc được {path}. Hãy kiểm tra tệp UTF-8 ({exc})."
    if isinstance(data, dict) and "chapter" in data:
        if type(data["chapter"]) is not int or data["chapter"] != chapter:
            return data, f"Hãy kiểm tra lại {path.name} và đặt chapter đúng bằng {chapter}."
    return data, None


def load_and_validate_adaptation(project: Project, chapter: int, cfg: Optional[dict] = None) -> AdaptResult:
    """Đọc hai tệp chuyển thể, luôn lấy văn bản đối chiếu từ tệp chương của dự án."""
    chapter_path = project.chapter_file(chapter)
    if not chapter_path:
        return AdaptResult(False, [f"Hãy bổ sung tệp chương {chapter} trong {project.chapters_dir}."])
    try:
        raw = Path(chapter_path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return AdaptResult(False, [f"Không đọc được {chapter_path}. Hãy kiểm tra tệp UTF-8 ({exc})."])
    paragraphs = split_paragraphs_with_pid(raw)
    errors, warnings = [], []
    stats = {"chapter": chapter, "paragraphs": len(paragraphs)}
    files = {}
    for kind in ("beats", "screenplay"):
        data, error = read_adapt_output(adapt_output_path(project, chapter, kind), chapter)
        if error:
            errors.append(error)
        if not error or data is not None:
            files[kind] = data

    chars = set(CharacterRegistry(project.characters_path).characters)
    if "beats" in files:
        locs = set(LocationRegistry(project.locations_path).locations)
        result = validate_beats(files["beats"], paragraphs, chars, locs)
        errors.extend(result.errors)
        warnings.extend(result.warnings)
        stats.update(result.stats)
    if "screenplay" in files:
        # Vẫn báo lỗi độc lập của từng dòng khi thiếu tệp beat hoặc beat sai cấu trúc.
        data = files.get("beats")
        beats = data.get("beats") if isinstance(data, dict) else None
        usable = [beat for beat in beats if isinstance(beat, dict)] if isinstance(beats, list) else []
        result = validate_screenplay(files["screenplay"], usable, paragraphs, chars, cfg)
        errors.extend(result.errors)
        warnings.extend(result.warnings)
        if not usable:
            result.stats.pop("missing_important_beats", None)
        stats.update(result.stats)
    return AdaptResult(not errors, errors, warnings, stats, files.get("screenplay") if not errors else None)


def director_screenplay(project: Project, chapter: int, cfg: dict) -> Optional[dict]:
    """Trả đúng bản screenplay đã kiểm tra, hoặc None khi đạo diễn theo nguyên văn."""
    mode = (cfg.get("director") or {}).get("source_mode", "verbatim")
    if mode == "verbatim":
        return None
    if mode != "adapted":
        raise ValueError("director.source_mode phải là verbatim hoặc adapted.")
    result = load_and_validate_adaptation(project, chapter, cfg.get("adapt", {}))
    if not result.ok or result.screenplay is None:
        raise ValueError(
            f"Chuyển thể chương {chapter} chưa hợp lệ. Chạy python studio.py adapt-batch {project.slug} --ch {chapter}\n"
            + "\n".join(result.errors)
        )
    return result.screenplay


def format_adaptation_report(project: Project, result: AdaptResult) -> str:
    st = result.stats
    status = "[OK] CHUYỂN THỂ HỢP LỆ" if result.ok else f"[XX] KHÔNG HỢP LỆ ({len(result.errors)} lỗi)"
    lines = [status, f"Thư mục chuyển thể   {Path(project.root) / 'adapt'}"]
    if "chapter" in st:
        lines.append(f"Chương {st['chapter']}   |   {st.get('paragraphs', 0)} đoạn   |   {st.get('beats', 0)} beat")
    if "ratio" in st:
        lines.extend([
            f"Lời đọc   {st['screenplay_chars']}/{st['original_chars']} ký tự ({st['ratio']:.2%})",
            f"Kịch bản   {st['lines']} dòng   |   action {st['action_ratio']:.2%}   |   "
            f"ước tính {st['estimated_minutes']:.2f} phút",
            f"Beat quan trọng còn thiếu   {st.get('missing_important_beats', 'chưa xác định')}",
        ])
    for heading, messages in (("LỖI", result.errors), ("CẢNH BÁO", result.warnings)):
        if messages:
            lines.append(f"\n{heading}")
            lines.extend(f"  - {msg}" for msg in messages)
    return "\n".join(lines)
