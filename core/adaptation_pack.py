"""Chuẩn bị prompt và điều phối agent ngoài theo hai tầng chuyển thể."""
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Iterable

from core.adaptation import (
    ACTION_DURATION_RANGE, BEAT_TYPES, IMPORTANT_BEAT_MIN, MAX_SOURCE_BACKTRACK,
    SCREENPLAY_DEFAULTS, AdaptResult, adapt_output_path, read_adapt_output,
    split_paragraphs_with_pid, validate_beats, validate_screenplay,
)
from core.character_registry import CharacterRegistry
from core.director_batch import format_agent_command
from core.director_script import SPECIAL_SPEAKERS, VALID_KINDS
from core.location_registry import LocationRegistry
from core.project import Project
from core.utils import read_yaml, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
STAGES = ("beats", "screenplay")
DEFAULT_AGENT_CMD = (
    'codex exec -m gpt-6.3-astra -c model_reasoning_effort="high" '
    '-s workspace-write --skip-git-repo-check "{prompt}"'
)

_BEATS_SCHEMA = """- Gốc: `chapter` (số nguyên đúng số chương), `paragraphs` (mảng đối tượng
  `{"pid": chuỗi, "text": chuỗi}` do chương trình tạo), `beats` và `keep_quotes` (mảng).
- Beat: `id` (chuỗi), `pids` (mảng pid), `summary_vi` (chuỗi tóm tắt tiếng Việt),
  `type` (chuỗi), `importance` (số nguyên), `characters` (mảng ID nhân vật),
  `location` (ID địa điểm hoặc null nếu chưa xác định), `props` (mảng chuỗi tên đạo cụ).
- Trích dẫn: `pid` (chuỗi), `quote` (chuỗi nguyên văn), `speaker` (ID người nói).
  Dùng `[]` cho `keep_quotes` nếu không có câu cần giữ."""

_SCREENPLAY_SCHEMA = """- Gốc: `version: 1`, `chapter` (số nguyên đúng số chương),
  `target_ratio` (số theo cấu hình), `scenes` (mảng cảnh).
- Cảnh: `id` (chuỗi duy nhất), `location_id` (ID địa điểm trong Bible hoặc null
  nếu chưa xác định), `time_of_day` (chuỗi, ví dụ `day`), `beat_ids` (mảng ID beat
  từ beats.json), `lines` (mảng dòng).
- Mỗi dòng: `id` (chuỗi), `kind` (chuỗi), `source_refs` (mảng pid).
  Có thể thêm `flashback: true` cho hồi tưởng có trong nguồn.
- Dòng `action`: thêm `visual_vi` (chuỗi) và `duration_sec` (số).
- Dòng có lời: thêm `speaker_id` (ID), `text_vi` (chuỗi) và
  `verbatim: true` CHỈ cho lời hệ thống `system_voice` (bắt buộc nguyên văn). Thoại nhân vật
  không đặt `verbatim` (được chuốt lại cho tự nhiên)."""

_BEATS_EXAMPLE = """{
  "chapter": 99,
  "paragraphs": [{"pid": "p001", "text": "Lam nói: “Đèn tắt rồi!”"}],
  "beats": [{"id": "b01", "pids": ["p001"], "summary_vi": "Lam báo đèn tắt.",
    "type": "reveal", "importance": 4, "characters": ["lam"], "location": "tram", "props": ["đèn"]}],
  "keep_quotes": [{"pid": "p001", "quote": "Đèn tắt rồi!", "speaker": "lam"}]
}"""

_SCREENPLAY_EXAMPLE = """{
  "version": 1, "chapter": 99, "target_ratio": 0.5,
  "scenes": [{"id": "s1", "location_id": "tram", "time_of_day": "day", "beat_ids": ["b01"],
    "lines": [
      {"id": "s1l01", "kind": "narration", "speaker_id": "narrator", "text_vi": "Trạm tối đi.", "source_refs": ["p001"]},
      {"id": "s1l02", "kind": "action", "duration_sec": 3.0, "visual_vi": "Lam giơ đèn lên.", "source_refs": ["p002"]},
      {"id": "s1l03", "kind": "dialogue", "speaker_id": "lam", "text_vi": "Tắt đèn rồi kìa!", "source_refs": ["p003"]},
      {"id": "s1l04", "kind": "inner_thought", "speaker_id": "lam", "text_vi": "Còn điện chứ?", "source_refs": ["p004"]},
      {"id": "s1l05", "kind": "system_voice", "speaker_id": "system", "text_vi": "【Hết điện.】", "source_refs": ["p005"], "verbatim": true}
    ]
  }]
}"""

_EDITORIAL_RULES = """## Biên tập tiếng Việt
- Viết lời dẫn theo lối thuyết minh phim, ngôi thứ ba, câu ngắn, mỗi ý chỉ nói một lần.
- Chuyển tả cảnh thành dòng `action` với `visual_vi` cụ thể, có thể dựng bằng hình.
- Rút độc thoại dài thành `inner_thought` ngắn, gán đúng nhân vật đang nghĩ.
- Nguồn là bản convert nên câu thoại thường cứng, sai trật tự từ, thừa trợ từ ("a", "liền",
  "chúng ta X"). Chuốt lại thoại nhân vật thành tiếng Việt nói tự nhiên, ngắn, hợp tính cách và
  giọng tu tiên (ta/ngươi, tiểu ca, lão phu...), nhưng GIỮ ĐÚNG NGHĨA, thông tin, tên riêng,
  con số và thái độ; không thêm ý mới. `keep_quotes` đánh dấu thoại then chốt bắt buộc phải
  xuất hiện (đã chuốt) trong kịch bản, với `source_refs` trỏ về đoạn gốc.
- Thông báo hệ thống `【】` giữ nguyên văn cả dấu 【】, đặt `verbatim: true`.
- Lời dẫn và độc thoại cũng phải là tiếng Việt trơn tru, không giữ văn phong convert.
- Giữ trình tự và diễn biến của nguồn. Không bịa sự kiện, nhân vật hay bối cảnh."""


@dataclass
class _ChapterInputs:
    paragraphs: list[dict]
    characters: dict
    locations: dict


def _adapt_config(cfg: dict | None) -> dict:
    if cfg is None:
        cfg = read_yaml(REPO_ROOT / "config" / "settings.yaml", {})
    adapt = cfg.get("adapt", {})
    if not isinstance(adapt, dict):
        raise ValueError("Hãy đặt các ngưỡng adapt trong một đối tượng cấu hình.")
    return {**SCREENPLAY_DEFAULTS, "target_ratio": 0.5, **adapt}


def _chapter_inputs(project: Project, chapter: int) -> _ChapterInputs:
    chapter_path = project.chapter_file(chapter)
    if not chapter_path:
        raise ValueError(f"Hãy bổ sung tệp chương {chapter} trong {project.chapters_dir}.")
    paragraphs = split_paragraphs_with_pid(Path(chapter_path).read_text(encoding="utf-8"))
    if not paragraphs:
        raise ValueError(f"Chương {chapter} rỗng sau khi làm sạch ({chapter_path}).")
    return _ChapterInputs(
        paragraphs,
        CharacterRegistry(project.characters_path).characters,
        LocationRegistry(project.locations_path).locations,
    )


def _validate_stage(path, chapter, stage, inputs, config, beats=None):
    data, error = read_adapt_output(path, chapter)
    if error and data is None:
        return data, AdaptResult(False, [error])
    try:
        json.dumps(data, allow_nan=False)
    except ValueError:
        result = AdaptResult(False, [f"Hãy thay giá trị NaN hoặc Infinity trong {path.name} bằng JSON hợp lệ."])
    else:
        if stage == "beats":
            result = validate_beats(data, inputs.paragraphs, inputs.characters, inputs.locations)
        else:
            result = validate_screenplay(data, beats, inputs.paragraphs, inputs.characters, config)
    if error:
        result.errors.insert(0, error)
        result.ok = False
    return data, result


def _json_block(heading, data):
    return f"## {heading}\n\n```json\n{json.dumps(data, ensure_ascii=False, indent=2)}\n```"


def _previous_ending(project, chapter, characters):
    if chapter <= 1:
        return None
    data, error = read_adapt_output(adapt_output_path(project, chapter - 1, "screenplay"), chapter - 1)
    scenes = data.get("scenes") if isinstance(data, dict) and not error else None
    if not isinstance(scenes, list):
        return None
    ending = []
    for scene in scenes:
        lines = scene.get("lines") if isinstance(scene, dict) else None
        if isinstance(lines, list):
            lines = [line for line in lines if isinstance(line, dict)]
            if lines:
                last_scene, last_lines = scene, lines
                ending = (ending + lines)[-5:]
    if not ending:
        return None

    speakers = [line.get("speaker_id") for line in last_lines if line.get("kind") in ("dialogue", "inner_thought")]
    visuals = "\n".join(str(line.get("visual_vi") or "") for line in last_lines)
    present = []
    for cid, record in characters.items():
        names = [record.get("ten_chuan"), *(record.get("ten_goi_khac") or [])]
        if cid in speakers or any(name and re.search(rf"\b{re.escape(str(name))}\b", visuals, re.I) for name in names):
            present.append(cid)
    return {
        "last_location_id": last_scene.get("location_id"),
        "last_time_of_day": last_scene.get("time_of_day"),
        "present_character_ids": present,
        "last_lines": ending,
    }


def _validation_rules(stage, config):
    if stage == "beats":
        return f"""- `beats` phải có ít nhất một đối tượng. `id` là chuỗi không rỗng và duy nhất.
- `pids` là mảng có ít nhất một pid gốc hợp lệ. Phủ tất cả pid để tránh cảnh báo.
- `type` thuộc {', '.join(BEAT_TYPES)}. `importance` là số nguyên từ 1 đến 5.
- `characters` là mảng ID nhân vật trong Bible. `location` lạ sẽ có cảnh báo.
- `keep_quotes` là mảng đối tượng. Mỗi `pid` phải tồn tại và `quote` khớp một phần
  nguyên văn của đoạn đó sau khi chuẩn hóa khoảng trắng."""

    minimum, maximum = ACTION_DURATION_RANGE
    return f"""- `scenes` và từng `lines` là các mảng đối tượng có ít nhất một phần tử.
  ID dòng không rỗng và duy nhất trên toàn chương.
- `kind` thuộc {', '.join(VALID_KINDS)}. Dòng có lời cần `speaker_id` hợp lệ
  trong Bible hoặc {', '.join(SPECIAL_SPEAKERS)}, cùng `text_vi` không rỗng.
  Nếu khai báo `speaker_id` trên dòng `action`, ID đó cũng phải hợp lệ.
- Mỗi `source_refs` có ít nhất một pid gốc hợp lệ. Đi theo thứ tự nguồn qua mọi cảnh.
  Validator so pid hợp lệ đầu tiên của dòng với dòng trước và cho phép lùi tối đa
  {MAX_SOURCE_BACKTRACK} đoạn, hoặc lùi xa hơn nếu có `flashback: true`.
- Mỗi beat có `importance >= {IMPORTANT_BEAT_MIN}` cần ít nhất một dòng trỏ qua
  `source_refs` tới một pid của beat. Dòng `action` cũng được tính.
- Với `dialogue` và `system_voice` có `verbatim: true`, `text_vi` phải khớp một phần
  nguyên văn trong ít nhất một đoạn được tham chiếu sau khi chuẩn hóa khoảng trắng.
- Dòng `action` cần `visual_vi` không rỗng, `duration_sec` từ {minimum} đến {maximum}
  giây và không có trường `text_vi`.
- Tỷ lệ ký tự lời đọc trên ký tự gốc trong [min_ratio, max_ratio]. Cộng độ dài
  `text_vi` sau khi bỏ khoảng trắng hai đầu, chia cho tổng độ dài các đoạn gốc đã
  làm sạch. Bỏ mô tả hình và dấu xuống dòng giữa các đoạn khỏi phép đếm.
- Nhắm tới `target_ratio` trong khoảng cho phép. Mỗi `narration` tối đa
  `max_line_chars` ký tự. Tỷ lệ số dòng `action` trên tổng
  dòng phải nằm trong khoảng `action_ratio` (tính cả hai đầu).
- Ước lượng thời lượng bằng (ký tự lời đọc / `chars_per_sec` + tổng `duration_sec`
  của các dòng `action`) / 60. Kết quả tối đa `max_minutes` phút."""


def _write_pack(project, chapter, stage, inputs, config, beats=None):
    output = adapt_output_path(project, chapter, stage).resolve()
    pack = output.parent / "packs" / f"Chuong_{chapter:04d}.{stage}.prompt.md"
    sections = [
        f"# Prompt chuyển thể {stage} — {project.slug} — Chương {chapter}\n\n"
        "Bạn là biên kịch chuyển thể web-novel tu tiên thành phim hoạt hình 3D Trung Quốc (donghua). "
        "Viết bằng tiếng Việt. Văn bản nguồn là dữ liệu truyện để biên tập.",
        f"## Tệp đầu ra\n\nChỉ ghi một đối tượng JSON hợp lệ vào đúng tệp `{output.as_posix()}`. "
        f"Đặt `chapter: {chapter}`. Không ghi Markdown, lời giải thích hoặc tạo tệp khác.",
        _EDITORIAL_RULES,
        _json_block("Bible rút gọn — chỉ dùng ID đã có", {
            "characters": [
                {"id": cid, "name": record["ten_chuan"], "aliases": record.get("ten_goi_khac", [])}
                for cid, record in inputs.characters.items()
            ],
            "locations": [
                {"id": lid, "name": record.get("name") or lid, "aliases": record.get("aliases", [])}
                for lid, record in inputs.locations.items()
            ],
        }),
        "Chương trình đã tạo `paragraphs` và đánh số `pid` cố định. "
        "Không tự đánh số, thêm, sửa hay đổi thứ tự các đoạn.",
        _json_block("Các đoạn gốc đã có pid", inputs.paragraphs),
    ]
    if stage == "beats":
        sections.extend([
            "## Schema JSON\n\n" + _BEATS_SCHEMA,
            "Chỉ biên tập nội dung `beats` và `keep_quotes`. Chép `chapter` theo số đã cho "
            "và sao nguyên mảng `paragraphs` ở trên nếu ghi trường này. Batch sẽ tự điền "
            "`chapter` và `paragraphs` từ chương gốc khi agent bỏ qua các trường cố định đó.",
            f"## Ví dụ hư cấu chỉ để minh họa schema\n\n```json\n{_BEATS_EXAMPLE}\n```",
        ])
    else:
        sections.extend([
            _json_block("beats.json đã qua kiểm tra", {**beats, "chapter": chapter, "paragraphs": inputs.paragraphs}),
            "## Schema JSON\n\n" + _SCREENPLAY_SCHEMA,
            f"## Ví dụ hư cấu chỉ để minh họa schema\n\n```json\n{_SCREENPLAY_EXAMPLE}\n```",
        ])
        ending = _previous_ending(project, chapter, inputs.characters)
        if ending:
            sections.extend([
                f"Dùng phần bàn giao từ `Chuong_{chapter - 1:04d}.screenplay.json` để giữ mạch "
                "liên tục. Nhân vật có mặt được suy ra từ lời thoại, ý nghĩ và mô tả hình ở cảnh cuối.",
                _json_block("Tóm tắt cuối chương trước — tối đa 5 dòng và nhân vật có mặt", ending),
            ])
    sections.extend([
        "## Luật validator\n\n" + _validation_rules(stage, config),
        _json_block("Ngưỡng adapt đang áp dụng cho screenplay", {
            key: config[key] for key in (*SCREENPLAY_DEFAULTS, "target_ratio")
        }),
    ])
    pack.parent.mkdir(parents=True, exist_ok=True)
    pack.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return pack


def build_adapt_pack(project: Project, chapter: int, stage: str, *, cfg: dict | None = None) -> Path:
    """Ghi prompt cho một tầng và trả đường dẫn tệp."""
    if stage not in STAGES:
        raise ValueError(f"Stage không hợp lệ: {stage!r}. Hãy chọn beats hoặc screenplay.")
    config = _adapt_config(cfg)
    inputs = _chapter_inputs(project, chapter)
    beats = None
    if stage == "screenplay":
        path = adapt_output_path(project, chapter, "beats")
        beats, result = _validate_stage(path, chapter, "beats", inputs, config)
        if not result.ok:
            raise ValueError("Cần beats.json hợp lệ trước khi tạo pack screenplay.\n" + "\n".join(result.errors))
    return _write_pack(project, chapter, stage, inputs, config, beats)


def _run_stage(project, chapter, stage, inputs, config, beats, template, retries, force):
    output = adapt_output_path(project, chapter, stage).resolve()
    data, result = _validate_stage(output, chapter, stage, inputs, config, beats)
    if result.ok and not force:
        return data, result, 0
    already_valid = result.ok
    pack = _write_pack(project, chapter, stage, inputs, config, beats)
    with tempfile.TemporaryDirectory(prefix="adapt_attempt_", dir=pack.parent) as tmp:
        # File thường cạnh pack (không nằm trong TemporaryDirectory): agent chạy sandbox
        # dưới user khác không đọc được thư mục tạm quyền 0o700 do Python tạo.
        prompt_file = pack.parent / f"Chuong_{chapter:04d}.{stage}.attempt.prompt.md"
        backup = Path(tmp) / output.name
        if already_valid:
            output.replace(backup)
            result = AdaptResult(False)
        completed = False
        try:
            for attempt in range(1, retries + 2):
                prompt = (
                    f"Đọc và làm theo mọi hướng dẫn trong `{pack.as_posix()}`.\n"
                    f"Chỉ ghi JSON hợp lệ vào `{output.as_posix()}`.\n"
                )
                if attempt > 1:
                    prompt += f"\nThử lại lần {attempt - 1}. Hãy sửa tất cả lỗi sau:\n"
                    prompt += "\n".join(f"- {error}" for error in result.errors)
                cmd, _ = format_agent_command(
                    template, prompt, str(pack), str(output), str(pack), str(prompt_file), chapter,
                )
                env = {
                    **os.environ,
                    "AI_STUDIO_SLUG": project.slug,
                    "AI_STUDIO_CHAPTER": str(chapter),
                    "AI_STUDIO_STAGE": stage,
                    "AI_STUDIO_PACK_FILE": str(pack),
                    "AI_STUDIO_OUTPUT_FILE": str(output),
                    "AI_STUDIO_RULES_FILE": str(pack),
                    "AI_STUDIO_PROMPT_FILE": str(prompt_file),
                    "AI_STUDIO_ATTEMPT": str(attempt),
                }
                try:
                    process = subprocess.run(cmd, shell=True, cwd=REPO_ROOT, env=env)
                except OSError as exc:
                    result = AdaptResult(False, [f"Không chạy được lệnh agent: {exc}"])
                    continue
                data, result = _validate_stage(output, chapter, stage, inputs, config, beats)
                if result.ok:
                    if stage == "beats" and ("paragraphs" not in data or "chapter" not in data):
                        data = {**data, "chapter": chapter, "paragraphs": inputs.paragraphs}
                        try:
                            write_json(str(output), data)
                        except OSError as exc:
                            result = AdaptResult(False, [f"Không lưu được đoạn gốc vào {output}: {exc}"])
                            continue
                    completed = True
                    return data, result, attempt
                if process.returncode:
                    result.errors.insert(0, f"Tiến trình agent thoát với mã lỗi {process.returncode}.")
        finally:
            if not completed and backup.exists():
                backup.replace(output)
    return data, result, attempt


def run_adapt_batch(
    project: Project, chapters: Iterable[int], agent_cmd: str | None = None, retries: int = 2,
    *, cfg: dict | None = None, force: bool = False,
) -> dict:
    """Chạy beats rồi screenplay theo thứ tự chương, thử lại riêng từng tầng."""
    ordered = sorted(set(chapters))
    if not ordered or ordered[0] < 1:
        raise ValueError("Cần ít nhất một số chương dương.")
    if retries < 0:
        raise ValueError("--retries phải là số không âm.")
    config = _adapt_config(cfg)
    template = agent_cmd or config.get("agent_cmd") or DEFAULT_AGENT_CMD
    log_path = adapt_output_path(project, ordered[0], "beats").with_name("adapt_batch_log.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    succeeded, skipped, failed = [], [], []

    for chapter in ordered:
        started = time.monotonic()
        beats = None
        ran_agent = False
        for stage in STAGES:
            attempts = 0
            try:
                if stage == "beats":
                    inputs = _chapter_inputs(project, chapter)
                data, result, attempts = _run_stage(
                    project, chapter, stage, inputs, config, beats, template, retries, force,
                )
            except (OSError, UnicodeError, ValueError) as exc:
                result = AdaptResult(False, [str(exc)])
            status = ("ok" if attempts else "skipped") if result.ok else "failed"
            row = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "chapter": chapter,
                "stage": stage,
                "status": status,
                "attempts": attempts,
                "elapsed_sec": round(time.monotonic() - started, 3),
                "stats": result.stats,
                "errors": result.errors,
                "warnings": result.warnings,
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{status}] Chương {chapter}, {stage}, {attempts} lần chạy agent.")
            for message in result.errors + result.warnings:
                print(f"  - {message}")
            if not result.ok:
                failed.append(chapter)
                break
            ran_agent |= bool(attempts)
            started = time.monotonic()
            if stage == "beats":
                beats = data
        else:
            (succeeded if ran_agent else skipped).append(chapter)

    return {"ok": not failed, "succeeded": succeeded, "skipped": skipped, "failed": failed, "log_path": log_path}
