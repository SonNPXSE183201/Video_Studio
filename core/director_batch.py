"""Batch runner chạy LLM đạo diễn ngoài theo từng phiên độc lập cho từng chương + bàn giao state."""
import csv
import os
import re
import subprocess
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from core.adaptation import adapt_output_path, director_screenplay
from core.character_registry import CharacterRegistry
from core.director_script import (
    build_director_pack,
    estimate_tokens,
    format_director_report,
    load_and_validate_director_script,
    save_director_state,
)
from core.drive_sync import DriveSync
from core.location_registry import LocationRegistry
from core.prop_registry import PropRegistry
from core.series_analyzer import heuristic_genre, heuristic_themes
from core.style import apply_themes, genre_for_chapter, load_art_style, load_style
from core.text_processor import clean_paragraphs

DEFAULT_AGENT_CMD = 'agy -p "{prompt}" --model gemini-4-neon-high --mode auto'

BATCH_LOG_HEADER = [
    "timestamp",
    "chapter",
    "status",
    "attempts",
    "elapsed_sec",
    "input_chars",
    "input_tokens_est",
    "output_bytes",
    "output_chars",
    "output_tokens_est",
    "uploaded",
    "script_path",
    "error",
]

_PLACEHOLDER_RE = re.compile(r"\{(prompt|pack_file|output_file|rules_file|prompt_file|chapter)\}")
_SHELL_UNSAFE_RE = re.compile(r'[\r\n"&|<>%^$`]')


def resolve_chapter_style_art(
    cfg: Dict[str, Any],
    series: Dict[str, Any],
    chapter: int,
    raw_text: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Suy ra `(style, art)` cho một chương theo `series.yaml` và `settings.yaml`."""
    sample = "\n".join(clean_paragraphs(raw_text))[:6000]
    genre = series.get("genre")
    if genre in (None, "", "auto"):
        genre = heuristic_genre(sample)
    else:
        genre = genre_for_chapter(series, chapter)

    themes = series.get("themes")
    if themes in (None, "", "auto"):
        themes = heuristic_themes(sample)
    elif not isinstance(themes, list):
        themes = [t.strip() for t in str(themes).split(",") if t.strip() and t.strip() != "auto"]

    style = apply_themes(load_style(genre), themes)
    art_name = series.get("art_style") or cfg.get("series", {}).get("default_art_style", "donghua_3d")
    art = load_art_style(art_name)
    return style, art


def _posix_path(path: str) -> str:
    return str(path or "").replace("\\", "/")


def format_agent_command(
    template: str,
    prompt_text: str,
    pack_path: str,
    output_path: str,
    rules_path: str,
    prompt_file: str,
    chapter: int,
    max_inline_chars: int = 1200,
) -> Tuple[str, str]:
    """Ghi `prompt_text` ra `prompt_file` và dựng lệnh CLI an toàn trên Windows/Linux.

    Nếu `prompt_text` dài hơn `max_inline_chars` hoặc chứa ký tự đặc biệt/xuống dòng,
    `{prompt}` sẽ tự động thu gọn thành chỉ dẫn ngắn yêu cầu agent đọc `prompt_file`.
    """
    os.makedirs(os.path.dirname(prompt_file) or ".", exist_ok=True)
    with open(prompt_file, "w", encoding="utf-8") as handle:
        handle.write(prompt_text)

    pf_norm = _posix_path(prompt_file)
    if len(prompt_text) > max_inline_chars or _SHELL_UNSAFE_RE.search(prompt_text):
        inline_prompt = f"Read and follow all instructions in {pf_norm}."
    else:
        inline_prompt = prompt_text.strip()

    mapping = {
        "prompt": inline_prompt,
        "pack_file": _posix_path(pack_path),
        "output_file": _posix_path(output_path),
        "rules_file": _posix_path(rules_path),
        "prompt_file": pf_norm,
        "chapter": str(chapter),
    }
    cmd = _PLACEHOLDER_RE.sub(lambda m: mapping[m.group(1)], template)
    return cmd, inline_prompt


def _append_batch_log(log_path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    write_header = not os.path.isfile(log_path) or os.path.getsize(log_path) == 0
    with open(log_path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=BATCH_LOG_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in BATCH_LOG_HEADER})


def _read_output_stats(output_path: str) -> Tuple[int, int, int]:
    """Trả về `(output_bytes, output_chars, output_tokens_est)` của file kịch bản đầu ra."""
    if not output_path or not os.path.isfile(output_path):
        return 0, 0, 0
    try:
        size_bytes = os.path.getsize(output_path)
        with open(output_path, "r", encoding="utf-8", errors="replace") as handle:
            chars_len = len(handle.read())
        return size_bytes, chars_len, estimate_tokens(chars_len)
    except OSError:
        return 0, 0, 0


def _build_initial_prompt(
    slug: str,
    chapter: int,
    rules_path: str,
    pack_path: str,
    output_path: str,
    version: int = 2,
) -> str:
    sources = _posix_path(pack_path) if version == 3 else f"{_posix_path(rules_path)} and {_posix_path(pack_path)}"
    return (
        f"Read {sources}. "
        f"Write a valid Schema v{version} compact director script JSON for chapter {chapter} to {_posix_path(output_path)}, "
        f"then verify it with: python studio.py director-check {slug} --ch {chapter}"
    )


def _build_retry_prompt(
    slug: str,
    chapter: int,
    rules_path: str,
    pack_path: str,
    output_path: str,
    errors: List[str],
    attempt: int,
    version: int = 2,
) -> str:
    sources = _posix_path(pack_path) if version == 3 else f"{_posix_path(rules_path)} and the chapter pack in {_posix_path(pack_path)}"
    err_lines = "\n".join(f"- {e}" for e in errors[:40]) or "- Output file missing or invalid JSON."
    return (
        f"Fix the existing director script file {_posix_path(output_path)} for chapter {chapter} "
        f"(retry attempt {attempt}).\n"
        f"Follow all rules in {sources}.\n"
        f"Do NOT drop valid scenes/shots unnecessarily; fix every validation error below and overwrite "
        f"{_posix_path(output_path)} with valid Schema v{version} compact JSON:\n\n"
        f"{err_lines}\n\n"
        f"After fixing, ensure `python studio.py director-check {slug} --ch {chapter}` passes with zero errors."
    )


def run_director_batch(
    cfg: Dict[str, Any],
    project: Any,
    chapters: Iterable[int],
    repo_root: str,
    agent_cmd: Optional[str] = None,
    upload: bool = False,
    retries: int = 1,
    skip_existing: bool = False,
    timeout_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Chạy batch đạo diễn ngoài cho danh sách chương theo thứ tự tăng dần.

    Mỗi chương chạy trong 1 tiến trình/phiên agent mới:
    1. `director-pack` (lọc Slim Bible + nạp `Chuong_{N-1}.state.json` nếu có);
    2. Chạy lệnh agent trong subprocess mới;
    3. `director-check`;
    4. Nếu lỗi, thử lại tối đa `retries` lần kèm danh sách lỗi để sửa file hiện có;
    5. Ghi `Chuong_XXXX.state.json`;
    6. Nếu `upload=True`, chép kịch bản lên Drive `<Series>/input/` bằng `DriveSync`;
    7. Ghi 1 dòng vào `projects/<slug>/director/batch_log.csv`.
    """
    ordered_chapters = sorted({int(c) for c in chapters})
    if not ordered_chapters:
        raise ValueError("Danh sách chương cần chạy không được rỗng.")

    director_cfg = cfg.get("director") or {}
    cmd_template = str(agent_cmd or director_cfg.get("agent_cmd") or DEFAULT_AGENT_CMD).strip()
    rules_path = os.path.join(repo_root, "tools", "agy_director_prompt.md")
    rules_chars = 0
    if os.path.isfile(rules_path):
        try:
            with open(rules_path, "r", encoding="utf-8") as handle:
                rules_chars = len(handle.read())
        except OSError:
            rules_chars = 0

    log_path = (
        project.director_batch_log_path()
        if hasattr(project, "director_batch_log_path")
        else os.path.join(project.director_dir, "batch_log.csv")
    )
    series = project.load_series()
    series_folder = str(series.get("drive_folder") or series.get("title") or project.slug)
    drive: Optional[DriveSync] = (
        DriveSync(cfg.get("upload", {}), os.path.join(project.logs_dir, "upload.log"))
        if upload
        else None
    )

    succeeded: List[int] = []
    skipped: List[int] = []
    failed_chapter: Optional[int] = None
    total_input_tokens = 0
    total_output_tokens = 0

    for ch in ordered_chapters:
        started = time.time()
        output_path = project.director_script_path(ch)
        state_path = (
            project.director_state_path(ch)
            if hasattr(project, "director_state_path")
            else os.path.join(project.director_dir, f"Chuong_{ch:04d}.state.json")
        )
        chapter_path = project.chapter_file(ch)
        try:
            if not chapter_path:
                raise ValueError(f"Không tìm thấy file chương {ch} trong {project.chapters_dir}")
            screenplay = director_screenplay(project, ch, cfg)
        except ValueError as exc:
            err_msg = str(exc)
            print(f"[XX] {err_msg}")
            _append_batch_log(
                log_path,
                {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "chapter": ch,
                    "status": "failed",
                    "attempts": 0,
                    "elapsed_sec": round(time.time() - started, 2),
                    "input_chars": 0,
                    "input_tokens_est": 0,
                    "output_bytes": 0,
                    "output_chars": 0,
                    "output_tokens_est": 0,
                    "uploaded": False,
                    "script_path": output_path,
                    "error": err_msg,
                },
            )
            failed_chapter = ch
            break

        with open(chapter_path, "r", encoding="utf-8") as handle:
            raw_text = handle.read()
        paragraphs = clean_paragraphs(raw_text)
        chars = CharacterRegistry(project.characters_path)
        locs = LocationRegistry(project.locations_path)
        props = PropRegistry(project.props_path)

        # --skip-existing: bỏ qua chương đã có kịch bản hợp lệ (và bảo đảm state.json tồn tại cho chương sau)
        if skip_existing and os.path.isfile(output_path):
            existing_res = load_and_validate_director_script(
                output_path, paragraphs, chapter=ch, chars=chars, locs=locs, props=props, screenplay=screenplay
            )
            if existing_res.ok and existing_res.data is not None:
                if not os.path.isfile(state_path):
                    save_director_state(project, ch, existing_res.data, chars, locs, props)
                print(f"[Bỏ qua] Chương {ch}: đã có kịch bản hợp lệ ({output_path})")
                skipped.append(ch)
                continue
            print(f"[Cảnh báo] Chương {ch}: file hiện có chưa hợp lệ -> chạy lại.")

        # 1. director-pack (nạp Slim Bible + state chương trước nếu có)
        style, art = resolve_chapter_style_art(cfg, series, ch, raw_text)
        pack_path, pack_info = build_director_pack(
            project=project,
            chapter=ch,
            chapter_path=chapter_path,
            style=style,
            art=art,
            series=series,
            repo_root=repo_root,
            screenplay=screenplay,
        )
        # tools/agy_director_prompt.md yêu cầu nguyên văn v2. Pack v3 đã chứa đủ luật.
        version = 3 if screenplay is not None else 2
        chapter_rules = pack_path if version == 3 else rules_path
        input_chars = int(pack_info["pack_chars"]) + (0 if version == 3 else rules_chars)
        input_tokens_est = estimate_tokens(input_chars)
        print(
            f"\n=== Chương {ch}/{ordered_chapters[-1]} ({pack_info['title']}) | "
            f"Pack: {pack_info['pack_chars']:,} ký tự (~{pack_info['estimated_tokens']:,} tok) | "
            f"Prev state: {'có' if pack_info['has_prev_state'] else 'không'} ==="
        )

        # 2-4. Chạy agent trong phiên mới + kiểm tra + retry sửa lỗi nếu thất bại
        max_attempts = 1 + max(0, int(retries))
        # Agent đạo diễn chỉ được ghi director.json; screenplay là đầu vào đã duyệt -> chụp lại để phát hiện bị sửa.
        sp_path = str(adapt_output_path(project, ch, "screenplay")) if screenplay is not None else ""
        sp_bytes = open(sp_path, "rb").read() if sp_path and os.path.isfile(sp_path) else None
        last_result = None
        last_errors: List[str] = []
        attempts_used = 0

        for attempt in range(1, max_attempts + 1):
            attempts_used = attempt
            if attempt == 1:
                prompt_text = _build_initial_prompt(project.slug, ch, chapter_rules, pack_path, output_path, version)
            else:
                print(f"[Thử lại {attempt - 1}/{max(0, int(retries))}] Chương {ch}: gửi {len(last_errors)} lỗi cho agent sửa file hiện có...")
                prompt_text = _build_retry_prompt(
                    project.slug, ch, chapter_rules, pack_path, output_path, last_errors, attempt - 1, version
                )

            fd, tmp_prompt_file = tempfile.mkstemp(
                prefix=f"director_ch{ch:04d}_a{attempt}_",
                suffix=".md",
                dir=project.director_dir,
            )
            os.close(fd)
            try:
                cmd, _ = format_agent_command(
                    template=cmd_template,
                    prompt_text=prompt_text,
                    pack_path=pack_path,
                    output_path=output_path,
                    rules_path=chapter_rules,
                    prompt_file=tmp_prompt_file,
                    chapter=ch,
                )
                child_env = dict(os.environ)
                child_env.update(
                    {
                        "AI_STUDIO_SLUG": project.slug,
                        "AI_STUDIO_CHAPTER": str(ch),
                        "AI_STUDIO_PACK_FILE": pack_path,
                        "AI_STUDIO_OUTPUT_FILE": output_path,
                        "AI_STUDIO_RULES_FILE": chapter_rules,
                        "AI_STUDIO_PROMPT_FILE": tmp_prompt_file,
                        "AI_STUDIO_ATTEMPT": str(attempt),
                    }
                )
                try:
                    proc = subprocess.run(
                        cmd,
                        shell=True,
                        cwd=repo_root,
                        env=child_env,
                        timeout=timeout_sec,
                    )
                    rc = proc.returncode
                except subprocess.TimeoutExpired:
                    rc = 124
                    last_errors = [f"Lệnh agent quá thời gian ({timeout_sec}s)."]
                    last_result = None
                    continue
                except OSError as exc:
                    rc = 127
                    last_errors = [f"Không chạy được lệnh agent: {exc}"]
                    last_result = None
                    continue

                screenplay_tampered = False
                if sp_bytes is not None:
                    current = open(sp_path, "rb").read() if os.path.isfile(sp_path) else None
                    if current != sp_bytes:
                        with open(sp_path, "wb") as handle:
                            handle.write(sp_bytes)
                        screenplay_tampered = True
                        print(f"[Cảnh báo] Agent đã sửa {sp_path}; đã khôi phục bản gốc.")

                # 3. director-check
                last_result = load_and_validate_director_script(
                    output_path, paragraphs, chapter=ch, chars=chars, locs=locs, props=props, screenplay=screenplay
                )
                if last_result.ok and not screenplay_tampered:
                    break
                last_errors = list(last_result.errors)
                if screenplay_tampered:
                    last_errors.insert(
                        0,
                        f"KHÔNG được sửa {sp_path} (đã khôi phục). Chỉ ghi {output_path}. "
                        "Nếu một dòng screenplay không thể đạo diễn, hãy dừng và ghi rõ lý do; "
                        "người dùng sẽ chạy lại adapt-batch.",
                    )
                if rc != 0:
                    last_errors.insert(0, f"Tiến trình agent thoát với mã lỗi {rc}.")
            finally:
                try:
                    if os.path.exists(tmp_prompt_file):
                        os.remove(tmp_prompt_file)
                except OSError:
                    pass

        elapsed = round(time.time() - started, 2)
        out_bytes, out_chars, out_tokens_est = _read_output_stats(output_path)

        if not last_result or not last_result.ok or last_result.data is None:
            if last_result is not None:
                print(format_director_report(output_path, last_result))
            err_summary = "; ".join(last_errors[:3]) or "Kịch bản không hợp lệ sau các lần thử."
            print(f"[XX] Dừng batch tại chương {ch} sau {attempts_used} lần thử: {err_summary}")
            print(f"     Sửa xong có thể chạy tiếp từ chương {ch} với cờ --skip-existing.")
            _append_batch_log(
                log_path,
                {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "chapter": ch,
                    "status": "failed",
                    "attempts": attempts_used,
                    "elapsed_sec": elapsed,
                    "input_chars": input_chars,
                    "input_tokens_est": input_tokens_est,
                    "output_bytes": out_bytes,
                    "output_chars": out_chars,
                    "output_tokens_est": out_tokens_est,
                    "uploaded": False,
                    "script_path": output_path,
                    "error": err_summary,
                },
            )
            failed_chapter = ch
            break

        # 5. Ghi state bàn giao chương sau
        saved_state_path, _ = save_director_state(project, ch, last_result.data, chars, locs, props)

        # 6. Upload lên Drive <Series>/input/ nếu có --upload
        uploaded = False
        if drive is not None:
            uploaded = drive.upload(output_path, f"{series_folder}/input", force=True)
            if uploaded:
                print(f"[OK] Đã upload lên Drive: {series_folder}/input/{os.path.basename(output_path)}")
            else:
                print(f"[Cảnh báo] Upload lên Drive thất bại (xem {drive.log_file}); bản cục bộ vẫn được giữ.")

        # 7. Ghi 1 dòng log vào batch_log.csv
        total_input_tokens += input_tokens_est
        total_output_tokens += out_tokens_est
        _append_batch_log(
            log_path,
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "chapter": ch,
                "status": "ok",
                "attempts": attempts_used,
                "elapsed_sec": elapsed,
                "input_chars": input_chars,
                "input_tokens_est": input_tokens_est,
                "output_bytes": out_bytes,
                "output_chars": out_chars,
                "output_tokens_est": out_tokens_est,
                "uploaded": uploaded,
                "script_path": output_path,
                "error": "",
            },
        )
        succeeded.append(ch)
        print(
            f"[OK] Chương {ch} xong trong {elapsed:.1f}s (lần {attempts_used}) | "
            f"Input ~{input_tokens_est:,} tok | Output {out_bytes:,} B (~{out_tokens_est:,} tok) | "
            f"State: {os.path.basename(saved_state_path)}"
        )

    return {
        "ok": failed_chapter is None,
        "succeeded": succeeded,
        "skipped": skipped,
        "failed_chapter": failed_chapter,
        "log_path": log_path,
        "total_input_tokens_est": total_input_tokens,
        "total_output_tokens_est": total_output_tokens,
    }
