#!/usr/bin/env python3
"""AI Video Studio - biến chương truyện thành video, chạy hoàn toàn bằng terminal.

  python studio.py new    "Tên bộ truyện" [--from thu_muc_chuong]
  python studio.py run    ten_du_an [--chapters 1-10] [--max-scenes N] [--finish] [--stop-pod]
  python studio.py status ten_du_an
  python studio.py redo   ten_du_an --ch 3 [--scene 12] --stage image
  python studio.py sync   ten_du_an <push|pull> [--chapters-folder thu_muc]
  python studio.py adapt-check ten_du_an --ch N
  python studio.py adapt-pack ten_du_an --ch N --stage beats|screenplay
  python studio.py adapt-batch ten_du_an --ch N [--to M] [--retries 2] [--agent-cmd "..."] [--force]
  python studio.py director-pack  ten_du_an --ch N
  python studio.py plan-dry ten_du_an --ch N
  python studio.py director-check ten_du_an --ch N [--file duong_dan]
  python studio.py director-state ten_du_an --ch N [--file duong_dan]
  python studio.py director-batch ten_du_an --ch 1-10 [--agent-cmd "..."] [--upload] [--retries 1] [--skip-existing]
  python studio.py voices
  python studio.py check
  python studio.py styles
"""
import argparse
import os
import shutil
import sys
from typing import Optional

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from core.adaptation import director_screenplay  # noqa: E402
from core.director_script import format_director_report, save_director_state  # noqa: E402
from core.hardware import code_dir  # noqa: E402
from core.pipeline import STAGES, Studio  # noqa: E402
from core.project import Project  # noqa: E402
from core.style import list_art_styles, list_styles, list_themes  # noqa: E402
from core.utils import format_duration, parse_range, read_json, read_yaml  # noqa: E402


def load_config(path: str):
    cfg = read_yaml(path, {})
    if not cfg:
        sys.exit(f"Không đọc được cấu hình {path}")
    return cfg


def projects_dir(cfg) -> str:
    path = cfg.get("paths", {}).get("projects_dir", "projects")
    return path if os.path.isabs(path) else os.path.join(code_dir(ROOT), path)


def open_project(cfg, name: str) -> Project:
    project = Project(projects_dir(cfg), name)
    if not project.exists():
        existing = sorted(os.listdir(projects_dir(cfg))) if os.path.isdir(projects_dir(cfg)) else []
        sys.exit(f"Chưa có dự án '{project.slug}'. Tạo bằng: python studio.py new \"{name}\"\nDự án hiện có: {', '.join(existing) or '(trống)'}")
    # series.yaml có thể chọn chế độ riêng cho bộ truyện: `source_mode: adapted` (ghi đè director.source_mode).
    mode = str((read_yaml(project.series_path, {}) or {}).get("source_mode") or "").strip().lower()
    if mode:
        if mode not in ("verbatim", "adapted"):
            sys.exit(f"source_mode trong {project.series_path} phải là verbatim hoặc adapted (đang là '{mode}').")
        cfg.setdefault("director", {})["source_mode"] = mode
    return project


# ---------------------------------------------------------------- commands
def set_project_voice(project: Project, wav: str, text: Optional[str] = None) -> None:
    """Chép giọng mẫu (wav + file lời đúng từng chữ) vào dự án và khai báo trong series.yaml."""
    if not os.path.isfile(wav):
        raise SystemExit(f"Không thấy file giọng mẫu: {wav}")
    text = text or os.path.splitext(wav)[0] + ".txt"
    folder = os.path.join(project.root, "voice")
    os.makedirs(folder, exist_ok=True)
    shutil.copyfile(wav, os.path.join(folder, "voice.wav"))
    series = project.load_series()
    series.setdefault("voice", {})["ref_audio"] = "voice/voice.wav"
    if os.path.isfile(text):
        shutil.copyfile(text, os.path.join(folder, "voice.txt"))
        series["voice"]["ref_text"] = "voice/voice.txt"
    else:
        print(f"[Cảnh báo] Không có file lời {text}: OmniVoice sẽ tự nhận dạng lời giọng mẫu (kém ổn định hơn).")
    project.save_series(series)
    print(f"Giọng đọc: {folder}")


def cmd_voice(cfg, args) -> None:
    set_project_voice(open_project(cfg, args.name), args.wav, args.text)


def cmd_new(cfg, args) -> None:
    project = Project(projects_dir(cfg), args.name)
    default_art = cfg.get("series", {}).get("default_art_style", "donghua_3d")
    imported = project.create(args.name, args.import_from, default_art_style=default_art)
    print(f"Đã tạo dự án: {project.root}")
    if imported:
        print(f"Đã nhập {len(imported)} chương từ {args.import_from}")
    if args.voice:
        set_project_voice(project, args.voice, args.voice_text)
    print(f"\n1. Chép file chương .txt vào: {project.chapters_dir}")
    print(f"2. (Tùy chọn) sửa {project.series_path} để chọn giọng đọc, thể loại, watermark")
    print(f"3. Chạy thử: python studio.py run {project.slug} --chapters 1 --max-scenes 3")
    print(f"4. Chạy full: python studio.py run {project.slug}")


def cmd_run(cfg, args) -> None:
    project = open_project(cfg, args.name)
    if args.max_scenes is not None and args.max_scenes <= 0:
        sys.exit("--max-scenes phải lớn hơn 0")
    if args.tts_backend:
        cfg.setdefault("tts", {})["backend"] = args.tts_backend
    options = {
        "force": [s.strip() for s in (args.force or "").split(",") if s.strip()],
        "until": args.until,
        "stop_pod": args.stop_pod,
        "max_scenes": args.max_scenes,
        "voice_mode": args.voice_mode,
        "no_state_sync": args.no_state_sync,
        "continuation": args.continuation,
        "reanchor": args.reanchor,
    }
    if args.no_upload:
        cfg.setdefault("upload", {})["enabled"] = False
    ok = Studio(cfg, project, options).run(parse_range(args.chapters), finish=args.finish)
    sys.exit(0 if ok else 1)


def cmd_redo(cfg, args) -> None:
    project = open_project(cfg, args.name)
    stage = {"image": "images", "img": "images"}.get(args.stage, args.stage)
    if stage not in STAGES:
        sys.exit(f"--stage phải là một trong: {', '.join(STAGES)}")
    if args.tts_backend:
        cfg.setdefault("tts", {})["backend"] = args.tts_backend
    redo = {}
    force = []
    if args.scene is not None:
        if stage not in ("images", "motion"):
            sys.exit("--scene chỉ dùng với --stage image hoặc motion")
        redo = {args.ch: {args.scene}}
    else:
        force = [stage]
    options = {
        "force": force + ["render"],
        "redo_scenes": redo,
        "stop_pod": False,
        "voice_mode": args.voice_mode,
        "no_state_sync": args.no_state_sync,
        "continuation": args.continuation,
        "reanchor": args.reanchor,
    }
    ok = Studio(cfg, project, options).run({args.ch}, finish=False)
    sys.exit(0 if ok else 1)


def cmd_analyze(cfg, args) -> None:
    project = open_project(cfg, args.name)
    studio = Studio(cfg, project, {"force": ["analyze"]})
    studio.ensure_series()
    print(f"Kết quả đã lưu vào {project.series_path}")


def cmd_status(cfg, args) -> None:
    project = open_project(cfg, args.name)
    series = project.load_series()
    print(f"Dự án   : {project.slug}  ({series.get('title')})")
    print(f"Thể loại: {series.get('genre')} | Chủ đề: {series.get('themes') or '-'} | "
          f"Vẽ: {series.get('art_style')} | {series.get('era_en', '')}")
    if series.get("genre_by_chapter"):
        print(f"Theo chương: {series['genre_by_chapter']}")
    chars = read_json(project.characters_path, {}) or {}
    locs = read_json(project.locations_path, {}) or {}
    props = read_json(project.props_path, {}) or {}
    refs = sum(1 for c in chars.values() if c.get("anh_tham_chieu"))
    voiced = sum(1 for c in chars.values() if c.get("voice_id") or c.get("voice"))
    print(f"Bible   : {len(chars)} nhân vật ({refs} ảnh mẫu, {voiced} khóa giọng), {len(locs)} địa điểm, {len(props)} đạo cụ\n")
    print(f"{'Chương':>7} | {'Cảnh':>4} | {'Audio':>8} | {'Ảnh':>7} | {'Motion':>6} | Video")
    for number, _ in project.chapter_files():
        work = os.path.join(project.work_dir, f"ch{number:04d}")
        scenes = (read_json(os.path.join(work, "scenes.json"), {}) or {}).get("scenes", [])
        timeline = read_json(os.path.join(work, "audio", "timeline.json"), {}) or {}
        state = read_json(os.path.join(work, "state.json"), {}) or {}
        images = state.get("images", {})
        qa_fail = sum(1 for r in images.values() if (r.get("qa") or {}).get("ok") is False)
        video = project.chapter_video_path(number)
        audio = format_duration(timeline["total_duration_sec"]) if timeline.get("total_duration_sec") else "-"
        img = f"{len(images)}" + (f"/{qa_fail}!" if qa_fail else "")
        print(f"{number:>7} | {len(scenes) or '-':>4} | {audio:>8} | {img:>7} | {len(state.get('motion', {})):>6} | "
              f"{'XONG (.done, đã lên Drive)' if project.is_done(number) else ('OK' if os.path.exists(video) else '-')}")
    episodes = read_json(project.episodes_state_path, {}) or {}
    if episodes:
        print("\nTập đã ghép:")
        for number, record in sorted(episodes.items(), key=lambda x: int(x[0])):
            print(f"  Tập {number}: {record.get('file')} {'(đã upload)' if record.get('uploaded') else ''}")
    print(f"\nLog: {os.path.join(project.logs_dir, 'studio.log')}")


def cmd_styles(cfg, args) -> None:
    print("THỂ LOẠI (genre trong series.yaml):")
    for style_id, name, desc in list_styles():
        print(f"  {style_id:<20} {name}")
    print("\nCHỦ ĐỀ cộng thêm (themes trong series.yaml, chọn nhiều được):")
    for theme_id, name, desc in list_themes():
        print(f"  {theme_id:<20} {name}")
    print("\nPHONG CÁCH VẼ (art_style trong series.yaml):")
    for style_id, data in list_art_styles().items():
        print(f"  {style_id:<20} {data.get('name', '')}")


def cmd_drive(cfg, args) -> None:
    import tempfile
    import time

    from core.drive_sync import DriveSync

    project = open_project(cfg, args.name)
    series = project.load_series()
    folder = str(series.get("drive_folder") or series.get("title") or project.slug)
    drive = DriveSync(cfg.get("upload", {}), os.path.join(project.logs_dir, "upload.log"))
    print(f"Đích: {' '.join(drive.destination(folder + '/review'))}")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "_kiem_tra_ket_noi.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"AI Video Studio - kiểm tra upload {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        ok = drive.upload(path, f"{folder}/review")
    print("[OK] Upload được, xem thư mục trên Drive." if ok else f"[XX] Upload lỗi, xem {drive.log_file}")


def cmd_voices(cfg, args) -> None:
    from core.tts_engine import TTSEngine
    from core.voice_casting import NARRATOR_VOICE, is_narrator_voice, parse_voice_presets

    tts_cfg = dict(cfg.get("tts") or {})
    tts_cfg["backend"] = "vieneu"
    tts = TTSEngine(tts_cfg)
    try:
        raw_voices = tts.list_voices()
    except Exception as exc:
        sys.exit(f"[XX] Không lấy được danh sách giọng VieNeu: {exc}")
    finally:
        tts.unload()

    presets = parse_voice_presets(raw_voices)
    if not presets:
        print("Không có preset giọng nào trả về từ VieNeu.")
        return
    print(f"Danh sách preset VieNeu-TTS ({len(presets)} giọng):")
    print(f"{'ID':<22} | {'Giới tính':<9} | {'Vùng':<8} | {'Phong cách':<14} | Ghi chú")
    print("-" * 74)
    for p in presets:
        note = "narrator (mặc định)" if is_narrator_voice(p.id) else ""
        print(f"{p.id:<22} | {p.gender:<9} | {p.region:<8} | {(p.style or '-'):<14} | {note}")
    has_narrator = any(is_narrator_voice(p.id) for p in presets)
    if not has_narrator:
        print(f"\n[Cảnh báo] Không thấy preset narrator mặc định '{NARRATOR_VOICE}'.")


def cmd_sync(cfg, args) -> None:
    from core.drive_sync import DriveSync

    upload_cfg = dict(cfg.get("upload") or {})
    if args.chapters_folder:
        upload_cfg["chapters_folder"] = args.chapters_folder
    if args.action == "push":
        project = open_project(cfg, args.name)
        series = project.load_series()
        folder = str(series.get("drive_folder") or series.get("title") or project.slug)
        drive = DriveSync(upload_cfg, os.path.join(project.logs_dir, "upload.log"))
        print(f"Đẩy state -> {' '.join(drive.state_destination(folder))}")
        ok = drive.push_state(project.root, folder)
        print("[OK] Đã đẩy state lên Drive." if ok else f"[XX] Đẩy state lỗi, xem {drive.log_file}")
    else:
        project = Project(projects_dir(cfg), args.name)
        project.ensure_dirs()
        os.makedirs(project.chapters_dir, exist_ok=True)
        series = project.load_series() if os.path.exists(project.series_path) else {}
        folder = str(series.get("drive_folder") or series.get("title") or args.name)
        drive = DriveSync(upload_cfg, os.path.join(project.logs_dir, "upload.log"))
        print(f"Kéo state <- {' '.join(drive.state_destination(folder))}")
        ok = drive.pull_state(project.root, folder, include_chapters=True)
        print("[OK] Đã kéo state từ Drive." if ok else f"[XX] Chưa kéo được state, xem {drive.log_file}")
    sys.exit(0 if ok else 1)


def _director_screenplay_or_exit(project, chapter, cfg):
    try:
        return director_screenplay(project, chapter, cfg)
    except ValueError as exc:
        sys.exit(str(exc))


def cmd_director_pack(cfg, args) -> None:
    from core.director_batch import resolve_chapter_style_art
    from core.director_script import build_director_pack

    project = open_project(cfg, args.name)
    chapter_path = project.chapter_file(args.ch)
    if not chapter_path:
        sys.exit(f"Không tìm thấy file chương {args.ch} trong {project.chapters_dir}")

    series = project.load_series()
    with open(chapter_path, "r", encoding="utf-8") as handle:
        raw_text = handle.read()
    style, art = resolve_chapter_style_art(cfg, series, args.ch, raw_text)

    out_path, info = build_director_pack(
        project=project,
        chapter=args.ch,
        chapter_path=chapter_path,
        style=style,
        art=art,
        series=series,
        repo_root=ROOT,
        screenplay=_director_screenplay_or_exit(project, args.ch, cfg),
    )
    print(f"[OK] Đã tạo director prompt pack: {out_path}")
    print(
        f"     Chương {info['chapter']} ({info['title']}): {info['paragraphs']} đoạn, {info['chars_len']} ký tự | "
        f"Slim Bible: {info['bible_characters']}/{info['bible_characters_total']} nhân vật, "
        f"{info['bible_locations']}/{info['bible_locations_total']} địa điểm, "
        f"{info['bible_props']}/{info['bible_props_total']} đạo cụ"
    )
    print(
        f"     Ước lượng pack: {info['pack_chars']:,} ký tự (~{info['estimated_tokens']:,} tokens @ chars/3.5) | "
        f"State chương trước: {'có' if info.get('has_prev_state') else 'không'}"
    )
    print(f"     File kịch bản đầu ra dự kiến: {info['target_script']}")


def cmd_adapt_check(cfg, args) -> None:
    from core.adaptation import format_adaptation_report, load_and_validate_adaptation

    project = open_project(cfg, args.name)
    result = load_and_validate_adaptation(project, args.ch, cfg.get("adapt", {}))
    print(format_adaptation_report(project, result))
    sys.exit(0 if result.ok else 1)


def cmd_adapt_pack(cfg, args) -> None:
    from core.adaptation_pack import build_adapt_pack

    project = open_project(cfg, args.name)
    try:
        path = build_adapt_pack(project, args.ch, args.stage, cfg=cfg)
    except (OSError, UnicodeError, ValueError) as exc:
        sys.exit(str(exc))
    print(f"[OK] Đã tạo prompt chuyển thể {path}")


def cmd_adapt_batch(cfg, args) -> None:
    from core.adaptation_pack import run_adapt_batch

    project = open_project(cfg, args.name)
    end = args.ch if args.to is None else args.to
    if end < args.ch:
        sys.exit("--to phải lớn hơn hoặc bằng --ch.")
    try:
        summary = run_adapt_batch(
            project, range(args.ch, end + 1), args.agent_cmd, args.retries, cfg=cfg, force=args.force,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        sys.exit(str(exc))
    print(
        f"[Batch] Thành công {len(summary['succeeded'])} | Bỏ qua {len(summary['skipped'])} | "
        f"Lỗi {len(summary['failed'])}"
    )
    print(f"[Batch] Log JSONL {summary['log_path']}")
    sys.exit(0 if summary["ok"] else 1)


def _load_director_input(cfg, args):
    from core.character_registry import CharacterRegistry
    from core.director_script import load_and_validate_director_script
    from core.location_registry import LocationRegistry
    from core.prop_registry import PropRegistry
    from core.text_processor import clean_paragraphs

    project = open_project(cfg, args.name)
    chapter_path = project.chapter_file(args.ch)
    if not chapter_path:
        sys.exit(f"Không tìm thấy file chương {args.ch} trong {project.chapters_dir}")
    screenplay = _director_screenplay_or_exit(project, args.ch, cfg)
    script_path = getattr(args, "file", None) or project.find_director_script(args.ch, chapter_path)
    if not script_path:
        sys.exit(
            f"[XX] Không tìm thấy kịch bản đạo diễn cho chương {args.ch}.\n"
            f"     Đã tìm tại: {project.director_script_path(args.ch)} và thư mục {project.chapters_dir}\n"
            f"     Chạy python studio.py director-batch {project.slug} --ch {args.ch}"
        )
    with open(chapter_path, "r", encoding="utf-8") as handle:
        paragraphs = clean_paragraphs(handle.read())
    registries = {
        "chars": CharacterRegistry(project.characters_path),
        "locs": LocationRegistry(project.locations_path),
        "props": PropRegistry(project.props_path),
    }
    result = load_and_validate_director_script(
        script_path, paragraphs, chapter=args.ch, screenplay=screenplay, **registries
    )
    if not result.ok or result.data is None:
        print(format_director_report(script_path, result))
        if screenplay is not None:
            print(f"Chạy python studio.py director-batch {project.slug} --ch {args.ch}")
        sys.exit(1)
    return project, script_path, result, registries, paragraphs, screenplay


def cmd_plan_dry(cfg, args) -> None:
    from core.adaptation import adapt_output_path
    from core.director_script import convert_director_script
    from core.utils import write_json

    project, _, result, registries, paragraphs, screenplay = _load_director_input(cfg, args)
    try:
        scenes, chunks = convert_director_script(
            result.data, paragraphs, args.ch, **registries,
            tts_cfg=cfg.get("tts"), glossary=project.load_glossary(), screenplay=screenplay,
        )
    except ValueError as exc:
        sys.exit(str(exc))
    shots = [shot for scene in scenes for shot in scene["shots"]]
    duration = round(sum(shot["estimated_sec"] for shot in shots), 2)
    empty_pct = 100 * result.stats["population_modes"].get("none", 0) / len(shots)
    dialogue = result.stats["kinds"].get("dialogue", 0)
    plan = {
        "chapter": args.ch,
        "source_mode": "adapted" if screenplay is not None else "verbatim",
        "schema_version": result.data["schema_version"],
        "stats": {
            "scenes": len(scenes), "shots": len(shots), "chunks": len(chunks),
            "estimated_duration_sec": duration, "empty_shot_pct": round(empty_pct, 2),
            "dialogue_shots": dialogue,
        },
        "scenes": scenes,
        "tts_chunks": chunks,
    }
    path = adapt_output_path(project, args.ch, "plan")
    write_json(str(path), plan)
    print(f"Chương {args.ch} | {len(scenes)} cảnh | {len(shots)} shot | {len(chunks)} chunk | "
          f"ước tính {duration:.2f} giây | {empty_pct:.1f}% shot không người | {dialogue} shot thoại")
    print(f"[OK] Đã ghi {path}")


def cmd_director_check(cfg, args) -> None:
    project, script_path, result, registries, *_ = _load_director_input(cfg, args)
    print(format_director_report(script_path, result))
    state_path, _ = save_director_state(project, args.ch, result.data, **registries)
    print(f"[OK] Đã lưu trạng thái cuối chương: {state_path}")
    sys.exit(0)


def cmd_director_state(cfg, args) -> None:
    project, _, result, registries, *_ = _load_director_input(cfg, args)
    state_path, state = save_director_state(project, args.ch, result.data, **registries)
    last_loc = state.get("last_location") or {}
    print(f"[OK] Đã trích xuất trạng thái cuối chương {args.ch}: {state_path}")
    print(
        f"     Bối cảnh cuối: {last_loc.get('location_id') or '-'} ({last_loc.get('time_of_day') or '-'}) | "
        f"Nhân vật có mặt: {', '.join(state.get('present_characters') or []) or 'không'}"
    )
    print(f"     Tóm tắt cuối : {state.get('ending_summary_vi') or '-'}")
    sys.exit(0)


def cmd_director_batch(cfg, args) -> None:
    from core.director_batch import run_director_batch

    project = open_project(cfg, args.name)
    chapters = parse_range(args.ch)
    if not chapters:
        sys.exit("Cần chỉ định phạm vi chương hợp lệ bằng --ch (ví dụ: --ch 1-10 hoặc --ch 1,3,5).")

    summary = run_director_batch(
        cfg=cfg,
        project=project,
        chapters=sorted(chapters),
        repo_root=ROOT,
        agent_cmd=args.agent_cmd,
        upload=bool(args.upload),
        retries=int(args.retries),
        skip_existing=bool(args.skip_existing),
    )
    print(
        f"\n[Batch] Thành công: {len(summary['succeeded'])} | Bỏ qua: {len(summary['skipped'])} | "
        f"Tổng ước lượng token: input ~{summary['total_input_tokens_est']:,}, "
        f"output ~{summary['total_output_tokens_est']:,}"
    )
    print(f"[Batch] Log CSV: {summary['log_path']}")
    sys.exit(0 if summary["ok"] else 1)


def cmd_check(cfg, args) -> None:
    from core.comfy_client import ComfyClient, ImageGenerator
    from core.hardware import DISK_WARN_GB, check_disk_space
    from core.motion_client import MotionGenerator
    from core.ollama_client import OllamaClient
    from core.style import load_art_style
    from core.tts_engine import TTSEngine
    from core.voice_casting import NARRATOR_VOICE, is_narrator_voice, parse_voice_presets

    ok = True

    def report(label: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(f"[{'OK' if good else 'XX'}] {label}{(' - ' + detail) if detail else ''}")

    report("ffmpeg", bool(shutil.which("ffmpeg")))
    report("ffprobe", bool(shutil.which("ffprobe")))
    report("rclone", bool(shutil.which("rclone")), "chỉ cần khi upload Drive")
    min_disk = float(cfg.get("runpod", {}).get("min_disk_free_gb", DISK_WARN_GB))
    disk = check_disk_space("/", min_free_gb=min_disk)
    report("Container disk", not disk["low"], f"còn {disk['free_gb']:.1f} / {disk['total_gb']:.1f} GB")

    ollama = OllamaClient(cfg.get("ollama", {}))
    if ollama.health():
        report("Ollama", True, ollama.host)
        report(f"LLM {ollama.model}", ollama.has_model(ollama.model))
        report(f"VLM {ollama.vision_model}", ollama.has_model(ollama.vision_model), "thiếu thì bỏ qua QA ảnh")
    else:
        report("Ollama", False, f"không chạy ở {ollama.host}")
    comfy = ComfyClient(cfg.get("comfyui", {}).get("host", "http://127.0.0.1:8188"))
    if comfy.health():
        report("ComfyUI", True, comfy.host)
        try:
            default_art = cfg.get("series", {}).get("default_art_style", "donghua_3d")
            gen = ImageGenerator(comfy, cfg.get("image", {}), load_art_style(default_art))
            gen.prepare()
            report("Workflow ảnh", True, f"{gen.active_workflow}{' + giữ mặt' if gen.edit_enabled else ''}")
        except Exception as exc:
            report("Workflow ảnh", False, str(exc))
        motion = MotionGenerator(comfy, cfg.get("motion", {}))
        report(f"Motion {motion.model}", motion.prepare(), "; ".join(motion.problems[:3]))
    else:
        report("ComfyUI", False, f"không chạy ở {comfy.host}")
    try:
        import torch

        report("CUDA", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    except ImportError:
        report("PyTorch", False, "chưa cài")

    tts_cfg = cfg.get("tts", {}) or {}
    tts_backend = str(tts_cfg.get("backend", "vieneu")).strip().lower()
    if tts_backend == "vieneu":
        tts = TTSEngine(tts_cfg)
        worker_py = tts._vieneu.worker_python if tts._vieneu else ""
        has_venv = bool(worker_py and os.path.exists(worker_py))
        report("VieNeu venv", has_venv, worker_py or "/opt/vieneu-venv/bin/python")
        if has_venv:
            try:
                presets = parse_voice_presets(tts.list_voices())
                has_narrator = any(is_narrator_voice(p.id) for p in presets)
                report(
                    f"VieNeu preset '{NARRATOR_VOICE}'",
                    has_narrator,
                    f"{len(presets)} preset" if has_narrator else "không tìm thấy preset narrator",
                )
            except Exception as exc:
                report("VieNeu voices", False, str(exc))
            finally:
                tts.unload()
    else:
        try:
            __import__("omnivoice")
            report("OmniVoice", True)
        except ImportError:
            report("OmniVoice", False)

    for module, label in (("transformers", "Transformers (ASR)"), ("soundfile", "soundfile")):
        try:
            __import__(module)
            report(label, True)
        except ImportError:
            report(label, False)
    sys.exit(0 if ok else 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Video Studio - chương truyện thành video tự động")
    parser.add_argument("--config", default=os.path.join(ROOT, "config", "settings.yaml"))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("new", help="Tạo dự án (bộ truyện) mới")
    p.add_argument("name")
    p.add_argument("--from", dest="import_from", help="Thư mục chứa các file chương .txt để nhập")
    p.add_argument("--voice", help="File giọng mẫu .wav (6-10 giây) để clone")
    p.add_argument("--voice-text", help="File lời của giọng mẫu (mặc định: cùng tên .txt)")
    p.set_defaults(func=cmd_new)

    p = sub.add_parser("voice", help="Đổi giọng clone của dự án")
    p.add_argument("name")
    p.add_argument("wav")
    p.add_argument("--text", help="File lời của giọng mẫu (mặc định: cùng tên .txt)")
    p.set_defaults(func=cmd_voice)

    p = sub.add_parser("run", help="Chạy toàn bộ quy trình")
    p.add_argument("name")
    p.add_argument("--chapters", help="Ví dụ: 1-10 hoặc 3,5,8 (mặc định: tất cả)")
    p.add_argument("--max-scenes", type=int, default=None, help="Chế độ pilot: chỉ dựng N cảnh đầu mỗi chương (xuất Chuong_XXXX_pilot.mp4, không .done)")
    p.add_argument("--until", choices=STAGES, help="Dừng sau bước này (xem thử nhanh)")
    p.add_argument("--force", help=f"Làm lại các bước: {','.join(STAGES)},analyze,done (chạy lại cả chương đã .done)")
    p.add_argument("--finish", action="store_true", help="Ghép cả tập cuối dù chưa đủ số chương")
    p.add_argument("--no-upload", action="store_true", help="Không upload Google Drive")
    p.add_argument("--no-state-sync", action="store_true", help="Bỏ qua pull/push state bền vững với Google Drive")
    p.add_argument("--tts-backend", choices=["vieneu", "omnivoice"], default=None, help="Ghi đè TTS backend (mặc định theo settings.yaml)")
    p.add_argument("--voice-mode", choices=["single", "per_character"], default=None, help="Ghi đè chế độ giọng đọc (single | per_character)")
    p.add_argument("--continuation", action="store_true", help="Bật nối tiếp đầu-cuối (FLF2V) cho cảnh được đánh dấu continuation")
    p.add_argument("--reanchor", action="store_true", help="Neo lại ảnh gốc cho mọi subclip I2V")
    p.add_argument("--stop-pod", action="store_true", help="Tự tắt RunPod khi xong")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("redo", help="Làm lại một bước / một cảnh của một chương")
    p.add_argument("name")
    p.add_argument("--ch", type=int, required=True)
    p.add_argument("--scene", type=int)
    p.add_argument("--stage", required=True, help="direct | audio | image | motion | render")
    p.add_argument("--tts-backend", choices=["vieneu", "omnivoice"], default=None, help="Ghi đè TTS backend")
    p.add_argument("--voice-mode", choices=["single", "per_character"], default=None, help="Ghi đè chế độ giọng đọc")
    p.add_argument("--no-state-sync", action="store_true", help="Bỏ qua pull/push state bền vững với Google Drive")
    p.add_argument("--continuation", action="store_true", help="Bật FLF2V cho cảnh continuation")
    p.add_argument("--reanchor", action="store_true", help="Neo lại ảnh gốc cho mọi subclip I2V")
    p.set_defaults(func=cmd_redo)

    p = sub.add_parser("analyze", help="Phân tích lại thể loại/thời đại bộ truyện")
    p.add_argument("name")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("status", help="Xem tiến độ dự án")
    p.add_argument("name")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("sync", help="Đồng bộ trạng thái bền vững (_state/) với Google Drive")
    p.add_argument("name")
    p.add_argument("action", choices=["push", "pull"], help="push (đẩy lên Drive) | pull (kéo từ Drive)")
    p.add_argument("--chapters-folder", default=None, help="Ghi đè thư mục chương đầu vào khi pull")
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("adapt-check", help="Kiểm tra beat và kịch bản chuyển thể theo chương gốc")
    p.add_argument("name")
    p.add_argument("--ch", type=int, required=True, help="Số thứ tự chương")
    p.set_defaults(func=cmd_adapt_check)

    p = sub.add_parser("adapt-pack", help="Tạo prompt chuyển thể cho một tầng của chương")
    p.add_argument("name")
    p.add_argument("--ch", type=int, required=True, help="Số thứ tự chương")
    p.add_argument("--stage", choices=["beats", "screenplay"], required=True)
    p.set_defaults(func=cmd_adapt_pack)

    p = sub.add_parser("adapt-batch", help="Chạy agent ngoài để viết beats rồi screenplay")
    p.add_argument("name")
    p.add_argument("--ch", type=int, required=True, help="Chương bắt đầu")
    p.add_argument("--to", type=int, help="Chương cuối, tính cả chương này")
    p.add_argument("--retries", type=int, default=2, help="Số lần thử lại sau lần chạy đầu của mỗi tầng")
    p.add_argument("--agent-cmd", help="Ghi đè adapt.agent_cmd trong settings.yaml")
    p.add_argument("--force", action="store_true", help="Chạy lại cả tầng đã hợp lệ")
    p.set_defaults(func=cmd_adapt_batch)

    p = sub.add_parser("plan-dry", help="Kiểm tra cảnh, shot và chunk TTS mà không dựng video")
    p.add_argument("name")
    p.add_argument("--ch", required=True, type=int)
    p.set_defaults(func=cmd_plan_dry)

    p = sub.add_parser("director-pack", help="Xuất prompt pack (Bible + chương + schema) cho LLM đạo diễn ngoài")
    p.add_argument("name")
    p.add_argument("--ch", type=int, required=True, help="Số thứ tự chương")
    p.set_defaults(func=cmd_director_pack)

    p = sub.add_parser("director-check", help="Kiểm tra tính hợp lệ, thống kê và tự lưu .state.json từ kịch bản đạo diễn ngoài")
    p.add_argument("name")
    p.add_argument("--ch", type=int, required=True, help="Số thứ tự chương")
    p.add_argument("--file", default=None, help="Đường dẫn file .director.json tùy chọn (mặc định tự tìm)")
    p.set_defaults(func=cmd_director_check)

    p = sub.add_parser("director-state", help="Trích xuất Chuong_XXXX.state.json từ kịch bản đạo diễn đã hợp lệ")
    p.add_argument("name")
    p.add_argument("--ch", type=int, required=True, help="Số thứ tự chương")
    p.add_argument("--file", default=None, help="Đường dẫn file .director.json tùy chọn (mặc định tự tìm)")
    p.set_defaults(func=cmd_director_state)

    p = sub.add_parser("director-batch", help="Chạy hàng loạt đạo diễn ngoài theo từng phiên/chương + bàn giao state")
    p.add_argument("name")
    p.add_argument("--ch", required=True, help="Phạm vi chương, ví dụ: 1-10 hoặc 1,3,5-8")
    p.add_argument("--agent-cmd", default=None, help="Ghi đè lệnh CLI chạy agent (mặc định lấy từ settings.yaml > director.agent_cmd)")
    p.add_argument("--upload", action="store_true", help="Tự chép kịch bản hợp lệ lên Google Drive <Series>/input/")
    p.add_argument("--retries", type=int, default=1, help="Số lần thử lại khi director-check báo lỗi (mặc định: 1)")
    p.add_argument("--skip-existing", action="store_true", help="Bỏ qua chương đã có kịch bản hợp lệ (để chạy tiếp sau khi dừng)")
    p.set_defaults(func=cmd_director_batch)

    sub.add_parser("voices", help="Liệt kê danh sách preset giọng thật của VieNeu-TTS").set_defaults(func=cmd_voices)
    sub.add_parser("styles", help="Liệt kê thể loại và phong cách vẽ").set_defaults(func=cmd_styles)
    sub.add_parser("check", help="Kiểm tra dịch vụ, model, GPU").set_defaults(func=cmd_check)

    p = sub.add_parser("drive", help="Thử upload một file nhỏ lên thư mục Drive của bộ truyện")
    p.add_argument("name")
    p.set_defaults(func=cmd_drive)

    args = parser.parse_args()
    args.func(load_config(args.config), args)


if __name__ == "__main__":
    main()
