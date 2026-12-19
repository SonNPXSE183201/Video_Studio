"""Điều phối toàn bộ quy trình: chương truyện -> video hoàn chỉnh, tự động, có cache."""
import os
import shutil
import subprocess
import time
import traceback

import numpy as np
from typing import Any, Dict, List, Optional, Set

from core.adaptation import director_screenplay
from core.asr_checker import ASRChecker, collect_ignore_terms
from core.audio_builder import AudioBuilder
from core.audio_utils import extract_speaker_track, speaker_intervals
from core.character_registry import CharacterRegistry
from core.comfy_client import ComfyClient, ImageGenerator
from core.director_script import convert_director_script, load_and_validate_director_script
from core.drive_sync import DriveSync
from core.hardware import DISK_WARN_GB, apply_quality, code_dir, detect, is_colab, warn_if_low_disk
from core.image_qa import ImageQA
from core.location_registry import LocationRegistry
from core.motion_client import MotionGenerator
from core.ollama_client import OllamaClient
from core.project import Project
from core.prop_registry import PropRegistry
from core.scene_director import SceneDirector
from core.series_analyzer import analyze_series, heuristic_genre, heuristic_themes
from core.storyboard import contact_sheet, thumbnail, write_report
from core.style import (
    apply_themes,
    detect_era_genre,
    genre_for_chapter,
    list_styles,
    list_themes,
    load_art_style,
    load_style,
)
from core.subtitle import SubtitleGenerator
from core.text_processor import build_chunks, chapter_title, clean_paragraphs, extract_standardization_table
from core.tts_engine import TTSEngine
from core.utils import file_fingerprint, fingerprint, format_duration, log, read_json, set_log_file, write_json
from core.video_renderer import VideoRenderer
from core.voice_casting import NARRATOR_VOICE, VoiceCaster

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGES = ("direct", "audio", "images", "motion", "render")


def resolve_path(path: str, project: Optional[Project] = None) -> str:
    if not path:
        return ""
    if os.path.isabs(path):
        return path
    repo_root = code_dir(ROOT)
    for base in ((project.root if project else None), repo_root, ROOT, os.getcwd()):
        if base and os.path.exists(os.path.join(base, path)):
            return os.path.join(base, path)
    return os.path.join(repo_root, path)


class Studio:
    def __init__(self, cfg: Dict[str, Any], project: Project, options: Optional[Dict[str, Any]] = None):
        self.cfg = cfg
        self.project = project
        self.opt = options or {}
        self.force: Set[str] = set(self.opt.get("force") or [])
        self.until: Optional[str] = self.opt.get("until")
        self.redo_scenes: Dict[int, Set[int]] = self.opt.get("redo_scenes") or {}
        raw_max = self.opt.get("max_scenes")
        self.max_scenes: Optional[int] = int(raw_max) if raw_max is not None and int(raw_max) > 0 else None
        project.ensure_dirs()
        set_log_file(os.path.join(project.logs_dir, "studio.log"))

        # Tự nâng chất lượng theo VRAM/RAM của pod (settings.yaml > quality).
        min_disk_gb = float(cfg.get("runpod", {}).get("min_disk_free_gb", DISK_WARN_GB))
        hw = detect(min_disk_gb=min_disk_gb)
        self.hw: Dict[str, Any] = dict(hw)
        base_llm = (cfg.get("ollama") or {}).copy()
        cfg, tier, changes = apply_quality(cfg, hw)
        self.cfg = cfg
        if hw.get("vram_gb"):
            log(
                f"Pod: {hw.get('gpu') or 'GPU'} {hw['vram_gb']:.0f} GB VRAM, "
                f"RAM {hw.get('ram_gb', 0):.0f} GB, Disk trống {hw.get('disk_free_gb', 0):.0f} GB"
                f" -> mức chất lượng '{tier}'" + (f": {changes}" if changes else ""),
                "Studio",
            )

        self.ollama = OllamaClient(cfg.get("ollama", {}))
        # Model LLM/VLM của mức cao chưa tải được thì dùng lại bản mặc định.
        if self.ollama.health():
            for key in ("model", "vision_model"):
                wanted, base = cfg["ollama"].get(key), base_llm.get(key)
                if wanted and base and wanted != base and not self.ollama.has_model(wanted):
                    log(f"Chưa có {wanted} trong Ollama, dùng {base}.", "Studio")
                    cfg["ollama"][key] = base
            self.ollama = OllamaClient(cfg.get("ollama", {}))
        self.comfy = ComfyClient(cfg.get("comfyui", {}).get("host", "http://127.0.0.1:8188"),
                                 int(cfg.get("comfyui", {}).get("timeout_seconds", 600)))
        self.tts = TTSEngine(cfg.get("tts", {}))
        self.asr = ASRChecker(cfg.get("asr", {}))
        self.audio = AudioBuilder(self.tts, self.asr, cfg.get("tts", {}), cfg.get("asr", {}), project.cache_dir)
        self.chars = CharacterRegistry(project.characters_path)
        self.locs = LocationRegistry(project.locations_path)
        self.props = PropRegistry(project.props_path)
        self.drive = DriveSync(cfg.get("upload", {}), os.path.join(project.logs_dir, "upload.log"))
        self.series: Dict[str, Any] = {}
        self.style: Dict[str, Any] = {}
        self.art: Dict[str, Any] = {}
        self._images: Optional[ImageGenerator] = None
        self._motion: Optional[MotionGenerator] = None
        self._renderer: Optional[VideoRenderer] = None

    # ============================================================ services
    def renderer(self) -> VideoRenderer:
        if self._renderer is None:
            self._renderer = VideoRenderer(self.cfg.get("video", {}))
        return self._renderer

    def images(self) -> ImageGenerator:
        if self._images is None:
            self._images = ImageGenerator(self.comfy, self.cfg.get("image", {}), self.art)
            self._images.prepare()
        return self._images

    def motion(self) -> MotionGenerator:
        if self._motion is None:
            self._motion = MotionGenerator(self.comfy, self.cfg.get("motion", {}))
            self._motion.prepare()
        return self._motion

    @property
    def pilot_mode(self) -> bool:
        return self.max_scenes is not None

    @property
    def drive_folder(self) -> str:
        """Thư mục của bộ truyện trên Drive: series.yaml > drive_folder, hoặc tên truyện."""
        return str(self.series.get("drive_folder") or self.series.get("title") or self.project.slug)

    def _min_disk_free_gb(self) -> float:
        return float(self.cfg.get("runpod", {}).get("min_disk_free_gb", DISK_WARN_GB))

    def _state_sync_enabled(self) -> bool:
        return (
            not self.opt.get("no_state_sync")
            and self.drive.available()
            and bool(getattr(self.drive, "state_sync_enabled", True))
        )

    def _pull_state(self) -> bool:
        if not self._state_sync_enabled():
            return False
        series_hint = self.project.load_series()
        series_name = str(series_hint.get("drive_folder") or series_hint.get("title") or self.project.slug)
        pulled = self.drive.pull_state(self.project.root, series_name)
        if pulled:
            self.chars = CharacterRegistry(self.project.characters_path)
            self.locs = LocationRegistry(self.project.locations_path)
            self.props = PropRegistry(self.project.props_path)
        return pulled

    def _push_state(self, reason: str = "") -> bool:
        if not self._state_sync_enabled():
            return False
        if self.series:
            folder = self.drive_folder
        else:
            series_hint = self.project.load_series()
            folder = str(series_hint.get("drive_folder") or series_hint.get("title") or self.project.slug)
        if reason:
            log(f"Đồng bộ state lên Drive ({reason})...", "Drive")
        return self.drive.push_state(self.project.root, folder)

    def _checkpoint_enabled(self) -> bool:
        return (
            not self.opt.get("no_state_sync")
            and self.drive.available()
            and self.drive.checkpoint_work_enabled()
        )

    def _pull_checkpoint(self, number: int, work: str) -> bool:
        if not self._checkpoint_enabled() or self.project.is_done(number):
            return False
        return self.drive.pull_checkpoint(work, self.drive_folder, number)

    def _push_checkpoint(self, number: int, work: str, reason: str = "") -> bool:
        if not self._checkpoint_enabled():
            return False
        if reason:
            log(f"Lưu checkpoint ch{number:04d} ({reason})...", "Drive")
        return self.drive.push_checkpoint(work, self.drive_folder, number)

    def _delete_checkpoint(self, number: int) -> bool:
        if not self._checkpoint_enabled():
            return False
        return self.drive.delete_checkpoint(self.drive_folder, number)

    def _keep_comfy_for_vlm(self) -> bool:
        vram = float((getattr(self, "hw", None) or {}).get("vram_gb") or 0)
        threshold = float(self.cfg.get("qa", {}).get("keep_comfy_min_vram_gb", 80))
        return vram >= threshold

    def _free_gpu_for_vlm(self) -> None:
        """Chuẩn bị VRAM cho VLM QA: trên GPU >= 80 GB giữ nguyên ComfyUI để tránh nạp lại model."""
        if self._keep_comfy_for_vlm():
            self.tts.unload()
            self.asr.unload()
        else:
            self.free_gpu(keep="ollama")

    def free_gpu(self, keep: str) -> None:
        """Chỉ giữ một nhóm model trên GPU để không tràn VRAM."""
        if keep != "ollama" and self.ollama.health():
            self.ollama.unload_all()
        if keep != "tts":
            self.tts.unload()
            self.asr.unload()
        if keep != "comfy" and self.comfy.health():
            self.comfy.free_memory()

    def require(self, service: str) -> None:
        ok = self.ollama.health() if service == "ollama" else self.comfy.health()
        if not ok:
            host = self.ollama.host if service == "ollama" else self.comfy.host
            raise RuntimeError(f"{service} không chạy ở {host}. Chạy `AUTO_RUN=0 bash setup.sh` để bật lại dịch vụ.")

    # ============================================================== series
    def ensure_series(self) -> None:
        series = self.project.load_series()
        valid = {s[0] for s in list_styles()}
        need_analysis = any(series.get(k) in (None, "", "auto") for k in ("genre", "art_style", "themes"))
        if need_analysis or "analyze" in self.force:
            chapters = self.project.chapter_files()
            if not chapters:
                raise RuntimeError(f"Chưa có chương nào trong {self.project.chapters_dir}")
            director_cfg = self.cfg.get("director", {})
            sample_chars = int(director_cfg.get("analysis_sample_chars", 6000))
            samples = []
            for _, path in chapters[: int(director_cfg.get("analysis_chapters", 3))]:
                with open(path, "r", encoding="utf-8") as handle:
                    samples.append("\n".join(clean_paragraphs(handle.read()))[:sample_chars])
            if self.ollama.health():
                log("Phân tích thể loại / thời đại bộ truyện...", "Phân tích")
                result = analyze_series(self.ollama, samples, series.get("title", ""))
                self.ollama.unload_all()
            else:
                genre = heuristic_genre("\n".join(samples))
                default_art = (
                    load_style(genre).get("default_art_style")
                    or self.cfg.get("series", {}).get("default_art_style", "donghua_3d")
                )
                result = {"genre": genre, "themes": heuristic_themes("\n".join(samples)),
                          "art_style": default_art, "analysis_note": "heuristic (Ollama không chạy)"}
            for key, value in result.items():
                if key in ("genre", "art_style", "themes"):
                    if series.get(key) in (None, "", "auto") or "analyze" in self.force:
                        series[key] = value
                elif value and (not series.get(key) or "analyze" in self.force):
                    series[key] = value
            self.project.save_series(series)
            log(f"Thể loại: {series['genre']} | Chủ đề: {series.get('themes') or 'không'} | "
                f"Phong cách vẽ: {series['art_style']} | {series.get('era_en', '')}", "Phân tích")
            if series.get("analysis_note"):
                log(f"Lý do: {series['analysis_note']}", "Phân tích")
        if not isinstance(series.get("themes"), list):
            series["themes"] = [t.strip() for t in str(series.get("themes") or "").split(",") if t.strip() and t.strip() != "auto"]
        known_themes = {t[0] for t in list_themes()}
        unknown = [t for t in series["themes"] if t not in known_themes]
        if unknown:
            log(f"Bỏ qua chủ đề không tồn tại: {unknown}. Có: {', '.join(sorted(known_themes))}", "Cảnh báo")
        for genre in [series["genre"], *(series.get("genre_by_chapter") or {}).values()]:
            if genre not in valid:
                raise RuntimeError(f"genre '{genre}' không hợp lệ. Có: {', '.join(sorted(valid))}")
        self.series = series
        self.style = apply_themes(load_style(series["genre"]), series["themes"])
        art_name = series.get("art_style") or self.cfg.get("series", {}).get("default_art_style", "donghua_3d")
        self.art = load_art_style(art_name)

    def _chapter_style(self, number: int, text: str) -> List[str]:
        """Chọn preset cho chương (genre_by_chapter / tự nhận thời đại) và cộng chủ đề."""
        notes: List[str] = []
        genre = genre_for_chapter(self.series, number)
        suggestion, counts = detect_era_genre(text, genre)
        if suggestion:
            auto = bool(self.cfg.get("director", {}).get("auto_era", True)) and not self.series.get("genre_by_chapter")
            msg = (f"Chương {number} nhắc nhiều năm thuộc '{suggestion}' ({counts}) nhưng đang dùng '{genre}'.")
            if auto:
                genre = suggestion
                msg += f" Tự chuyển sang '{suggestion}' cho chương này."
            else:
                msg += " Nếu truyện đã sang thời kỳ mới, thêm genre_by_chapter trong series.yaml."
            log(msg, "Thời đại")
            notes.append(msg)
        self.style = apply_themes(load_style(genre), self.series.get("themes") or [])
        return notes

    def director(self) -> SceneDirector:
        return SceneDirector(
            self.ollama, self.chars, self.locs, self.style, self.art, self.series,
            self.cfg.get("director", {}), self.props,
        )

    def voice(self) -> Dict[str, Any]:
        series_voice = self.series.get("voice") or {}
        if getattr(self.tts, "backend", "omnivoice") == "vieneu":
            mode = str(
                self.opt.get("voice_mode")
                or ("per_character" if self.cfg.get("director", {}).get("source_mode") == "adapted" else None)
                or series_voice.get("mode")
                or self.cfg.get("tts", {}).get("voice_mode", "single")
            ).strip().lower()
            overrides = {} if mode == "single" else dict(series_voice.get("overrides") or {})
            narrator = str(self.cfg.get("tts", {}).get("narrator_voice") or NARRATOR_VOICE)
            return {
                "ref_audio": None,
                "ref_text": None,
                "fp": fingerprint("vieneu", narrator, mode),
                "mode": mode,
                "narrator": narrator,
                "overrides": overrides,
            }
        voice = series_voice
        ref_audio = resolve_path(str(voice.get("ref_audio") or ""), self.project)
        ref_text_path = resolve_path(str(voice.get("ref_text") or ""), self.project)
        if not ref_audio or not os.path.exists(ref_audio):
            log("Không có giọng mẫu, OmniVoice sẽ dùng giọng mặc định.", "Cảnh báo")
            return {"ref_audio": None, "ref_text": None, "fp": "default"}
        ref_text = ""
        if os.path.exists(ref_text_path):
            with open(ref_text_path, "r", encoding="utf-8") as handle:
                ref_text = handle.read().strip()
        else:
            log(f"Thiếu file lời giọng mẫu {ref_text_path}; OmniVoice sẽ tự nhận dạng.", "Cảnh báo")
        fp = fingerprint(file_fingerprint(ref_audio), ref_text)
        prepared = os.path.join(self.project.cache_dir, f"voice_ref_{fp}.wav")
        if not os.path.exists(prepared):
            TTSEngine.prepare_reference(ref_audio, prepared)
        return {"ref_audio": prepared, "ref_text": ref_text or None, "fp": fp}

    # ================================================================= run
    def _acquire_lock(self) -> str:
        lock = os.path.join(self.project.work_dir, ".lock")
        if os.path.exists(lock):
            try:
                pid = int(open(lock).read().strip())
                os.kill(pid, 0)
                raise RuntimeError(f"Dự án đang được xử lý bởi tiến trình {pid}.")
            except (ValueError, ProcessLookupError, PermissionError, OSError):
                pass
        with open(lock, "w") as handle:
            handle.write(str(os.getpid()))
        return lock

    def run(self, chapter_filter: Optional[Set[int]] = None, finish: bool = False) -> bool:
        lock = self._acquire_lock()
        started = time.time()
        failures: List[int] = []
        try:
            self._pull_state()
            self.ensure_series()
            chapters = [(n, p) for n, p in self.project.chapter_files() if chapter_filter is None or n in chapter_filter]
            done = [n for n, _ in chapters if self.project.is_done(n)]
            if done and "done" not in self.force:
                log(f"Bỏ qua {len(done)} chương đã xong và đã lên Drive (.done): {done[:10]}{'...' if len(done) > 10 else ''}. "
                    "Muốn làm lại: --force done", "Studio")
                chapters = [(n, p) for n, p in chapters if n not in done]
            if not chapters:
                log("Không có chương nào cần xử lý.", "Studio")
                failures.append(0)   # báo "không làm gì", nhưng vẫn tắt pod nếu có --stop-pod
            else:
                mode_note = f" [PILOT: tối đa {self.max_scenes} cảnh/chương]" if self.pilot_mode else ""
                log(f"Dự án '{self.project.slug}': {len(chapters)} chương cần kiểm tra.{mode_note}", "Studio")
            for number, path in chapters:
                try:
                    warn_if_low_disk(self.project.root, min_free_gb=self._min_disk_free_gb())
                    self.process_chapter(number, path)
                    self._push_state(f"xong chương {number}")
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    failures.append(number)
                    log(f"CHƯƠNG {number} LỖI: {exc}", "LỖI")
                    log(traceback.format_exc()[-2000:], "LỖI")
            if chapters and self.until in (None, "render") and not self.pilot_mode:
                self.build_episodes(finish)
        finally:
            try:
                self._push_state("kết thúc phiên")
            except Exception as exc:
                log(f"Đồng bộ state cuối phiên lỗi: {exc}", "Cảnh báo")
            self.free_gpu(keep="none")
            if os.path.exists(lock):
                os.remove(lock)
        errors = [n for n in failures if n]
        log(f"Hoàn tất sau {format_duration(time.time() - started)}. Lỗi: {errors or 'không'}", "Studio")
        if self.opt.get("stop_pod") or self.cfg.get("runpod", {}).get("stop_pod_when_done"):
            self.stop_pod()
        return not failures

    def stop_pod(self) -> None:
        """Tắt pod/runtime để ngừng tính tiền (RunPod API / runpodctl, hoặc runtime.unassign() trên Colab)."""
        if is_colab():
            log("Đang chạy trên Google Colab: đồng bộ đĩa và gọi runtime.unassign()...", "Studio")
            try:
                if hasattr(os, "sync"):
                    os.sync()
                time.sleep(5)
            except Exception:
                pass
            try:
                from google.colab import runtime  # type: ignore

                runtime.unassign()
                return
            except Exception as exc:
                log(f"Không gọi được google.colab.runtime.unassign(): {exc}", "Studio")
                return
        pod_id = os.environ.get("RUNPOD_POD_ID")
        if not pod_id:
            log("Không thấy RUNPOD_POD_ID (không chạy trên RunPod?), không tự tắt pod.", "Studio")
            return
        log(f"Tắt pod {pod_id} để ngừng tính tiền...", "Studio")
        api_key = os.environ.get("RUNPOD_API_KEY")
        if api_key:
            try:
                import requests

                query = 'mutation { podStop(input: {podId: "%s"}) { id desiredStatus } }' % pod_id
                res = requests.post("https://api.runpod.io/graphql", params={"api_key": api_key},
                                    json={"query": query}, timeout=30)
                if res.ok and "desiredStatus" in res.text:
                    log(f"Đã gửi lệnh tắt pod: {res.text[:200]}", "Studio")
                    return
                log(f"RunPod API chưa tắt được pod: {res.status_code} {res.text[:200]}", "Studio")
            except Exception as exc:
                log(f"RunPod API lỗi: {exc}", "Studio")
        if shutil.which("runpodctl"):
            subprocess.run(["runpodctl", "stop", "pod", pod_id])
        else:
            log("Không tắt được pod tự động: hãy bấm Stop trên RunPod.", "Studio")

    # ============================================================ chapter
    def process_chapter(self, number: int, path: str) -> None:
        try:
            screenplay = director_screenplay(self.project, number, self.cfg)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        work = self.project.chapter_dir(number)
        self._pull_checkpoint(number, work)
        state = self.project.load_chapter_state(number)
        with open(path, "r", encoding="utf-8") as handle:
            raw = handle.read()
        paragraphs = clean_paragraphs(raw)
        if not paragraphs:
            raise RuntimeError("Chương rỗng sau khi làm sạch.")
        title = chapter_title(paragraphs) or f"Chương {number}"
        log(f"===== CHƯƠNG {number}: {title} =====", "Studio")
        self.chapter_notes = self._chapter_style(number, "\n".join(paragraphs))
        log(f"Preset: {self.style['id']}" + (f" + chủ đề {self.style.get('themes')}" if self.style.get("themes") else ""), "Studio")

        for item in extract_standardization_table(raw):
            self.chars.upsert_from_analysis({"canonical_name": item["name"], "description_source": item["description"]}, number)

        tts_cfg = self.cfg.get("tts", {})

        # ---------------- 1. đạo diễn
        director = self.director()
        dcfg = self.cfg.get("director", {})
        external_required = bool(dcfg.get("external_required", False))
        full_scenes_path = os.path.join(work, "scenes.json")
        scenes_path = (
            os.path.join(work, f"scenes_pilot_{self.max_scenes}.json")
            if self.pilot_mode
            else full_scenes_path
        )

        script_path = self.project.find_director_script(number, path)
        used_external = False
        hint = f"Chạy python studio.py director-batch {self.project.slug} --ch {number}"
        if screenplay is not None and not script_path:
            raise RuntimeError(f"Thiếu kịch bản đạo diễn v3 cho chương {number}. {hint}")
        if script_path:
            validation = load_and_validate_director_script(
                script_path, paragraphs, chapter=number, chars=self.chars, locs=self.locs, props=self.props,
                screenplay=screenplay,
            )
            if screenplay is not None and not validation.ok:
                raise RuntimeError(f"Kịch bản đạo diễn v3 không hợp lệ ({script_path}). {hint}\n"
                                   + "\n".join(validation.errors))
            if validation.ok and validation.data is not None:
                used_external = True
                log(f"Dùng kịch bản đạo diễn ngoài: {script_path}", "Đạo diễn")
                for warn in validation.warnings:
                    log(warn, "Cảnh báo")
                directed_full, script_chunks = convert_director_script(
                    validation.data,
                    paragraphs,
                    chapter=number,
                    chars=self.chars,
                    locs=self.locs,
                    props=self.props,
                    tts_cfg=tts_cfg,
                    glossary=self.project.load_glossary(),
                    screenplay=screenplay,
                )
                chunks = script_chunks
                script_fp = file_fingerprint(script_path)
                direct_fp = fingerprint(
                    f"external_director_v{validation.data.get('schema_version', 1)}",
                    script_fp,
                    director.fingerprint("\n".join(paragraphs)),
                    [c["display"] for c in chunks],
                )
                if screenplay is not None:
                    direct_fp = fingerprint(direct_fp, screenplay, chunks)
                directed = directed_full[: self.max_scenes] if (self.pilot_mode and self.max_scenes) else directed_full
                if self.pilot_mode and self.max_scenes:
                    log(f"Chế độ pilot: dùng {len(directed)}/{len(directed_full)} cảnh đầu từ kịch bản ngoài.", "Đạo diễn")
                full_cached = read_json(full_scenes_path)
                cached = full_cached if (self.pilot_mode and full_cached and full_cached.get("fp") == direct_fp) else read_json(scenes_path)
                if "direct" in self.force or not cached or cached.get("fp") != direct_fp:
                    write_json(
                        scenes_path,
                        {
                            "fp": direct_fp,
                            "source": "external",
                            "script_path": script_path,
                            "script_fp": script_fp,
                            "scenes": directed,
                        },
                    )
                    state.pop("pilot_render_fp" if self.pilot_mode else "render_fp", None)
            else:
                log(f"Kịch bản đạo diễn ngoài không hợp lệ ({script_path}):", "Cảnh báo")
                for err in validation.errors:
                    log(f"  - {err}", "Cảnh báo")
                if external_required:
                    raise RuntimeError(
                        f"Kịch bản đạo diễn ngoài không hợp lệ ({script_path}) với director.external_required=true: "
                        + "; ".join(validation.errors[:5])
                    )
                log("Quay lại dùng đạo diễn Ollama.", "Cảnh báo")
        elif external_required:
            raise RuntimeError(
                f"Không tìm thấy kịch bản đạo diễn ngoài cho chương {number} "
                f"(director.external_required=true; dự kiến tại {self.project.director_script_path(number)})."
            )

        if not used_external:
            chunks = build_chunks(
                paragraphs,
                max_chars=int(tts_cfg.get("max_chars", 160)),
                merge_sentences=bool(tts_cfg.get("merge_sentences", True)),
                pauses=tts_cfg.get("pauses_ms"),
                glossary=self.project.load_glossary(),
            )
            direct_fp = fingerprint(director.fingerprint("\n".join(paragraphs)), [c["display"] for c in chunks])
            full_cached = read_json(full_scenes_path)
            cached = full_cached if (self.pilot_mode and full_cached and full_cached.get("fp") == direct_fp) else read_json(scenes_path)
            if "direct" in self.force or not cached or cached.get("fp") != direct_fp:
                self.require("ollama")
                self.free_gpu(keep="ollama")
                log("Quét Story Bible (nhân vật, địa điểm, đạo cụ)...", "Đạo diễn")
                director.discover_bible(paragraphs, number)
                director.attribute_audio_chunks(chunks, number)
                scenes = SceneDirector.group_scenes(
                    chunks, int(dcfg.get("scene_target_chars", 230)), int(dcfg.get("scene_max_chars", 360))
                )
                if self.pilot_mode and self.max_scenes:
                    total_scenes = len(scenes)
                    scenes = scenes[: self.max_scenes]
                    log(f"Chế độ pilot: chỉ đạo diễn {len(scenes)}/{total_scenes} cảnh đầu bằng {self.ollama.model}...", "Đạo diễn")
                else:
                    log(f"Phân {len(scenes)} cảnh, đạo diễn bằng {self.ollama.model}...", "Đạo diễn")
                directed = director.direct(scenes, number)
                write_json(scenes_path, {"fp": direct_fp, "scenes": directed})
                self.ollama.unload_all()
                state.pop("pilot_render_fp" if self.pilot_mode else "render_fp", None)
            else:
                directed = cached["scenes"]
                if self.pilot_mode and self.max_scenes:
                    directed = directed[: self.max_scenes]
                self._restore_chunk_attribution(chunks, directed)
                log(f"Dùng phân cảnh đã có ({len(directed)} cảnh).", "Đạo diễn")
        self.project.save_chapter_state(number, state)
        if self.until == "direct":
            return

        # ---------------- 2. giọng đọc
        scene_count = len(directed)
        if self.pilot_mode:
            pilot_chunk_ids = {cid for s in directed for cid in s["chunk_ids"]}
            audio_chunks = [c for c in chunks if c["id"] in pilot_chunk_ids]
            audio_wav = os.path.join(work, "audio", f"chapter_pilot_{scene_count}.wav")
            timeline_path = os.path.join(work, "audio", f"timeline_pilot_{scene_count}.json")
            ass_target = os.path.join(work, "render_pilot", f"subs_pilot_{scene_count}.ass")
        else:
            audio_chunks = chunks
            audio_wav = os.path.join(work, "audio", "chapter.wav")
            timeline_path = os.path.join(work, "audio", "timeline.json")
            ass_target = os.path.join(work, "render", "subs.ass")

        voice = self.voice()
        if "audio" in self.force and os.path.exists(timeline_path):
            os.remove(timeline_path)

        voice_resolver = None
        if audio_chunks and getattr(self.tts, "backend", "omnivoice") == "vieneu":
            presets = self.tts.list_voices()
            caster = VoiceCaster(
                presets,
                mode=voice.get("mode", "single"),
                overrides=voice.get("overrides"),
                accent_pool=str(self.cfg.get("tts", {}).get("accent_pool", "north_first")),
                narrator_voice=voice.get("narrator"),
                existing_only=screenplay is not None,
            )
            if caster.mode == "per_character" and screenplay is None:
                before_voices = {cid: self.chars.get_voice(cid) for cid in self.chars.characters}
                caster.cast_for_chunks(audio_chunks, self.chars)
                after_voices = {cid: self.chars.get_voice(cid) for cid in self.chars.characters}
                self.chars.save()
                if after_voices != before_voices:
                    self._push_state("khóa giọng nhân vật")
            voice_resolver = caster

        ignore_terms = collect_ignore_terms(
            glossary=self.project.load_glossary(),
            characters=self.chars,
            locations=self.locs,
            props=self.props,
            names_file=os.path.join(self.project.bible_dir, "names.txt"),
        )
        if hasattr(self.asr, "set_ignore_terms"):
            self.asr.set_ignore_terms(ignore_terms)

        self.free_gpu(keep="tts")
        self.audio.force = "audio" in self.force
        silent_shots = {}
        if screenplay is not None:
            position = 0
            for scene in directed:
                for shot in scene["shots"]:
                    if not shot["chunk_ids"]:
                        ms = round(shot["duration_sec"] * 1000)
                        silent_shots.setdefault(position, []).append((shot["index"], ms))
                    position += len(shot["chunk_ids"])
        timeline = self.audio.build(
            audio_chunks,
            voice["ref_audio"],
            voice["ref_text"],
            voice["fp"],
            audio_wav,
            timeline_path,
            voice_resolver=voice_resolver,
            ignore_terms=ignore_terms,
            registry=self.chars,
            silent_shots=silent_shots,
        )
        self.tts.unload()
        self.asr.unload()
        ass_path = None
        subtitle_cfg = self.cfg.get("video", {}).get("subtitle", {})
        if subtitle_cfg.get("enabled", True):
            ass_path = SubtitleGenerator(subtitle_cfg, tuple(self.cfg.get("video", {}).get("resolution", [1920, 1080]))).generate(
                timeline, ass_target
            )

        # Căn từng shot theo timeline audio thực tế và tách shot > 5s thành nhiều keyframe mới.
        aligned_shots = director.align_shots_to_timeline(directed, timeline, number)
        compiled = director.compile(aligned_shots, number, lambda idx: self.project.scene_override(number, idx))
        durations = self._scene_durations(compiled, timeline)
        log(f"Biên tập chi tiết: {scene_count} cảnh -> {len(compiled)} shot (trung bình {timeline['total_duration_sec'] / max(1, len(compiled)):.1f}s/shot).", "Đạo diễn")
        self._push_checkpoint(number, work, "audio")
        if self.until == "audio":
            return

        # ---------------- 3. ảnh + casting + làm mới ảnh tham chiếu + QA
        self.require("comfy")
        self.free_gpu(keep="comfy")
        self._casting(compiled, number)
        compiled = director.compile(aligned_shots, number, lambda idx: self.project.scene_override(number, idx))
        director.refresh_references(compiled, number)
        prompts_name = f"prompts_pilot_{scene_count}.json" if self.pilot_mode else "prompts.json"
        write_json(os.path.join(work, prompts_name), [
            {
                k: s.get(k)
                for k in (
                    "index", "scene_index", "shot_in_scene", "start_ms", "end_ms", "duration",
                    "text", "positive", "negative", "motion_prompt", "speech_prompt",
                    "reference_images", "reference_roles", "speaker_id", "seed",
                )
            }
            for s in compiled
        ])
        self._render_images(compiled, number, work, state, director=director)
        if self.until == "images":
            self._outputs(number, title, compiled, durations, timeline, state, work, suffix="_pilot" if self.pilot_mode else "")
            return

        # ---------------- 4. chuyển động
        clips: Dict[int, str] = {}
        if self.cfg.get("motion", {}).get("enabled", True):
            clips = self._render_motion(compiled, durations, number, work, state,
                                        timeline=timeline, chunks=audio_chunks, audio_wav=audio_wav)
        if self.until == "motion":
            self._outputs(number, title, compiled, durations, timeline, state, work, clips, suffix="_pilot" if self.pilot_mode else "")
            return

        # ---------------- 5. dựng phim
        self.free_gpu(keep="none")
        out = self.project.chapter_pilot_video_path(number) if self.pilot_mode else self.project.chapter_video_path(number)
        fp_key = "pilot_render_fp" if self.pilot_mode else "render_fp"
        uploaded_key = "pilot_uploaded" if self.pilot_mode else "chapter_uploaded"
        render_dir = os.path.join(work, "render_pilot") if self.pilot_mode else os.path.join(work, "render")
        bgm = self._pick_bgm(number)
        render_fp = fingerprint(
            timeline.get("audio_fp"),
            [state.get("images", {}).get(str(s["index"]), {}).get("fp") for s in compiled],
            {str(k): state.get("motion", {}).get(str(k)) for k in clips},
            durations,
            self.cfg.get("video", {}),
            file_fingerprint(ass_path),
            self.series.get("watermark"),
            file_fingerprint(bgm),
            self.max_scenes,
        )
        if "render" not in self.force and state.get(fp_key) == render_fp and os.path.exists(out):
            log(f"Video chương đã mới nhất: {out}", "Render")
        else:
            renderer = self.renderer()
            visual = []
            for scene in compiled:
                visual.append(
                    {
                        "image": self._shot_image_path(work, scene),
                        "clip": clips.get(scene["index"]),
                        "duration": durations[scene["index"]],
                        "kb_mode": renderer.pick_kb_mode(scene["seed"], scene["meta"].get("shot_type", "")),
                    }
                )
            log(f"Dựng video {format_duration(timeline['total_duration_sec'])} ({len(visual)} shot)...", "Render")
            renderer.render_chapter(
                visual, audio_wav, ass_path, out, render_dir,
                timeline["total_duration_sec"], self.series.get("watermark", ""), bgm,
            )
            state[fp_key] = render_fp
            state.pop(uploaded_key, None)
            self.project.save_chapter_state(number, state)
            log(f"XONG: {out}", "Render")
        self._outputs(number, title, compiled, durations, timeline, state, work, clips, suffix="_pilot" if self.pilot_mode else "")
        if self.pilot_mode:
            # Chế độ pilot luôn upload bản chạy thử nếu upload.enabled=true, và KHÔNG đánh dấu .done.
            if self.cfg.get("upload", {}).get("enabled", True):
                marker = f"{out}.uploaded"
                if os.path.exists(marker):
                    os.remove(marker)
                if self.drive.upload(out, f"{self.drive_folder}/chapters"):
                    state[uploaded_key] = True
                    self.project.save_chapter_state(number, state)
        elif self.cfg.get("upload", {}).get("upload_chapters", False) and not state.get(uploaded_key):
            if self.drive.upload(out, f"{self.drive_folder}/chapters"):
                state[uploaded_key] = True
                self.project.save_chapter_state(number, state)
        if not self.pilot_mode and self.until in (None, "render"):
            upload_needed = bool(self.cfg.get("upload", {}).get("upload_chapters", False)) and self.drive.available()
            if (not upload_needed) or state.get(uploaded_key):
                self._delete_checkpoint(number)

    @staticmethod
    def _shot_stem(shot: Dict[str, Any]) -> str:
        sc_idx = int(shot.get("scene_index", shot["index"]))
        sh_in = int(shot.get("shot_in_scene", 1))
        return f"scene_{sc_idx:04d}_shot_{sh_in:02d}"

    @classmethod
    def _shot_image_path(cls, work: str, shot: Dict[str, Any]) -> str:
        return os.path.join(work, "images", f"{cls._shot_stem(shot)}.png")

    @classmethod
    def _shot_clip_path(cls, work: str, shot: Dict[str, Any]) -> str:
        return os.path.join(work, "motion", f"{cls._shot_stem(shot)}.mp4")

    def _restore_chunk_attribution(self, chunks: List[Dict[str, Any]], directed: List[Dict[str, Any]]) -> None:
        """Khôi phục speaker_id/kind từ scenes.json (gồm cả shots) đã cache vào chunks để giữ cache audio nhất quán."""
        by_id: Dict[Any, Dict[str, Any]] = {}
        scene_speaker_by_chunk: Dict[Any, Optional[str]] = {}
        for scene in directed:
            items = scene.get("shots") if isinstance(scene.get("shots"), list) and scene.get("shots") else [scene]
            for item in items:
                item_spk = (item.get("meta") or {}).get("speaker_id")
                for cid in item.get("chunk_ids") or []:
                    if item_spk:
                        scene_speaker_by_chunk[cid] = item_spk
                for cached_chunk in item.get("audio_chunks") or []:
                    if isinstance(cached_chunk, dict) and "id" in cached_chunk:
                        by_id[cached_chunk["id"]] = cached_chunk
            for cached_chunk in scene.get("audio_chunks") or []:
                if isinstance(cached_chunk, dict) and "id" in cached_chunk and cached_chunk["id"] not in by_id:
                    by_id[cached_chunk["id"]] = cached_chunk
        for chunk in chunks:
            saved = by_id.get(chunk["id"])
            if saved:
                for key in ("kind", "speaker_id", "speaker_gender", "age_group"):
                    if key in saved:
                        chunk[key] = saved[key]
            else:
                chunk.setdefault("kind", "dialogue" if chunk.get("dialogue") else "narration")
                if chunk["kind"] in {"dialogue", "inner_thought"} and not chunk.get("speaker_id"):
                    spk = self.chars.resolve_character(chunk.get("speaker_name")) if chunk.get("speaker_name") else None
                    chunk["speaker_id"] = spk or scene_speaker_by_chunk.get(chunk["id"])
                else:
                    chunk.setdefault("speaker_id", None)
                spk = chunk.get("speaker_id")
                chunk["speaker_gender"] = self.chars.get_gender(spk) if spk else "unknown"
                chunk["age_group"] = self.chars.get_age_group(spk) if spk else "unknown"

    @staticmethod
    def _scene_windows(compiled: List[Dict[str, Any]], timeline: Dict[str, Any]) -> Dict[int, tuple]:
        """Mốc (bắt đầu, kết thúc) ms của từng shot/cảnh trên trục thời gian audio chương."""
        if compiled and all("start_ms" in s and "end_ms" in s for s in compiled):
            return {s["index"]: (float(s["start_ms"]), float(s["end_ms"])) for s in compiled}
        durations = Studio._scene_durations(compiled, timeline)
        windows: Dict[int, tuple] = {}
        cursor = 0.0
        for scene in compiled:
            length = durations[scene["index"]] * 1000.0
            windows[scene["index"]] = (cursor, cursor + length)
            cursor += length
        return windows

    @staticmethod
    def _scene_durations(compiled: List[Dict[str, Any]], timeline: Dict[str, Any]) -> Dict[int, float]:
        if compiled and all("start_ms" in s and "end_ms" in s for s in compiled):
            return {
                s["index"]: max(0.6, (float(s["end_ms"]) - float(s["start_ms"])) / 1000.0)
                for s in compiled
            }
        starts = {c["id"]: c["start_ms"] for c in timeline["chunks"]}
        total_ms = timeline["total_duration_ms"]
        scene_starts = []
        for scene in compiled:
            ids = [i for i in scene["chunk_ids"] if i in starts]
            scene_starts.append(starts[ids[0]] if ids else None)
        # Cảnh thiếu chunk (hiếm) mượn mốc của cảnh trước.
        for i, value in enumerate(scene_starts):
            if value is None:
                scene_starts[i] = scene_starts[i - 1] if i else 0
        scene_starts[0] = 0
        durations: Dict[int, float] = {}
        for i, scene in enumerate(compiled):
            end = scene_starts[i + 1] if i + 1 < len(compiled) else total_ms
            durations[scene["index"]] = max(0.6, (end - scene_starts[i]) / 1000.0)
        return durations

    # ============================================================ casting
    def _casting_prompts(self, cid: str, number: int, strict_retry: bool = False) -> tuple:
        gender = self.chars.get_gender(cid)
        identity = self.chars.get_character_prompt(cid, number)
        if gender == "male":
            lead = (
                "male character reference portrait, single masculine man, front view, head and shoulders, "
                "looking at camera, calm confident expression, plain soft studio background, even lighting"
            )
            if strict_retry:
                lead += ", unmistakably male face, angular masculine jaw, broad shoulders, flat chest, no femininity"
        elif gender == "female":
            lead = (
                "female character reference portrait, single woman, front view, head and shoulders, "
                "looking at camera, gentle neutral expression, plain soft studio background, even lighting"
            )
        else:
            lead = (
                "character reference portrait, single person, front view, head and shoulders, "
                "looking at camera, neutral expression, plain soft studio background, even lighting"
            )
        positive = ", ".join(p for p in (
            lead,
            identity,
            self.series.get("era_en") or self.style.get("world_en", ""),
            self.art.get("positive", ""),
        ) if p)
        gender_neg = self.chars.get_gender_negative([cid])
        negative = ", ".join(p for p in (
            self.art.get("negative", ""),
            self.style.get("negative", ""),
            self.style.get("anatomy_negative", ""),
            "duplicate person, twins, clone, same face twice",
            gender_neg,
            (self.style.get("population_negative") or {}).get("single", ""),
            "profile view, back view, hands covering face",
        ) if p)
        return positive, negative

    def _casting(self, compiled: List[Dict[str, Any]], number: int) -> None:
        ccfg = self.cfg.get("casting", {})
        if not ccfg.get("enabled", True):
            return
        counts: Dict[str, int] = {}
        speakers: Set[str] = set()
        for scene in compiled:
            vis = list(scene["meta"].get("visible_character_ids") or [])
            spk = scene.get("speaker_id") or scene["meta"].get("speaker_id")
            if spk:
                speakers.add(spk)
                if spk not in vis:
                    vis.append(spk)
            for cid in vis:
                counts[cid] = counts.get(cid, 0) + 1
        ordered = sorted(counts, key=lambda c: (-counts[c], c not in speakers))
        min_scenes = int(ccfg.get("min_scenes", 2))
        targets = [
            c for c in self.chars.casting_candidates(ordered, int(ccfg.get("min_mentions", 2)))
            if counts.get(c, 0) >= min_scenes
            or self.chars.get_role(c) in ("main", "support")
            or c in speakers
        ][: int(ccfg.get("max_per_chapter", 6))]
        if not targets:
            return
        log(f"Casting ảnh mẫu cho {len(targets)} nhân vật: {', '.join(targets)}", "Casting")
        images = self.images()
        cast_w = int(ccfg.get("width") or self.cfg.get("image", {}).get("casting_width", 1664))
        cast_h = int(ccfg.get("height") or self.cfg.get("image", {}).get("casting_height", 928))
        n_candidates = max(1, int(ccfg.get("candidates", 3)))
        candidates: Dict[str, List[str]] = {}
        for cid in targets:
            positive, negative = self._casting_prompts(cid, number)
            folder = os.path.join(self.project.refs_dir, cid)
            paths = []
            for k in range(n_candidates):
                out = os.path.join(folder, f"candidate_{k + 1}.png")
                seed = self.chars.get_seed(cid) + k * 101
                try:
                    if isinstance(images, ImageGenerator):
                        images.generate(positive, negative, seed, out, width=cast_w, height=cast_h)
                    else:
                        images.generate(positive, negative, seed, out)
                    paths.append(out)
                except Exception as exc:
                    log(f"Casting {cid} ứng viên {k + 1} lỗi: {exc}", "Casting")
            if paths:
                candidates[cid] = paths

        qa = ImageQA(self.ollama, self.cfg.get("qa", {}), self.style, self.series)
        use_qa = qa.available()

        def evaluate_candidates(cid: str, paths: List[str]) -> tuple:
            expected_gender = self.chars.get_gender(cid)
            valid_scored = []
            rejected_scored = []
            fake_scene = {
                "meta": {
                    "population_mode": "single",
                    "subject_en": "portrait of " + self.chars.get_character_prompt(cid, number),
                }
            }
            for p in paths:
                gender_ok = True
                if expected_gender in ("male", "female"):
                    gcheck = qa.check_gender(p, expected_gender)
                    if not gcheck.get("ok", True):
                        gender_ok = False
                        log(
                            f"Casting {cid}: loại ảnh {os.path.basename(p)} vì sai giới tính "
                            f"(cần {expected_gender}, VLM thấy {gcheck.get('detected_gender')}).",
                            "Casting",
                        )
                score = 10.0
                if len(paths) > 1 or not gender_ok:
                    review = qa.review(p, fake_scene)
                    score = float(review.get("score", 0)) - (5.0 if not review.get("ok", True) else 0.0)
                if gender_ok:
                    valid_scored.append((score, p))
                else:
                    rejected_scored.append((score, p))
            return valid_scored, rejected_scored

        if use_qa:
            self._free_gpu_for_vlm()
        chosen: Dict[str, str] = {}
        retry_ids: List[str] = []
        fallback_best: Dict[str, str] = {}
        for cid, paths in candidates.items():
            if not use_qa:
                chosen[cid] = paths[0]
                continue
            valid, rejected = evaluate_candidates(cid, paths)
            if valid:
                chosen[cid] = max(valid, key=lambda x: x[0])[1]
            else:
                retry_ids.append(cid)
                fallback_best[cid] = max(rejected, key=lambda x: x[0])[1] if rejected else paths[0]

        # Nếu toàn bộ ứng viên bị loại vì sai giới tính -> vẽ lại 1 lượt với prompt nam tính/nữ tính tăng cường.
        if retry_ids and use_qa:
            self.ollama.unload_all()
            self.free_gpu(keep="comfy")
            retry_candidates: Dict[str, List[str]] = {}
            for cid in retry_ids:
                log(f"Casting {cid}: vẽ lại ứng viên vì các ứng viên trước sai giới tính.", "Casting")
                positive, negative = self._casting_prompts(cid, number, strict_retry=True)
                folder = os.path.join(self.project.refs_dir, cid)
                paths = []
                for k in range(n_candidates):
                    out = os.path.join(folder, f"candidate_retry_{k + 1}.png")
                    seed = self.chars.get_seed(cid) + 5003 + k * 211
                    try:
                        if isinstance(images, ImageGenerator):
                            images.generate(positive, negative, seed, out, width=cast_w, height=cast_h)
                        else:
                            images.generate(positive, negative, seed, out)
                        paths.append(out)
                    except Exception as exc:
                        log(f"Casting retry {cid} ứng viên {k + 1} lỗi: {exc}", "Casting")
                if paths:
                    retry_candidates[cid] = paths
            if retry_candidates:
                self._free_gpu_for_vlm()
                for cid, paths in retry_candidates.items():
                    valid, rejected = evaluate_candidates(cid, paths)
                    if valid:
                        chosen[cid] = max(valid, key=lambda x: x[0])[1]
                    else:
                        log(f"Casting {cid}: vẫn chưa đạt kiểm tra giới tính sau retry, tạm dùng ứng viên điểm cao nhất.", "Cảnh báo")
                        chosen[cid] = max(rejected, key=lambda x: x[0])[1] if rejected else fallback_best[cid]
            for cid in retry_ids:
                chosen.setdefault(cid, fallback_best[cid])

        for cid, best in chosen.items():
            ref = os.path.join(self.project.refs_dir, cid, "ref.png")
            shutil.copyfile(best, ref)
            self.chars.set_reference_image(cid, os.path.relpath(ref, self.project.root).replace(os.sep, "/"))
            log(f"Ảnh mẫu {cid}: {ref}", "Casting")
        self.chars.save()
        if chosen:
            self._push_state("casting ảnh mẫu")
        if use_qa:
            self.ollama.unload_all()

    # ============================================================== images
    def _render_images(
        self,
        compiled: List[Dict[str, Any]],
        number: int,
        work: str,
        state: Dict[str, Any],
        director: Optional[SceneDirector] = None,
    ) -> None:
        images = self.images()
        qa_cfg = self.cfg.get("qa", {})
        records: Dict[str, Any] = state.setdefault("images", {})
        redo = self.redo_scenes.get(number, set())
        settings = images.settings_fingerprint()

        # Luôn tính/làm mới ảnh tham chiếu ngay lúc vẽ ảnh (sau casting) để mọi nhân vật đã cast luôn có ref!
        ref_director = director if director is not None else self.director()
        ref_director.refresh_references(compiled, number)

        def image_path(scene: Dict[str, Any]) -> str:
            return self._shot_image_path(work, scene)

        def scene_fp(scene: Dict[str, Any]) -> str:
            return fingerprint(
                scene["positive"],
                scene["negative"],
                scene["seed"],
                [(r, file_fingerprint(r)) for r in scene["reference_images"]],
                scene.get("reference_roles") or [],
                settings,
            )

        def draw(scene: Dict[str, Any], attempt: int, repair: Optional[Dict[str, Any]] = None) -> None:
            seed = scene["seed"] + attempt * 1009
            positive = scene["positive"]
            negative = scene["negative"]
            if repair:
                add_pos = str(repair.get("add_positive_en") or "").strip()
                add_neg = str(repair.get("add_negative_en") or "").strip()
                if add_pos:
                    positive = f"{positive}, {add_pos}"
                if add_neg:
                    negative = f"{negative}, {add_neg}"
            if isinstance(images, ImageGenerator):
                images.generate(
                    positive, negative, seed, image_path(scene),
                    refs=scene["reference_images"],
                    ref_roles=scene.get("reference_roles"),
                )
            else:
                images.generate(positive, negative, seed, image_path(scene), scene["reference_images"])

        todo = []
        fps: Dict[str, str] = {}
        for scene in compiled:
            key = str(scene["index"])
            rec = records.get(key)
            fp = fps[key] = scene_fp(scene)
            is_redo = scene["index"] in redo or scene.get("scene_index") in redo
            if "images" in self.force or is_redo or not rec or rec.get("fp") != fp or not os.path.exists(image_path(scene)):
                todo.append(scene)
                records.pop(key, None)   # chỉ ghi lại sau khi vẽ xong (dừng giữa chừng không bị coi là đã vẽ)

        # Gom cảnh theo model: Qwen-Image (không ảnh mẫu, đang nóng sau casting) trước, Qwen-Image-Edit sau.
        # Xen kẽ hai model 20 GB buộc ComfyUI nạp lại từ ổ mỗi lần đổi (đo: vài phút/lần trên volume mạng).
        def model_order(scene: Dict[str, Any]) -> tuple:
            return (bool(images.edit_enabled and scene["reference_images"]), scene["index"])

        todo.sort(key=model_order)
        if todo:
            log(f"Vẽ {len(todo)}/{len(compiled)} ảnh ({images.active_workflow})...", "Ảnh")
        cp_every = max(1, int(getattr(self.drive, "checkpoint_every", 5)))
        for n, scene in enumerate(todo, start=1):
            try:
                draw(scene, 0)
            except Exception as exc:
                self.project.save_chapter_state(number, state)
                raise RuntimeError(f"Vẽ cảnh {scene['index']} thất bại: {exc}")
            records[str(scene["index"])] = {"fp": fps[str(scene["index"])], "attempt": 0, "qa": None}
            self.project.save_chapter_state(number, state)   # lưu từng ảnh: dừng giữa chừng không mất ảnh đã vẽ
            if n % 5 == 0:
                log(f"  {n}/{len(todo)} ảnh", "Ảnh")
            if n % cp_every == 0:
                self._push_checkpoint(number, work, f"{n}/{len(todo)} ảnh")
        self.project.save_chapter_state(number, state)
        if todo:
            self._push_checkpoint(number, work, f"xong {len(todo)} ảnh")

        qa = ImageQA(self.ollama, qa_cfg, self.style, self.series)
        if not qa.enabled:
            return
        if not qa.available():
            log(f"Bỏ qua QA ảnh: chưa có model thị giác {self.ollama.vision_model} trong Ollama.", "QA")
            return
        max_rounds = int(qa_cfg.get("max_rounds", 1))
        for round_no in range(max_rounds + 1):
            pending = []
            skipped_no_char = 0
            for s in compiled:
                rec = records.get(str(s["index"]))
                if not rec or rec.get("qa") is not None:
                    continue
                if not qa.should_review(s):
                    rec["qa"] = {"ok": True, "skipped": True, "reason": "no_visible_characters"}
                    skipped_no_char += 1
                    continue
                pending.append(s)
            if skipped_no_char:
                self.project.save_chapter_state(number, state)
                log(f"QA bỏ qua {skipped_no_char} shot không có nhân vật (qa.characters_only: true).", "QA")
            if not pending:
                break
            self._free_gpu_for_vlm()
            log(f"QA ảnh vòng {round_no + 1}: kiểm {len(pending)} ảnh...", "QA")
            failed = []
            for scene in pending:
                rec = records[str(scene["index"])]
                review = qa.review(image_path(scene), scene)
                rec["qa"] = review
                if not review.get("ok", True):
                    failed.append(scene)
            self.project.save_chapter_state(number, state)
            retry = sorted((s for s in failed if records[str(s["index"])]["attempt"] < max_rounds), key=model_order)
            if not retry or round_no == max_rounds:
                break
            self.ollama.unload_all()
            if not self._keep_comfy_for_vlm():
                self.free_gpu(keep="comfy")
            log(f"Vẽ lại {len(retry)} ảnh chưa đạt: {[s['index'] for s in retry]}", "QA")
            for scene in retry:
                rec = records[str(scene["index"])]
                repair = (rec.get("qa") or {}).get("repair_directives")
                rec["attempt"] += 1
                try:
                    draw(scene, rec["attempt"], repair=repair)
                    rec["qa"] = None
                except Exception as exc:
                    log(f"Vẽ lại cảnh {scene['index']} lỗi: {exc}", "QA")
            self.project.save_chapter_state(number, state)
            self._push_checkpoint(number, work, f"QA vòng {round_no + 1}")
        self.ollama.unload_all()

    # ============================================================== motion
    def _choose_motion(self, compiled: List[Dict[str, Any]], durations: Dict[int, float]) -> List[int]:
        mcfg = self.cfg.get("motion", {})
        ratio = float(mcfg.get("ratio", 0.25))
        forced_on = {s["index"] for s in compiled if s.get("motion_override") is True}
        forced_off = {s["index"] for s in compiled if s.get("motion_override") is False}
        quota = max(0, int(round(len(compiled) * ratio)))
        ranked = sorted(
            (s for s in compiled if s["index"] not in forced_off and s["index"] not in forced_on),
            key=lambda s: (-(3 if s["index"] == 1 else s["meta"].get("motion_priority", 1)), durations[s["index"]]),
        )
        chosen = list(forced_on)
        for scene in ranked:
            if len(chosen) >= quota:
                break
            if scene["meta"].get("motion_priority", 1) >= int(mcfg.get("min_priority", 1)) or scene["index"] == 1:
                chosen.append(scene["index"])
        return sorted(set(chosen))

    @staticmethod
    def _speech_track(audio_wav: str, window: tuple, speech: List[tuple], out: str, pad_ms: int = 80) -> str:
        """Cắt audio của cảnh, chỉ giữ các đoạn thoại (dẫn truyện -> im lặng để miệng không mấp máy)."""
        import soundfile as sf

        samples, sr = sf.read(audio_wav, dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        start = int(window[0] * sr / 1000)
        end = max(start + 1, int(window[1] * sr / 1000))
        clip = samples[start:end].copy()
        mask = np.zeros(clip.shape[0], dtype=bool)
        for s_ms, e_ms in speech:
            a = max(0, int((s_ms - window[0] - pad_ms) * sr / 1000))
            b = min(clip.shape[0], int((e_ms - window[0] + pad_ms) * sr / 1000))
            if b > a:
                mask[a:b] = True
        clip[~mask] = 0.0
        os.makedirs(os.path.dirname(out), exist_ok=True)
        sf.write(out, clip, sr)
        return out

    @staticmethod
    def _is_still_establishing_shot(shot: Dict[str, Any]) -> bool:
        """Cảnh dẫn truyện không nhân vật (population_mode=none, wide/establishing) -> dùng Ken Burns thay Wan."""
        meta = shot.get("meta") or {}
        role = str(meta.get("shot_role") or shot.get("shot_role") or "narration").strip().lower()
        if role != "narration":
            return False
        if meta.get("speaker_id") or shot.get("speaker_id"):
            return False
        pop = str(meta.get("population_mode") or "none").strip().lower()
        vis = meta.get("visible_character_ids") or []
        if pop != "none" or vis:
            return False
        shot_type = str(meta.get("shot_type") or "").strip().lower()
        visual_type = str(meta.get("visual_type") or "").strip().lower()
        return shot_type in ("wide_shot", "establishing_wide", "establishing", "empty") or visual_type == "environment"

    def _render_motion(self, compiled, durations, number: int, work: str, state: Dict[str, Any],
                       timeline: Optional[Dict[str, Any]] = None, chunks: Optional[List[Dict[str, Any]]] = None,
                       audio_wav: Optional[str] = None) -> Dict[int, str]:
        motion = self.motion()
        mcfg = self.cfg.get("motion", {})
        records: Dict[str, Any] = state.setdefault("motion", {})
        clips: Dict[int, str] = {}
        by_index = {s["index"]: s for s in compiled}
        redo = self.redo_scenes.get(number, set())
        if not motion.ready:
            return clips
        if str(mcfg.get("coverage", "all")) == "all":
            chosen = [s["index"] for s in compiled if s.get("motion_override") is not False]
        else:
            chosen = self._choose_motion(compiled, durations)
        if bool(mcfg.get("still_establishing", False)):
            skipped = [
                idx for idx in chosen
                if by_index[idx].get("motion_override") is not True
                and self._is_still_establishing_shot(by_index[idx])
            ]
            if skipped:
                log(
                    f"Dùng Ken Burns cho {len(skipped)} shot thiết lập không nhân vật (motion.still_establishing: true): "
                    f"{skipped[:10]}{'...' if len(skipped) > 10 else ''}",
                    "Motion",
                )
                skip_set = set(skipped)
                chosen = [idx for idx in chosen if idx not in skip_set]

        # Thoại: cảnh có người nói đang ở một mình trong khung -> S2V nhép miệng (track riêng từng speaker).
        lipsync = bool(mcfg.get("lipsync", True)) and motion.s2v_ready and timeline and chunks and audio_wav
        windows = self._scene_windows(compiled, timeline) if timeline else {}
        dialogue_ids = {c["id"] for c in (chunks or []) if c.get("dialogue")}
        timeline_chunks = (timeline or {}).get("chunks", [])
        times = {c["id"]: (c["start_ms"], c["end_ms"]) for c in timeline_chunks}
        has_speaker_tracks = any(c.get("speaker_id") for c in timeline_chunks)

        # Cài đặt continuity (endpoint FLF2V & reanchor từng clip)
        ccfg = dict(mcfg.get("continuity") or {})
        cont_enabled = bool(ccfg.get("enabled", False)) or bool(self.opt.get("continuation", False))
        flf_enabled = bool(ccfg.get("first_last_frame", False)) or bool(self.opt.get("continuation", False))
        default_reanchor = bool(ccfg.get("reanchor_each_clip", True)) or bool(self.opt.get("reanchor", False))
        flf_node = str(ccfg.get("first_last_node") or "WanFirstLastFrameToVideo")

        prev_index_map: Dict[int, Optional[int]] = {}
        prev_idx: Optional[int] = None
        for sc in compiled:
            prev_index_map[sc["index"]] = prev_idx
            prev_idx = sc["index"]

        self.free_gpu(keep="comfy")
        todo = []
        for index in chosen:
            scene = by_index[index]
            seconds = durations[index]
            sc_idx = int(scene.get("scene_index", index))
            sc_ov = self.project.scene_override(number, sc_idx)
            sh_ov = self.project.shot_override(number, index)
            override = {**sc_ov, **sh_ov}
            speech: List[tuple] = []
            use_speaker_track = False
            if (
                lipsync
                and scene.get("speaker_id")
                and scene["meta"].get("population_mode") == "single"
                and scene["meta"].get("lipsync") is not False
            ):
                if has_speaker_tracks:
                    speech = speaker_intervals(
                        timeline,
                        speaker_id=scene["speaker_id"],
                        window_ms=windows.get(index),
                        kinds=("dialogue",),
                    )
                    use_speaker_track = bool(speech)
                if not speech and not has_speaker_tracks:
                    speech = [times[i] for i in scene["chunk_ids"] if i in dialogue_ids and i in times]
            mode = "s2v" if speech else "i2v"
            clip = self._shot_clip_path(work, scene)
            img = state.get("images", {}).get(str(index), {})

            shot_reanchor = bool(override["reanchor"]) if "reanchor" in override else default_reanchor
            scene_cont = bool(sc_ov.get("continuation")) and int(scene.get("shot_in_scene", 1)) == 1
            is_continuation = bool(sh_ov.get("continuation") or scene_cont or scene["meta"].get("continuation"))
            p_idx = prev_index_map.get(index)
            prev_image = self._shot_image_path(work, by_index[p_idx]) if p_idx is not None else ""
            cur_image = self._shot_image_path(work, scene)
            use_continuation = bool(
                mode == "i2v"
                and cont_enabled
                and flf_enabled
                and is_continuation
                and prev_image
                and os.path.exists(prev_image)
                and os.path.exists(cur_image)
            )
            prev_fp = state.get("images", {}).get(str(p_idx), {}).get("fp") if use_continuation and p_idx is not None else None
            continuity_fp = {
                "enabled": cont_enabled,
                "first_last_frame": flf_enabled,
                "reanchor": shot_reanchor,
                "first_last_node": flf_node,
                "continuation": use_continuation,
                "prev_fp": prev_fp,
            }

            if mode == "s2v":
                fp = fingerprint(img.get("fp"), img.get("attempt"), mode, scene.get("speech_prompt"), speech,
                                 windows.get(index), timeline.get("audio_fp"), motion.s2v_fingerprint(),
                                 use_speaker_track)
            else:
                fp = fingerprint(img.get("fp"), img.get("attempt"), mode, scene.get("motion_beats") or scene["motion_prompt"],
                                 motion.clips_needed(seconds), motion.settings_fingerprint(), continuity_fp)
            is_redo = index in redo or sc_idx in redo
            if "motion" in self.force or is_redo or records.get(str(index)) != fp or not os.path.exists(clip):
                todo.append({
                    "scene": scene,
                    "clip": clip,
                    "fp": fp,
                    "mode": mode,
                    "speech": speech,
                    "use_speaker_track": use_speaker_track,
                    "seconds": seconds,
                    "reanchor": shot_reanchor,
                    "use_continuation": use_continuation,
                    "start_frame": prev_image if use_continuation else cur_image,
                })
            else:
                clips[index] = clip
        # Gom theo model: I2V trước, S2V sau (mỗi lần đổi model 14B phải nạp lại hàng chục GB).
        todo.sort(key=lambda t: (t["mode"] != "i2v", t["scene"]["index"]))
        if todo:
            n_s2v = sum(1 for t in todo if t["mode"] == "s2v")
            n_clips = sum(motion.clips_needed(t["seconds"]) for t in todo if t["mode"] == "i2v")
            log(f"Chuyển động {len(todo)} shot ({motion.model}: {len(todo) - n_s2v} shot / {n_clips} clip; "
                f"nhép miệng S2V: {n_s2v} shot)...", "Motion")
        started = time.time()
        cp_every = max(1, int(getattr(self.drive, "checkpoint_every", 5)))
        for n, task in enumerate(todo, start=1):
            scene, clip = task["scene"], task["clip"]
            image = self._shot_image_path(work, scene)
            negative = scene.get("motion_negative", "")
            ok = False
            if task["mode"] == "s2v":
                speech_wav = os.path.join(work, "motion", f"speech_{self._shot_stem(scene)}.wav")
                if task.get("use_speaker_track"):
                    wav = extract_speaker_track(
                        audio_wav,
                        timeline,
                        speaker_id=scene["speaker_id"],
                        out_wav=speech_wav,
                        window_ms=windows[scene["index"]],
                        kinds=("dialogue",),
                        target_sr=16000,
                    )
                else:
                    wav = self._speech_track(audio_wav, windows[scene["index"]], task["speech"], speech_wav)
                ok = motion.generate_s2v(image, wav, scene.get("speech_prompt") or scene["motion_prompt"], negative, scene["seed"], clip)
            if not ok:
                if task.get("use_continuation") and hasattr(motion, "generate_continuation"):
                    ok = motion.generate_continuation(
                        task["start_frame"], image, scene["motion_prompt"], negative, scene["seed"], clip
                    )
                else:
                    ok = motion.generate_chain(
                        image, scene.get("motion_beats") or [scene["motion_prompt"]], negative,
                        scene["seed"], task["seconds"], clip, reanchor=bool(task.get("reanchor", True)),
                    )
            if ok:
                records[str(scene["index"])] = task["fp"]
                clips[scene["index"]] = clip
            else:
                records.pop(str(scene["index"]), None)
            self.project.save_chapter_state(number, state)
            if n % cp_every == 0:
                self._push_checkpoint(number, work, f"motion {n}/{len(todo)}")
            per = (time.time() - started) / n
            log(f"  shot {n}/{len(todo)} ({task['mode']}, {task['seconds']:.1f}s) - còn ~{per * (len(todo) - n) / 60:.0f} phút", "Motion")
        if todo:
            self._push_checkpoint(number, work, f"xong {len(todo)} motion")
        self.comfy.free_memory()
        return clips

    # ============================================================= outputs
    def _pick_bgm(self, number: int) -> Optional[str]:
        bcfg = self.cfg.get("video", {}).get("bgm", {})
        if not bcfg.get("enabled", True):
            return None
        base = resolve_path(bcfg.get("dir", "assets/bgm"))
        mood = self.style.get("bgm_mood", "")
        files: List[str] = []
        for folder in (os.path.join(base, mood), base):
            if os.path.isdir(folder):
                files = sorted(
                    os.path.join(folder, f) for f in os.listdir(folder)
                    if f.lower().endswith((".mp3", ".wav", ".m4a", ".ogg", ".flac"))
                )
                if files:
                    break
        return files[number % len(files)] if files else None

    def _outputs(self, number, title, compiled, durations, timeline, state, work, clips=None, suffix: str = "") -> None:
        clips = clips or {}
        records = state.get("images", {})
        rows = []
        for scene in compiled:
            rec = records.get(str(scene["index"]), {})
            qa = rec.get("qa") or {}
            rows.append(
                {
                    "index": scene["index"],
                    "text": scene["text"],
                    "image": self._shot_image_path(work, scene),
                    "duration": durations.get(scene["index"], 0),
                    "clip": clips.get(scene["index"]),
                    "fallback": scene["meta"].get("fallback"),
                    "qa_failed": qa.get("ok") is False,
                    "qa_reasons": qa.get("reasons", []),
                }
            )
        out = self.project.output_dir
        stem = f"Chuong_{number:04d}{suffix}"
        sheet = contact_sheet(rows, os.path.join(out, "storyboards", f"{stem}.jpg"))
        cover = next((r["image"] for r in rows if r["image"] and os.path.exists(r["image"]) and not r["qa_failed"]
                      and any(s["index"] == r["index"] and s["meta"]["population_mode"] == "single" for s in compiled)), None)
        thumbnail(cover or (rows[0]["image"] if rows else ""), title, os.path.join(out, "thumbnails", f"{stem}.jpg"))
        report = write_report(os.path.join(out, "reports", f"{stem}.md"), number, title, timeline, rows,
                              getattr(self, "chapter_notes", []))
        if self.cfg.get("upload", {}).get("upload_storyboards", True):
            for path in (sheet, report):
                if path and os.path.exists(path):
                    marker = f"{path}.uploaded"
                    if os.path.exists(marker):
                        os.remove(marker)  # luôn cập nhật bản mới
                    self.drive.upload(path, f"{self.drive_folder}/review")

    # ============================================================ episodes
    def build_episodes(self, finish: bool = False) -> None:
        per = int(self.series.get("chapters_per_episode") or self.cfg.get("episodes", {}).get("chapters_per_episode", 10))
        chapters = self.project.chapter_files()
        if per <= 0 or not chapters:
            return
        state = read_json(self.project.episodes_state_path, {}) or {}
        ucfg = self.cfg.get("upload", {})
        for start in range(0, len(chapters), per):
            group = chapters[start : start + per]
            episode_no = start // per + 1
            if all(self.project.is_done(n) for n, _ in group):
                continue  # đã upload và dọn dẹp từ trước
            videos = [self.project.chapter_video_path(n) for n, _ in group]
            if not all(os.path.exists(v) for v in videos):
                continue
            if len(group) < per and not finish:
                log(f"Tập {episode_no} mới có {len(group)}/{per} chương; thêm chương hoặc chạy --finish.", "Tập")
                continue
            first, last = group[0][0], group[-1][0]
            name = f"{self.project.slug}_Tap{episode_no:03d}_Chuong{first:04d}-{last:04d}.mp4"
            out = os.path.join(self.project.output_dir, "episodes", name)
            fp = fingerprint([(v, os.path.getsize(v), int(os.path.getmtime(v))) for v in videos])
            record = state.get(str(episode_no), {})
            if record.get("fp") == fp and (os.path.exists(out) or record.get("uploaded")):
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            log(f"Ghép tập {episode_no}: chương {first}-{last}", "Tập")
            self.renderer().concat_videos(videos, out)
            record = {"fp": fp, "file": name, "uploaded": False}
            if ucfg.get("enabled", True):
                marker = f"{out}.uploaded"
                if os.path.exists(marker):
                    os.remove(marker)
                record["uploaded"] = self.drive.upload(out, self.drive_folder, delete_after=bool(ucfg.get("delete_local_episode", True)))
            state[str(episode_no)] = record
            write_json(self.project.episodes_state_path, state)
            if record.get("uploaded") and ucfg.get("cleanup_after_upload", True):
                for number, _ in group:
                    freed = self.project.mark_done(number, {"episode": episode_no, "file": name, "drive_folder": self.drive_folder})
                    self._delete_checkpoint(number)
                    log(f"Chương {number}: đã lên Drive, đánh dấu .done, xóa {freed / 1e9:.1f} GB file trung gian.", "Dọn dẹp")
                self._push_state(f"xong tập {episode_no}")
