"""Đẩy file, đồng bộ trạng thái bền vững và checkpoint với Google Drive (rclone hoặc Drive mount trên Colab).

- Backend `upload.backend`: `auto | rclone | mount`.
  - `auto`: dùng `mount` nếu `mount_path` (mặc định `/content/drive/MyDrive/Dự án truyện/AI_Video_Studio`) tồn tại,
    ngược lại dùng `rclone`.
  - Cả hai chế độ dùng chung bố cục `<Series>/{input,chapters,review,_state,_checkpoint}`.
- Video thành phẩm: chỉ xóa bản local khi upload thành công.
- Trạng thái bền vững (`_state/`): chỉ đồng bộ bible JSON, ảnh tham chiếu, voice map,
  `series.yaml`/`series.json`, glossary, dấu `.done`, tóm tắt chương — không bao giờ đồng bộ
  file trung gian nặng.
- Checkpoint phiên bị ngắt (`_checkpoint/chXXXX/`): khi `upload.checkpoint_work` bật (mặc định `auto` ->
  `true` trên Colab, `false` trên RunPod), đồng bộ định kỳ `work/chXXXX` (images/motion/audio/state)
  lên Drive, kéo lại đầu chương để tiếp tục đúng chỗ dừng, và xóa sau khi chương hoàn tất.
"""
import os
import re
import shutil
import subprocess
import unicodedata
from typing import Any, Dict, List, Optional

from core.hardware import is_colab
from core.project import is_persistent_state_path, list_persistent_state_paths, state_rclone_filters
from core.utils import log

DEFAULT_MOUNT_PATH = "/content/drive/MyDrive/Dự án truyện/AI_Video_Studio"

_CHECKPOINT_SKIP_EXTS = (".tmp", ".part", ".uploaded")
_CHECKPOINT_SUBDIRS = frozenset({"images", "motion", "audio"})
_CHECKPOINT_ROOT_PREFIXES = ("state.json", "scenes", "prompts")


def drive_folder_name(name: str) -> str:
    """Tên thư mục Drive an toàn: NFC, bỏ ký tự rclone/Drive không cho."""
    name = unicodedata.normalize("NFC", str(name or "")).strip()
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", name)
    return re.sub(r"\s+", " ", name).strip(" .") or "Khong_ten"


def _is_checkpoint_rel(rel_path: str) -> bool:
    """Kiểm tra file trong `work/chXXXX/` có nằm trong phạm vi checkpoint hay không."""
    norm = str(rel_path or "").replace("\\", "/").lstrip("/")
    if not norm or norm.endswith("/"):
        return False
    lower = norm.lower()
    if lower.endswith(_CHECKPOINT_SKIP_EXTS):
        return False
    parts = norm.split("/")
    if any(p.endswith(".parts") for p in parts):
        return False
    if len(parts) == 1:
        return any(parts[0].startswith(pref) and parts[0].endswith(".json") for pref in _CHECKPOINT_ROOT_PREFIXES)
    return parts[0] in _CHECKPOINT_SUBDIRS


def _copy_file_atomic(src: str, dst: str) -> bool:
    """Chép file an toàn qua `.part` -> `os.replace`, bỏ qua nếu đích đã cùng kích thước & mới hơn."""
    if not os.path.isfile(src):
        return False
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    try:
        src_st = os.stat(src)
        if os.path.isfile(dst):
            dst_st = os.stat(dst)
            if dst_st.st_size == src_st.st_size and dst_st.st_mtime >= src_st.st_mtime - 1.0:
                return True
    except OSError:
        pass
    part = f"{dst}.part"
    try:
        shutil.copyfile(src, part)
        os.replace(part, dst)
        return True
    except OSError:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass
        return False


class DriveSync:
    def __init__(self, cfg: Dict[str, Any], log_file: str):
        self.enabled = bool(cfg.get("enabled", True))
        self.backend_mode = str(
            os.environ.get("AI_STUDIO_UPLOAD_BACKEND") or cfg.get("backend") or "auto"
        ).strip().lower()
        if self.backend_mode not in ("auto", "rclone", "mount"):
            self.backend_mode = "auto"
        self.mount_path = str(
            os.environ.get("AI_STUDIO_DRIVE_MOUNT") or cfg.get("mount_path") or DEFAULT_MOUNT_PATH
        ).strip()
        self.root_folder_id = str(cfg.get("root_folder_id") or "").strip()
        self.base_folder = str(cfg.get("base_folder") or cfg.get("root_subfolder") or "").strip("/")
        self.remote_name = str(cfg.get("remote", "gdrive")).rstrip(":")
        self.remote = str(cfg.get("remote_dest", "gdrive:AI_Video_Studio")).rstrip("/")
        self.config_path = cfg.get("config_path", "rclone.conf")
        self.log_file = log_file
        self.state_sync_enabled = bool(cfg.get("state_sync", True))
        self.state_subfolder = str(cfg.get("state_subfolder", "_state")).strip("/") or "_state"
        self.checkpoint_subfolder = str(cfg.get("checkpoint_subfolder", "_checkpoint")).strip("/") or "_checkpoint"
        self.checkpoint_every = max(1, int(cfg.get("checkpoint_every", 5)))
        self.chapters_folder = str(cfg.get("chapters_folder") or "").strip()
        self.chapters_folder_id = str(cfg.get("chapters_folder_id") or "").strip()
        self.transfers = max(1, int(cfg.get("transfers", 8)))
        self.cfg = dict(cfg)

    def resolve_backend(self) -> str:
        """Chọn backend thực tế: `mount` nếu chế độ mount hoặc auto thấy `mount_path` tồn tại, ngược lại `rclone`."""
        if self.backend_mode == "mount":
            return "mount"
        if self.backend_mode == "rclone":
            return "rclone"
        if self.mount_path and os.path.isdir(self.mount_path):
            return "mount"
        return "rclone"

    def checkpoint_work_enabled(self) -> bool:
        """Bật checkpoint trung gian (mặc định auto = True trên Colab, False trên RunPod)."""
        raw = self.cfg.get("checkpoint_work", "auto")
        if isinstance(raw, bool):
            return raw
        text = str(raw if raw is not None else "auto").strip().lower()
        if text in ("true", "1", "yes", "on"):
            return True
        if text in ("false", "0", "no", "off"):
            return False
        return is_colab()

    def _config(self) -> Optional[str]:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for path in (
            os.environ.get("RCLONE_CONFIG", ""),
            self.config_path,
            os.path.join(root, str(self.config_path)),
            "/root/AI_Video_Studio/rclone.conf",
            "/workspace/rclone.conf",
            os.path.expanduser("~/.config/rclone/rclone.conf"),
        ):
            if path and os.path.exists(path):
                return path
        return None

    def available(self) -> bool:
        if not self.enabled:
            return False
        if self.resolve_backend() == "mount":
            return bool(self.mount_path and os.path.isdir(self.mount_path))
        return shutil.which("rclone") is not None and self._config() is not None

    def _mount_dir(self, subfolder: str = "") -> str:
        raw_parts = [drive_folder_name(p) for p in str(subfolder or "").split("/") if p.strip()]
        base_name = drive_folder_name(os.path.basename(self.mount_path.rstrip("/\\"))) if self.mount_path else ""
        if raw_parts and base_name and raw_parts[0] == base_name:
            raw_parts = raw_parts[1:]
        return os.path.join(self.mount_path, *raw_parts) if raw_parts else self.mount_path

    def destination(self, subfolder: str = "") -> List[str]:
        """Đích Drive (đường dẫn mount hoặc đích rclone + cờ). subfolder dạng 'Tên truyện/review'."""
        if self.resolve_backend() == "mount":
            return [self._mount_dir(subfolder)]
        raw_parts = [drive_folder_name(p) for p in str(subfolder or "").split("/") if p.strip()]
        base_parts = [drive_folder_name(p) for p in self.base_folder.split("/") if p.strip()] if self.base_folder else []
        if self.root_folder_id:
            if base_parts and raw_parts[: len(base_parts)] != base_parts:
                parts = base_parts + raw_parts
            else:
                parts = raw_parts or base_parts
            sub = "/".join(parts)
            return [f"{self.remote_name}:{sub}", "--drive-root-folder-id", self.root_folder_id]
        sub = "/".join(raw_parts)
        return [f"{self.remote}/{sub}".rstrip("/") if sub else self.remote]

    def state_destination(self, series_name: str) -> List[str]:
        """Đích Drive cho trạng thái bền vững: `<series>/_state`."""
        return self.destination(f"{series_name}/{self.state_subfolder}")

    def checkpoint_destination(self, series_name: str, chapter: int) -> List[str]:
        """Đích Drive cho checkpoint chương đang dở: `<series>/_checkpoint/chXXXX`."""
        return self.destination(f"{series_name}/{self.checkpoint_subfolder}/ch{int(chapter):04d}")

    def chapters_source(self, series_name: str, chapters_folder: Optional[str] = None) -> Optional[List[str]]:
        """Nguồn Drive cho thư mục chương đầu vào nếu có."""
        folder = str(chapters_folder if chapters_folder is not None else self.chapters_folder).strip()
        if self.resolve_backend() == "mount":
            if folder:
                if os.path.isabs(folder):
                    return [folder]
                return [self._mount_dir(f"{series_name}/{folder}")]
            for candidate in ("input", "chapters"):
                path = self._mount_dir(f"{series_name}/{candidate}")
                if os.path.isdir(path):
                    return [path]
            return None
        if not folder and self.chapters_folder_id:
            return [f"{self.remote_name}:", "--drive-root-folder-id", self.chapters_folder_id]
        if not folder:
            return None
        if ":" in folder:
            return [folder.rstrip("/")]
        return self.destination(f"{series_name}/{folder}")

    def _log_line(self, message: str) -> None:
        log(message, "Drive")
        try:
            os.makedirs(os.path.dirname(self.log_file) or ".", exist_ok=True)
            with open(self.log_file, "a", encoding="utf-8") as handle:
                handle.write(message + "\n")
        except OSError:
            pass

    def _run_rclone(self, cmd: List[str], label: str, timeout: Optional[float] = None) -> int:
        log(label, "Drive")
        os.makedirs(os.path.dirname(self.log_file) or ".", exist_ok=True)
        with open(self.log_file, "a", encoding="utf-8") as handle:
            try:
                result = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout)
            except subprocess.TimeoutExpired:
                # Drive giới hạn tốc độ (rateLimitExceeded): không chặn pipeline, lần đồng bộ sau thử lại.
                log(f"rclone quá {timeout:.0f}s (Drive đang giới hạn tốc độ?) -> bỏ qua, sẽ thử lại sau.", "Drive")
                return 124
        return result.returncode

    def upload(self, local_path: str, subfolder: str = "", delete_after: bool = False, force: bool = False) -> bool:
        if not self.enabled or not os.path.exists(local_path):
            return False
        marker = f"{local_path}.uploaded"
        if not force and os.path.exists(marker):
            return True
        if not self.available():
            log("Thiếu Drive mount hoặc rclone/rclone.conf; giữ file cục bộ.", "Drive")
            return False
        if self.resolve_backend() == "mount":
            dest_dir = self._mount_dir(subfolder)
            dest_file = os.path.join(dest_dir, os.path.basename(local_path))
            ok = _copy_file_atomic(local_path, dest_file)
            if not ok:
                self._log_line(f"Copy lên Drive mount thất bại: {local_path} -> {dest_file}")
                return False
            self._log_line(f"Copy {os.path.basename(local_path)} -> {dest_file}")
        else:
            dest = self.destination(subfolder)
            cmd = ["rclone", "copy", local_path, dest[0], *dest[1:], "--config", self._config(), "--retries", "5"]
            rc = self._run_rclone(cmd, f"Upload {os.path.basename(local_path)} -> {dest[0]}")
            if rc != 0:
                log(f"Upload thất bại, xem {self.log_file}. File gốc được giữ.", "Drive")
                return False
        open(marker, "a").close()
        if delete_after:
            try:
                os.remove(local_path)
            except OSError:
                pass
        return True

    def _filter_args(self) -> List[str]:
        args: List[str] = []
        for rule in state_rclone_filters():
            args.extend(["--filter", rule])
        return args

    def push_state(self, project_dir: str, series_name: str) -> bool:
        """Đẩy trạng thái bền vững của bộ truyện (bible, refs, .done, summaries...) lên `<series>/_state/`."""
        if not self.enabled or not self.state_sync_enabled:
            return False
        if not project_dir or not os.path.isdir(project_dir):
            return False
        if not self.available():
            log("Thiếu Drive mount hoặc rclone/rclone.conf; bỏ qua push_state.", "Drive")
            return False
        if self.resolve_backend() == "mount":
            dest_root = self._mount_dir(f"{series_name}/{self.state_subfolder}")
            os.makedirs(dest_root, exist_ok=True)
            rel_paths = list_persistent_state_paths(project_dir)
            copied = 0
            for rel in rel_paths:
                src = os.path.join(project_dir, *rel.split("/"))
                dst = os.path.join(dest_root, *rel.split("/"))
                if not _copy_file_atomic(src, dst):
                    self._log_line(f"Push state mount lỗi file: {rel}")
                    return False
                copied += 1
            self._log_line(f"Push state (mount) {copied} file -> {dest_root}")
            return True
        dest = self.state_destination(series_name)
        cmd = [
            "rclone", "copy", project_dir, dest[0], *dest[1:],
            "--config", self._config(),
            "--retries", "5",
            "--transfers", str(self.transfers),
            *self._filter_args(),
        ]
        rc = self._run_rclone(cmd, f"Push state -> {dest[0]}", timeout=float(self.cfg.get("state_timeout_s", 180)))
        if rc != 0:
            log(f"Push state thất bại (mã {rc}), xem {self.log_file}.", "Drive")
            return False
        return True

    def pull_chapters(
        self,
        project_dir: str,
        series_name: str,
        chapters_folder: Optional[str] = None,
    ) -> bool:
        """Kéo file chương đầu vào (*.txt và *.director.json) từ Drive về `<project_dir>/chapters/` nếu đã cấu hình/tồn tại."""
        if not self.enabled or not project_dir:
            return False
        if not self.available():
            log("Thiếu Drive mount hoặc rclone/rclone.conf; bỏ qua pull_chapters.", "Drive")
            return False
        src = self.chapters_source(series_name, chapters_folder=chapters_folder)
        if not src:
            return False
        local_chapters = os.path.join(project_dir, "chapters")
        os.makedirs(local_chapters, exist_ok=True)
        if self.resolve_backend() == "mount":
            src_dir = src[0]
            if not os.path.isdir(src_dir):
                return False
            copied = 0
            for entry in sorted(os.listdir(src_dir)):
                full = os.path.join(src_dir, entry)
                lower_entry = entry.lower()
                if os.path.isfile(full) and (lower_entry.endswith(".txt") or lower_entry.endswith(".director.json")):
                    if not _copy_file_atomic(full, os.path.join(local_chapters, entry)):
                        return False
                    copied += 1
            self._log_line(f"Pull chapters (mount) {copied} file <- {src_dir}")
            return True
        cmd = [
            "rclone", "copy", src[0], local_chapters, *src[1:],
            "--config", self._config(),
            "--retries", "5",
            "--transfers", str(self.transfers),
            "--filter", "+ *.txt",
            "--filter", "+ *.director.json",
            "--filter", "- **",
        ]
        rc = self._run_rclone(cmd, f"Pull chapters <- {src[0]}")
        if rc != 0:
            log(f"Pull chapters không thành công (mã {rc}), xem {self.log_file}.", "Drive")
            return False
        return True

    def pull_state(self, project_dir: str, series_name: str, include_chapters: bool = True) -> bool:
        """Kéo trạng thái bền vững từ `<series>/_state/` về `project_dir` (và kéo chương nếu có)."""
        if not self.enabled or not self.state_sync_enabled:
            return False
        if not project_dir:
            return False
        if not self.available():
            log("Thiếu Drive mount hoặc rclone/rclone.conf; bỏ qua pull_state.", "Drive")
            return False
        os.makedirs(project_dir, exist_ok=True)
        if self.resolve_backend() == "mount":
            src_root = self._mount_dir(f"{series_name}/{self.state_subfolder}")
            state_ok = False
            if os.path.isdir(src_root):
                copied = 0
                for root, dirs, files in os.walk(src_root):
                    dirs.sort()
                    rel_root = os.path.relpath(root, src_root).replace("\\", "/")
                    for fname in sorted(files):
                        rel = fname if rel_root == "." else f"{rel_root}/{fname}"
                        if is_persistent_state_path(rel):
                            if not _copy_file_atomic(
                                os.path.join(root, fname),
                                os.path.join(project_dir, *rel.split("/")),
                            ):
                                return False
                            copied += 1
                self._log_line(f"Pull state (mount) {copied} file <- {src_root}")
                state_ok = True
            else:
                log(f"Chưa có state tại {src_root} (bình thường nếu bộ truyện chạy lần đầu).", "Drive")
            if include_chapters:
                self.pull_chapters(project_dir, series_name)
            return state_ok
        src = self.state_destination(series_name)
        cmd = [
            "rclone", "copy", src[0], project_dir, *src[1:],
            "--config", self._config(),
            "--retries", "5",
            "--transfers", str(self.transfers),
            *self._filter_args(),
        ]
        rc = self._run_rclone(cmd, f"Pull state <- {src[0]}")
        state_ok = rc == 0
        if not state_ok:
            log(f"Chưa kéo được state từ {src[0]} (mã {rc}, bình thường nếu bộ truyện chạy lần đầu).", "Drive")
        if include_chapters and (self.chapters_folder or self.chapters_folder_id):
            self.pull_chapters(project_dir, series_name)
        return state_ok

    # ------------------------------------------------------------ checkpoints
    @staticmethod
    def _checkpoint_rclone_filters() -> List[str]:
        rules = (
            "- *.tmp",
            "- *.part",
            "- *.uploaded",
            "- *.parts/**",
            "+ /state.json",
            "+ /scenes*.json",
            "+ /prompts*.json",
            "+ /images/**",
            "+ /motion/**",
            "+ /audio/**",
            "- **",
        )
        args: List[str] = []
        for rule in rules:
            args.extend(["--filter", rule])
        return args

    def push_checkpoint(self, work_ch_dir: str, series_name: str, chapter: int) -> bool:
        """Đồng bộ file trung gian (images/motion/audio/state) của chương lên `<series>/_checkpoint/chXXXX/`."""
        if not self.enabled or not self.checkpoint_work_enabled():
            return False
        if not work_ch_dir or not os.path.isdir(work_ch_dir):
            return False
        if not self.available():
            return False
        if self.resolve_backend() == "mount":
            dest_root = self._mount_dir(f"{series_name}/{self.checkpoint_subfolder}/ch{int(chapter):04d}")
            os.makedirs(dest_root, exist_ok=True)
            copied = 0
            for root, dirs, files in os.walk(work_ch_dir):
                dirs[:] = sorted(d for d in dirs if not d.endswith(".parts"))
                rel_root = os.path.relpath(root, work_ch_dir).replace("\\", "/")
                for fname in sorted(files):
                    rel = fname if rel_root == "." else f"{rel_root}/{fname}"
                    if _is_checkpoint_rel(rel):
                        if not _copy_file_atomic(
                            os.path.join(root, fname),
                            os.path.join(dest_root, *rel.split("/")),
                        ):
                            return False
                        copied += 1
            self._log_line(f"Checkpoint ch{int(chapter):04d} (mount): {copied} file -> {dest_root}")
            return True
        dest = self.checkpoint_destination(series_name, chapter)
        cmd = [
            "rclone", "copy", work_ch_dir, dest[0], *dest[1:],
            "--config", self._config(),
            "--retries", "3",
            "--transfers", str(self.transfers),
            *self._checkpoint_rclone_filters(),
        ]
        rc = self._run_rclone(cmd, f"Push checkpoint ch{int(chapter):04d} -> {dest[0]}", timeout=float(self.cfg.get("state_timeout_s", 180)))
        return rc == 0

    def pull_checkpoint(self, work_ch_dir: str, series_name: str, chapter: int) -> bool:
        """Khôi phục file trung gian từ `<series>/_checkpoint/chXXXX/` về `work/chXXXX/` đầu chương."""
        if not self.enabled or not self.checkpoint_work_enabled():
            return False
        if not work_ch_dir or not self.available():
            return False
        if self.resolve_backend() == "mount":
            src_root = self._mount_dir(f"{series_name}/{self.checkpoint_subfolder}/ch{int(chapter):04d}")
            if not os.path.isdir(src_root):
                return False
            os.makedirs(work_ch_dir, exist_ok=True)
            copied = 0
            for root, dirs, files in os.walk(src_root):
                dirs[:] = sorted(d for d in dirs if not d.endswith(".parts"))
                rel_root = os.path.relpath(root, src_root).replace("\\", "/")
                for fname in sorted(files):
                    rel = fname if rel_root == "." else f"{rel_root}/{fname}"
                    if _is_checkpoint_rel(rel):
                        if not _copy_file_atomic(
                            os.path.join(root, fname),
                            os.path.join(work_ch_dir, *rel.split("/")),
                        ):
                            return False
                        copied += 1
            if copied:
                self._log_line(f"Khôi phục checkpoint ch{int(chapter):04d} (mount): {copied} file <- {src_root}")
            return copied > 0
        os.makedirs(work_ch_dir, exist_ok=True)
        src = self.checkpoint_destination(series_name, chapter)
        cmd = [
            "rclone", "copy", src[0], work_ch_dir, *src[1:],
            "--config", self._config(),
            "--retries", "3",
            "--transfers", str(self.transfers),
            *self._checkpoint_rclone_filters(),
        ]
        rc = self._run_rclone(cmd, f"Pull checkpoint ch{int(chapter):04d} <- {src[0]}")
        return rc == 0

    def delete_checkpoint(self, series_name: str, chapter: int) -> bool:
        """Xóa `<series>/_checkpoint/chXXXX/` trên Drive sau khi chương đã hoàn tất."""
        if not self.enabled or not self.checkpoint_work_enabled():
            return False
        if not self.available():
            return False
        if self.resolve_backend() == "mount":
            target = self._mount_dir(f"{series_name}/{self.checkpoint_subfolder}/ch{int(chapter):04d}")
            if os.path.isdir(target):
                shutil.rmtree(target, ignore_errors=True)
                self._log_line(f"Đã xóa checkpoint ch{int(chapter):04d}: {target}")
                return True
            return False
        dest = self.checkpoint_destination(series_name, chapter)
        cmd = [
            "rclone", "purge", dest[0], *dest[1:],
            "--config", self._config(),
            "--retries", "3",
        ]
        rc = self._run_rclone(cmd, f"Delete checkpoint ch{int(chapter):04d}: {dest[0]}")
        return rc == 0
