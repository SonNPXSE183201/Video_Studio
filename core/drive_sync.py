"""Đẩy file và đồng bộ trạng thái bền vững với Google Drive bằng rclone.

- Video thành phẩm: chỉ xóa bản local khi upload thành công.
- Trạng thái bền vững (`_state/`): chỉ đồng bộ bible JSON, ảnh tham chiếu, voice map,
  `series.yaml`/`series.json`, glossary, dấu `.done`, tóm tắt chương — không bao giờ đồng bộ
  file trung gian nặng (ảnh cảnh, clip motion, audio WAV, video render).
- Thư mục chương đầu vào (`chapters_folder` / `chapters_folder_id`): có thể kéo từ Drive
  về `projects/<slug>/chapters/` trên pod chỉ dùng container disk.

Nếu khai báo `root_folder_id` (ID trong link drive.google.com/drive/folders/<ID>), mọi file được
đưa vào đúng thư mục đó, mỗi bộ truyện một thư mục con. Dùng ID thay cho đường dẫn chữ để tránh
lỗi tên tiếng Việt có dấu (cùng tên nhưng khác mã Unicode -> rclone tạo thư mục trùng).
"""
import os
import re
import shutil
import subprocess
import unicodedata
from typing import Any, Dict, List, Optional

from core.project import state_rclone_filters
from core.utils import log


def drive_folder_name(name: str) -> str:
    """Tên thư mục Drive an toàn: NFC, bỏ ký tự rclone/Drive không cho."""
    name = unicodedata.normalize("NFC", str(name or "")).strip()
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", name)
    return re.sub(r"\s+", " ", name).strip(" .") or "Khong_ten"


class DriveSync:
    def __init__(self, cfg: Dict[str, Any], log_file: str):
        self.enabled = bool(cfg.get("enabled", True))
        self.root_folder_id = str(cfg.get("root_folder_id") or "").strip()
        self.base_folder = str(cfg.get("base_folder") or cfg.get("root_subfolder") or "").strip("/")
        self.remote_name = str(cfg.get("remote", "gdrive")).rstrip(":")
        self.remote = str(cfg.get("remote_dest", "gdrive:AI_Video_Studio")).rstrip("/")
        self.config_path = cfg.get("config_path", "rclone.conf")
        self.log_file = log_file
        self.state_sync_enabled = bool(cfg.get("state_sync", True))
        self.state_subfolder = str(cfg.get("state_subfolder", "_state")).strip("/") or "_state"
        self.chapters_folder = str(cfg.get("chapters_folder") or "").strip()
        self.chapters_folder_id = str(cfg.get("chapters_folder_id") or "").strip()
        self.transfers = max(1, int(cfg.get("transfers", 8)))
        self.cfg = dict(cfg)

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
        return self.enabled and shutil.which("rclone") is not None and self._config() is not None

    def destination(self, subfolder: str = "") -> List[str]:
        """Đích rclone + cờ cần thêm. subfolder dạng 'Tên truyện/review'."""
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
        """Đích rclone cho trạng thái bền vững: `<series>/_state`."""
        return self.destination(f"{series_name}/{self.state_subfolder}")

    def chapters_source(self, series_name: str, chapters_folder: Optional[str] = None) -> Optional[List[str]]:
        """Nguồn rclone cho thư mục chương đầu vào nếu được cấu hình, ngược lại None."""
        folder = str(chapters_folder if chapters_folder is not None else self.chapters_folder).strip()
        if not folder and self.chapters_folder_id:
            return [f"{self.remote_name}:", "--drive-root-folder-id", self.chapters_folder_id]
        if not folder:
            return None
        if ":" in folder:
            return [folder.rstrip("/")]
        return self.destination(f"{series_name}/{folder}")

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

    def upload(self, local_path: str, subfolder: str = "", delete_after: bool = False) -> bool:
        if not self.enabled or not os.path.exists(local_path):
            return False
        marker = f"{local_path}.uploaded"
        if os.path.exists(marker):
            return True
        if not self.available():
            log("Thiếu rclone hoặc rclone.conf; giữ file trên pod.", "Drive")
            return False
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
            log("Thiếu rclone hoặc rclone.conf; bỏ qua push_state.", "Drive")
            return False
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
        """Kéo file chương đầu vào (*.txt) từ Drive về `<project_dir>/chapters/` nếu đã cấu hình."""
        if not self.enabled or not project_dir:
            return False
        src = self.chapters_source(series_name, chapters_folder=chapters_folder)
        if not src:
            return False
        if not self.available():
            log("Thiếu rclone hoặc rclone.conf; bỏ qua pull_chapters.", "Drive")
            return False
        local_chapters = os.path.join(project_dir, "chapters")
        os.makedirs(local_chapters, exist_ok=True)
        cmd = [
            "rclone", "copy", src[0], local_chapters, *src[1:],
            "--config", self._config(),
            "--retries", "5",
            "--transfers", str(self.transfers),
            "--filter", "+ *.txt",
            "--filter", "- **",
        ]
        rc = self._run_rclone(cmd, f"Pull chapters <- {src[0]}")
        if rc != 0:
            log(f"Pull chapters không thành công (mã {rc}), xem {self.log_file}.", "Drive")
            return False
        return True

    def pull_state(self, project_dir: str, series_name: str, include_chapters: bool = True) -> bool:
        """Kéo trạng thái bền vững từ `<series>/_state/` về `project_dir` (và kéo chương nếu cấu hình)."""
        if not self.enabled or not self.state_sync_enabled:
            return False
        if not project_dir:
            return False
        if not self.available():
            log("Thiếu rclone hoặc rclone.conf; bỏ qua pull_state.", "Drive")
            return False
        os.makedirs(project_dir, exist_ok=True)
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
