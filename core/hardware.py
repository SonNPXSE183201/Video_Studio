"""Phát hiện cấu hình pod (VRAM, RAM, GPU) để tự chọn model phù hợp.

Không khởi tạo CUDA trong tiến trình chính (ComfyUI đang giữ GPU): đọc qua nvidia-smi và
/proc/meminfo, giới hạn RAM của container lấy từ cgroup.
"""
import copy
import importlib.util
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

from core.utils import log

_CACHE: Optional[Dict[str, Any]] = None
DISK_WARN_GB: float = 60.0
DEFAULT_LOCAL_HOME: str = "/opt/ai-video-studio-runtime"
COLAB_LOCAL_HOME: str = "/content/runtime"
DEFAULT_VIENEU_VENV: str = "/opt/vieneu-venv"


def is_colab() -> bool:
    """Phát hiện đang chạy trong môi trường Google Colab."""
    override = os.environ.get("AI_STUDIO_IS_COLAB")
    if override is not None and override.strip() != "":
        return override.strip().lower() in ("1", "true", "yes", "on")
    if (
        os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU")
        or os.environ.get("COLAB_BACKEND_VERSION")
    ):
        return True
    if "google.colab" in sys.modules:
        return True
    if os.path.isdir("/content") and not os.environ.get("RUNPOD_POD_ID"):
        try:
            if importlib.util.find_spec("google.colab") is not None:
                return True
        except Exception:
            pass
    return False


def local_home() -> str:
    """Thư mục runtime cục bộ (ghi đè bằng AI_STUDIO_LOCAL_HOME; mặc định /content/runtime trên Colab)."""
    env = os.environ.get("AI_STUDIO_LOCAL_HOME", "").strip()
    if env:
        return env
    return COLAB_LOCAL_HOME if is_colab() else DEFAULT_LOCAL_HOME


def vieneu_venv_path(cfg_venv_path: Optional[str] = None) -> str:
    """Đường dẫn venv VieNeu-TTS (ưu tiên env AI_STUDIO_VIENEU_VENV / VIENEU_VENV, hỗ trợ Colab)."""
    for key in ("AI_STUDIO_VIENEU_VENV", "VIENEU_VENV"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    cfg_val = str(cfg_venv_path or "").strip()
    if cfg_val:
        if is_colab() and cfg_val == DEFAULT_VIENEU_VENV:
            return os.path.join(local_home(), "vieneu-venv")
        return cfg_val
    if is_colab():
        return os.path.join(local_home(), "vieneu-venv")
    return DEFAULT_VIENEU_VENV


def code_dir(default: Optional[str] = None) -> str:
    """Thư mục mã nguồn dự án (ghi đè bằng CODE_DIR hoặc AI_STUDIO_CODE_DIR)."""
    env = os.environ.get("CODE_DIR", "").strip() or os.environ.get("AI_STUDIO_CODE_DIR", "").strip()
    if env:
        return env
    if default:
        return default
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _existing_ancestor(path: str) -> str:
    cur = os.path.abspath(path or "/")
    while cur and not os.path.exists(cur):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return cur or "/"


def disk_usage_gb(path: str = "/") -> Dict[str, float]:
    """Đo dung lượng ổ đĩa (GB) chứa `path`. Mặc định `/` (container disk trên Linux)."""
    target = _existing_ancestor(path)
    usage = shutil.disk_usage(target)
    gb = 1024 ** 3
    free_gb = round(usage.free / gb, 1)
    total_gb = round(usage.total / gb, 1)
    used_gb = round(usage.used / gb, 1)
    override = os.environ.get("AI_STUDIO_DISK_FREE_GB")
    if override:
        try:
            free_gb = round(float(override), 1)
        except ValueError:
            pass
    return {"free_gb": free_gb, "total_gb": total_gb, "used_gb": used_gb}


def check_disk_space(path: str = "/", min_free_gb: float = DISK_WARN_GB) -> Dict[str, Any]:
    """Kiểm tra dung lượng trống container disk; cảnh báo khi < `min_free_gb` (mặc định 60 GB)."""
    stats = disk_usage_gb(path)
    free_gb = stats["free_gb"]
    low = free_gb < float(min_free_gb)
    warning = (
        f"Ổ đĩa container ({_existing_ancestor(path)}) chỉ còn {free_gb:.1f} GB trống "
        f"(< {min_free_gb:.0f} GB); cần dọn cache hoặc tăng container disk."
        if low
        else ""
    )
    return {
        "path": _existing_ancestor(path),
        **stats,
        "min_free_gb": float(min_free_gb),
        "low": low,
        "warning": warning,
    }


def warn_if_low_disk(path: str = "/", min_free_gb: float = DISK_WARN_GB) -> Dict[str, Any]:
    """Đo ổ đĩa và ghi log cảnh báo nếu dung lượng trống < `min_free_gb`."""
    info = check_disk_space(path=path, min_free_gb=min_free_gb)
    if info["low"]:
        log(info["warning"], "Cảnh báo")
    return info


def _ram_gb() -> float:
    total = 0.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) / 1024 / 1024
                    break
    except OSError:
        pass
    # RunPod giới hạn RAM container bằng cgroup (free -g vẫn báo RAM của cả máy chủ).
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = open(path, encoding="utf-8").read().strip()
            if raw.isdigit() and int(raw) < (1 << 50):
                limit = int(raw) / 1024 ** 3
                total = min(total, limit) if total else limit
                break
        except OSError:
            continue
    return round(total, 1)


def detect(refresh: bool = False, disk_path: str = "/", min_disk_gb: float = DISK_WARN_GB) -> Dict[str, Any]:
    global _CACHE
    if _CACHE is not None and not refresh:
        return _CACHE
    disk = check_disk_space(path=disk_path, min_free_gb=min_disk_gb)
    info: Dict[str, Any] = {
        "gpu": "",
        "vram_gb": 0.0,
        "ram_gb": _ram_gb(),
        "disk_free_gb": disk["free_gb"],
        "disk_total_gb": disk["total_gb"],
        "disk_low": disk["low"],
        "disk_warning": disk["warning"],
    }
    if disk["low"]:
        log(disk["warning"], "Cảnh báo")
    override = os.environ.get("AI_STUDIO_VRAM_GB")
    if override:
        info["vram_gb"] = float(override)
    elif shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15,
            ).stdout.strip().splitlines()
            if out:
                name, mem = [p.strip() for p in out[0].split(",")[:2]]
                info["gpu"], info["vram_gb"] = name, round(float(mem) / 1024, 1)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    if os.environ.get("AI_STUDIO_RAM_GB"):
        info["ram_gb"] = float(os.environ["AI_STUDIO_RAM_GB"])
    _CACHE = info
    return info


def pick_motion(cfg: Dict[str, Any], hw: Dict[str, Any]) -> Dict[str, Any]:
    """Chọn model chuyển động/nhép miệng theo VRAM-RAM (motion.model: auto).

    Ngưỡng nằm trong settings.yaml > motion.auto. Trả về {"model", "lipsync", "reason"}.
    """
    rules = dict(cfg.get("auto", {}) or {})
    vram, ram = float(hw.get("vram_gb") or 0), float(hw.get("ram_gb") or 0)
    need14 = rules.get("wan14b_min", {"vram_gb": 20, "ram_gb": 40})
    need_s2v = rules.get("s2v_min", {"vram_gb": 24, "ram_gb": 40})
    use14 = vram >= float(need14.get("vram_gb", 20)) and ram >= float(need14.get("ram_gb", 40))
    lipsync = vram >= float(need_s2v.get("vram_gb", 24)) and ram >= float(need_s2v.get("ram_gb", 40))
    model = "wan22_14b" if use14 else "wan22_5b"
    reason = f"GPU {hw.get('gpu') or '?'} {vram:.0f} GB VRAM, RAM {ram:.0f} GB -> {model}" + (", nhép miệng S2V" if lipsync else ", không nhép miệng")
    return {"model": model, "lipsync": lipsync, "reason": reason}


def _meets(minimum: Dict[str, Any], hw: Dict[str, Any]) -> bool:
    return (float(hw.get("vram_gb") or 0) >= float(minimum.get("vram_gb", 0))
            and float(hw.get("ram_gb") or 0) >= float(minimum.get("ram_gb", 0)))


def pick_quality(cfg: Dict[str, Any], hw: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Mức chất lượng cao nhất pod đáp ứng (settings.yaml > quality.tiers, xếp từ thấp lên cao)."""
    quality = cfg.get("quality") or {}
    if not quality.get("auto", True):
        return "cố định (quality.auto: false)", {}
    colab_guard = is_colab() and os.environ.get("AI_STUDIO_ALLOW_72B", "").strip() != "1"
    disk_free = hw.get("disk_free_gb")
    name, changes = "mặc định", {}
    for tier in quality.get("tiers") or []:
        tier_min = tier.get("min") or {}
        tier_set = dict(tier.get("set") or {})
        if not _meets(tier_min, hw):
            continue
        # Trên Colab (~236 GB đĩa) tránh tự kéo thêm Ollama 72B (~47 GB) làm tràn ổ.
        ollama_model = str(tier_set.get("ollama.model") or "")
        if "72b" in ollama_model.lower():
            if colab_guard:
                continue
            if disk_free is not None and 0 < float(disk_free) < 130.0:
                continue
        name, changes = str(tier.get("name", "?")), tier_set
    return name, changes


def _set_dotted(cfg: Dict[str, Any], key: str, value: Any) -> None:
    node = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def apply_quality(cfg: Dict[str, Any], hw: Dict[str, Any]) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
    """Trả về (cfg đã nâng theo pod, tên mức, các thay đổi). Không sửa cfg gốc."""
    name, changes = pick_quality(cfg, hw)
    result = copy.deepcopy(cfg)
    for key, value in changes.items():
        _set_dotted(result, key, value)
    return result, name, changes


def ollama_models_wanted(cfg: Dict[str, Any], hw: Dict[str, Any]) -> List[str]:
    """Model Ollama cần có trên pod: bản mặc định (dự phòng) + bản của mức chất lượng hiện tại."""
    tuned, _, _ = apply_quality(cfg, hw)
    wanted: List[str] = []
    for source in (cfg.get("ollama") or {}, tuned.get("ollama") or {}):
        for key in ("model", "vision_model"):
            name = source.get(key)
            if name and name not in wanted:
                wanted.append(str(name))
    return wanted
