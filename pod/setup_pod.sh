#!/usr/bin/env bash
# Cài đặt AI Video Studio trên RunPod.
# Hỗ trợ cả hai chế độ:
#   1. Container-disk-only (~250 GB, không gắn network volume): mọi thứ đặt trên ổ container
#      (/root/AI_Video_Studio, /opt/ai-video-studio-runtime), tải model song song nhanh bằng
#      hf_transfer, trạng thái bền vững đồng bộ Google Drive qua rclone (<series>/_state/).
#   2. Có gắn persistent volume tại /workspace: tận dụng volume làm cache như trước.
#
# Chạy từ bất kỳ thư mục nào:
#   bash /root/AI_Video_Studio/pod/setup_pod.sh
#
# Script có thể chạy lại nhiều lần; file/model đã có đúng kích thước sẽ được bỏ qua.

set -Eeuo pipefail
IFS=$'\n\t'

trap 'echo "[LỖI] Dừng tại dòng ${LINENO}. Xem log trong ${LOG_DIR:-/opt/ai-video-studio-runtime/logs}." >&2' ERR

SETUP_START_TS="$(date +%s)"
STEP_NAMES=()
STEP_SECS=()
CURRENT_STEP_NAME=""
CURRENT_STEP_TS=0

format_elapsed() {
  local secs="${1:-0}"
  local h=$((secs / 3600))
  local m=$(((secs % 3600) / 60))
  local s=$((secs % 60))
  if (( h > 0 )); then
    printf '%d:%02d:%02d' "${h}" "${m}" "${s}"
  else
    printf '%02d:%02d' "${m}" "${s}"
  fi
}

log() { printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

step_start() {
  if [[ -n "${CURRENT_STEP_NAME}" ]]; then
    step_end
  fi
  CURRENT_STEP_NAME="$1"
  CURRENT_STEP_TS="$(date +%s)"
  log "$1"
}

step_end() {
  if [[ -n "${CURRENT_STEP_NAME}" ]]; then
    local now elapsed
    now="$(date +%s)"
    elapsed=$((now - CURRENT_STEP_TS))
    STEP_NAMES+=("${CURRENT_STEP_NAME}")
    STEP_SECS+=("${elapsed}")
    echo "[XONG] ${CURRENT_STEP_NAME} ($(format_elapsed "${elapsed}"))"
    CURRENT_STEP_NAME=""
  fi
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${CODE_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
if [[ -z "${AI_STUDIO_LOCAL_HOME:-}" ]]; then
  if [[ -n "${COLAB_RELEASE_TAG:-}" || -n "${COLAB_GPU:-}" || ( -d /content && -z "${RUNPOD_POD_ID:-}" ) ]]; then
    LOCAL_RUNTIME_DIR="/content/runtime"
  else
    LOCAL_RUNTIME_DIR="/opt/ai-video-studio-runtime"
  fi
else
  LOCAL_RUNTIME_DIR="${AI_STUDIO_LOCAL_HOME}"
fi
USE_VOLUME_CACHE="${USE_VOLUME_CACHE:-auto}"   # auto | 1 | 0

detect_persistent_volume() {
  if [[ "${USE_VOLUME_CACHE}" == "0" ]]; then
    return 1
  fi
  if [[ "${USE_VOLUME_CACHE}" == "1" ]]; then
    mkdir -p "${WORKSPACE_ROOT}" 2>/dev/null || return 1
    return 0
  fi
  [[ -d "${WORKSPACE_ROOT}" ]] || return 1
  if command -v mountpoint >/dev/null 2>&1 && mountpoint -q "${WORKSPACE_ROOT}" 2>/dev/null; then
    return 0
  fi
  local ws_dev root_dev
  ws_dev="$(stat -c '%d' "${WORKSPACE_ROOT}" 2>/dev/null || true)"
  root_dev="$(stat -c '%d' / 2>/dev/null || true)"
  [[ -n "${ws_dev}" && -n "${root_dev}" && "${ws_dev}" != "${root_dev}" ]]
}

if detect_persistent_volume; then
  HAS_VOLUME=1
  STORAGE_MODE="Volume cache (${WORKSPACE_ROOT})"
  RUNTIME_DIR="${AI_STUDIO_HOME:-${WORKSPACE_ROOT}/ai-video-studio-runtime}"
else
  HAS_VOLUME=0
  STORAGE_MODE="Container disk only (${LOCAL_RUNTIME_DIR})"
  RUNTIME_DIR="${AI_STUDIO_HOME:-${LOCAL_RUNTIME_DIR}}"
fi

VENV_ROOT="${LOCAL_RUNTIME_DIR}/venvs"
STUDIO_VENV="${VENV_ROOT}/studio"
COMFY_VENV="${VENV_ROOT}/comfy"
COMFY_DIR="${LOCAL_RUNTIME_DIR}/ComfyUI"
LOCAL_COMFY_MODELS="${LOCAL_RUNTIME_DIR}/models/comfyui"
if (( HAS_VOLUME == 1 )); then
  COMFY_MODELS="${RUNTIME_DIR}/models/comfyui"
else
  COMFY_MODELS="${LOCAL_COMFY_MODELS}"
fi
OLLAMA_HOME="${LOCAL_RUNTIME_DIR}/ollama"
OLLAMA_MODELS="${LOCAL_RUNTIME_DIR}/models/ollama"
OLLAMA_ARCHIVE="${RUNTIME_DIR}/models/ollama-cache.tar"
OLLAMA_ARCHIVE_MARKER="${RUNTIME_DIR}/models/ollama-cache.model"
LEGACY_OLLAMA_MODELS="${RUNTIME_DIR}/models/ollama"
PERSISTENT_CACHE_ROOT="${RUNTIME_DIR}/cache"
CACHE_ROOT="${LOCAL_RUNTIME_DIR}/cache"
HF_ARCHIVE="${PERSISTENT_CACHE_ROOT}/huggingface-cache.tar"
HF_ARCHIVE_MARKER="${PERSISTENT_CACHE_ROOT}/huggingface-cache.model"
LOG_DIR="${RUNTIME_DIR}/logs"
RUN_DIR="${LOCAL_RUNTIME_DIR}/run"
DOWNLOAD_DIR="${LOCAL_RUNTIME_DIR}/downloads"
CONFIG_DIR="${LOCAL_RUNTIME_DIR}/config"

export PROJECT_DIR
export AI_STUDIO_HOME="${RUNTIME_DIR}"
export AI_STUDIO_LOCAL_HOME="${LOCAL_RUNTIME_DIR}"
export HF_HOME="${CACHE_ROOT}/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TORCH_HOME="${CACHE_ROOT}/torch"
export PIP_NO_CACHE_DIR=1
export UV_CACHE_DIR="${CACHE_ROOT}/uv"
export OLLAMA_MODELS
export PATH="${OLLAMA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${OLLAMA_HOME}/lib/ollama:${LD_LIBRARY_PATH:-}"

if [[ -n "${AI_STUDIO_VIENEU_VENV:-}" ]]; then
  VIENEU_VENV="${AI_STUDIO_VIENEU_VENV}"
elif [[ -n "${VIENEU_VENV:-}" ]]; then
  VIENEU_VENV="${VIENEU_VENV}"
elif [[ "${LOCAL_RUNTIME_DIR}" != "/opt/ai-video-studio-runtime" ]]; then
  VIENEU_VENV="${LOCAL_RUNTIME_DIR}/vieneu-venv"
else
  VIENEU_VENV="/opt/vieneu-venv"
fi
export VIENEU_VENV
export AI_STUDIO_VIENEU_VENV="${VIENEU_VENV}"
export CODE_DIR="${PROJECT_DIR}"

INSTALL_PROFILE="${INSTALL_PROFILE:-full}"          # full | minimal (bỏ SDXL, Qwen-Image base nếu single_model, Wan 5B, OmniVoice)
if [[ "${INSTALL_PROFILE}" == "minimal" ]]; then
  INSTALL_SDXL="${INSTALL_SDXL:-0}"
  INSTALL_WAN5B="${INSTALL_WAN5B:-0}"
  INSTALL_OMNIVOICE="${INSTALL_OMNIVOICE:-0}"
  if [[ -z "${INSTALL_QWEN_IMAGE+x}" ]]; then
    if grep -Eq '^[[:space:]]*single_model:[[:space:]]*true\b' "${PROJECT_DIR}/config/settings.yaml" 2>/dev/null; then
      INSTALL_QWEN_IMAGE=0
    else
      INSTALL_QWEN_IMAGE=1
    fi
  fi
else
  INSTALL_OMNIVOICE="${INSTALL_OMNIVOICE:-1}"
fi

INSTALL_VIDEO_MODELS="${INSTALL_VIDEO_MODELS:-1}"
INSTALL_QWEN_IMAGE="${INSTALL_QWEN_IMAGE:-1}"     # Qwen-Image + Lightning (~21 GB): dự phòng khi Edit lỗi
INSTALL_QWEN_EDIT="${INSTALL_QWEN_EDIT:-1}"       # Qwen-Image-Edit giữ mặt nhân vật (~20 GB)
INSTALL_SDXL="${INSTALL_SDXL:-1}"                 # SDXL (~7 GB): dự phòng cuối cùng cho ảnh
INSTALL_WAN14B="${INSTALL_WAN14B:-1}"             # Wan 2.2 14B I2V + LightX2V (~30 GB): chuyển động đẹp
INSTALL_S2V="${INSTALL_S2V:-1}"                   # Wan 2.2 S2V 14B nhép miệng theo thoại (~17 GB)
INSTALL_WAN5B="${INSTALL_WAN5B:-1}"               # Wan 2.2 5B (~10 GB): tự dùng trên pod yếu
INSTALL_SAGEATTENTION="${INSTALL_SAGEATTENTION:-1}"
PRELOAD_TTS_MODEL="${PRELOAD_TTS_MODEL:-1}"
START_SERVICES="${START_SERVICES:-1}"
UPDATE_COMFYUI="${UPDATE_COMFYUI:-0}"
HF_DOWNLOAD_WORKERS="${HF_DOWNLOAD_WORKERS:-4}"
DISK_WARN_GB="${DISK_WARN_GB:-60}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

mkdir -p "${VENV_ROOT}" "${COMFY_MODELS}" "${LOCAL_COMFY_MODELS}" "${OLLAMA_MODELS}" \
  "${CACHE_ROOT}" "${PERSISTENT_CACHE_ROOT}" "${LOG_DIR}" "${RUN_DIR}" \
  "${DOWNLOAD_DIR}" "${CONFIG_DIR}"

container_disk_free_gb() {
  df --output=avail -BG "${LOCAL_RUNTIME_DIR}" 2>/dev/null | tail -1 | tr -dc '0-9' || echo 0
}

check_container_disk() {
  local free_gb
  free_gb="$(container_disk_free_gb)"
  echo "[INFO] Chế độ lưu trữ: ${STORAGE_MODE}"
  echo "[INFO] Ổ đĩa container còn trống: ${free_gb} GB"
  if (( free_gb > 0 && free_gb < DISK_WARN_GB )); then
    echo "[CẢNH BÁO] Ổ đĩa container chỉ còn ${free_gb} GB trống (< ${DISK_WARN_GB} GB)! Khuyến nghị >= 250 GB." >&2
  fi
}

check_container_disk

wait_for_url() {
  local url="$1" name="$2" attempts="${3:-90}"
  local i
  for ((i=1; i<=attempts; i++)); do
    if curl -fsS --max-time 3 "${url}" >/dev/null 2>&1; then
      echo "[OK] ${name} đã sẵn sàng."
      return 0
    fi
    sleep 2
  done
  echo "[LỖI] ${name} không sẵn sàng sau $((attempts * 2)) giây." >&2
  return 1
}

download_file() {
  local url="$1" target="$2" min_bytes="$3"
  local current_size=0
  if [[ -f "${target}" ]]; then
    current_size="$(stat -c '%s' "${target}" 2>/dev/null || echo 0)"
  fi
  if (( current_size >= min_bytes )); then
    echo "[BỎ QUA] $(basename "${target}") đã có ($((current_size / 1024 / 1024)) MiB)."
    return 0
  fi

  mkdir -p "$(dirname "${target}")"
  echo "[TẢI] $(basename "${target}")"
  curl -fL --retry 8 --retry-delay 5 --continue-at - \
    --output "${target}.part" "${url}"
  current_size="$(stat -c '%s' "${target}.part" 2>/dev/null || echo 0)"
  if (( current_size < min_bytes )); then
    echo "[LỖI] File tải chưa đủ: ${target}.part (${current_size} byte)." >&2
    return 1
  fi
  mv -f "${target}.part" "${target}"
}

# Tải song song danh sách model Hugging Face (dùng hf_transfer nếu có, dự phòng curl).
# Mỗi dòng stdin dạng: repo_id|filename|target_path|min_bytes
download_hf_batch() {
  local batch_label="$1"
  local payload
  payload="$(cat)"
  [[ -n "${payload//[$' \t\r\n']/}" ]] || return 0

  "${STUDIO_VENV}/bin/python" - "${batch_label}" "${HF_DOWNLOAD_WORKERS}" "${DOWNLOAD_DIR}" <<PY
import concurrent.futures
import os
import shutil
import subprocess
import sys
import tempfile
import time

label = sys.argv[1]
workers = max(1, int(sys.argv[2]))
staging_root = os.path.join(sys.argv[3], "hf_staging")
os.makedirs(staging_root, exist_ok=True)

use_hf_transfer = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"
try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None

items = []
for raw in """${payload}""".splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    parts = line.split("|")
    if len(parts) != 4:
        continue
    items.append((parts[0].strip(), parts[1].strip(), parts[2].strip(), int(parts[3].strip())))

if not items:
    raise SystemExit(0)

print(
    f"[INFO] {label}: {len(items)} file, {workers} luồng song song"
    + (" (hf_transfer bật)" if use_hf_transfer else " (huggingface_hub/curl)"),
    flush=True,
)

def fetch_one(item):
    repo_id, filename, target, min_bytes = item
    name = os.path.basename(target)
    if os.path.isfile(target) and os.path.getsize(target) >= min_bytes:
        mib = os.path.getsize(target) // (1024 * 1024)
        print(f"[BỎ QUA] {name} đã có ({mib} MiB).", flush=True)
        return ("skip", name, 0, 0.0)

    os.makedirs(os.path.dirname(target), exist_ok=True)
    t0 = time.monotonic()
    print(f"[TẢI] {name} ({repo_id})", flush=True)

    # Ưu tiên huggingface_hub + hf_transfer vào thư mục tạm (không nhân đôi cache trong HF_HOME).
    if hf_hub_download is not None:
        stage_dir = tempfile.mkdtemp(prefix="hf_", dir=staging_root)
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=stage_dir,
            )
            size = os.path.getsize(downloaded) if os.path.exists(downloaded) else 0
            if size >= min_bytes:
                part = target + ".part"
                shutil.move(downloaded, part)
                os.replace(part, target)
                dt = time.monotonic() - t0
                mib = size / (1024 * 1024)
                speed = mib / max(dt, 0.1)
                print(f"[OK] {name} ({mib:.0f} MiB trong {dt:.1f}s, {speed:.0f} MiB/s)", flush=True)
                return ("ok", name, size, dt)
            print(f"[CẢNH BÁO] {name} tải qua HF chưa đủ kích thước ({size} < {min_bytes}), thử curl...", flush=True)
        except Exception as exc:
            print(f"[CẢNH BÁO] HF tải {name} lỗi ({exc}), chuyển sang curl...", flush=True)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    # Dự phòng curl có resume.
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    part = target + ".part"
    res = subprocess.run(
        ["curl", "-fL", "--retry", "8", "--retry-delay", "5", "--continue-at", "-", "--output", part, url],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    size = os.path.getsize(part) if os.path.isfile(part) else 0
    if res.returncode == 0 and size >= min_bytes:
        os.replace(part, target)
        dt = time.monotonic() - t0
        mib = size / (1024 * 1024)
        print(f"[OK] {name} qua curl ({mib:.0f} MiB trong {dt:.1f}s)", flush=True)
        return ("ok", name, size, dt)
    if os.path.exists(part):
        try:
            os.remove(part)
        except OSError:
            pass
    print(f"[CẢNH BÁO] Không tải được {name}; tool sẽ dùng workflow dự phòng.", file=sys.stderr, flush=True)
    return ("fail", name, 0, time.monotonic() - t0)

t_batch = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    results = list(pool.map(fetch_one, items))

ok_n = sum(1 for r in results if r[0] == "ok")
skip_n = sum(1 for r in results if r[0] == "skip")
fail_n = sum(1 for r in results if r[0] == "fail")
total_mib = sum(r[2] for r in results) / (1024 * 1024)
print(
    f"[TÓM TẮT] {label}: tải {ok_n} ({total_mib:.0f} MiB), bỏ qua {skip_n}, lỗi {fail_n} "
    f"trong {time.monotonic() - t_batch:.1f}s",
    flush=True,
)
PY
}

create_venv() {
  local path="$1"
  if [[ ! -x "${path}/bin/python" ]] || \
     ! "${path}/bin/python" -m pip --version >/dev/null 2>&1; then
    # virtualenv tự mang pip seed phù hợp với Python của RunPod template, tránh
    # lệch phiên bản giữa /usr/local Python 3.11 và apt python3-venv 3.10.
    python3 -m virtualenv --system-site-packages --clear "${path}"
  fi
  "${path}/bin/python" -m pip install --upgrade pip setuptools wheel
}

start_detached() {
  local pid_file="$1" log_file="$2"
  shift 2
  setsid "$@" >"${log_file}" 2>&1 < /dev/null &
  echo "$!" >"${pid_file}"
}

directory_has_files() {
  [[ -n "$(find "$1" -mindepth 1 -print -quit 2>/dev/null)" ]]
}

restore_archive() {
  local archive="$1" destination="$2" label="$3"
  if (( HAS_VOLUME == 0 )); then
    return 0
  fi
  if [[ -s "${archive}" ]] && ! directory_has_files "${destination}"; then
    log "Khôi phục ${label} từ volume cache"
    mkdir -p "${destination}"
    tar -xf "${archive}" -C "${destination}"
  fi
}

save_archive() {
  local source="$1" archive="$2" label="$3"
  if (( HAS_VOLUME == 0 )); then
    return 0
  fi
  log "Lưu ${label} vào volume cache"
  mkdir -p "$(dirname "${archive}")"
  tar -cf "${archive}.part" -C "${source}" .
  mv -f "${archive}.part" "${archive}"
}

# ==============================================================================
step_start "1/8 - Cài gói hệ thống"
need_apt=0
for bin in curl ffmpeg git rclone unzip wget zstd fc-match; do
  if ! command -v "${bin}" >/dev/null 2>&1; then
    need_apt=1
    break
  fi
done
if (( need_apt == 0 )) && [[ ! -d /usr/share/fonts/truetype/noto ]]; then
  need_apt=1
fi
if (( need_apt == 1 )); then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -y
  apt-get install -y --no-install-recommends \
    ca-certificates curl ffmpeg git libsndfile1 python3-pip python3-venv \
    rclone unzip wget zstd fontconfig fonts-noto-core fonts-dejavu-core
else
  echo "[BỎ QUA] Các gói hệ thống đã có đủ."
fi
step_end

# ==============================================================================
step_start "2/8 - Tạo môi trường Python trên container disk"
# Ubuntu 24.04 (PEP 668) chặn pip vào Python hệ thống -> thử lại với --break-system-packages.
if ! python3 -m virtualenv --version >/dev/null 2>&1; then
  python3 -m pip install --upgrade virtualenv || \
    python3 -m pip install --break-system-packages --upgrade virtualenv
fi
create_venv "${STUDIO_VENV}"
create_venv "${COMFY_VENV}"

"${STUDIO_VENV}/bin/python" -m pip install -r "${PROJECT_DIR}/requirements.txt"
STUDIO_EXTRA_PKGS=(accelerate huggingface_hub sentencepiece soundfile transformers)
if [[ "${INSTALL_OMNIVOICE}" == "1" ]]; then
  STUDIO_EXTRA_PKGS+=(omnivoice)
fi
"${STUDIO_VENV}/bin/python" -m pip install "${STUDIO_EXTRA_PKGS[@]}"

# Cài hf_transfer (tùy chọn) để tải model Hugging Face tốc độ cao trên RunPod.
if ! "${STUDIO_VENV}/bin/python" -c 'import hf_transfer' >/dev/null 2>&1; then
  "${STUDIO_VENV}/bin/python" -m pip install hf_transfer || \
    echo "[INFO] Không cài được hf_transfer; dùng tải chuẩn của huggingface_hub."
fi
if "${STUDIO_VENV}/bin/python" -c 'import hf_transfer' >/dev/null 2>&1; then
  export HF_HUB_ENABLE_HF_TRANSFER=1
  echo "[OK] Đã bật HF_HUB_ENABLE_HF_TRANSFER=1"
else
  export HF_HUB_ENABLE_HF_TRANSFER=0
fi

# Tận dụng PyTorch/CUDA có sẵn trong RunPod PyTorch Template. Nếu template không
# có PyTorch CUDA, chỉ khi đó mới tải wheel CUDA vào hai venv.
if ! python3 -c 'import torch; assert torch.cuda.is_available()' >/dev/null 2>&1; then
  log "Không thấy PyTorch CUDA của template; cài wheel CUDA"
  "${STUDIO_VENV}/bin/python" -m pip install torch torchvision torchaudio --index-url "${TORCH_INDEX_URL}"
  "${COMFY_VENV}/bin/python" -m pip install torch torchvision torchaudio --index-url "${TORCH_INDEX_URL}"
fi

"${STUDIO_VENV}/bin/python" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("PyTorch không nhận GPU CUDA. Hãy dùng RunPod PyTorch Template phù hợp.")
print(f"[OK] PyTorch {torch.__version__}; GPU: {torch.cuda.get_device_name(0)}")
PY
step_end

# ==============================================================================
step_start "3/8 - Cài Ollama và tải model LLM/VLM"
if [[ ! -x "${OLLAMA_HOME}/bin/ollama" ]]; then
  case "$(uname -m)" in
    x86_64) ollama_arch="amd64" ;;
    aarch64|arm64) ollama_arch="arm64" ;;
    *) echo "Kiến trúc CPU không hỗ trợ Ollama: $(uname -m)" >&2; exit 1 ;;
  esac
  ollama_archive="${DOWNLOAD_DIR}/ollama-linux-${ollama_arch}.tar.zst"
  download_file \
    "https://ollama.com/download/ollama-linux-${ollama_arch}.tar.zst" \
    "${ollama_archive}" 50000000
  mkdir -p "${OLLAMA_HOME}"
  tar --zstd -xf "${ollama_archive}" -C "${OLLAMA_HOME}"
  rm -f "${ollama_archive}"
else
  echo "[BỎ QUA] Ollama đã cài tại ${OLLAMA_HOME}."
fi
"${OLLAMA_HOME}/bin/ollama" --version

if (( HAS_VOLUME == 1 )); then
  restore_archive "${OLLAMA_ARCHIVE}" "${OLLAMA_MODELS}" "Ollama model"
  if ! directory_has_files "${OLLAMA_MODELS}" && \
     [[ -d "${LEGACY_OLLAMA_MODELS}" ]] && directory_has_files "${LEGACY_OLLAMA_MODELS}"; then
    log "Khôi phục lần tải Ollama dở trước đó từ volume"
    cp -r "${LEGACY_OLLAMA_MODELS}/." "${OLLAMA_MODELS}/"
    chmod -R u+rwX "${OLLAMA_MODELS}"
  fi
fi

# Luôn khởi động lại tiến trình Ollama do setup quản lý qua start_services.sh để chắc chắn dùng model local.
RESTART_OLLAMA=1 OLLAMA_HOME="${OLLAMA_HOME}" OLLAMA_MODELS="${OLLAMA_MODELS}" \
  RUN_DIR="${RUN_DIR}" LOG_DIR="${LOG_DIR}" AI_STUDIO_LOCAL_HOME="${LOCAL_RUNTIME_DIR}" \
  AI_STUDIO_HOME="${RUNTIME_DIR}" CODE_DIR="${PROJECT_DIR}" \
  bash "${SCRIPT_DIR}/start_services.sh" --only ollama

# Model Ollama: bản mặc định + bản của mức chất lượng ứng với VRAM/RAM pod này (quality.tiers).
mapfile -t OLLAMA_WANTED < <("${STUDIO_VENV}/bin/python" - "${PROJECT_DIR}/config/settings.yaml" "${PROJECT_DIR}" <<'PY'
import sys, yaml
sys.path.insert(0, sys.argv[2])
with open(sys.argv[1], encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
try:
    from core.hardware import detect, ollama_models_wanted, pick_quality
    hw = detect()
    print(f"[INFO] Pod {hw.get('gpu')} {hw.get('vram_gb')} GB VRAM, RAM {hw.get('ram_gb')} GB, "
          f"Disk trống {hw.get('disk_free_gb')} GB -> mức '{pick_quality(cfg, hw)[0]}'", file=sys.stderr)
    for name in ollama_models_wanted(cfg, hw):
        print(name)
except Exception as exc:
    print(f"[CẢNH BÁO] Không xác định được mức chất lượng: {exc}", file=sys.stderr)
    print(cfg["ollama"]["model"])
    if cfg["ollama"].get("vision_model"):
        print(cfg["ollama"]["vision_model"])
PY
)
for model_name in "${OLLAMA_WANTED[@]}"; do
  if ! "${OLLAMA_HOME}/bin/ollama" list | awk 'NR > 1 {print $1}' | grep -Fxq "${model_name}"; then
    log "Tải model Ollama ${model_name}"
    "${OLLAMA_HOME}/bin/ollama" pull "${model_name}" || \
      echo "[CẢNH BÁO] Không tải được ${model_name}." >&2
  else
    echo "[BỎ QUA] Ollama model ${model_name} đã có."
  fi
done
if (( HAS_VOLUME == 1 )); then
  OLLAMA_MARKER_VALUE="$(printf '%s,' "${OLLAMA_WANTED[@]}")"
  if [[ ! -s "${OLLAMA_ARCHIVE}" ]] || \
     [[ "$(cat "${OLLAMA_ARCHIVE_MARKER}" 2>/dev/null || true)" != "${OLLAMA_MARKER_VALUE}" ]]; then
    save_archive "${OLLAMA_MODELS}" "${OLLAMA_ARCHIVE}" "Ollama models ${OLLAMA_MARKER_VALUE}"
    printf '%s\n' "${OLLAMA_MARKER_VALUE}" >"${OLLAMA_ARCHIVE_MARKER}"
  fi
fi
step_end

# ==============================================================================
step_start "4/8 - Cài ComfyUI trên container disk"
if [[ ! -d "${COMFY_DIR}/.git" ]]; then
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFY_DIR}"
elif [[ "${UPDATE_COMFYUI}" == "1" ]]; then
  git -C "${COMFY_DIR}" pull --ff-only
else
  echo "[BỎ QUA] ComfyUI đã có tại ${COMFY_DIR}."
fi
"${COMFY_VENV}/bin/python" -m pip install -r "${COMFY_DIR}/requirements.txt"

# comfy-kitchen mới dùng annotation list[int] trong torch.library.custom_op.
# PyTorch chỉ hỗ trợ kiểu này từ 2.7; template PyTorch 2.4 sẽ làm ComfyUI crash.
# GPU Blackwell (RTX PRO 4000/6000, RTX 50xx: sm_120) cần bản build CUDA 12.8 có
# kernel sm_120; bản cu126 dù >= 2.7 vẫn báo "no kernel image" nên cũng phải nâng.
if ! "${COMFY_VENV}/bin/python" - <<'PY'
import torch
parts = torch.__version__.split("+", 1)[0].split(".")
ok = tuple(map(int, parts[:2])) >= (2, 7)
if ok and torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    compatible = False
    for a in torch.cuda.get_arch_list():
        digits = "".join(ch for ch in a.split("_", 1)[-1] if ch.isdigit())
        if len(digits) >= 2 and int(digits[:-1]) == major and int(digits[-1]) <= minor:
            compatible = True
    if not compatible:
        print(f"[INFO] PyTorch {torch.__version__} thiếu kernel {arch} cho GPU này")
        ok = False
raise SystemExit(0 if ok else 1)
PY
then
  log "Nâng riêng ComfyUI lên PyTorch 2.7.1 CUDA 12.8"
  "${COMFY_VENV}/bin/python" -m pip install --upgrade \
    torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
    --index-url https://download.pytorch.org/whl/cu128
fi
"${COMFY_VENV}/bin/python" - <<'PY'
import torch, comfy_kitchen
assert torch.cuda.is_available(), "ComfyUI PyTorch không nhận CUDA"
(torch.ones(4, device="cuda") * 2).sum().item()
free, total = torch.cuda.mem_get_info()
print(f"[OK] ComfyUI PyTorch {torch.__version__}; GPU {torch.cuda.get_device_name(0)} "
      f"{total / 2**30:.0f} GB; comfy-kitchen import thành công")
if total < 30 * 2**30:
    print("[INFO] GPU < 30 GB: giữ ollama.model qwen2.5:14b và motion.model wan22_5b")
PY

# Cài SageAttention (pip wheel; bỏ qua nếu thất bại) để tăng tốc Wan 2.2 / Qwen trên GPU >= sm_89.
if [[ "${INSTALL_SAGEATTENTION}" == "1" ]] && ! "${COMFY_VENV}/bin/python" -c 'import sageattention' >/dev/null 2>&1; then
  echo "[INFO] Cài sageattention (pip wheel; bỏ qua nếu thất bại)..."
  "${COMFY_VENV}/bin/python" -m pip install --only-binary=sageattention sageattention || \
    echo "[INFO] Không cài được wheel sageattention; ComfyUI sẽ chạy attention chuẩn."
fi

STUDIO_SITE_PACKAGES="$("${STUDIO_VENV}/bin/python" - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)"
INSTALL_OMNIVOICE="${INSTALL_OMNIVOICE}" PYTHONPATH="${STUDIO_SITE_PACKAGES}" "${COMFY_VENV}/bin/python" - <<'PY'
import os, torch, torchaudio, transformers
assert torch.cuda.is_available(), "Pipeline chính không nhận CUDA"
extra = ""
if os.environ.get("INSTALL_OMNIVOICE", "1") == "1":
    from omnivoice import OmniVoice  # noqa: F401
    extra = "; OmniVoice import thành công"
print(
    f"[OK] Pipeline PyTorch {torch.__version__}; "
    f"Torchaudio {torchaudio.__version__}; Transformers {transformers.__version__}{extra}"
)
PY
step_end

# ==============================================================================
step_start "5/8 - Tải song song model tạo ảnh"
IMAGE_BATCH=""
if [[ "${INSTALL_SDXL}" == "1" ]]; then
  IMAGE_BATCH+=$'stabilityai/stable-diffusion-xl-base-1.0|sd_xl_base_1.0.safetensors|'"${COMFY_MODELS}/checkpoints/sd_xl_base_1.0.safetensors|5000000000"$'\n'
  IMAGE_BATCH+=$'goofyai/3d_render_style_xl|3d_render_style_xl.safetensors|'"${COMFY_MODELS}/loras/3d_render_style_xl.safetensors|80000000"$'\n'
fi
if [[ "${INSTALL_QWEN_IMAGE}" == "1" || "${INSTALL_QWEN_EDIT}" == "1" ]]; then
  IMAGE_BATCH+=$'Comfy-Org/Qwen-Image_ComfyUI|split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors|'"${COMFY_MODELS}/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors|7000000000"$'\n'
  IMAGE_BATCH+=$'Comfy-Org/Qwen-Image_ComfyUI|split_files/vae/qwen_image_vae.safetensors|'"${COMFY_MODELS}/vae/qwen_image_vae.safetensors|200000000"$'\n'
fi
if [[ "${INSTALL_QWEN_IMAGE}" == "1" ]]; then
  IMAGE_BATCH+=$'Comfy-Org/Qwen-Image_ComfyUI|split_files/diffusion_models/qwen_image_fp8_e4m3fn.safetensors|'"${COMFY_MODELS}/diffusion_models/qwen_image_fp8_e4m3fn.safetensors|15000000000"$'\n'
  IMAGE_BATCH+=$'lightx2v/Qwen-Image-Lightning|Qwen-Image-Lightning-8steps-V1.0.safetensors|'"${COMFY_MODELS}/loras/Qwen-Image-Lightning-8steps-V1.0.safetensors|500000000"$'\n'
fi
if [[ "${INSTALL_QWEN_EDIT}" == "1" ]]; then
  IMAGE_BATCH+=$'Comfy-Org/Qwen-Image-Edit_ComfyUI|split_files/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors|'"${COMFY_MODELS}/diffusion_models/qwen_image_edit_2509_fp8_e4m3fn.safetensors|15000000000"$'\n'
  IMAGE_BATCH+=$'lightx2v/Qwen-Image-Lightning|Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors|'"${COMFY_MODELS}/loras/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors|300000000"$'\n'
fi
printf '%s' "${IMAGE_BATCH}" | download_hf_batch "Model tạo ảnh"
step_end

# ==============================================================================
step_start "6/8 - Tải song song model Wan 2.2 tạo animation"
if [[ "${INSTALL_VIDEO_MODELS}" == "1" ]]; then
  VIDEO_BATCH=""
  VIDEO_BATCH+=$'Comfy-Org/Wan_2.1_ComfyUI_repackaged|split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors|'"${COMFY_MODELS}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors|5000000000"$'\n'
  if [[ "${INSTALL_WAN5B}" == "1" ]]; then
    VIDEO_BATCH+=$'Comfy-Org/Wan_2.2_ComfyUI_Repackaged|split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors|'"${COMFY_MODELS}/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors|8000000000"$'\n'
    VIDEO_BATCH+=$'Comfy-Org/Wan_2.2_ComfyUI_Repackaged|split_files/vae/wan2.2_vae.safetensors|'"${COMFY_MODELS}/vae/wan2.2_vae.safetensors|1000000000"$'\n'
  fi
  if [[ "${INSTALL_WAN14B}" == "1" || "${INSTALL_S2V}" == "1" ]]; then
    VIDEO_BATCH+=$'Comfy-Org/Wan_2.1_ComfyUI_repackaged|split_files/vae/wan_2.1_vae.safetensors|'"${COMFY_MODELS}/vae/wan_2.1_vae.safetensors|200000000"$'\n'
  fi
  if [[ "${INSTALL_S2V}" == "1" ]]; then
    VIDEO_BATCH+=$'Comfy-Org/Wan_2.2_ComfyUI_Repackaged|split_files/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors|'"${COMFY_MODELS}/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors|10000000000"$'\n'
    VIDEO_BATCH+=$'Comfy-Org/Wan_2.2_ComfyUI_Repackaged|split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors|'"${COMFY_MODELS}/audio_encoders/wav2vec2_large_english_fp16.safetensors|300000000"$'\n'
    VIDEO_BATCH+=$'Comfy-Org/Wan_2.2_ComfyUI_Repackaged|split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors|'"${COMFY_MODELS}/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors|100000000"$'\n'
  fi
  if [[ "${INSTALL_WAN14B}" == "1" ]]; then
    for f in wan2.2_i2v_high_noise_14B_fp8_scaled wan2.2_i2v_low_noise_14B_fp8_scaled; do
      VIDEO_BATCH+=$'Comfy-Org/Wan_2.2_ComfyUI_Repackaged|split_files/diffusion_models/'"${f}.safetensors|${COMFY_MODELS}/diffusion_models/${f}.safetensors|10000000000"$'\n'
    done
    for f in wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise; do
      VIDEO_BATCH+=$'Comfy-Org/Wan_2.2_ComfyUI_Repackaged|split_files/loras/'"${f}.safetensors|${COMFY_MODELS}/loras/${f}.safetensors|100000000"$'\n'
    done
  fi
  printf '%s' "${VIDEO_BATCH}" | download_hf_batch "Model Wan 2.2"
else
  echo "[BỎ QUA] Model video (INSTALL_VIDEO_MODELS=0)."
fi
step_end

# ==============================================================================
step_start "7/8 - Chuẩn bị TTS, VieNeu-TTS, rclone và thư mục dự án"
if [[ "${PRELOAD_TTS_MODEL}" == "1" ]]; then
  TTS_MODEL="$(INSTALL_OMNIVOICE="${INSTALL_OMNIVOICE}" "${STUDIO_VENV}/bin/python" - "${PROJECT_DIR}/config/settings.yaml" <<'PY'
import os, sys, yaml
with open(sys.argv[1], encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
models = []
if os.environ.get("INSTALL_OMNIVOICE", "1") == "1":
    tts_id = (cfg.get("tts") or {}).get("model_id")
    if tts_id:
        models.append(tts_id)
if cfg.get("asr", {}).get("enabled", True):
    asr_id = cfg["asr"].get("model_id", "vinai/PhoWhisper-large")
    for mid in [asr_id] + list(cfg["asr"].get("fallback_model_ids") or []):
        if mid and mid not in models:
            models.append(mid)
print(",".join(models))
PY
)"
  restore_archive "${HF_ARCHIVE}" "${HF_HOME}" "Hugging Face/TTS cache"
  if [[ -n "${TTS_MODEL}" ]]; then
    "${STUDIO_VENV}/bin/python" - "${TTS_MODEL}" "${HF_DOWNLOAD_WORKERS}" <<'PY'
import concurrent.futures
import sys
from huggingface_hub import snapshot_download

repos = [r.strip() for r in sys.argv[1].split(",") if r.strip()]
workers = max(1, min(len(repos), int(sys.argv[2])))

def dl(repo):
    print(f"Đang chuẩn bị model {repo}...", flush=True)
    try:
        snapshot_download(repo_id=repo)
        print(f"[OK] Sẵn sàng model {repo}", flush=True)
    except Exception as exc:
        print(f"[CẢNH BÁO] Không tải được {repo}: {exc}", flush=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    list(pool.map(dl, repos))
PY
    if (( HAS_VOLUME == 1 )); then
      if [[ ! -s "${HF_ARCHIVE}" ]] || \
         [[ "$(cat "${HF_ARCHIVE_MARKER}" 2>/dev/null || true)" != "${TTS_MODEL}" ]]; then
        save_archive "${HF_HOME}" "${HF_ARCHIVE}" "TTS model ${TTS_MODEL}"
        printf '%s\n' "${TTS_MODEL}" >"${HF_ARCHIVE_MARKER}"
      fi
    fi
  fi
fi

# Gọi pod/setup_vieneu.sh nếu có (Workstream B - VieNeu-TTS v3 Turbo trong venv riêng).
if [[ -f "${SCRIPT_DIR}/setup_vieneu.sh" ]]; then
  log "Chạy pod/setup_vieneu.sh (VieNeu-TTS -> ${VIENEU_VENV})"
  VIENEU_VENV="${VIENEU_VENV}" STUDIO_VENV="${STUDIO_VENV}" COMFY_VENV="${COMFY_VENV}" \
    bash "${SCRIPT_DIR}/setup_vieneu.sh" || \
    echo "[CẢNH BÁO] pod/setup_vieneu.sh gặp lỗi; tool sẽ dùng TTS dự phòng." >&2
fi

# rclone.conf: ưu tiên thư mục tool, sau đó /root/.config/rclone/rclone.conf và /workspace/rclone.conf.
for rclone_src in \
  "${PROJECT_DIR}/rclone.conf" \
  "/root/.config/rclone/rclone.conf" \
  "${WORKSPACE_ROOT}/rclone.conf"; do
  if [[ -f "${rclone_src}" ]]; then
    mkdir -p /root/.config/rclone
    if [[ "${rclone_src}" != "/root/.config/rclone/rclone.conf" ]]; then
      install -m 600 "${rclone_src}" /root/.config/rclone/rclone.conf
    fi
    if [[ "${rclone_src}" != "${PROJECT_DIR}/rclone.conf" && ! -f "${PROJECT_DIR}/rclone.conf" ]]; then
      cp "${rclone_src}" "${PROJECT_DIR}/rclone.conf" 2>/dev/null || true
      chmod 600 "${PROJECT_DIR}/rclone.conf" 2>/dev/null || true
    fi
    echo "[OK] Dùng rclone.conf từ ${rclone_src}"
    break
  fi
done

# Thư mục dự án:
# - Có volume tại /workspace: liên kết projects/ -> /workspace/video_studio_projects để giữ qua Stop.
# - Chỉ có container disk: giữ projects/ trực tiếp trên container disk (${PROJECT_DIR}/projects),
#   trạng thái bền vững được đồng bộ với Google Drive qua push_state/pull_state.
if (( HAS_VOLUME == 1 )) && [[ "${PROJECT_DIR}" != "${WORKSPACE_ROOT}"/* ]]; then
  DATA_PROJECTS="${WORKSPACE_ROOT}/video_studio_projects"
  mkdir -p "${DATA_PROJECTS}"
  if [[ ! -L "${PROJECT_DIR}/projects" ]]; then
    if [[ -d "${PROJECT_DIR}/projects" ]]; then
      cp -r "${PROJECT_DIR}/projects/." "${DATA_PROJECTS}/"
      rm -rf "${PROJECT_DIR}/projects"
    fi
    ln -s "${DATA_PROJECTS}" "${PROJECT_DIR}/projects"
  fi
  echo "[OK] Dự án lưu trên volume: ${DATA_PROJECTS} (liên kết tại ${PROJECT_DIR}/projects)"
else
  mkdir -p "${PROJECT_DIR}/projects"
  echo "[OK] Dự án lưu trên container disk: ${PROJECT_DIR}/projects (đồng bộ trạng thái qua Google Drive)"
fi

# Ghi env.sh lên cả local runtime (luôn tồn tại) và RUNTIME_DIR (nếu dùng volume).
write_env_sh() {
  local target="$1"
  mkdir -p "$(dirname "${target}")"
  cat >"${target}" <<EOF
export CODE_DIR="${PROJECT_DIR}"
export AI_STUDIO_HOME="${RUNTIME_DIR}"
export AI_STUDIO_LOCAL_HOME="${LOCAL_RUNTIME_DIR}"
export AI_STUDIO_HAS_VOLUME="${HAS_VOLUME}"
export VIENEU_VENV="${VIENEU_VENV}"
export AI_STUDIO_VIENEU_VENV="${VIENEU_VENV}"
export HF_HOME="${HF_HOME}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export TORCH_HOME="${TORCH_HOME}"
export PIP_NO_CACHE_DIR=1
export UV_CACHE_DIR="${UV_CACHE_DIR}"
export OLLAMA_HOME="${OLLAMA_HOME}"
export OLLAMA_MODELS="${OLLAMA_MODELS}"
export PATH="${OLLAMA_HOME}/bin:\${PATH}"
export LD_LIBRARY_PATH="${OLLAMA_HOME}/lib/ollama:\${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${STUDIO_SITE_PACKAGES}:\${PYTHONPATH:-}"
export AI_STUDIO_PYTHON="${COMFY_VENV}/bin/python"
export COMFY_VENV="${COMFY_VENV}"
export COMFYUI_DIR="${COMFY_DIR}"
export CONFIG_DIR="${CONFIG_DIR}"
export LOG_DIR="${LOG_DIR}"
export RUN_DIR="${RUN_DIR}"
EOF
}
write_env_sh "${LOCAL_RUNTIME_DIR}/env.sh"
if [[ "${RUNTIME_DIR}" != "${LOCAL_RUNTIME_DIR}" ]]; then
  write_env_sh "${RUNTIME_DIR}/env.sh"
fi

# Nếu dùng volume, chép model hay dùng sang ổ container để nạp nhanh hơn (như trước).
# Nếu chỉ dùng container disk, COMFY_MODELS đã nằm sẵn tại LOCAL_COMFY_MODELS -> không cần chép!
MODEL_BASE="${COMFY_MODELS}"
if (( HAS_VOLUME == 1 )) && [[ "${LOCAL_MODEL_CACHE:-1}" != "0" ]] && [[ "${COMFY_MODELS}" != "${LOCAL_COMFY_MODELS}" ]]; then
  log "Chép model hay dùng từ volume sang ổ container (đọc nhanh hơn volume)"
  mkdir -p "${LOCAL_COMFY_MODELS}"
  reserve=$(( ${LOCAL_MODEL_CACHE_RESERVE_GB:-8} * 1024 * 1024 * 1024 ))
  mapfile -t model_files < <(
    cd "${COMFY_MODELS}" && {
      for pattern in text_encoders/qwen_2.5_vl*.safetensors diffusion_models/qwen_image_edit*.safetensors \
        vae/qwen_image*.safetensors loras/Qwen-Image*.safetensors text_encoders/umt5*.safetensors \
        diffusion_models/wan2.2_i2v_high*.safetensors diffusion_models/wan2.2_i2v_low*.safetensors \
        loras/wan2.2*.safetensors vae/wan_2.1*.safetensors diffusion_models/wan2.2_s2v*.safetensors \
        audio_encoders/*.safetensors diffusion_models/qwen_image_fp8*.safetensors \
        diffusion_models/wan2.2_ti2v*.safetensors vae/wan2.2*.safetensors; do
        for f in ${pattern}; do [[ -f "${f}" ]] && echo "${f}"; done
      done
      find . -type f -name '*.safetensors' | sed 's|^\./||'
    }
  )
  declare -A seen_model=()
  for rel in "${model_files[@]}"; do
    [[ -n "${rel}" && -z "${seen_model[$rel]:-}" ]] || continue
    seen_model[$rel]=1
    src="${COMFY_MODELS}/${rel}"
    dst="${LOCAL_COMFY_MODELS}/${rel}"
    [[ -f "${src}" ]] || continue
    mkdir -p "$(dirname "${dst}")"
    size="$(stat -c %s "${src}")"
    if [[ -f "${dst}" && ! -L "${dst}" ]] && [[ "$(stat -c %s "${dst}")" == "${size}" ]]; then
      continue
    fi
    avail="$(df --output=avail -B1 "${LOCAL_COMFY_MODELS}" | tail -1 | tr -d ' ')"
    if (( avail - size > reserve )); then
      rm -f "${dst}" "${dst}.part"
      # /workspace cùng ổ với container (không có volume thật): hard link, không tốn thêm chỗ.
      if [[ "$(stat -c %d "${COMFY_MODELS}")" == "$(stat -c %d "${LOCAL_COMFY_MODELS}")" ]] && ln -f "${src}" "${dst}" 2>/dev/null; then
        echo "[HARDLINK] ${rel}"
        continue
      fi
      if cp "${src}" "${dst}.part" && mv -f "${dst}.part" "${dst}"; then
        echo "[CHÉP] ${rel} ($((size / 1024 / 1024)) MiB)"
        continue
      fi
      rm -f "${dst}.part"
    fi
    [[ -L "${dst}" ]] || { rm -f "${dst}"; ln -s "${src}" "${dst}"; echo "[LIÊN KẾT] ${rel} (ổ container không đủ chỗ, đọc từ volume)"; }
  done
  MODEL_BASE="${LOCAL_COMFY_MODELS}"
fi

cat >"${CONFIG_DIR}/extra_model_paths.yaml" <<YAML
ai_video_studio:
  base_path: ${MODEL_BASE}
  checkpoints: checkpoints
  diffusion_models: diffusion_models
  text_encoders: text_encoders
  vae: vae
  clip_vision: clip_vision
  audio_encoders: audio_encoders
  loras: loras
YAML
step_end

# ==============================================================================
step_start "8/8 - Khởi động ComfyUI và kiểm tra tổng thể"
if [[ "${START_SERVICES}" == "1" ]]; then
  AI_STUDIO_LOCAL_HOME="${LOCAL_RUNTIME_DIR}" AI_STUDIO_HOME="${RUNTIME_DIR}" \
    CODE_DIR="${PROJECT_DIR}" bash "${SCRIPT_DIR}/start_services.sh"

  curl -fsS http://127.0.0.1:8188/object_info >"${RUN_DIR}/comfyui_object_info.json"
  for node in WanImageToVideo TextEncodeQwenImageEditPlus ModelSamplingAuraFlow WanSoundImageToVideo WanSoundImageToVideoExtend AudioEncoderLoader; do
    if ! grep -q "\"${node}\"" "${RUN_DIR}/comfyui_object_info.json"; then
      echo "[CẢNH BÁO] ComfyUI thiếu node ${node}. Cập nhật: UPDATE_COMFYUI=1 bash setup.sh" >&2
    fi
  done

  (cd "${PROJECT_DIR}" && source "${LOCAL_RUNTIME_DIR}/env.sh" && "${COMFY_VENV}/bin/python" studio.py check) || \
    echo "[CẢNH BÁO] Một số thành phần chưa sẵn sàng (xem danh sách trên); tool sẽ dùng phương án dự phòng."
else
  echo "[BỎ QUA] START_SERVICES=0 - hãy gọi 'bash pod/start_services.sh' để bật Ollama & ComfyUI."
fi
step_end

TOTAL_SECS=$(( $(date +%s) - SETUP_START_TS ))
FINAL_FREE_GB="$(container_disk_free_gb)"

echo
echo "============================================================"
echo "CÀI ĐẶT HOÀN TẤT - TỔNG KẾT THỜI GIAN"
for i in "${!STEP_NAMES[@]}"; do
  printf '  %-52s : %s\n' "${STEP_NAMES[$i]}" "$(format_elapsed "${STEP_SECS[$i]}")"
done
echo "------------------------------------------------------------"
printf '  %-52s : %s\n' "TỔNG THỜI GIAN" "$(format_elapsed "${TOTAL_SECS}")"
echo "------------------------------------------------------------"
echo "Chế độ lưu trữ     : ${STORAGE_MODE}"
echo "Project            : ${PROJECT_DIR}"
echo "Runtime            : ${RUNTIME_DIR}"
echo "Local runtime      : ${LOCAL_RUNTIME_DIR}"
echo "Log                : ${LOG_DIR}"
echo "Ổ container trống  : ${FINAL_FREE_GB} GB"
if (( FINAL_FREE_GB > 0 && FINAL_FREE_GB < DISK_WARN_GB )); then
  echo "[CẢNH BÁO] Ổ đĩa container còn dưới ${DISK_WARN_GB} GB (${FINAL_FREE_GB} GB)!"
fi
echo
echo "Sử dụng:"
echo "  cd \"${PROJECT_DIR}\""
echo "  bash run.sh new \"Ten bo truyen\"        # tạo dự án, chép chương vào projects/<ten>/chapters/"
echo "  bash run.sh run ten_bo_truyen           # chạy toàn bộ"
echo "  bash run.sh status ten_bo_truyen        # xem tiến độ"
echo "============================================================"
