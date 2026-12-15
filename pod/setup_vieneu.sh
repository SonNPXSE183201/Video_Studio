#!/usr/bin/env bash
# Cài đặt môi trường cô lập cho VieNeu-TTS v3 Turbo trên RunPod (container disk).
# Tách hoàn toàn torch/transformers khỏi ComfyUI (/opt/vieneu-venv).
#
# Script chạy lại nhiều lần (idempotent): venv, gói đúng phiên bản và cache model
# đã tồn tại sẽ được bỏ qua.
#
# Biến môi trường tùy chọn:
#   VIENEU_VENV          Đường dẫn venv (mặc định: /opt/vieneu-venv)
#   VIENEU_CACHE_DIR     Thư mục cache HuggingFace (mặc định: ${HF_HOME:-/opt/ai-video-studio-runtime/cache/huggingface})
#   TORCH_INDEX_URL      PyTorch wheel index (mặc định: https://download.pytorch.org/whl/cu128)
#   PRELOAD_PHOWHISPER   1 = tải sẵn vinai/PhoWhisper-large vào cache (mặc định: 1)
#   FORCE_REINSTALL      1 = cài lại gói dù đã đúng phiên bản (mặc định: 0)
#   SKIP_APT             1 = bỏ qua kiểm tra apt-get (mặc định: 0)

set -Eeuo pipefail
IFS=$'\n\t'

VIENEU_VENV="${AI_STUDIO_VIENEU_VENV:-${VIENEU_VENV:-/opt/vieneu-venv}}"
CACHE_DIR="${VIENEU_CACHE_DIR:-${HF_HOME:-${AI_STUDIO_LOCAL_HOME:-/opt/ai-video-studio-runtime}/cache/huggingface}}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
PRELOAD_PHOWHISPER="${PRELOAD_PHOWHISPER:-1}"
FORCE_REINSTALL="${FORCE_REINSTALL:-0}"
SKIP_APT="${SKIP_APT:-0}"

# Phiên bản ghim khớp Audio_Studio (requirements.txt + pod/setup_pod.sh)
TORCH_VER="2.8.0"
TORCHAUDIO_VER="2.8.0"
VIENEU_VER="3.8.5"
TRANSFORMERS_VER="4.57.6"

export HF_HOME="${CACHE_DIR}"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export HF_HUB_ENABLE_HF_TRANSFER=0
export TOKENIZERS_PARALLELISM=false
export PIP_NO_CACHE_DIR=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { printf '\n[VIENEU-SETUP %s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

# ------------------------------------------------------------------ 1. Hệ thống
if [[ "${SKIP_APT}" != "1" ]] && command -v apt-get >/dev/null 2>&1; then
  need_apt=()
  dpkg -s libsndfile1 >/dev/null 2>&1 || need_apt+=(libsndfile1)
  command -v ffmpeg >/dev/null 2>&1 || need_apt+=(ffmpeg)
  if (( ${#need_apt[@]} > 0 )); then
    log "1/4 - Cài gói hệ thống còn thiếu: ${need_apt[*]}"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -y >/dev/null
    apt-get install -y --no-install-recommends "${need_apt[@]}" >/dev/null
  else
    log "1/4 - Gói hệ thống (libsndfile1, ffmpeg) đã sẵn sàng [BỎ QUA]"
  fi
else
  log "1/4 - Bỏ qua bước apt-get"
fi

# ------------------------------------------------------------------ 2. Venv cô lập
log "2/4 - Chuẩn bị venv cô lập: ${VIENEU_VENV}"
mkdir -p "$(dirname "${VIENEU_VENV}")" "${CACHE_DIR}" "${HUGGINGFACE_HUB_CACHE}"

if [[ ! -x "${VIENEU_VENV}/bin/python" ]] || \
   ! "${VIENEU_VENV}/bin/python" -m pip --version >/dev/null 2>&1; then
  # Không dùng --system-site-packages để tránh đụng torch/transformers của ComfyUI hoặc template.
  if python3 -m venv "${VIENEU_VENV}" 2>/dev/null; then
    true
  else
    python3 -m pip install -q --upgrade virtualenv || \
      python3 -m pip install -q --break-system-packages --upgrade virtualenv
    python3 -m virtualenv --clear "${VIENEU_VENV}"
  fi
  "${VIENEU_VENV}/bin/python" -m pip install -q --upgrade pip setuptools wheel
else
  echo "[BỎ QUA] Venv ${VIENEU_VENV} đã tồn tại."
fi

# ------------------------------------------------------------------ 3. Gói Python ghim phiên bản
pkgs_ready() {
  "${VIENEU_VENV}/bin/python" - "${TORCH_VER}" "${TORCHAUDIO_VER}" "${VIENEU_VER}" "${TRANSFORMERS_VER}" <<'PY'
import importlib.metadata as md
import sys

want_torch, want_ta, want_vieneu, want_tf = sys.argv[1:5]

def ver(pkg):
    return md.version(pkg)

try:
    assert ver("torch").split("+")[0] == want_torch
    assert ver("torchaudio").split("+")[0] == want_ta
    assert ver("vieneu") == want_vieneu
    assert ver("transformers") == want_tf
    for req in ("numpy", "soundfile", "scipy", "safetensors", "accelerate", "sentencepiece", "huggingface-hub"):
        ver(req)
except Exception:
    sys.exit(1)
sys.exit(0)
PY
}

if [[ "${FORCE_REINSTALL}" == "1" ]] || ! pkgs_ready; then
  log "3/4 - Cài gói VieNeu-TTS ghim phiên bản (torch==${TORCH_VER}+cu128, vieneu==${VIENEU_VER}, transformers==${TRANSFORMERS_VER})"
  "${VIENEU_VENV}/bin/python" -m pip install -q \
    "torch==${TORCH_VER}" "torchaudio==${TORCHAUDIO_VER}" \
    --index-url "${TORCH_INDEX_URL}"
  "${VIENEU_VENV}/bin/python" -m pip install -q \
    "numpy>=1.24" "soundfile>=0.12.1" "scipy>=1.10" \
    "vieneu==${VIENEU_VER}" \
    "transformers==${TRANSFORMERS_VER}" \
    safetensors accelerate sentencepiece huggingface_hub
  "${VIENEU_VENV}/bin/python" -m pip uninstall -y -q omnivoice 2>/dev/null || true
else
  log "3/4 - Các gói Python trong ${VIENEU_VENV} đã khớp phiên bản ghim [BỎ QUA]"
fi

"${VIENEU_VENV}/bin/python" - <<'PY'
import json, os, torch, transformers, vieneu

cuda_ok = torch.cuda.is_available()
gpu_info = torch.cuda.get_device_name(0) if cuda_ok else "CPU (ONNX fallback)"
print(f"[OK] torch={torch.__version__}, transformers={transformers.__version__}, GPU={gpu_info}")

manifest = os.path.join(os.path.dirname(os.path.abspath(vieneu.__file__)), "assets", "voices_v3_turbo.json")
if os.path.isfile(manifest):
    presets = (json.load(open(manifest, encoding="utf-8")) or {}).get("presets", {})
    has_nh = "Ngọc Huyền" in presets
    print(f"[OK] VieNeu presets: {len(presets)} giọng (Ngọc Huyền={'có' if has_nh else 'KHÔNG'})")
PY

# ------------------------------------------------------------------ 4. Tải trước model vào cache
log "4/4 - Tải trước model VieNeu-TTS v3 Turbo vào cache: ${HF_HOME}"
"${VIENEU_VENV}/bin/python" - "${PRELOAD_PHOWHISPER}" <<'PY'
import sys
from huggingface_hub import snapshot_download

repos = [
    "pnnbao-ump/VieNeu-TTS-v3-Turbo",
    "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano",
]
if sys.argv[1] == "1":
    repos.append("vinai/PhoWhisper-large")

for repo in repos:
    try:
        path = snapshot_download(repo)
        print(f"[OK] {repo} -> {path}")
    except Exception as exc:  # repo gated/lỗi mạng: không chặn cài đặt
        print(f"[BỎ QUA] {repo}: {str(exc).splitlines()[0][:160]}")
PY

log "HOÀN TẤT. Đặt VIENEU_VENV=${VIENEU_VENV} và HF_HOME=${HF_HOME} khi chạy AI_Video_Studio."
