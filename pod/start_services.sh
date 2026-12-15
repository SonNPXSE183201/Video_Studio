#!/usr/bin/env bash
# Khởi động dịch vụ nền Ollama (127.0.0.1:11434) và ComfyUI (8188).
# Dùng chung cho cả RunPod (pod/setup_pod.sh) và Google Colab.
#
# Tùy chọn:
#   --only ollama|comfyui     Chỉ khởi động một dịch vụ
#   COMFY_EXTRA_ARGS="..."    Ghi đè tham số thêm cho ComfyUI (đặt "" để không truyền cờ tăng tốc).
#                             Mặc định khi bỏ trống (unset): tự bật
#                             "--fast fp8_matrix_mult" (GPU compute capability >= 8.9).
#                             KHÔNG bật --use-sage-attention toàn cục: Qwen-Image ra ảnh đen (đo 15/12/2026).
#   COMFY_LISTEN              Mặc định 127.0.0.1 trên Colab, 0.0.0.0 trên RunPod
#   COMFY_PORT                Mặc định 8188
#   RESTART_OLLAMA=1          Khởi động lại Ollama do script quản lý nếu đang chạy
#   RESTART_COMFYUI=1         Khởi động lại ComfyUI do script quản lý nếu đang chạy
set -Eeuo pipefail
IFS=$'\n\t'

ONLY="all"
while (( $# > 0 )); do
  case "$1" in
    --only)
      ONLY="${2:-all}"
      shift 2
      ;;
    --only=*)
      ONLY="${1#*=}"
      shift
      ;;
    *)
      echo "[CẢNH BÁO] Bỏ qua tham số không nhận diện: $1" >&2
      shift
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${CODE_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

IS_COLAB=0
if [[ -n "${COLAB_RELEASE_TAG:-}" || -n "${COLAB_GPU:-}" || ( -d /content && -z "${RUNPOD_POD_ID:-}" ) ]]; then
  IS_COLAB=1
fi

DEFAULT_LOCAL_HOME="/opt/ai-video-studio-runtime"
if (( IS_COLAB == 1 )); then
  DEFAULT_LOCAL_HOME="/content/runtime"
fi

ENV_SH=""
for candidate in \
  "${AI_STUDIO_HOME:-}/env.sh" \
  "${AI_STUDIO_LOCAL_HOME:-}/env.sh" \
  "${DEFAULT_LOCAL_HOME}/env.sh" \
  "/opt/ai-video-studio-runtime/env.sh" \
  "/content/runtime/env.sh" \
  "/workspace/ai-video-studio-runtime/env.sh"; do
  if [[ -n "${candidate}" && -f "${candidate}" ]]; then
    ENV_SH="${candidate}"
    break
  fi
done
if [[ -n "${ENV_SH}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_SH}"
fi

LOCAL_RUNTIME_DIR="${AI_STUDIO_LOCAL_HOME:-${DEFAULT_LOCAL_HOME}}"
RUNTIME_DIR="${AI_STUDIO_HOME:-${LOCAL_RUNTIME_DIR}}"
OLLAMA_HOME="${OLLAMA_HOME:-${LOCAL_RUNTIME_DIR}/ollama}"
OLLAMA_MODELS="${OLLAMA_MODELS:-${LOCAL_RUNTIME_DIR}/models/ollama}"
COMFY_VENV="${COMFY_VENV:-${LOCAL_RUNTIME_DIR}/venvs/comfy}"
COMFY_DIR="${COMFYUI_DIR:-${COMFY_DIR:-${LOCAL_RUNTIME_DIR}/ComfyUI}}"
CONFIG_DIR="${CONFIG_DIR:-${LOCAL_RUNTIME_DIR}/config}"
LOG_DIR="${LOG_DIR:-${RUNTIME_DIR}/logs}"
RUN_DIR="${RUN_DIR:-${LOCAL_RUNTIME_DIR}/run}"
HF_HOME="${HF_HOME:-${LOCAL_RUNTIME_DIR}/cache/huggingface}"
TORCH_HOME="${TORCH_HOME:-${LOCAL_RUNTIME_DIR}/cache/torch}"

COMFY_PORT="${COMFY_PORT:-8188}"
if [[ -z "${COMFY_LISTEN:-}" ]]; then
  if (( IS_COLAB == 1 )); then
    COMFY_LISTEN="127.0.0.1"
  else
    COMFY_LISTEN="0.0.0.0"
  fi
fi

mkdir -p "${LOG_DIR}" "${RUN_DIR}" "${OLLAMA_MODELS}"

export PATH="${OLLAMA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${OLLAMA_HOME}/lib/ollama:${LD_LIBRARY_PATH:-}"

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

start_detached() {
  local pid_file="$1" log_file="$2"
  shift 2
  setsid "$@" >"${log_file}" 2>&1 < /dev/null &
  echo "$!" >"${pid_file}"
}

stop_managed_pid() {
  local pid_file="$1"
  if [[ -s "${pid_file}" ]]; then
    local old_pid
    old_pid="$(cat "${pid_file}" 2>/dev/null || true)"
    if [[ "${old_pid}" =~ ^[0-9]+$ ]] && kill -0 "${old_pid}" 2>/dev/null; then
      kill "${old_pid}" 2>/dev/null || true
      for _ in {1..20}; do
        kill -0 "${old_pid}" 2>/dev/null || break
        sleep 0.5
      done
    fi
  fi
}

detect_comfy_extra_args() {
  if [[ -n "${COMFY_EXTRA_ARGS+x}" ]]; then
    printf '%s' "${COMFY_EXTRA_ARGS}"
    return 0
  fi
  local py="${COMFY_VENV}/bin/python"
  [[ -x "${py}" ]] || return 0
  "${py}" - <<'PY' 2>/dev/null || true
try:
    import torch
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        if (major, minor) >= (8, 9):
            pass  # Không bật cờ tăng tốc mặc định: Qwen-Image ra ảnh đen với --fast (đo 15/12/2026)
except Exception:
    pass
PY
}

start_ollama() {
  if [[ "${RESTART_OLLAMA:-0}" == "1" ]]; then
    stop_managed_pid "${RUN_DIR}/ollama.pid"
  fi
  if curl -fsS --max-time 3 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    if [[ "${RESTART_OLLAMA:-0}" == "1" ]]; then
      echo "[LỖI] Một Ollama khác vẫn chiếm cổng 11434. Chạy: pkill -x ollama" >&2
      return 1
    fi
    echo "[BỎ QUA] Ollama đang chạy ở http://127.0.0.1:11434."
    return 0
  fi
  if [[ ! -x "${OLLAMA_HOME}/bin/ollama" ]]; then
    echo "[LỖI] Không tìm thấy Ollama tại ${OLLAMA_HOME}/bin/ollama." >&2
    return 1
  fi
  start_detached "${RUN_DIR}/ollama.pid" "${LOG_DIR}/ollama.log" \
    env OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MODELS="${OLLAMA_MODELS}" \
    PATH="${PATH}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" \
    "${OLLAMA_HOME}/bin/ollama" serve
  wait_for_url http://127.0.0.1:11434/api/tags Ollama 60
}

start_comfyui() {
  if [[ "${RESTART_COMFYUI:-0}" == "1" ]]; then
    stop_managed_pid "${RUN_DIR}/comfyui.pid"
  fi
  if curl -fsS --max-time 3 "http://127.0.0.1:${COMFY_PORT}/system_stats" >/dev/null 2>&1; then
    echo "[BỎ QUA] ComfyUI đang chạy ở http://127.0.0.1:${COMFY_PORT}."
    return 0
  fi
  if [[ ! -x "${COMFY_VENV}/bin/python" || ! -f "${COMFY_DIR}/main.py" ]]; then
    echo "[LỖI] Không tìm thấy ComfyUI (${COMFY_DIR}/main.py) hoặc venv (${COMFY_VENV})." >&2
    return 1
  fi
  local extra_raw
  extra_raw="$(detect_comfy_extra_args)"
  local -a extra_arr=()
  if [[ -n "${extra_raw}" ]]; then
    IFS=' ' read -r -a extra_arr <<< "${extra_raw}"
    echo "[INFO] Khởi động ComfyUI (${COMFY_LISTEN}:${COMFY_PORT}) với cờ tăng tốc: ${extra_raw}"
  else
    echo "[INFO] Khởi động ComfyUI (${COMFY_LISTEN}:${COMFY_PORT}) chế độ chuẩn (không extra args)."
  fi
  local -a cmd=(
    env HF_HOME="${HF_HOME}" TORCH_HOME="${TORCH_HOME}"
    "${COMFY_VENV}/bin/python" "${COMFY_DIR}/main.py"
    --listen "${COMFY_LISTEN}" --port "${COMFY_PORT}"
  )
  if [[ -f "${CONFIG_DIR}/extra_model_paths.yaml" ]]; then
    cmd+=(--extra-model-paths-config "${CONFIG_DIR}/extra_model_paths.yaml")
  fi
  if (( ${#extra_arr[@]} > 0 )); then
    cmd+=("${extra_arr[@]}")
  fi
  start_detached "${RUN_DIR}/comfyui.pid" "${LOG_DIR}/comfyui.log" "${cmd[@]}"
  if ! wait_for_url "http://127.0.0.1:${COMFY_PORT}/system_stats" ComfyUI 120; then
    tail -n 100 "${LOG_DIR}/comfyui.log" || true
    return 1
  fi
}

case "${ONLY}" in
  ollama)
    start_ollama
    ;;
  comfyui|comfy)
    start_comfyui
    ;;
  all|*)
    start_ollama
    start_comfyui
    ;;
esac
