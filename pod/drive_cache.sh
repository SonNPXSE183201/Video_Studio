#!/usr/bin/env bash
# Cache cài đặt + model trên Google Drive để pod mới (chỉ container disk) bật lên nhanh và rẻ.
#
#   bash pod/drive_cache.sh push     # đẩy môi trường/model đang có lên Drive (làm 1 lần sau khi cài xong)
#   bash pod/drive_cache.sh pull     # kéo về trước khi chạy setup.sh (bootstrap.sh tự gọi)
#   bash pod/drive_cache.sh status   # xem cache trên Drive
#
# Vị trí trên Drive: <root_folder_id>/AI_Video_Studio/_cache/
#   env.tar        venv Python, ComfyUI + custom node, Ollama binary, venv VieNeu (bỏ qua pip/git ~5-10 phút)
#   hf.tar         cache Hugging Face (VieNeu, MOSS tokenizer, Whisper)
#   ollama.tar     model Ollama (LLM/VLM)
#   models/...     model ComfyUI từng file (Wan 2.2, Qwen-Image, S2V, LoRA...)
#   slow/...      chỉ các file tải CHẬM từ nguồn gốc (mặc định)
#
# Đo thực tế (RTX 6000 Ada, 12/2026): Hugging Face 90-120 MB/s; Drive qua client_id dùng chung
# của rclone < 6 MB/s và hay bị rateLimitExceeded -> mặc định CHỈ cache file nguồn chậm
# (vd goofyai/3d_render_style_xl 1.8 MB/s). Có client_id Google riêng thì đo lại rồi bật thêm mục.
# Biến:
#   CACHE_ITEMS="slow"                    chọn mục: slow env hf ollama models
#   CACHE_MODELS_FROM_DRIVE=1            0 = model ComfyUI tải từ Hugging Face (khi HF nhanh hơn Drive)
set -Eeuo pipefail

ACTION="${1:-status}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOCAL="${AI_STUDIO_LOCAL_HOME:-/opt/ai-video-studio-runtime}"
VIENEU_VENV="${VIENEU_VENV:-/opt/vieneu-venv}"
ITEMS="${CACHE_ITEMS:-slow}"
SLOW_FILES="${CACHE_SLOW_FILES:-loras/3d_render_style_xl.safetensors}"
MODELS_FROM_DRIVE="${CACHE_MODELS_FROM_DRIVE:-1}"
TMP="${CACHE_TMP:-/root/.drive_cache_tmp}"

conf=""
for c in "${RCLONE_CONFIG:-}" "${PROJECT_DIR}/rclone.conf" /root/.config/rclone/rclone.conf /workspace/rclone.conf; do
  [[ -n "${c}" && -f "${c}" ]] && { conf="${c}"; break; }
done
if [[ -z "${conf}" ]] || ! command -v rclone >/dev/null 2>&1; then
  echo "[drive_cache] Không có rclone/rclone.conf -> bỏ qua cache Drive."
  exit 0
fi

read_setting() {  # đọc upload.<key> trong settings.yaml không cần PyYAML
  grep -E "^\s+$1:" "${PROJECT_DIR}/config/settings.yaml" | head -1 | sed -E 's/^[^:]+:\s*"?([^"#]*)"?.*/\1/' | xargs
}
ROOT_ID="${DRIVE_ROOT_FOLDER_ID:-$(read_setting root_folder_id)}"
BASE="${DRIVE_BASE_FOLDER:-$(read_setting base_folder)}"
BASE="${BASE:-AI_Video_Studio}"
R=(rclone --config "${conf}" --drive-chunk-size 256M --transfers 8 --checkers 16
   --multi-thread-streams 16 --multi-thread-cutoff 64M --retries 5 --low-level-retries 20)
[[ -n "${ROOT_ID}" ]] && R+=(--drive-root-folder-id "${ROOT_ID}")
REMOTE="gdrive:${BASE}/_cache"

# Môi trường chỉ tái dùng được khi cùng phiên bản Python/CUDA của template pod.
fingerprint() {
  local py cuda
  py="$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || echo none)"
  cuda="$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | head -1 | awk '{print $3}')"
  echo "py${py}-cuda${cuda:-none}-$(uname -m)"
}
FP="$(fingerprint)"

comfy_models_src() {  # nơi có bộ model ComfyUI đầy đủ nhất trên pod hiện tại
  local best="" best_size=0 d s
  for d in /workspace/ai-video-studio-runtime/models/comfyui "${LOCAL}/models/comfyui"; do
    [[ -d "${d}" ]] || continue
    s="$(du -sb "${d}" 2>/dev/null | cut -f1)"
    (( s > best_size )) && { best="${d}"; best_size="${s}"; }
  done
  echo "${best}"
}

has_item() { [[ " ${ITEMS} " == *" $1 "* ]]; }
t0=$(date +%s)
elapsed() { echo "$(( $(date +%s) - t0 ))s"; }

push_tar() {  # $1 tên, $2.. đường dẫn tuyệt đối cần nén
  local name="$1"; shift
  local paths=() p
  for p in "$@"; do [[ -e "${p}" ]] && paths+=("${p#/}"); done
  (( ${#paths[@]} )) || { echo "[drive_cache] ${name}: không có gì để đẩy"; return 0; }
  mkdir -p "${TMP}"
  echo "[drive_cache] Nén ${name}.tar (${paths[*]})..."
  tar -C / --exclude='*/__pycache__' --exclude='ComfyUI/models/*' --exclude='ComfyUI/output/*' \
      --exclude='ComfyUI/input/*' --exclude='ComfyUI/temp/*' -cf "${TMP}/${name}.tar" "${paths[@]}"
  "${R[@]}" copyto "${TMP}/${name}.tar" "${REMOTE}/${FP}/${name}.tar"
  rm -f "${TMP}/${name}.tar"
  echo "[drive_cache] Đã đẩy ${name}.tar ($(elapsed))"
}

pull_tar() {  # $1 tên
  local name="$1"
  if ! "${R[@]}" lsf "${REMOTE}/${FP}/${name}.tar" >/dev/null 2>&1 || \
     [[ -z "$("${R[@]}" lsf "${REMOTE}/${FP}/${name}.tar" 2>/dev/null)" ]]; then
    echo "[drive_cache] Chưa có ${FP}/${name}.tar trên Drive -> cài như bình thường."
    return 0
  fi
  mkdir -p "${TMP}"
  "${R[@]}" copyto "${REMOTE}/${FP}/${name}.tar" "${TMP}/${name}.tar"
  tar -C / -xf "${TMP}/${name}.tar"
  rm -f "${TMP}/${name}.tar"
  echo "[drive_cache] Đã khôi phục ${name} ($(elapsed))"
}

case "${ACTION}" in
  push)
    if has_item slow; then
      src="$(comfy_models_src)"
      for rel in ${SLOW_FILES}; do
        [[ -n "${src}" && -f "${src}/${rel}" ]] || continue
        echo "[drive_cache] Đẩy file nguồn chậm ${rel}"
        "${R[@]}" copyto "${src}/${rel}" "${REMOTE}/slow/${rel}" || true
      done
    fi
    has_item env && push_tar env "${LOCAL}/venvs" "${LOCAL}/ComfyUI" "${LOCAL}/ollama" "${VIENEU_VENV}"
    has_item hf && push_tar hf "${LOCAL}/cache/huggingface"
    has_item ollama && push_tar ollama "${LOCAL}/models/ollama"
    if has_item models; then
      src="$(comfy_models_src)"
      if [[ -n "${src}" ]]; then
        echo "[drive_cache] Đồng bộ model ComfyUI ${src} -> ${REMOTE}/models/comfyui"
        "${R[@]}" copy "${src}" "${REMOTE}/models/comfyui" --exclude '*.part'
      fi
    fi
    echo "${FP} $(date -u +%FT%TZ) $(git -C "${PROJECT_DIR}" rev-parse --short HEAD 2>/dev/null)" > "${TMP}.manifest" 2>/dev/null || true
    "${R[@]}" copyto "${TMP}.manifest" "${REMOTE}/${FP}/manifest.txt" 2>/dev/null || true
    echo "[drive_cache] PUSH xong ($(elapsed))"
    ;;
  pull)
    pids=()
    if has_item slow; then
      dst="${COMFY_MODELS_DIR:-${LOCAL}/models/comfyui}"
      for rel in ${SLOW_FILES}; do
        [[ -f "${dst}/${rel}" ]] && continue
        mkdir -p "$(dirname "${dst}/${rel}")"
        ( timeout 900 "${R[@]}" copyto "${REMOTE}/slow/${rel}" "${dst}/${rel}" 2>/dev/null \
            && echo "[drive_cache] Đã kéo ${rel} từ Drive" || rm -f "${dst}/${rel}" ) & pids+=($!)
      done
    fi
    has_item env && { pull_tar env & pids+=($!); }
    has_item hf && { pull_tar hf & pids+=($!); }
    has_item ollama && { pull_tar ollama & pids+=($!); }
    if has_item models && [[ "${MODELS_FROM_DRIVE}" == "1" ]]; then
      dst="${COMFY_MODELS_DIR:-${LOCAL}/models/comfyui}"
      mkdir -p "${dst}"
      ( "${R[@]}" copy "${REMOTE}/models/comfyui" "${dst}" --exclude '*.part' \
          && echo "[drive_cache] Đã kéo model ComfyUI ($(elapsed))" ) & pids+=($!)
    fi
    rc=0; for p in "${pids[@]}"; do wait "${p}" || rc=1; done
    echo "[drive_cache] PULL xong ($(elapsed)), mã ${rc} -> setup.sh sẽ bỏ qua phần đã có."
    ;;
  status)
    echo "Fingerprint pod này: ${FP}"
    "${R[@]}" lsl "${REMOTE}" --max-depth 2 2>/dev/null | grep -v '/models/comfyui/' | head -30 || echo "(chưa có cache)"
    "${R[@]}" size "${REMOTE}/models/comfyui" 2>/dev/null || true
    ;;
  *) echo "Dùng: bash pod/drive_cache.sh push|pull|status"; exit 2 ;;
esac
