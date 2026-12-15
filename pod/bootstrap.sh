#!/usr/bin/env bash
# MỘT LỆNH cho pod mới tạo hoặc pod vừa Start lại (hỗ trợ cả pod chỉ dùng container disk
# lẫn pod có gắn network volume /workspace):
#
#   curl -fsSL https://raw.githubusercontent.com/SonNPXSE183201/Video_Studio/main/pod/bootstrap.sh | bash
#
# - Code đặt ở /root/AI_Video_Studio (container disk).
# - Nếu pod chỉ dùng container disk (~250 GB, mất khi Stop): model tải trực tiếp về
#   /opt/ai-video-studio-runtime, dự án nằm tại /root/AI_Video_Studio/projects, trạng thái
#   bền vững đồng bộ lên Google Drive (<series>/_state/).
# - Nếu pod có gắn volume tại /workspace: volume vẫn được tận dụng làm cache như trước.
#
# Biến tùy chọn:
#   AUTO_RUN=1 PROJECT=ten_du_an   cài xong tự chạy dự án
#   RCLONE_CONF_B64=<base64>       nạp rclone.conf từ biến môi trường RunPod
#   USE_VOLUME_CACHE=auto|1|0      chế độ dùng /workspace làm cache (mặc định: auto)
#   HF_DOWNLOAD_WORKERS=4          số luồng tải song song từ Hugging Face
set -Eeuo pipefail

REPO="${REPO:-https://github.com/SonNPXSE183201/Video_Studio.git}"
CODE_DIR="${CODE_DIR:-/root/AI_Video_Studio}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"

has_mounted_volume() {
  [[ -d "${WORKSPACE_ROOT}" ]] || return 1
  if command -v mountpoint >/dev/null 2>&1 && mountpoint -q "${WORKSPACE_ROOT}" 2>/dev/null; then
    return 0
  fi
  local ws_dev root_dev
  ws_dev="$(stat -c '%d' "${WORKSPACE_ROOT}" 2>/dev/null || true)"
  root_dev="$(stat -c '%d' / 2>/dev/null || true)"
  [[ -n "${ws_dev}" && -n "${root_dev}" && "${ws_dev}" != "${root_dev}" ]]
}

if [[ -z "${SETUP_LOG:-}" ]]; then
  if has_mounted_volume && [[ -w "${WORKSPACE_ROOT}" ]]; then
    LOG="${WORKSPACE_ROOT}/setup.log"
  else
    LOG="/opt/ai-video-studio-runtime/logs/setup.log"
  fi
else
  LOG="${SETUP_LOG}"
fi
mkdir -p "$(dirname "${LOG}")"

if [[ -d "${CODE_DIR}/.git" ]]; then
  git -C "${CODE_DIR}" pull --ff-only
else
  git clone --depth 1 "${REPO}" "${CODE_DIR}"
fi

# Tùy chọn nạp rclone.conf từ biến môi trường (tiện cho pod chỉ có container disk).
if [[ -n "${RCLONE_CONF_B64:-}" ]]; then
  mkdir -p /root/.config/rclone
  printf '%s' "${RCLONE_CONF_B64}" | base64 -d > /root/.config/rclone/rclone.conf
  chmod 600 /root/.config/rclone/rclone.conf
  cp /root/.config/rclone/rclone.conf "${CODE_DIR}/rclone.conf"
  chmod 600 "${CODE_DIR}/rclone.conf"
  echo "[OK] Đã nạp rclone.conf từ biến môi trường RCLONE_CONF_B64."
fi

cd "${CODE_DIR}"
# Pod chỉ có container disk: kéo môi trường + model đã cache trên Google Drive (nếu có)
# để setup.sh bỏ qua pip/git/tải model. Lần đầu tạo cache: bash pod/drive_cache.sh push
if ! has_mounted_volume && [[ "${DRIVE_CACHE:-1}" == "1" ]]; then
  for c in /workspace/rclone.conf /root/.config/rclone/rclone.conf; do
    [[ -f "${c}" && ! -f "${CODE_DIR}/rclone.conf" ]] && cp "${c}" "${CODE_DIR}/rclone.conf"
  done
  command -v rclone >/dev/null 2>&1 || (curl -fsSL https://rclone.org/install.sh | bash >/dev/null 2>&1) || true
  echo "[INFO] Kéo cache cài đặt/model từ Google Drive..."
  bash pod/drive_cache.sh pull 2>&1 | tee -a "${LOG}" || true
fi
echo "[INFO] Cài đặt, log đầy đủ: ${LOG}"
AUTO_RUN="${AUTO_RUN:-0}" bash setup.sh 2>&1 | tee -a "${LOG}"

if has_mounted_volume && [[ "${USE_VOLUME_CACHE:-auto}" != "0" ]]; then
  PROJECTS_HINT="${WORKSPACE_ROOT}/video_studio_projects/<ten>/chapters/"
else
  PROJECTS_HINT="${CODE_DIR}/projects/<ten>/chapters/ (hoặc kéo tự động từ Drive qua rclone)"
fi

cat <<EOF

Lệnh tiếp theo:
  cd ${CODE_DIR}
  bash run.sh check
  bash run.sh new "Ten Bo Truyen"     # chương .txt đặt tại ${PROJECTS_HINT}
  bash run.sh run ten_bo_truyen
EOF
