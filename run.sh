#!/usr/bin/env bash
# Chạy studio.py bằng đúng môi trường Python của Pod.
#   bash run.sh run ten_du_an
#   bash run.sh status ten_du_an
set -Eeuo pipefail

PROJECT_DIR="${CODE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

ENV_SH=""
for candidate in \
  "${AI_STUDIO_HOME:-}/env.sh" \
  "${AI_STUDIO_LOCAL_HOME:-}/env.sh" \
  "/content/runtime/env.sh" \
  "/opt/ai-video-studio-runtime/env.sh" \
  "/workspace/ai-video-studio-runtime/env.sh"; do
  if [[ -n "${candidate}" && -f "${candidate}" ]]; then
    ENV_SH="${candidate}"
    break
  fi
done

if [[ -z "${ENV_SH}" ]]; then
  echo "Chưa cài runtime. Hãy chạy: bash ${PROJECT_DIR}/setup.sh" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "${ENV_SH}"

case "${1:-}" in
  run|redo|analyze)
    if ! curl -fsS --max-time 3 http://127.0.0.1:11434/api/tags >/dev/null 2>&1 || \
       ! curl -fsS --max-time 3 http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
      echo "Ollama/ComfyUI chưa chạy (thường do vừa Stop/Start Pod). Chạy: AUTO_RUN=0 bash setup.sh" >&2
      exit 1
    fi
    ;;
esac

cd "${PROJECT_DIR}"
exec "${AI_STUDIO_PYTHON}" -u studio.py "$@"
