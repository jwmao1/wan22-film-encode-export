#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="wan22_film_encode"
LOG_FILE="/home/efs/mjw29/wan22_film_encode.log"
PYTHON_BIN="/home/efs/cy/miniconda3/envs/wan/bin/python"
SCRIPT_PATH="/home/efs/mjw29/wan22_film_encode_pipeline.py"
TOKEN_VALUE="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-}}"

if [[ -z "${TOKEN_VALUE}" ]]; then
  echo "HF_TOKEN/HUGGINGFACE_TOKEN is not set."
  echo "Example: export HF_TOKEN=hf_xxx"
  exit 1
fi

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "tmux session ${SESSION_NAME} already exists."
  echo "Attach: tmux attach -t ${SESSION_NAME}"
  exit 1
fi

CMD="export HF_TOKEN='${TOKEN_VALUE}'; export HF_HUB_DISABLE_XET=1; ${PYTHON_BIN} ${SCRIPT_PATH} --max-text-tokens 2048 --download-max-workers 1 --download-retries 60 --download-retry-sleep 15"
tmux new-session -d -s "${SESSION_NAME}" "${CMD} > ${LOG_FILE} 2>&1"

echo "Started tmux session: ${SESSION_NAME}"
echo "Log: ${LOG_FILE}"
echo "Monitor: tail -f ${LOG_FILE}"
echo "Attach: tmux attach -t ${SESSION_NAME}"
