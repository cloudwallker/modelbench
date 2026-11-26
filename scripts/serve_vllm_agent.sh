#!/usr/bin/env sh
set -eu
if [ "$#" -ne 2 ]; then
  echo 'Usage: sh scripts/serve_vllm_agent.sh MODEL_PATH SERVED_MODEL_NAME' >&2
  exit 2
fi
python "$(dirname "$0")/check_serving_safety.py"
exec python -m vllm.entrypoints.openai.api_server \
  --model "$1" --served-model-name "$2" \
  --host 127.0.0.1 --port 18000 --dtype half \
  --allowed-origins '[]' \
  --max-model-len 4096 --max-num-seqs 4 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.55 --swap-space 1 --no-enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --enforce-eager --disable-log-requests
