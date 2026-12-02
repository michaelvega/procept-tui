#!/usr/bin/env bash
# One-shot: Qwen3.8-Flash-Next NVFP4 on a 96 GB RunPod pod. Run ON THE POD from a clone of this repo.
# Assembled from the steps that worked on 2026-12-02; not yet run end to end as a single script.
#   scripts/runpod-qwen-next.sh
#   PROCEPT_HOME=/workspace/procept scripts/runpod-qwen-next.sh   # keep weights + env on a network volume
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PROCEPT_HOME="${PROCEPT_HOME:-$PWD/.procept}"
export UV_HTTP_TIMEOUT=60
M=qwen3.8-flash-next-nvfp4
mkdir -p "$PROCEPT_HOME"

if ! command -v node >/dev/null; then
  curl -fsSL https://nodejs.org/dist/v22.22.2/node-v22.22.2-linux-x64.tar.xz | tar -xJ -C /usr/local --strip-components=1
fi
npm install --no-audit --no-fund
npm run build
npm install -g .

# Download weights (~133 GB) in parallel with the vLLM install, using a separate small env.
uv venv -q --allow-existing -p python3.12 /root/dl-venv
uv pip install -q -p /root/dl-venv/bin/python 'huggingface_hub[hf_xet]'
PATH="/root/dl-venv/bin:$PATH" procept-tui download $M > /root/download.log 2>&1 &
DL=$!

# The uv install once hung silently for 27 minutes: cap each attempt and retry (the cache is kept).
ok=
for try in 1 2 3; do
  if timeout 600 scripts/setup-vllm.sh; then ok=1; break; fi
  echo "vLLM setup attempt $try failed or timed out"
done
[ -n "$ok" ] || { echo "vLLM setup failed" >&2; exit 1; }

echo "waiting for the download (tail -f /root/download.log)"
wait $DL

nohup procept-tui --headless --model $M --no-download --keep-server > /root/procept.log 2>&1 &
for _ in $(seq 1 120); do
  grep -q '"phase":"ready"' /root/procept.log && { echo "ready. TUI: PROCEPT_HOME=$PROCEPT_HOME procept-tui --no-download --model $M"; exit 0; }
  grep -qE '"phase":"error"|"event":"fatal"' /root/procept.log && break
  sleep 5
done
echo "server not ready; see /root/procept.log and $PROCEPT_HOME/vllm.log" >&2
exit 1
