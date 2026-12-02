#!/usr/bin/env bash
# Idempotently create a dedicated Python env for procept-tui and install vLLM.
#
#   scripts/setup-vllm.sh            # nightly vLLM (needed for Inkling-2-Mini, vLLM >= 0.35)
#   VLLM_CHANNEL=stable scripts/setup-vllm.sh   # latest PyPI release (enough for Qwen3.8)
#   FORCE=1 scripts/setup-vllm.sh    # reinstall/upgrade even if vllm already imports
#
# Env lives in $PROCEPT_HOME/pyenv (default <pkg>/.procept/pyenv), a conda prefix
# env with Python 3.12. vLLM + torch are installed with uv (--torch-backend=auto
# picks the CUDA build matching the driver). Nothing here touches other users'
# processes or GPUs; no GPU is used during install.
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROCEPT_HOME="${PROCEPT_HOME:-$PKG_DIR/.procept}"
ENV_DIR="$PROCEPT_HOME/pyenv"
CONDA="${CONDA_EXE:-}"
[ -x "$CONDA" ] || CONDA="/home/heck2/mvega38/miniconda3/bin/conda"
[ -x "$CONDA" ] || CONDA="$(command -v conda || true)"
CHANNEL="${VLLM_CHANNEL:-nightly}"
PY="$ENV_DIR/bin/python"

mkdir -p "$PROCEPT_HOME"
chmod 700 "$PROCEPT_HOME"

log() { printf '[setup-vllm] %s\n' "$*"; }

if [ ! -x "$PY" ]; then
  if [ -n "$CONDA" ]; then
    log "creating conda env at $ENV_DIR (python 3.12)"
    # conda-forge only: avoids the Anaconda defaults-channel ToS prompt.
    "$CONDA" create -y -q -p "$ENV_DIR" --override-channels -c conda-forge python=3.12 pip
  elif command -v python3.12 >/dev/null; then
    log "conda not found; creating venv at $ENV_DIR (python 3.12)"
    python3.12 -m venv "$ENV_DIR"
  else
    echo "neither conda nor python3.12 found; set CONDA_EXE" >&2; exit 1
  fi
else
  log "env exists: $ENV_DIR"
fi

if ! "$PY" -m uv --version >/dev/null 2>&1; then
  log "installing uv into env"
  "$PY" -m pip install -q -U uv
fi
UV=("$PY" -m uv)

if [ -z "${FORCE:-}" ] && "$PY" -c "import vllm" >/dev/null 2>&1; then
  log "vLLM already installed: $("$PY" -c 'import vllm; print(vllm.__version__)' 2>/dev/null | tail -1) (FORCE=1 to upgrade)"
else
  # Keep big caches off the (small) home quota.
  export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROCEPT_HOME/uv-cache}"
  if [ "$CHANNEL" = "nightly" ]; then
    log "installing vLLM nightly (wheels.vllm.ai/nightly)"
    "${UV[@]}" pip install --python "$PY" -U --pre vllm --torch-backend=auto \
      --extra-index-url https://wheels.vllm.ai/nightly --index-strategy unsafe-best-match
  else
    log "installing latest vLLM release from PyPI"
    "${UV[@]}" pip install --python "$PY" -U vllm --torch-backend=auto
  fi
  # Qwen3.8 needs transformers >= 5.8.0 (per recipes.vllm.ai).
  # No -U: only acts if unsatisfied; pin numpy to what numba/mistral-common accept.
  "${UV[@]}" pip install --python "$PY" "transformers>=5.8.0" "numpy<2.4"
fi

# Precompiled FlashInfer kernels: without them vLLM JIT-compiles at startup, which needs
# ninja + nvcc and fails with "No such file or directory: 'ninja'" (seen with Qwen3.8).
if [ -n "${FORCE:-}" ] || ! "$PY" -c "import flashinfer_jit_cache, flashinfer_cubin" >/dev/null 2>&1; then
  log "installing precompiled kernels (vllm download-kernels)"
  PATH="$ENV_DIR/bin:$PATH" UV_CACHE_DIR="${UV_CACHE_DIR:-$PROCEPT_HOME/uv-cache}" "$ENV_DIR/bin/vllm" download-kernels
fi

"$PY" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda)"
log "vllm binary: $ENV_DIR/bin/vllm"
