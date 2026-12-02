# Serving with vLLM

procept-tui serves the selected model with vLLM, always bound to `127.0.0.1`,
protected by an API key, on the GPUs chosen by the selector only
(`CUDA_VISIBLE_DEVICES`, with `CUDA_DEVICE_ORDER=PCI_BUS_ID` so indices match
`nvidia-smi`). It never touches other users' processes.

## State directory

Everything lives in `<pkg>/.procept/` (override with `$PROCEPT_HOME`), mode 0700:

| file | purpose |
|---|---|
| `api_key` | `sk-procept-<base64url 256-bit>`, mode 0600 |
| `pyenv/` | dedicated Python env with vLLM (created by `scripts/setup-vllm.sh`) |
| `vllm.log` (`.1`) | full server log of the current (previous) run |
| `vllm.pid.json` | pid / container id, port, model, GPUs; used to reattach |
| `cloudflared.log`, `cloudflared.pid` | optional quick tunnel |
| `uv-cache/` | pip/uv download cache (kept off the home quota) |

## Installing vLLM

```bash
scripts/setup-vllm.sh                       # default: nightly vLLM
VLLM_CHANNEL=stable scripts/setup-vllm.sh   # latest PyPI release instead
FORCE=1 scripts/setup-vllm.sh               # upgrade an existing env
```

The script is idempotent. It creates a conda prefix env (`.procept/pyenv`,
Python 3.12, conda-forge only so no Anaconda ToS prompt), installs `uv` into
it, then:

```bash
uv pip install -U --pre vllm --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/nightly --index-strategy unsafe-best-match
uv pip install -U "transformers>=5.8.0"
```

Why nightly: per <https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini>,
Inkling-2-Mini needs **vLLM >= 0.35.0, not yet released (nightly wheel)**.
Qwen3.8-27B only needs vLLM >= 0.17 plus `transformers>=5.8.0`, so the stable
0.34.0 release (2026-11-16) is enough if you only serve Qwen. Nightly wheels are
built for CUDA 13.2; this host's driver (620.70.06, CUDA 13.5) supports that.

Docker images (only used if `docker ps` works for you): `vllm/vllm-openai:latest`
by default, `vllm/vllm-openai:qwen38` for Qwen3.8, and
`vllm/vllm-openai:nightly` (recipe) or `vllm/vllm-openai:inkling-2-mini` (blog)
for Inkling. Set `ModelCandidate.dockerImage` to choose.

## Backends

`VllmServer.detectBackend()` picks **docker** only if `docker ps` succeeds;
otherwise the **python** backend. On heck-srv2 your user gets
`permission denied` on `/var/run/docker.sock`, so python is used. To enable
docker an admin must add you to the `docker` group (not required).

Python backend command (spawned detached in its own process group, stdout/stderr
straight into `.procept/vllm.log`, so it keeps running if the TUI exits):

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<sel> HF_HOME=<hf-cache> VLLM_API_KEY=<key> \
.procept/pyenv/bin/vllm serve <repo> --host 127.0.0.1 --port <p> \
  --tensor-parallel-size <n> --gpu-memory-utilization <u> \
  --served-model-name <repo> <model-key> [--max-model-len N] <model.vllmArgs...>
```

The key is passed through the environment, never argv, so it does not appear in
`ps`. Log lines are additionally scrubbed of the key before being shown.

Docker backend: `docker run -d --name procept-vllm --gpus '"device=<sel>"'
--ipc=host -p 127.0.0.1:<p>:8000 -e VLLM_API_KEY -v <hf-cache>:/root/.cache/huggingface <image> <repo> ...`
(the port is published on loopback only).

### GPU memory utilization on a shared box

vLLM refuses to start unless `gpu_memory_utilization * total` is free on every
selected GPU, and it pre-allocates that much. The default is computed from the
tightest selected GPU: `floor(((free - 2 GiB) / total) * 100) / 100`, capped at
0.90, so other tenants keep ~2 GiB headroom. Pass `gpuMemoryUtilization` to
`start()` to use less.

## Lifecycle and status

`starting` (process spawned) → `loading` (log shows weight loading / graph
capture) → `ready` (`GET /health` is 200 **and** `GET /v1/models` with the key is
200). `error` if the process dies first (the last error-looking log line is
reported, e.g. CUDA OOM). `stop()` sends SIGTERM to the process group, SIGKILL
after 30 s (docker: `docker stop`), and removes the pidfile. `attach()` reattaches
to a server recorded in `vllm.pid.json` (checked to be alive and a vLLM/python
process). `detach()` stops monitoring without killing the server.

While `ready`, `/metrics` is polled every 2 s: `vllm:num_requests_running`,
`vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc` (or the older
`vllm:gpu_cache_usage_perc`) ×100, and token rates from the deltas of
`vllm:prompt_tokens_total` / `vllm:generation_tokens_total`.

## Access

`getOrCreateApiKey()` returns `AccessInfo`; `rotateApiKey()` writes a new key
(restart the server to apply it). Remote use is via SSH tunnel from your laptop:

```bash
ssh -N -L 8000:127.0.0.1:<port> <user>@heck-srv2.ece.gatech.edu
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $(cat .procept/api_key)" -H "Content-Type: application/json" \
  -d '{"model":"<model-key>","messages":[{"role":"user","content":"Hello!"}]}'
```

Note: vLLM's `--api-key` protects the `/v1/*` routes only; `/health` and
`/metrics` are unauthenticated, which is fine on loopback.

### Optional: Cloudflare quick tunnel

`startCloudflareQuickTunnel(port)` runs `~/.local/bin/cloudflared tunnel --url
http://127.0.0.1:<port>` and returns the random `https://*.trycloudflare.com`
URL. It is **public**: the API key still protects `/v1/*`, but `/health` and
`/metrics` become world-readable and anyone with the key can use your GPUs.
Treat the key as a secret and rotate it after sharing. Quick tunnels have no
SLA. For a stable hostname with Cloudflare Access (SSO) in front, you need a
Cloudflare account and domain: run `cloudflared tunnel login`, create a named
tunnel, route DNS to it, and add an Access application. Nothing in procept-tui
starts a tunnel unless you ask.

## Model notes

- **Qwen3.8-27B 4-bit (A40 / Ampere)**: NVFP4/MXFP4 builds target Blackwell; on
  Ampere use an INT4 W4A16 (AWQ/GPTQ) build, e.g. `RedHatAI/Qwen3.8-27B-INT4`,
  `cyankiwi/Qwen3.8-27B-AWQ-INT4` or `barrydeen/Qwen3.8-27B-AWQ-4bit`. Recipe
  flags: `--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder`.
  Disable thinking per request with `"chat_template_kwargs":{"enable_thinking":false}`.
- **Inkling-2-Mini** (`thinkingmachines/Inkling-2-Mini`, 26B / 3.5B active, NVFP4
  experts): needs the nightly. Flags: `--reasoning-parser inkling
  --tool-call-parser inkling --enable-auto-tool-choice`, optionally
  `--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'`.
  The recipe says Ampere/Ada (SM80/86/89) are supported with BF16 KV cache and
  BF16 expert activations, but lists no verified Ampere setup.
