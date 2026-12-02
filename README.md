# procept-tui

A terminal UI that inspects the GPUs on this machine, picks **Inkling-2-Mini** or
**Qwen3.8-27B (4-bit)** with the help of `llmfit`, serves the chosen model with
**vLLM** on `127.0.0.1` behind an API key, and shows live GPU and vLLM metrics.

```
 ◆ procept-tui   1 Hardware & Model  2 Models  3 Serve  4 Monitor  5 Chat  6 Remote Access  7 Benchmark   ● ready
 ─────────────────────────────────────────────────────────────────────────────────
 GPU 0 · NVIDIA GeForce RTX 4090  72°C  358 W
 util  ███████████████████████████████████████████████████████░░░  95%
 mem   ██████████████████████████████████████████████████░░░░░░░░ 21.6/24.0 GiB
 ...
```

## Requirements

- Node.js >= 20
- NVIDIA driver (`nvidia-smi`), and either Docker with the NVIDIA runtime or a
  Python environment with vLLM
- At least **24 GiB of free VRAM** across the selected GPUs
- Optional: `cloudflared`, if you want a public quick tunnel

## Install and run

```bash
npm install
npm run build                # emits dist/cli.js (executable)
npm install -g --prefix ~/.local .   # once: puts `procept-tui` on PATH (~/.local/bin), linked to this folder

procept-tui                  # the TUI (or: node dist/cli.js, or: npm run dev)
procept-tui download all     # fetch all built-in models' weights up front (resumable)

npm run dev -- --demo        # preview the UI with a mock core (no GPU needed)
```

### What happens on launch

1. The hardware is inspected: host, CPU/RAM, GPUs, and the free VRAM on the selected GPUs.
2. If a vLLM server started earlier by procept-tui is still running, the TUI
   **reattaches** to it and does not start a new one.
3. Both models' weights are looked for in `.procept/models` and the usual Hugging Face
   caches. Missing ones start downloading in the background (Models tab, progress bars).
4. `llmfit` runs on both candidates and a model is chosen. The reason is shown.
   With less than 24 GiB of usable VRAM, a red error appears and nothing is started.
5. Press **Enter** to start vLLM (if its weights are still downloading, it waits), or pass `--auto` to start it without asking.
6. When the server is ready, the TUI switches to the **Monitor** tab.

## Qwen3.8-Flash-Next (96 GB card)

`--model qwen3.8-flash-next-nvfp4` serves `nvidia/Qwen3.8-Flash-Next-NVFP4` (~133 GB, vLLM nightly, ~48 GiB of
system RAM for the n-gram table). It is never auto-picked, and is downloaded only when chosen
(`procept-tui download qwen3.8-flash-next-nvfp4`; `download all` skips it). RunPod steps and measured
limits: [docs/runpod-qwen3.8-next.md](docs/runpod-qwen3.8-next.md).

## Options

| Flag | Meaning |
| --- | --- |
| `--auto` | start vLLM without waiting for Enter |
| `--model inkling-2-mini\|qwen3.8-27b-4bit\|qwen3.8-flash-next-nvfp4` | force a model (the 24 GiB minimum still applies) |
| `--gpus 0,1` | GPU indices to serve on |
| `--port 8000` | local port (always bound to 127.0.0.1) |
| `--headless` | no TUI: print JSON lines and run until SIGINT/SIGTERM (implies `--auto`) |
| `--keep-server` | headless only: leave vLLM running when you exit |
| `--show-key` | headless only: print the full API key (masked by default) |
| `--tab 1-7` | tab to open first |
| `--models-dir <path>` | where weights live (default `.procept/models`; env `PROCEPT_MODELS_DIR`) |
| `--no-download` | don't auto-download missing models on launch |
| `--demo`, `--demo-lowvram`, `--demo-running` | mock core, for trying out the UI |

If stdin or stdout is not a TTY, procept-tui switches to `--headless` on its own.

## Keys

| Key | Where | Action |
| --- | --- | --- |
| `1`–`7`, `←` `→`, `Tab` | anywhere (in Chat only `Tab` / `←` `→`) | switch tabs |
| `↑↓` / `Enter` / `x` | Models | pick / start it (stops the running model first, if VRAM permits) / kill the running model |
| `d` / `D` / `c` / `f` / `-` | Models | download highlighted / download all missing / cancel download / rescan caches / remove a Hub-added model |
| `/` | Models | search Hugging Face: type, `↑↓` pick, `Enter` add & download, `Esc` back |
| `Enter` | anywhere, while it waits for confirmation | start vLLM |
| `s` / `x` / `r` | Serve | start / stop (also cancels a download) / restart |
| `a` | Monitor | show all GPUs, or only the selected ones |
| `Enter` / `Esc` / `↑↓` `PgUp` `PgDn` | Chat | send / stop generating / scroll |
| `Ctrl+T` / `Ctrl+L` / `Ctrl+U` | Chat | thinking on/off / clear chat / clear input |
| `b` / `x` | Benchmark | run the 1 / 16 / 64-at-once test / cancel it |
| `y` | Remote Access | copy the laptop commands (with the real key) to your clipboard via OSC 52, and save them to `.procept/remote-access.txt` |
| `k` | Remote Access | show or hide the API key |
| `R` | Remote Access | rotate the API key (asks first; restart the server to apply the new key) |
| `c` | Remote Access | turn the Cloudflare quick tunnel on or off |
| `q` (not in Chat), `Ctrl+C` | anywhere | quit. If a server is running you're asked: `Enter`/`s` (or `Ctrl+C` again) stops it and frees the VRAM (recommended); `k` keeps it running and the next launch reattaches; `Esc` cancels |

A server that you leave running keeps going after the TUI exits. Run
`procept-tui` again to reattach to it.

## Tabs

1. **Hardware & Model**: host, CPU/RAM, a GPU table (selected GPUs marked `▶`),
   usable VRAM, both llmfit results side by side (fits, score, estimated VRAM,
   tok/s, run mode), and the chosen model with the reason.
2. **Models**: the built-in models are Inkling-2-Mini, Qwen3.8-27B INT4 and a small test model,
   Qwen3.5-0.8B Weight-Space-Programming (`qwen3.5-0.8b-wsp`, ~6 GiB). The test model is never
   picked automatically: start it here (`Enter`) or with `--model qwen3.5-0.8b-wsp`. The tab shows each model's pinned revision, whether it is present and where it was
   found, and a progress bar while downloading. `/` searches the Hugging Face Hub; results
   vLLM can't serve here (no safetensors, MLX exports, non-chat pipelines, architectures the
   installed vLLM lacks, gated without a token) are marked ✘. Added models are pinned to their
   current commit and saved in `.procept/custom-models.json`; their VRAM need is estimated
   from the weight size.
3. **Serve**: the server phase (downloading, starting, loading, ready, error), backend, model,
   port, PID or container, and the tail of the log.
4. **Monitor**: utilization and memory bars for each GPU, refreshed every 1.5 s,
   plus vLLM metrics: running and waiting requests, KV-cache usage, and prompt and
   generation tokens/s.
5. **Chat**: talk to the running model directly (streams tokens, shows thinking dimmed,
   tokens/s per reply). History is kept for the session.
6. **Remote Access**: the API key and its file, the `ssh -L` command to run on your
   laptop, an example `curl`, and the optional Cloudflare quick tunnel.
7. **Benchmark**: `b` sends 1, then 16, then 64 simultaneous requests (256-token replies,
   short prompt, thinking off) and shows total tok/s, per-request tok/s, reply time and
   failures, plus KV-cache capacity from the vLLM log. The last run is saved to
   `.procept/bench.json` and shown on the next launch.

## Model weights

Weights live in **`.procept/models`** (Hugging Face hub-cache layout), on the shared
`/home/heck2` NFS, so every machine that mounts it reuses one copy. Each model is pinned to
an exact HF commit (`revision` in `src/core/models.ts`), so every machine serves identical
weights. A model counts as present when a complete snapshot of that revision exists in
`.procept/models` or any usual HF cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`,
`~/.cache/huggingface/hub`); vLLM is then pointed at that cache and started with
`HF_HUB_OFFLINE=1`, so startup never touches the network. Downloads run through `hf download`
and resume if interrupted; logs are in `.procept/download-*.log`.

## Connecting from a laptop

vLLM only listens on `127.0.0.1`. Forward the port over SSH. The Remote Access tab
shows the exact command:

```bash
ssh -N -L 8000:127.0.0.1:8000 you@server
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $(cat <key file>)" -H "Content-Type: application/json" \
  -d '{"model":"<served-model>","messages":[{"role":"user","content":"Hello!"}]}'
```

The Cloudflare quick tunnel (`c`) gives the server a public `*.trycloudflare.com`
URL. Every `/v1` request still needs the API key. Leave the tunnel off unless you need it.

## Headless and nohup

```bash
nohup node dist/cli.js --headless --gpus 0,1 > procept.log 2>&1 &
tail -f procept.log | jq -c 'select(.event != "log")'
```

Each line is a JSON object with an `event` field: `hardware`, `selection` or
`selection_error`, `access`, `status` (on each phase change), `log` (new vLLM log
lines), `stats` (every 10 s), `shutdown`, or `fatal`. SIGINT and SIGTERM stop the
server unless you pass `--keep-server`.

## Layout

```
src/cli.tsx           entry point: flags, TUI or headless
src/tui/core.ts       adapter to src/core/* (the only place that wires to the core modules)
src/tui/controller.ts launch flow state machine, shared by the TUI and headless mode
src/tui/App.tsx       Ink app: header, tab bar, footer, key handling
src/tui/tabs/*.tsx    the four tabs
src/tui/headless.ts   JSON-lines mode
src/tui/mock.ts       mock core used by --demo
src/core/*            hardware, selector (llmfit), vLLM server, access
```
