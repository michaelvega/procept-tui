---
name: procept-tui
description: Install, run and operate procept-tui, the terminal UI that inspects GPUs, serves a model with vLLM and monitors it. Use for installing or building it, its CLI commands and flags, what each of its seven tabs does and their keys, headless mode, remote access, benchmarking and troubleshooting.
---

# procept-tui

Inspects the machine's GPUs, picks a model with help from `llmfit`, serves it with vLLM on
`127.0.0.1` behind an API key, and shows live GPU and vLLM metrics.

## Safety rules for agents

- Running `procept-tui` without a TTY (as from an agent's shell) **switches to `--headless`,
  which implies `--auto` and starts a vLLM server**. Use `--help` or `--demo` to look around,
  and start a real server only when the user asks.
- GPUs may be shared. Check `nvidia-smi` first, pick GPUs with `--gpus`, and never stop other
  users' processes.
- Stopping or switching models ends active requests. Ask first.
- Never print or commit `.procept/api_key`. `--show-key` and the Cloudflare tunnel need an
  explicit request.

## Install

Requires Node.js >= 20, an NVIDIA driver (`nvidia-smi`), conda (or Docker with the NVIDIA
runtime) and at least 24 GiB of free VRAM across the selected GPUs. `cloudflared` is optional.

```bash
gh repo clone michaelvega/procept-tui && cd procept-tui
npm install
npm run build                          # emits dist/cli.js
npm install -g --prefix ~/.local .     # puts procept-tui on PATH (~/.local/bin), linked to this folder
scripts/setup-vllm.sh                  # vLLM nightly into .procept/pyenv
procept-tui --help
```

| Setup variant | Command |
| --- | --- |
| Latest stable vLLM (enough for Qwen3.8-27B; Inkling needs nightly) | `VLLM_CHANNEL=stable scripts/setup-vllm.sh` |
| Upgrade an existing env | `FORCE=1 scripts/setup-vllm.sh` |
| conda not found | `CONDA_EXE=/path/to/conda scripts/setup-vllm.sh` |

`llmfit` is informational. If the prebuilt binary fails on old glibc (RHEL 8), build it with
`cargo install llmfit --locked --root .procept`.

## CLI commands

```bash
procept-tui                                   # the TUI
procept-tui download all                      # fetch all built-in weights (resumable, large)
procept-tui download qwen3.8-27b-4bit         # fetch one model
procept-tui --model qwen3.8-27b-4bit --gpus 0,1 --auto
procept-tui --demo                            # mock core, no GPU needed

npm run dev                                   # run from source
npm run dev -- --demo
npm run typecheck
npm start                                     # node dist/cli.js
```

Model keys: `inkling-2-mini`, `qwen3.8-27b-4bit`, `qwen3.5-0.8b-wsp` (small test model, never
picked automatically), `qwen3.8-flash-next-nvfp4` (96 GB card, ~133 GB download, only when chosen;
see `docs/runpod-qwen3.8-next.md`).

| Flag | Meaning |
| --- | --- |
| `--auto` | start vLLM without waiting for Enter |
| `--model <key>` | force a model (the 24 GiB minimum still applies) |
| `--gpus 0,1` | GPU indices to serve on |
| `--port <n>` | local port, default 8000, bound to 127.0.0.1 |
| `--headless` | no TUI, JSON lines (implies `--auto`) |
| `--keep-server` | headless: leave vLLM running on exit |
| `--show-key` | headless: print the full API key |
| `--tab <1-7>` | tab to open first |
| `--models-dir <path>` | weights location (default `.procept/models`, env `PROCEPT_MODELS_DIR`) |
| `--no-download` | don't auto-download missing models |
| `--demo`, `--demo-lowvram`, `--demo-running` | mock core variants |
| `-h`, `--help` | usage |

## Tabs

Global keys: `1`-`7`, `←` `→` or `Tab` switch tabs. `Enter` starts vLLM while it waits for
confirmation (except on Models, where it acts on the highlighted model). `q` or `Ctrl+C` quits.
In Chat and in Hub search, typing goes to the input, so switch with `Tab` and quit with `Ctrl+C`.

| # | Tab | Shows | Keys |
| --- | --- | --- | --- |
| 1 | Hardware & Model | host, CPU/RAM, GPUs, usable VRAM, llmfit results, chosen model and reason | `Enter` start |
| 2 | Models | built-in and Hub-added models, presence, download progress | `↑↓` pick, `Enter`/`s`/`w` start or switch, `x`/`k` kill, `d` download highlighted (all missing if it is present), `D` all missing, `c` cancel download, `f` rescan, `/` search Hub, `-` remove Hub-added model |
| 3 | Serve | phase, backend, model, address, PID or container, log tail | `s` start, `x` stop or cancel download, `r` restart |
| 4 | Monitor | per-GPU utilization and memory, running/waiting requests, KV-cache use, tokens/s | `a` all or selected GPUs |
| 5 | Chat | talk to the running model | `Enter` send, `Esc` stop, `↑↓`/`PgUp`/`PgDn` scroll, `Ctrl+T` thinking, `Ctrl+L` clear chat, `Ctrl+U` clear input |
| 6 | Remote Access | API key, SSH tunnel command, example curl, Cloudflare tunnel | `y` copy commands with the real key and save to `.procept/remote-access.txt`, `k` show/hide key, `R` rotate key (restart to apply), `c` toggle tunnel |
| 7 | Benchmark | 1 / 16 / 64 concurrent requests: tok/s, reply time, failures, KV capacity | `b` run, `x` cancel |

Hub search (`/` on Models): type, `↑↓`/`PgUp`/`PgDn` pick, `Enter` add and download, `Ctrl+U`
clear, `Esc` back.

Quit prompt while a server runs: `Enter`/`s` stops it and frees VRAM, `k` keeps it running
(the next launch reattaches), `Esc` cancels.

The Benchmark tab uses a short prompt and 256-token replies. It does not represent long-prompt
workloads.

## Headless

```bash
nohup procept-tui --headless --gpus 0,1 > procept.log 2>&1 &
tail -f procept.log | jq -c 'select(.event != "log")'
```

Events: `hardware`, `selection` / `selection_error`, `access`, `download`, `status`, `log`,
`stats`, `shutdown`, `fatal`. SIGINT or SIGTERM stops the server unless `--keep-server`.

## Remote access

```bash
ssh -N -L 8000:127.0.0.1:8000 user@server
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"<model-key>","messages":[{"role":"user","content":"Hello!"}]}'
```

The Cloudflare quick tunnel is public. `/v1` needs the key, but `/health` and `/metrics` don't.

## Model selection

Under 24 GiB usable VRAM: nothing starts. 24 to under 32 GiB: Inkling-2-Mini. 32 GiB or more:
Qwen3.8-27B INT4. Details in `docs/models.md`.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Server enters `error` | Serve tab log, or `.procept/vllm.log` |
| CUDA out of memory, or not enough free memory | `nvidia-smi`; choose freer GPUs with `--gpus` |
| Download stalls or fails | `.procept/download-*.log`; rerun, downloads resume |
| `No such file or directory: 'ninja'` | rerun `scripts/setup-vllm.sh` to install precompiled kernels |
| Port in use | `--port <n>`, or run `procept-tui` to reattach to an existing server |

State lives in `<package>/.procept/` (override with `PROCEPT_HOME`). More in `README.md` and
`docs/serving.md`.
