# Qwen3.8-Flash-Next NVFP4 on one RTX PRO 6000 (RunPod), 2026-12-02

## Result

It works. The model served on one 96 GB card through procept-tui, answered all five test prompts,
and no request failed in any completed load level. We did not reach the point of failure: the
session was ended during the stress run.

| | |
| --- | --- |
| Model | `nvidia/Qwen3.8-Flash-Next-NVFP4` @ `fc694b54fb0174e0913e6adf86691ef85a4ead47` (132.7 GB) |
| Pod | RunPod Secure Cloud, RTX PRO 6000 Blackwell Server Edition, US-NE-1, $2.69/h, 250 GB container disk |
| Image | `runpod/pytorch:1.0.7-cu1300-torch291-ubuntu2404` (driver 595.112.07) |
| vLLM | 0.35.0rc1.dev84+g40e16a241 (nightly), torch 2.14.0+cu132 |
| Weights on GPU | 73.73 GiB |
| KV cache | 14.36 GiB, 345,027 tokens (10.5 x 32k) |

## How Qwen did

Full output: [responses.txt](results/2026-12-02-rtx-pro-6000/responses.txt). This is a smoke test, not an evaluation.

| Prompt | Time | Result |
| --- | --- | --- |
| Introduce yourself | 0.8 s | correct (says it is Qwen, from Alibaba) |
| Bat and ball | 1.7 s | correct, $0.05 |
| Count "r" in "strawberry raspberry" | 3.9 s | correct, 3 + 3 = 6 |
| `merge_intervals` in Python | 1.7 s | looks correct (not executed); sorts the input in place |
| Weather in Tokyo, with a tool | 0.7 s | correct tool call `get_weather({"city":"Tokyo"})` |

The visible reasoning is terse and clipped ("We need answer classic puzzle. Done.").

## Concurrency

### procept-tui Benchmark tab, `--max-num-seqs 8` (the shipped setting)

256-token replies, short prompt, thinking off.

| At once | Total tok/s | Per request | Reply time | OK |
| --- | --- | --- | --- | --- |
| 1 | 91 | 91.0 | 2.8 s | 1/1 |
| 16 | 437 | 38.2 | 7.3 s | 16/16 |
| 64 | 489 | 20.2 | 19.0 s | 64/64 |

A second pass sampling `/metrics` showed **at most 8 running**; the rest waited (8 of 16, 56 of 64).

The tab also says "345,027 tokens shared, about 10.5 full 32k chats, about 172 chats of 2k". **The 172 figure
is wrong here**: the panel ignores `--max-num-seqs`. Screens: [tui-screens](results/2026-12-02-rtx-pro-6000/tui-screens-max-num-seqs-8.txt).

### Stress run, `--max-num-seqs 64` (edited on the pod only)

`scripts/stress.py`, random-token prompts, streaming, fixed-length replies.
Raw: [jsonl](results/2026-12-02-rtx-pro-6000/stress-max-num-seqs-64.jsonl).

| Requests | Prompt / output tokens | OK | Output tok/s | Peak running | Median / max first token | Peak KV | Preemptions (cumulative) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 30 / 256 | 64 | 1093 | 60 | 0.2 / 11.5 s | 100% | 0 |
| 128 | 30 / 256 | 128 | 1203 | 60 | 11.9 / 22.9 s | 100% | 0 |
| 256 | 30 / 256 | 256 | 1343 | 60 | 21.8 / 43.0 s | 100% | 0 |
| 512 | 30 / 256 | 512 | 1375 | 60 | 43.8 / 87.5 s | 100% | 0 |
| 32 | 8000 / 256 | 32 | 358 | 32 | 8.4 / 15.3 s | 98% | 0 |
| 64 | 8000 / 256 | 64 | 357 | 32 | 23.0 / 38.1 s | 98% | 0 |
| 16 | 31000 / 256 | 16 | 100 | 14 | 17.3 / 37.7 s | 97% | 3 |

Peaks: 94,147 MiB VRAM, 65 C, 484 W. Prompt throughput reached about 12,100 tok/s.

What this means:

- **Short chats:** about 60 run at once; more simply queue. Output tops out near 1,375 tok/s, 2.8x the 8-seq setting.
- **8k prompts:** about 32 at once. **31k prompts:** about 14 at once, with preemptions.
- Even tiny requests filled the KV cache at 60 running. Probably each sequence holds a fixed amount of
  hybrid-attention state (inferred, not verified).

**Not tested** (session ended): 64 x 31k, over-length requests, 1024+ queued, `--max-num-seqs` above 64,
`--max-model-len` above 32768, MTP speculative decoding, images/video.

## Timeline (UTC)

| Time | Step | Duration |
| --- | --- | --- |
| 20:38:36 | start: auth, checks, code change (before the pod existed) | ~1.3 min |
| 20:39:55 | pod created; SSH ready 13 s later | |
| ~20:41 | weights download and vLLM install started in parallel | |
| ~21:09 | download finished (about 75-85 MB/s) | ~28 min |
| ~21:10 | install found hung since early on; restarted | |
| 21:15:59 | vLLM installed | ~6 min after restart |
| 21:16:06 to 21:19:06 | model load to ready | 3 min |
| 21:19:25 | first responses | |
| 21:20:27 | TUI benchmark done | |
| 21:21:56 to 21:23:18 | restart with 64 seqs (weights in page cache) | ~80 s |
| 21:23 to ~21:30 | stress run | |
| 21:31:08 | pod deleted | |

Pod lifetime about **51 minutes, about $2.30** of GPU time at the list rate (computed; the balance could not be read).
Go to first response: about 41 minutes.

## How hard it was

The model was easy: the supplied `vllm serve` flags worked unchanged, and the code change is about 50 lines.
The trouble was around it:

| Problem | Effect | Fix |
| --- | --- | --- |
| `uv pip install` hung with 32 large wheels unfinished, no error | several minutes of idle GPU after the download ended | restart; `UV_HTTP_TIMEOUT=60`, timeout and retry in the script |
| Download at ~80 MB/s | ~28 min, most of the bill | network volume next time |
| No conda on the RunPod image | setup script would fail | falls back to `python3.12 -m venv` |
| Launch auto-downloads every missing model | would pull 133 GB onto any machine | new `explicitDownload` flag |
| Auto-delete timer using the pod's own key got `Unauthorized` | no on-pod safety net | timer run from the laptop |
| Log copy command killed its own SSH session just before deletion | full vLLM and install logs lost | don't `pkill -f` a name that appears in the same remote command |

## Golden path

1. Create a pod: RTX PRO 6000 (96 GB), Secure Cloud, image above, min CUDA 13.0, 250 GB container disk, port 22.
   ```bash
   runpodctl pod create --name qwen-next --image runpod/pytorch:1.0.7-cu1300-torch291-ubuntu2404 \
     --gpu-id "NVIDIA RTX PRO 6000 Blackwell Server Edition" --cloud-type SECURE --min-cuda-version 13.0 \
     --container-disk-in-gb 250 --volume-in-gb 0 --ports 22/tcp --wait
   ```
2. Set a deadline from your own machine: `runpodctl pod delete <id>` after N hours.
3. SSH in, then:
   ```bash
   git clone https://github.com/michaelvega/procept-tui && cd procept-tui
   scripts/runpod-qwen-next.sh
   procept-tui --no-download --model qwen3.8-flash-next-nvfp4     # tab 5 chat, tab 7 benchmark
   ```
4. Copy results off, then delete the pod.

Expect about 35 minutes to ready without a volume (the script has not been run end to end).

### Persistent disk (not created or tested yet)

- Create a ~200 GB network volume (about $14/month) in a datacenter that also offers the RTX PRO 6000,
  and attach it when creating the pod (`--network-volume-id`). It cannot be attached later.
- Run with `PROCEPT_HOME=/workspace/procept`, so weights and the vLLM env both persist.
- To seed weights cheaply, use a CPU pod with the volume and only run the download. Install vLLM on the
  GPU pod: `--torch-backend=auto` on a CPU pod would pick a CPU build.
- Load time from a network volume is unmeasured and may be much slower than the 3 minutes seen here.

## Known issues and next steps

- Benchmark tab capacity panel ignores `--max-num-seqs`.
- `--max-num-seqs 64` gave far more throughput than 8 with no failures; consider making it the default.
- Hardware tab shows a red "NOT ENOUGH VRAM" box when attaching to a running server.
- `llmfit` was not installed on the pod, so the selection screen had no estimates.
