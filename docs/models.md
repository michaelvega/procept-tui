# Model candidates

Research date: 2026-11-27. Target hardware: shared 8x NVIDIA A40 46 GB (Ampere, sm_86, so no FP4
or FP8 tensor cores), NVIDIA driver 620.70.06 (CUDA 13.5). Code: `src/core/models.ts`,
`src/core/selector.ts`.

## Selection rule (user's rule, authoritative)

| usable VRAM (sum of free VRAM on selected GPUs) | model |
|---|---|
| `< 24 GiB` | none: `InsufficientVramError` |
| `24 <= v < 32 GiB` (the "about 24 GiB" band) | `thinkingmachines/Inkling-2-Mini` |
| `>= 32 GiB` | `RedHatAI/Qwen3.8-27B-INT4`. Extra VRAM goes to KV cache and batching, not to a bigger model |

Why the 32 GiB boundary (`QWEN_MIN_USABLE_VRAM_GIB`): Qwen INT4 weights take about 18.1 GiB, runtime
overhead (activations, CUDA graphs) is about 2-3 GiB, and 64K-token KV is 4 GiB (16 full-attention
layers x 64 KiB/token). On top of that comes the fixed linear-attention state. So Qwen needs about
26 GiB just to start one 64K sequence. 32 GiB is the next natural tier and leaves room for
concurrency. llmfit runs for information only and never overrides the rule. A manual override is
available: `selectModel(hw, 'qwen3.8-27b-4bit')`.

GPU selection (`src/core/hardware.ts`): `opts.gpus` takes priority, then `CUDA_VISIBLE_DEVICES`.
Otherwise the code auto-picks GPUs with at least 90% of their memory free, sorted by free memory
and trimmed to 1, 2, 4 or 8 GPUs. If no GPU is idle (the usual case on this shared box), it falls
back to the single GPU with the most free memory. For TP > 1, usable VRAM is computed as
`min(free) x count`, because vLLM shards weights evenly.

**Shared GPUs:** vLLM's `--gpu-memory-utilization` is a fraction of *total* memory, and vLLM
refuses to start if that much is not free. Use `suggestGpuMemoryUtilization(hw)` from
`selector.ts`, which takes free memory minus a 1.5 GiB margin on the tightest GPU and divides by
total memory.

---

## 1. thinkingmachines/Inkling-2-Mini

Sources: [model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
[config.json](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json),
[hf_quant_config.json](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/hf_quant_config.json),
[HF API](https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini?blobs=true),
[vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini) (`.md` variant),
[vLLM blog](https://vllm.ai/blog/2026-11-20-inkling2-mini),
[vLLM registry (main)](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/registry.py),
[Docker Hub tags](https://hub.docker.com/r/vllm/vllm-openai/tags?name=inkling).

- **Architecture:** `Inkling2LoopForConditionalGeneration` / `model_type: inkling2_loop`. A looped
  MoE VLM: 24 layers, with the middle 12 (layers 6-17) run 3 times, giving 48 layer visits per
  token. 128 routed experts with top-8 routing, a 23-layer ViT, a built-in DSpark/MTP speculator,
  and up to 1M context. Release date 2026-11-20, Apache-2.0, **not gated**.
- **Parameters:** 26.4B total and 3.4B active (5.4B effective active with 3 passes). The HF
  safetensors total is 26,388,646,440.
- **Size on disk:** 20.19 GB (sum of the repo files). The card says "about 20GB".
- **Quantization: is it 4-bit or 8-bit?** It is mixed precision and mostly 4-bit:
  - `config.json`: `quantization_config = {quant_method: "modelopt", quant_algo: "NVFP4"}`.
  - `hf_quant_config.json` (`quant_method: "inkling2"`) has these parameter groups:
    - **NVFP4** (e2m1, 16-element blocks, FP8-E4M3 scales, W4A4 with per-token NVFP4
      activations) for the routed-expert `w13`/`w2` weights of 20 of the 24 layers (40 tensors).
      This is the bulk of the parameters.
    - **MXFP8** (e4m3, 32x32 blocks, UE8M0 scales) for the experts of layers 20-23 (8 tensors).
    - **BF16** for attention, embeddings, norms, router, vision tower, MTP head and unembed.
      FP32 is used for a few small query and bias tensors.
  - The model card says: "single checkpoint of about 20GB, in mixed NVFP4 and MXFP8 precisions".
  - The HF **"8-bit" tag is misleading**. HF derives it from the tensor dtypes (`F8_E4M3` and
    `U8`, where `U8` is packed FP4 pairs). The user is essentially right: this is a native
    4-bit (NVFP4) checkpoint, with FP8 used only for the last 4 layers' experts.
- **vLLM support:** the `inkling2_loop` arch is **not in vLLM 0.34.0**, the latest PyPI release.
  It is in vLLM `main`, and the recipe says it requires vLLM >= 0.35.0 (unreleased, nightly wheels
  built for cu132). There **is** a dedicated Docker image, `vllm/vllm-openai:inkling-2-mini`
  (pushed 2026-11-20, plus `-x86_64-7cb5dae` and `-arm64-7cb5dae`), named in the vLLM blog.
  `vllm/vllm-openai:nightly` also works. The older `inkling-2-small` tag is for the Small model.
  This machine's driver supports CUDA 13.5, so cu13x images are fine.
- **Ampere / A40:** The vLLM recipe says: "Ampere and Ada GPUs (SM80, SM86, SM89) are supported,
  with a BF16 KV cache and BF16 expert activations". That means weight-only FP4/FP8 dequant
  kernels with no native W4A4. Verified hardware is Blackwell, Hopper and DGX Spark, so A40 is
  *supported but not verified upstream*. Do not use `--kv-cache-dtype fp8`.
- **Memory:** the card recommends "32GB or more of VRAM". About 18.8 GiB is weights. KV is cheap,
  about 32 KiB/token: only 8 full-attention layer visits per token, and the other layers use a
  1024-token sliding window. In the 24-32 GiB band, we use `--max-model-len 32768` and drop
  DSpark speculative decoding to save memory.
- **vLLM args used:** `--max-model-len 32768 --reasoning-parser inkling --enable-auto-tool-choice
  --tool-call-parser inkling`. Optional when VRAM allows: `--speculative-config
  '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'`.

## 2. Qwen3.8-27B 4-bit: `RedHatAI/Qwen3.8-27B-INT4`

Sources: [HF search API](https://huggingface.co/api/models?search=Qwen3.8-27B&sort=downloads),
[Qwen org listing](https://huggingface.co/api/models?author=Qwen&search=Qwen3.8),
[RedHatAI/Qwen3.8-27B-INT4](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4),
[vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B) (`.md?variant=int4&features=text_only,reasoning,tool_calling`),
[Qwen/Qwen3.8-27B card](https://huggingface.co/Qwen/Qwen3.8-27B).

**No official Qwen 4-bit exists.** The Qwen org ships only `Qwen/Qwen3.8-27B` (BF16, 55.6 GB) and
`Qwen/Qwen3.8-27B-FP8` (30.9 GB). FP8 on A40 would be weight-only Marlin at about 29 GiB, which is
too big for the 32 GiB tier with any KV cache.

Candidates compared (downloads as of 2026-11-27, safetensors size):

| repo | format | size | downloads | notes |
|---|---|---|---|---|
| **RedHatAI/Qwen3.8-27B-INT4** | compressed-tensors W4A16, int4 sym, group 128, AWQ smoothing + GPTQ, actorder static | 19.45 GB | 200,754 (released 2026-11-19) | **Chosen.** The INT4 variant in the official vLLM recipe. Published evals show 98.5-101% recovery vs BF16 (IFEval, MMLU-Pro, GSM8K-Platinum, MATH-500, GPQA-D, AIME25). Validated on vLLM 0.28.0. Vision tower kept in BF16. Static FP8 KV scales included |
| cyankiwi/Qwen3.8-27B-AWQ-INT4 | compressed-tensors W4A16, int4 asym, group 32 | 21.02 GB | 890,668 | Most-downloaded community AWQ. Larger (g32 plus zero points), no published eval numbers |
| nicosuter/Qwen3.8-27B-AWQ | compressed-tensors AWQ | 21.55 GB | 435,890 | Fewer docs |
| unsloth/, nvidia/, RadixArk/, Inferact/ ...-NVFP4 | NVFP4 (W4A4) | 21.9-23.4 GB | 0.37-2.0 M | Native only on Blackwell. On Ampere it falls back to W4A16 Marlin emulation, so there is no gain and it is a riskier path |
| RedHatAI/Qwen3.8-27B-MXFP4 | MXFP4 (W4A4 on SM100+, W4A16 Marlin elsewhere) | 19.83 GB | 3,693 | Works on Ampere via Marlin per the recipe, but has very few users |

Why the RedHatAI build wins on the A40: plain INT4 W4A16 maps directly onto vLLM's Marlin/Machete
W4A16 kernels on sm_80+ (the compressed-tensors `W4A16` scheme is auto-detected, so no
`--quantization` flag is needed). It is the smallest 4-bit build, it is the build the vLLM recipe
uses, and it has the best-documented accuracy.

- **Model:** `Qwen3_5ForConditionalGeneration`. 27.8B dense parameters, 64 layers: 16 full
  attention (4 KV heads, head_dim 256) and 48 linear-attention (Gated DeltaNet) layers. Has a
  vision tower and a built-in MTP head. Native context is 262,144 tokens. Apache-2.0, **not gated**.
- **vLLM:** requires >= 0.17.0 and `transformers >= 5.8.0`. The recipe image is
  `vllm/vllm-openai:qwen38`.
- **vLLM args used:** `--max-model-len 65536 --language-model-only --reasoning-parser qwen3
  --enable-auto-tool-choice --tool-call-parser qwen3_coder`. The tool parser comes from the vLLM
  recipe; the RedHat card uses `qwen3_xml`, and both exist. `--language-model-only` skips the
  vision encoder to free VRAM for KV.
  - Optional: `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` (built-in MTP).
  - Optional: `--kv-cache-dtype fp8`, which uses the checkpoint's static FP8 KV scales and halves
    KV memory. It is off by default on Ampere for safety.

---

## llmfit

llmfit 1.1.21. The PyPI wheel's binary needs glibc >= 2.39, but RHEL8 has 2.28, so it fails with
`GLIBC_2.29 not found`. Build it with cargo instead:
`cargo install llmfit --locked --root .procept`, which produces `.procept/bin/llmfit` (about
2.5 min to build).

Both repos are in llmfit's embedded DB by exact HF id. `src/core/llmfit.ts` runs these commands:

```
llmfit --no-dashboard plan <repo> --context <max-model-len> [--quant AWQ-4bit] --json   # requirements
llmfit --no-dashboard info <repo> --memory <usable/8>G --max-context <len> --json       # score / fit
```

- `plan` rejects `--quant NVFP4`, so Inkling uses its DB default, which is NVFP4.
- `--memory` is **per detected GPU**. llmfit always counts all 8 GPUs and ignores
  `CUDA_VISIBLE_DEVICES`, so we pass usable/8.
- `--no-dashboard` prevents a background web server from starting.

llmfit underestimates both footprints. It reports 15.3 GB for Inkling, against 20.2 GB on disk,
and 13.9 GB for Qwen INT4, against 19.45 GB on disk, because it ignores the BF16 vision tower and
embeddings and the MXFP8 layers. For Qwen, `info` scores it as a llama.cpp GGUF Q8_0, because the
DB entry's format is `gguf`. This is why llmfit is informational only.

Observed on this host (2026-11-27, GPU 3 selected, about 31 GiB free):

| model | fits | est. VRAM (plan, gpu path) | est. tok/s | score | run mode |
|---|---|---|---|---|---|
| inkling-2-mini (ctx 32768, NVFP4) | yes | 18.81 GiB | 76.2 | 74.5 | GPU / Perfect / vLLM |
| qwen3.8-27b-4bit (ctx 65536, AWQ-4bit) | yes | 18.39 GiB | 9.5 | 80.2 | GPU / Marginal / llama.cpp |
