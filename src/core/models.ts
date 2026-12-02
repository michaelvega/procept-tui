// The two serving candidates. Research and sources: docs/models.md.
import type { BuiltinModelKey, ModelCandidate, ModelKey } from '../types.js';

/**
 * thinkingmachines/Inkling-2-Mini — 26.4B total / 3.4B active looped MoE (VLM).
 * Checkpoint (~20.2 GB) is MIXED precision: routed experts of 20/24 layers in NVFP4
 * (ModelOpt, 16-element blocks, FP8-E4M3 scales), experts of layers 20-23 in MXFP8,
 * attention/embeddings/router/vision in BF16. config.json: quant_method=modelopt,
 * quant_algo=NVFP4. The HF "8-bit" tag only reflects the F8_E4M3/U8 tensor dtypes.
 *
 * Arch `inkling2_loop` is NOT in vLLM 0.34.0 (latest release); it is in vLLM main
 * (needs >= 0.35.0). Use the dedicated `vllm/vllm-openai:inkling-2-mini` image
 * (or `:nightly`). Per the vLLM recipe, Ampere (SM80/86/89) is supported with a BF16 KV
 * cache and BF16 expert activations (weight-only FP4/FP8 path), so no --kv-cache-dtype fp8.
 * DSpark speculative decoding is omitted: it costs extra VRAM and this model is only
 * chosen in the tight 24-32 GiB band.
 */
export const INKLING_2_MINI: ModelCandidate = {
  key: 'inkling-2-mini',
  hfRepo: 'thinkingmachines/Inkling-2-Mini',
  revision: 'c9d028302cd0f035fdf8e7e91f089a4ce94d2195', // pinned 2026-11-28
  displayName: 'Inkling 2 Mini (26.4B-A3.4B MoE, NVFP4+MXFP8)',
  quantization: 'modelopt (mixed NVFP4 + MXFP8)',
  vllmArgs: [
    '--max-model-len', '32768',
    '--reasoning-parser', 'inkling',
    '--enable-auto-tool-choice',
    '--tool-call-parser', 'inkling',
  ],
  dockerImage: 'vllm/vllm-openai:inkling-2-mini',
  minVramGiB: 24, // MIN_USABLE_VRAM_GIB
};

/**
 * RedHatAI/Qwen3.8-27B-INT4 — W4A16 (INT4 weights, group 128, symmetric, AWQ smoothing +
 * GPTQ, compressed-tensors pack-quantized) of Qwen/Qwen3.8-27B. Runs on Ampere via vLLM's
 * Marlin W4A16 kernels (auto-detected from config.json, no --quantization flag needed).
 * ~19.5 GB on disk; 98.5-101% accuracy recovery vs BF16 (model card). No official Qwen
 * INT4/AWQ exists (Qwen only ships BF16 and FP8; FP8 on A40 is weight-only Marlin and 31 GB).
 * This is the INT4 variant used by the official vLLM recipe for Qwen3.8-27B.
 *
 * --language-model-only skips the vision tower (text serving, saves VRAM for KV cache).
 * The checkpoint carries static FP8 KV scales, but we keep the default (BF16) KV cache on
 * Ampere for safety; add `--kv-cache-dtype fp8` to roughly double KV capacity if desired.
 * Optional: --speculative-config '{"method":"mtp","num_speculative_tokens":3}' (built-in MTP).
 */
export const QWEN38_27B_4BIT: ModelCandidate = {
  key: 'qwen3.8-27b-4bit',
  hfRepo: 'RedHatAI/Qwen3.8-27B-INT4',
  revision: '71dface38d4cbfa34121f1d446d4a0fa1025f13c', // pinned 2026-11-28
  displayName: 'Qwen3.8-27B INT4 (W4A16, RedHatAI)',
  quantization: 'compressed-tensors (W4A16 int4, Marlin)',
  vllmArgs: [
    '--max-model-len', '65536',
    '--language-model-only',
    '--reasoning-parser', 'qwen3',
    '--enable-auto-tool-choice',
    '--tool-call-parser', 'qwen3_coder',
  ],
  dockerImage: 'vllm/vllm-openai:qwen38',
  minVramGiB: 32, // QWEN_MIN_USABLE_VRAM_GIB
};

/**
 * RikiyaT/Qwen3.5-0.8B-weight-space-programming — 0.87B BF16 fine-tune of Qwen/Qwen3.5-0.8B
 * (Qwen3_5ForConditionalGeneration, ~1.75 GB of weights). A small model for testing, offered on the
 * Models tab only: the VRAM rule in selector.ts never picks it, so it runs only when chosen
 * there (or with --model). Chat is text-only, so the vision tower is skipped; the config
 * allows 262K context, capped at 32K to keep the KV cache modest.
 */
export const QWEN35_08B_WSP: ModelCandidate = {
  key: 'qwen3.5-0.8b-wsp',
  hfRepo: 'RikiyaT/Qwen3.5-0.8B-weight-space-programming',
  revision: 'd1671a178705bcab7644806d23c535517f35723b', // pinned 2026-11-28
  displayName: 'Qwen3.5-0.8B Weight-Space-Programming (BF16, test model)',
  quantization: 'none (bfloat16, 0.87B params)',
  vllmArgs: [
    '--max-model-len', '32768',
    '--language-model-only',
    '--reasoning-parser', 'qwen3',
  ],
  minVramGiB: 6, // weights ~1.6 GiB + runtime + a small KV cache
};

/**
 * nvidia/Qwen3.8-Flash-Next-NVFP4 — 125B-total / 6B-active hybrid MoE (Qwen4ExpForConditionalGeneration)
 * plus a 51B n-gram embedding table and MTP weights, ~133 GB on disk in one repo. Needs a 96 GB
 * Blackwell card and vLLM nightly. The n-gram ("engram") table is kept in system RAM (~48 GiB).
 * Never picked automatically, and only downloaded when asked for.
 */
export const QWEN38_FLASH_NEXT: ModelCandidate = {
  key: 'qwen3.8-flash-next-nvfp4',
  hfRepo: 'nvidia/Qwen3.8-Flash-Next-NVFP4',
  revision: 'fc694b54fb0174e0913e6adf86691ef85a4ead47',
  displayName: 'Qwen3.8-Flash-Next NVFP4 (125B-A6B, needs 96 GB)',
  quantization: 'modelopt (NVFP4)',
  vllmArgs: [
    '--quantization', 'modelopt',
    '--trust-remote-code',
    '--engram-config', '{"cpu_offload":true}',
    '--max-model-len', '32768',
    '--max-num-seqs', '8',
    '--reasoning-parser', 'qwen3',
    '--enable-auto-tool-choice',
    '--tool-call-parser', 'qwen3_coder',
  ],
  dockerImage: 'vllm/vllm-openai:nightly',
  minVramGiB: 90,
  gpuMemoryUtilization: 0.95,
  explicitDownload: true,
};

/** Built-in models. Only the first two take part in automatic selection (see selector.ts). */
export const MODELS: Record<BuiltinModelKey, ModelCandidate> = {
  'inkling-2-mini': INKLING_2_MINI,
  'qwen3.8-27b-4bit': QWEN38_27B_4BIT,
  'qwen3.5-0.8b-wsp': QWEN35_08B_WSP,
  'qwen3.8-flash-next-nvfp4': QWEN38_FLASH_NEXT,
};

export function getModel(key: ModelKey): ModelCandidate | undefined {
  return MODELS[key as BuiltinModelKey];
}

/** Read --max-model-len from a candidate's vllmArgs (used for llmfit context planning). */
export function maxModelLen(m: ModelCandidate, fallback = 32768): number {
  const i = m.vllmArgs.indexOf('--max-model-len');
  const v = i >= 0 ? Number.parseInt(m.vllmArgs[i + 1] ?? '', 10) : NaN;
  return Number.isFinite(v) ? v : fallback;
}
