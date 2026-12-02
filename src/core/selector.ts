// Model selection. llmfit is run for information only; the USER'S RULE below is authoritative.
import { InsufficientVramError } from '../types.js';
import type { BuiltinModelKey, HardwareReport, LlmfitResult, ModelKey, Selection } from '../types.js';
import { runLlmfit } from './llmfit.js';
import { INKLING_2_MINI, MODELS, QWEN38_27B_4BIT } from './models.js';

/** Below this, nothing is served (matches InsufficientVramError's message). */
export const MIN_USABLE_VRAM_GIB = 24;

/**
 * Upper edge of the "roughly 24 GiB" band. 24 <= v < 32 -> Inkling-2-Mini; v >= 32 -> Qwen3.8-27B INT4.
 *
 * Why 32: Qwen3.8-27B INT4 needs ~18.1 GiB of weights (19.45 GB on disk), ~2-3 GiB for
 * activations / CUDA graphs / sampler, and KV for 16 full-attention layers at 64 KiB/token
 * (64K context = 4 GiB) plus fixed linear-attention state -> ~25-26 GiB just to start with a
 * single 64K sequence. 32 GiB is the next "natural" tier (e.g. a 32 GB card, or one A40 with
 * ~1/3 used by others) and leaves ~6 GiB of KV headroom so it is actually useful for batching.
 * Inkling-2-Mini (~18.8 GiB weights, ~32 KiB/token KV thanks to sliding-window layers) is the
 * only one of the two that starts reliably in 24-32 GiB.
 */
export const QWEN_MIN_USABLE_VRAM_GIB = 32;

export interface SelectOptions {
  /** Force a specific model, bypassing the VRAM band rule (the 24 GiB floor still applies). */
  override?: ModelKey;
  /** Also bypass the 24 GiB floor (for experiments; vLLM may OOM). */
  allowInsufficient?: boolean;
  /** Skip running llmfit (e.g. for fast tests). */
  skipLlmfit?: boolean;
}

/** Pure rule, exported for tests/TUI: which model the user's rule picks for a VRAM amount. */
export function ruleChoice(usableVramGiB: number): ModelKey | null {
  if (usableVramGiB < MIN_USABLE_VRAM_GIB) return null;
  if (usableVramGiB < QWEN_MIN_USABLE_VRAM_GIB) return INKLING_2_MINI.key;
  return QWEN38_27B_4BIT.key;
}

/**
 * Suggested vLLM --gpu-memory-utilization for the selected GPUs. vLLM interprets it as a fraction
 * of TOTAL per-GPU memory and refuses to start if that much is not free, so on shared GPUs it
 * must be derived from the tightest GPU's free memory (minus a safety margin for other users'
 * allocations that may grow).
 */
export function suggestGpuMemoryUtilization(hw: HardwareReport, marginGiB = 1.5): number {
  const sel = hw.gpus.filter((g) => hw.selectedGpuIndices.includes(g.index));
  if (sel.length === 0) return 0.9;
  const frac = Math.min(
    ...sel.map((g) => (g.memoryFreeMiB - marginGiB * 1024) / Math.max(1, g.memoryTotalMiB)),
  );
  return Math.max(0.05, Math.min(0.92, Math.floor(frac * 100) / 100));
}

function fmt(r: LlmfitResult | undefined): string {
  if (!r) return 'llmfit: not run';
  if (r.error && r.estVramGiB === undefined) return `llmfit: ${r.error}`;
  const parts = [
    r.fits ? 'fits' : 'does NOT fit',
    r.estVramGiB !== undefined ? `~${r.estVramGiB.toFixed(1)} GiB` : undefined,
    r.estTokensPerSec !== undefined ? `~${r.estTokensPerSec} tok/s` : undefined,
    r.score !== undefined ? `score ${r.score}` : undefined,
  ].filter(Boolean);
  return `llmfit: ${parts.join(', ')}`;
}

/**
 * Apply the user's rule. Second arg may be a bare ModelKey (manual override) or SelectOptions.
 * Throws InsufficientVramError when usable VRAM < 24 GiB (unless allowInsufficient).
 */
export async function selectModel(
  hw: HardwareReport,
  overrideOrOpts?: ModelKey | SelectOptions,
): Promise<Selection> {
  const opts: SelectOptions =
    typeof overrideOrOpts === 'string' ? { override: overrideOrOpts } : (overrideOrOpts ?? {});
  const v = hw.usableVramGiB;
  const gpus = hw.selectedGpuIndices.length;
  if (v < MIN_USABLE_VRAM_GIB && !opts.allowInsufficient) throw new InsufficientVramError(v);

  const llmfit: LlmfitResult[] = opts.skipLlmfit
    ? []
    : await Promise.all([runLlmfit(INKLING_2_MINI, hw), runLlmfit(QWEN38_27B_4BIT, hw)]);

  const ruleKey = ruleChoice(v);
  const key: ModelKey = opts.override ?? ruleKey ?? INKLING_2_MINI.key;
  const chosen = MODELS[key as BuiltinModelKey];
  if (!chosen) throw new Error(`Unknown model "${key}"`);
  const fit = llmfit.find((r) => r.model === key);
  const where = `${v.toFixed(1)} GiB usable VRAM on ${gpus} GPU(s) [${hw.selectedGpuIndices.join(',')}]`;

  let reason: string;
  if (opts.override) {
    reason =
      `Manual override: ${chosen.displayName}. ${where}; the VRAM rule would have picked ` +
      `${ruleKey ? MODELS[ruleKey as BuiltinModelKey].displayName : 'nothing (below 24 GiB)'}.`;
  } else if (ruleKey === null) {
    reason = `${where} is below ${MIN_USABLE_VRAM_GIB} GiB; forced ${chosen.displayName} (allowInsufficient).`;
  } else if (key === INKLING_2_MINI.key) {
    reason =
      `${where} is in the ~24 GiB band (${MIN_USABLE_VRAM_GIB} <= v < ${QWEN_MIN_USABLE_VRAM_GIB}): ` +
      `serving ${chosen.displayName}, the smaller-footprint model.`;
  } else {
    reason =
      `${where} is >= ${QWEN_MIN_USABLE_VRAM_GIB} GiB: serving ${chosen.displayName}; ` +
      `VRAM beyond the weights goes to KV cache / concurrent batching, not a bigger model.`;
  }
  reason += ` (${fmt(fit)}; rule is authoritative, llmfit is informational.)`;
  if (fit && !fit.fits && fit.estVramGiB !== undefined) {
    reason += ' Warning: llmfit estimates it may not fit.';
  }

  return { chosen, reason, llmfit };
}
