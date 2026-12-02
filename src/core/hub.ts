// Hugging Face Hub search + a registry of user-added models (.procept/custom-models.json).
// A search result is "valid" when vLLM can serve it: safetensors weights, a generative
// pipeline, not an MLX/GGUF-only export, an architecture the installed vLLM knows, and
// (if gated) an HF token to download it with.
import { execFile } from 'node:child_process';
import { existsSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import type { ModelCandidate } from '../types.js';
import { ensureStateDir, paths } from './paths.js';

const HF = 'https://huggingface.co';

export interface HubResult {
  id: string;
  sha?: string;
  pipeline?: string;
  libraryName?: string;
  downloads: number;
  likes: number;
  gated: boolean;
  tags: string[];
  architectures: string[];
  modelType?: string;
  /** config.json quantization_config.quant_method; null when it is quantized without one (MLX). */
  quantMethod?: string | null;
  /** Parameter count per safetensors dtype, e.g. { BF16: 873436192 }. */
  paramsByDtype?: Record<string, number>;
  totalParams?: number;
  /** Estimated size of the weights in bytes (from the safetensors metadata). */
  weightBytes?: number;
  /** VRAM (GiB) estimated to start it with a modest KV cache. */
  estVramGiB?: number;
  /** Why it can't be served, or undefined when it can. */
  invalid?: string;
}

/** Pipelines vLLM serves as a chat/completions model. */
const GENERATIVE = new Set(['text-generation', 'image-text-to-text', 'any-to-any', 'text2text-generation', 'video-text-to-text']);
/** Bytes per element of each safetensors dtype (U32/I32 hold packed int4 words). */
const DTYPE_BYTES: Record<string, number> = {
  F64: 8, I64: 8, U64: 8, F32: 4, I32: 4, U32: 4, F16: 2, BF16: 2, I16: 2, U16: 2,
  F8_E4M3: 1, F8_E5M2: 1, F8_E8M0: 1, I8: 1, U8: 1, BOOL: 1, F4: 0.5, F6_E2M3: 0.75, F6_E3M2: 0.75,
};

function hfToken(): string | undefined {
  if (process.env.HF_TOKEN) return process.env.HF_TOKEN;
  const home = process.env.HF_HOME ?? join(homedir(), '.cache', 'huggingface');
  try {
    return readFileSync(join(home, 'token'), 'utf8').trim() || undefined;
  } catch {
    return undefined;
  }
}

function headers(): Record<string, string> {
  const t = hfToken();
  return t ? { Authorization: `Bearer ${t}` } : {};
}

/** Weights + ~15% (activations, CUDA graphs, sampler) + 2 GiB runtime + 2 GiB of KV cache. */
export function estimateVramGiB(weightBytes: number): number {
  return Math.ceil((weightBytes / 1024 ** 3) * 1.15 + 4);
}

function toResult(m: any, archs?: Set<string>): HubResult {
  const params: Record<string, number> | undefined = m.safetensors?.parameters;
  const weightBytes = params ? Object.entries(params).reduce((a, [dt, n]) => a + n * (DTYPE_BYTES[dt] ?? 2), 0) : undefined;
  const tags: string[] = m.tags ?? [];
  const r: HubResult = {
    id: m.id,
    sha: m.sha,
    pipeline: m.pipeline_tag,
    libraryName: m.library_name,
    downloads: m.downloads ?? 0,
    likes: m.likes ?? 0,
    gated: !!m.gated,
    tags,
    architectures: m.config?.architectures ?? [],
    modelType: m.config?.model_type,
    quantMethod: m.config?.quantization_config ? (m.config.quantization_config.quant_method ?? null) : undefined,
    paramsByDtype: params,
    totalParams: m.safetensors?.total,
    weightBytes,
    estVramGiB: weightBytes ? estimateVramGiB(weightBytes) : undefined,
  };
  r.invalid = whyInvalid(r, archs);
  return r;
}

function whyInvalid(r: HubResult, archs?: Set<string>): string | undefined {
  if (r.libraryName === 'mlx' || r.tags.includes('mlx') || /^mlx-community\//i.test(r.id) || r.quantMethod === null)
    return 'MLX export (Apple only)';
  if (!r.paramsByDtype) return 'no safetensors weights';
  if (r.pipeline && !GENERATIVE.has(r.pipeline)) return `not a chat model (${r.pipeline})`;
  if (!r.architectures.length) return 'no architecture in config.json';
  if (archs && !r.architectures.some((a) => archs.has(a))) return `vLLM doesn't support ${r.architectures[0]}`;
  if (r.gated && !hfToken()) return 'gated: accept the license on HF and run `hf auth login`';
  return undefined;
}

/** Search the Hub for models with safetensors weights, most-downloaded first. */
export async function searchHub(query: string, opts: { limit?: number; signal?: AbortSignal } = {}): Promise<HubResult[]> {
  const q = new URLSearchParams({ search: query.trim(), limit: String(opts.limit ?? 40), sort: 'downloads', direction: '-1', filter: 'safetensors' });
  for (const e of ['safetensors', 'pipeline_tag', 'downloads', 'likes', 'gated', 'config', 'sha', 'tags', 'library_name']) q.append('expand[]', e);
  const res = await fetch(`${HF}/api/models?${q}`, { headers: headers(), signal: opts.signal ?? AbortSignal.timeout(15_000) });
  if (!res.ok) throw new Error(`Hugging Face search failed: HTTP ${res.status}`);
  const archs = await supportedArchs();
  const list = ((await res.json()) as any[]).map((m) => toResult(m, archs));
  // A pasted exact repo id should always be found, even if it ranks low or has no safetensors tag.
  if (/^[\w.-]+\/[\w.-]+$/.test(query.trim()) && !list.some((r) => r.id.toLowerCase() === query.trim().toLowerCase())) {
    const one = await lookupHub(query.trim(), opts.signal).catch(() => undefined);
    if (one) list.unshift(one);
  }
  // Servable ones first, keeping download order within each group.
  return [...list.filter((r) => !r.invalid), ...list.filter((r) => r.invalid)];
}

/** Fetch one repo's metadata (for exact ids). */
export async function lookupHub(id: string, signal?: AbortSignal): Promise<HubResult> {
  const q = new URLSearchParams();
  for (const e of ['safetensors', 'pipeline_tag', 'downloads', 'likes', 'gated', 'config', 'sha', 'tags', 'library_name']) q.append('expand[]', e);
  const res = await fetch(`${HF}/api/models/${id}?${q}`, { headers: headers(), signal: signal ?? AbortSignal.timeout(15_000) });
  if (!res.ok) throw new Error(`${id}: HTTP ${res.status}`);
  return toResult(await res.json(), await supportedArchs());
}

// ------------------------------------------------------------ vLLM architectures

let archCache: Promise<Set<string> | undefined> | undefined;

/**
 * Architectures the installed vLLM can load (cached in .procept/vllm-archs.json, keyed by the
 * vllm binary's mtime). Undefined when vLLM isn't installed locally (e.g. docker backend).
 */
export function supportedArchs(): Promise<Set<string> | undefined> {
  archCache ??= (async () => {
    const py = join(paths.pyenv, 'bin', 'python');
    if (!existsSync(py) || !existsSync(paths.vllmBin)) return undefined;
    const stamp = statSync(paths.vllmBin).mtimeMs;
    const file = join(paths.stateDir, 'vllm-archs.json');
    try {
      const c = JSON.parse(readFileSync(file, 'utf8'));
      if (c.stamp === stamp && Array.isArray(c.archs)) return new Set<string>(c.archs);
    } catch {
      /* no cache yet */
    }
    const archs = await new Promise<string[] | undefined>((resolve) =>
      execFile(
        py,
        ['-c', 'import json; from vllm.model_executor.models import ModelRegistry as R; print(json.dumps(sorted(R.get_supported_archs())))'],
        { timeout: 120_000, maxBuffer: 4 << 20 },
        (err, out) => {
          if (err) return resolve(undefined);
          try {
            resolve(JSON.parse(String(out).trim().split('\n').pop()!));
          } catch {
            resolve(undefined);
          }
        },
      ),
    );
    if (!archs) return undefined;
    try {
      ensureStateDir();
      writeFileSync(file, JSON.stringify({ stamp, archs }));
    } catch {
      /* cache is optional */
    }
    return new Set(archs);
  })();
  return archCache;
}

// -------------------------------------------------------------- custom registry

const registryPath = () => join(paths.stateDir, 'custom-models.json');

export function loadCustomModels(): ModelCandidate[] {
  try {
    const list = JSON.parse(readFileSync(registryPath(), 'utf8'));
    return Array.isArray(list) ? list.map((m: ModelCandidate) => ({ ...m, custom: true })) : [];
  } catch {
    return [];
  }
}

function saveCustomModels(list: ModelCandidate[]) {
  ensureStateDir();
  writeFileSync(registryPath(), JSON.stringify(list, null, 2) + '\n', { mode: 0o600 });
}

export function addCustomModel(m: ModelCandidate) {
  saveCustomModels([...loadCustomModels().filter((x) => x.key !== m.key), { ...m, custom: true }]);
}

export function removeCustomModel(key: string) {
  saveCustomModels(loadCustomModels().filter((x) => x.key !== key));
}

/**
 * Turn a valid search result into a serving candidate pinned to its current commit.
 * Reads config.json to cap the context (vLLM rejects a --max-model-len above the model's).
 */
export async function toCandidate(r: HubResult): Promise<ModelCandidate> {
  if (r.invalid) throw new Error(`${r.id}: ${r.invalid}`);
  const rev = r.sha ?? 'main';
  let cfg: any = {};
  try {
    const res = await fetch(`${HF}/${r.id}/resolve/${rev}/config.json`, { headers: headers(), signal: AbortSignal.timeout(15_000) });
    if (res.ok) cfg = await res.json();
  } catch {
    /* fall back to vLLM's defaults */
  }
  const text = cfg.text_config ?? cfg;
  const maxPos: number | undefined = text.max_position_embeddings ?? cfg.max_position_embeddings;
  const args: string[] = [];
  if (maxPos) args.push('--max-model-len', String(Math.min(32768, maxPos)));
  // Chat is text-only: skip the vision tower of VLMs to leave more VRAM for the KV cache.
  if (r.pipeline === 'image-text-to-text' && cfg.vision_config) args.push('--language-model-only');
  if (/^qwen3/.test(r.modelType ?? '')) args.push('--reasoning-parser', 'qwen3');
  const quant = cfg.quantization_config?.quant_method ?? text.torch_dtype ?? text.dtype ?? cfg.torch_dtype ?? 'unknown';
  const params = r.totalParams ? ` · ${(r.totalParams / 1e9).toFixed(r.totalParams < 1e10 ? 2 : 1)}B params` : '';
  return {
    key: r.id,
    hfRepo: r.id,
    revision: r.sha,
    displayName: r.id,
    quantization: String(quant) + params,
    vllmArgs: args,
    minVramGiB: r.estVramGiB ?? 8,
    custom: true,
  };
}
