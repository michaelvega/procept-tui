// Wrapper around the `llmfit` CLI (https://pypi.org/project/llmfit/, Rust binary, v1.1.21).
//
// Install note (RHEL8, glibc 2.28): the PyPI wheel's binary needs glibc >= 2.39 and fails to
// start, so build it from crates.io instead:
//   cargo install llmfit --locked --root <project>/.procept     -> .procept/bin/llmfit
//
// How we use it (verified against llmfit 1.1.21):
//   llmfit --no-dashboard plan <hf-repo> --context <N> [--quant <Q>] --json
//       Hardware-independent requirements: weights GB, minimum VRAM incl. KV cache at N tokens,
//       estimated tok/s per run path (gpu / cpu_offload / cpu_only).
//   llmfit --no-dashboard info <hf-repo> --memory <G> --max-context <N> --json
//       Fit analysis + composite score against this machine. `--memory` overrides VRAM PER
//       DETECTED GPU (llmfit always sees all nvidia-smi GPUs and ignores CUDA_VISIBLE_DEVICES),
//       so we pass usableVramGiB / gpuCount to make its aggregate pool equal our usable VRAM.
// Both models are present in llmfit's embedded DB (it mirrors HF repos by exact id). `plan`
// rejects --quant NVFP4, so Inkling uses its DB default (NVFP4); Qwen INT4 is planned as
// AWQ-4bit (llmfit's W4A16 equivalent). `--no-dashboard` stops llmfit from spawning its
// background web dashboard. llmfit numbers labelled "GB" are GiB (A40 46068 MiB -> 44.99).
import { constants as fsConstants } from 'node:fs';
import { access } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { execa } from 'execa';
import type { HardwareReport, LlmfitResult, ModelCandidate, ModelKey } from '../types.js';
import { maxModelLen } from './models.js';

/** llmfit `plan --quant` value per model (undefined = llmfit DB default for that repo). */
const LLMFIT_QUANT: Record<ModelKey, string | undefined> = {
  'inkling-2-mini': undefined, // DB default is NVFP4; `--quant NVFP4` is rejected by plan
  'qwen3.8-27b-4bit': 'AWQ-4bit',
  'qwen3.5-0.8b-wsp': undefined,
  'qwen3.8-flash-next-nvfp4': undefined,
};

const TIMEOUT_MS = 60_000;

const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

async function isExecutable(p: string): Promise<boolean> {
  try {
    await access(p, fsConstants.X_OK);
    return true;
  } catch {
    return false;
  }
}

async function runsOk(bin: string): Promise<boolean> {
  try {
    const r = await execa(bin, ['--version'], { timeout: 10_000, reject: false });
    return r.exitCode === 0 && /llmfit/i.test(r.stdout);
  } catch {
    return false;
  }
}

let cachedBin: string | null | undefined;

/**
 * Locate a WORKING llmfit binary (a found-but-unrunnable binary, e.g. the PyPI build on old
 * glibc, is skipped). Search order: $LLMFIT_BIN, <project>/.procept/bin, <cwd>/.procept/bin,
 * $PATH, ~/.cargo/bin, ~/.local/bin. Result is cached for the process lifetime.
 */
export async function findLlmfit(): Promise<string | null> {
  if (cachedBin !== undefined) return cachedBin;
  const candidates: string[] = [];
  if (process.env.LLMFIT_BIN) candidates.push(process.env.LLMFIT_BIN);
  candidates.push(path.join(projectRoot, '.procept', 'bin', 'llmfit'));
  candidates.push(path.join(process.cwd(), '.procept', 'bin', 'llmfit'));
  for (const dir of (process.env.PATH ?? '').split(path.delimiter)) {
    if (dir) candidates.push(path.join(dir, 'llmfit'));
  }
  candidates.push(path.join(os.homedir(), '.cargo', 'bin', 'llmfit'));
  candidates.push(path.join(os.homedir(), '.local', 'bin', 'llmfit'));

  const seen = new Set<string>();
  for (const c of candidates) {
    if (seen.has(c)) continue;
    seen.add(c);
    if ((await isExecutable(c)) && (await runsOk(c))) {
      cachedBin = c;
      return c;
    }
  }
  cachedBin = null;
  return null;
}

type Json = Record<string, any>;

async function llmfitJson(bin: string, args: string[]): Promise<Json> {
  const r = await execa(bin, ['--no-dashboard', ...args], {
    timeout: TIMEOUT_MS,
    reject: false,
    env: { NO_COLOR: '1' },
  });
  let parsed: Json | undefined;
  try {
    parsed = JSON.parse(r.stdout) as Json;
  } catch {
    /* fall through */
  }
  if (parsed?.error) {
    throw new Error(`llmfit ${args[0]}: ${parsed.error.message ?? JSON.stringify(parsed.error)}`);
  }
  if (r.exitCode !== 0 || !parsed) {
    const msg = (r.stderr || r.stdout || `exit ${r.exitCode}`).toString().trim().slice(0, 500);
    throw new Error(`llmfit ${args[0]} failed: ${msg}`);
  }
  return parsed;
}

function errMsg(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

/**
 * Evaluate one candidate with llmfit against the selected GPUs. Never throws:
 * on any failure returns { fits: false, error }.
 * - estVramGiB / estTokensPerSec: from `plan` (gpu run path) at the model's --max-model-len.
 * - fits: plan's minimum GPU VRAM <= hw.usableVramGiB.
 * - score / runMode: from `info` with VRAM overridden to our usable budget.
 */
export async function runLlmfit(model: ModelCandidate, hw: HardwareReport): Promise<LlmfitResult> {
  const bin = await findLlmfit();
  if (!bin) {
    return {
      model: model.key,
      fits: false,
      error:
        'llmfit not found. Build it: cargo install llmfit --locked --root .procept ' +
        '(PyPI wheel needs glibc >= 2.39), or set LLMFIT_BIN.',
    };
  }

  const ctx = maxModelLen(model);
  const planArgs = ['plan', model.hfRepo, '--context', String(ctx), '--json'];
  const quant = LLMFIT_QUANT[model.key];
  if (quant) planArgs.push('--quant', quant);

  // llmfit multiplies --memory by the number of GPUs it detects (all GPUs on the box).
  const detected = Math.max(1, hw.gpus.length);
  const perGpuGiB = Math.max(0.1, hw.usableVramGiB / detected);
  const infoArgs = [
    'info', model.hfRepo,
    '--memory', `${perGpuGiB.toFixed(2)}G`,
    '--max-context', String(ctx),
    '--json',
  ];

  const [plan, info] = await Promise.allSettled([llmfitJson(bin, planArgs), llmfitJson(bin, infoArgs)]);
  if (plan.status === 'rejected' && info.status === 'rejected') {
    return {
      model: model.key,
      fits: false,
      error: `${errMsg(plan.reason)}; ${errMsg(info.reason)}`,
    };
  }

  const result: LlmfitResult = { model: model.key, fits: false };
  const raw: Json = { context: ctx, quant: quant ?? 'default', usableVramGiB: hw.usableVramGiB };
  const errors: string[] = [];

  if (plan.status === 'fulfilled') {
    const p = plan.value;
    raw.plan = p;
    const gpuPath = (p.run_paths as Json[] | undefined)?.find((r) => r.path === 'gpu');
    const minVram: number | undefined = gpuPath?.minimum?.vram_gb ?? p.minimum?.vram_gb;
    if (typeof minVram === 'number') {
      result.estVramGiB = Math.round(minVram * 100) / 100;
      result.fits = minVram <= hw.usableVramGiB;
    }
    if (typeof gpuPath?.estimated_tps === 'number') {
      result.estTokensPerSec = Math.round(gpuPath.estimated_tps * 10) / 10;
    }
  } else {
    errors.push(errMsg(plan.reason));
  }

  if (info.status === 'fulfilled') {
    raw.info = info.value;
    const m = (info.value.models as Json[] | undefined)?.[0];
    if (m) {
      if (typeof m.score === 'number') result.score = m.score;
      const fitLevel = m.fit_level ?? m.fit_label;
      result.runMode = [m.run_mode_label ?? m.run_mode, fitLevel, m.runtime_label ?? m.runtime]
        .filter(Boolean)
        .join(' / ');
      if (result.estVramGiB === undefined && typeof m.memory_required_gb === 'number') {
        result.estVramGiB = m.memory_required_gb;
        result.fits = m.memory_required_gb <= hw.usableVramGiB && m.run_mode === 'GPU';
      }
      if (result.estTokensPerSec === undefined && typeof m.estimated_tps === 'number') {
        result.estTokensPerSec = m.estimated_tps;
      }
    }
  } else {
    errors.push(errMsg(info.reason));
  }

  result.raw = raw;
  if (errors.length) result.error = errors.join('; ');
  return result;
}
