// GPU / host inspection. Read-only: only runs `nvidia-smi --query-gpu`, never
// touches other users' processes.
import os from 'node:os';
import { execa } from 'execa';
import type { GpuInfo, HardwareReport } from '../types.js';

const QUERY_FIELDS = [
  'index',
  'name',
  'memory.total',
  'memory.used',
  'memory.free',
  'utilization.gpu',
  'temperature.gpu',
  'power.draw',
] as const;

/** A GPU counts as "idle" (auto-selectable) when at least this fraction of its memory is free. */
export const IDLE_FREE_FRACTION = 0.9;

/** Tensor-parallel sizes vLLM handles well (must divide attention heads). */
export const TP_SIZES = [8, 4, 2, 1] as const;

const MIB_PER_GIB = 1024;

function num(field: string | undefined): number | undefined {
  if (field === undefined) return undefined;
  const v = Number.parseFloat(field.trim());
  return Number.isFinite(v) ? v : undefined; // "[N/A]", "[Not Supported]" -> undefined
}

/** Parse `nvidia-smi --format=csv,noheader,nounits` output for QUERY_FIELDS. */
export function parseNvidiaSmiCsv(stdout: string): GpuInfo[] {
  const gpus: GpuInfo[] = [];
  for (const line of stdout.split('\n')) {
    if (!line.trim()) continue;
    const f = line.split(',').map((s) => s.trim());
    if (f.length < QUERY_FIELDS.length) continue;
    const index = num(f[0]);
    if (index === undefined) continue;
    gpus.push({
      index,
      name: f[1] ?? 'unknown',
      memoryTotalMiB: num(f[2]) ?? 0,
      memoryUsedMiB: num(f[3]) ?? 0,
      memoryFreeMiB: num(f[4]) ?? 0,
      utilizationPct: num(f[5]) ?? 0,
      temperatureC: num(f[6]),
      powerW: num(f[7]),
    });
  }
  return gpus;
}

/** Live snapshot of all GPUs (for the utilization view). Returns [] if nvidia-smi is unavailable. */
export async function pollGpus(): Promise<GpuInfo[]> {
  try {
    const { stdout } = await execa(
      'nvidia-smi',
      [`--query-gpu=${QUERY_FIELDS.join(',')}`, '--format=csv,noheader,nounits'],
      { timeout: 15_000 },
    );
    return parseNvidiaSmiCsv(stdout);
  } catch {
    return [];
  }
}

/** Parse CUDA_VISIBLE_DEVICES ("0,3" -> [0,3]). UUID/MIG forms are ignored (returns undefined). */
export function parseCudaVisibleDevices(v: string | undefined): number[] | undefined {
  if (v === undefined || v.trim() === '') return undefined;
  const parts = v.split(',').map((s) => s.trim()).filter(Boolean);
  const ids = parts.map((p) => Number.parseInt(p, 10));
  if (ids.some((n, i) => !Number.isInteger(n) || String(n) !== parts[i])) return undefined;
  return ids;
}

/** Largest power-of-two TP size <= n (0 if n == 0). */
export function largestTpSize(n: number): number {
  return TP_SIZES.find((s) => s <= n) ?? 0;
}

/**
 * Choose serving GPUs.
 * - explicit list (opts.gpus or CUDA_VISIBLE_DEVICES): honored as given (unknown indices dropped),
 *   trimmed to a power-of-two count keeping the GPUs with the most free memory.
 * - otherwise: GPUs with >= 90% memory free, sorted by free memory desc, trimmed to a power of two.
 *   If NO GPU is idle (shared box is busy), fall back to the single GPU with the most free memory
 *   so the user still gets a (probably sub-24 GiB) measurement instead of nothing.
 */
export function selectGpus(gpus: GpuInfo[], explicit?: number[]): number[] {
  const byFreeDesc = (a: GpuInfo, b: GpuInfo) => b.memoryFreeMiB - a.memoryFreeMiB;
  let pool: GpuInfo[];
  if (explicit && explicit.length > 0) {
    const want = new Set(explicit);
    pool = gpus.filter((g) => want.has(g.index)).sort(byFreeDesc);
  } else {
    pool = gpus
      .filter((g) => g.memoryTotalMiB > 0 && g.memoryFreeMiB / g.memoryTotalMiB >= IDLE_FREE_FRACTION)
      .sort(byFreeDesc);
    if (pool.length === 0 && gpus.length > 0) pool = [...gpus].sort(byFreeDesc).slice(0, 1);
  }
  return pool.slice(0, largestTpSize(pool.length)).map((g) => g.index);
}

/**
 * Usable VRAM for tensor-parallel serving. vLLM shards evenly across TP ranks, so the
 * effective budget is limited by the tightest GPU: min(free) * count. This equals the plain
 * sum of free VRAM when the selected GPUs are equally free (the normal idle case) and avoids
 * over-promising when one rank is much fuller than the others.
 */
function usableGiB(selected: GpuInfo[]): number {
  if (selected.length === 0) return 0;
  const minFree = Math.min(...selected.map((g) => g.memoryFreeMiB));
  return (minFree * selected.length) / MIB_PER_GIB;
}

export async function inspectHardware(opts: { gpus?: number[] } = {}): Promise<HardwareReport> {
  const gpus = await pollGpus();
  const explicit = opts.gpus ?? parseCudaVisibleDevices(process.env.CUDA_VISIBLE_DEVICES);
  const selectedGpuIndices = selectGpus(gpus, explicit);
  const selected = gpus.filter((g) => selectedGpuIndices.includes(g.index));
  return {
    hostname: os.hostname(),
    cpuCores: os.cpus().length,
    ramTotalGiB: os.totalmem() / 1024 ** 3,
    gpus,
    selectedGpuIndices,
    usableVramGiB: usableGiB(selected),
  };
}
