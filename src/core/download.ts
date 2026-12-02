// Model weight downloads into modelsDir() (HF hub-cache layout), pinned to model.revision.
// A model counts as downloaded only after `hf download` exits 0, which writes a marker file;
// interrupted downloads resume on the next attempt.
import { spawn } from 'node:child_process';
import { existsSync, lstatSync, mkdirSync, openSync, closeSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { homedir } from 'node:os';
import type { ModelCandidate } from '../types.js';
import { modelsDir, paths } from './paths.js';

export interface DownloadProgress {
  repo: string;
  bytesDone: number;
  bytesTotal?: number;
}

export interface DownloadHandle {
  done: Promise<void>;
  cancel(): void;
}

export function repoCacheDir(repo: string): string {
  return join(modelsDir(), 'models--' + repo.replace(/\//g, '--'));
}

function markerPath(m: ModelCandidate, root = modelsDir()): string {
  return join(root, 'models--' + m.hfRepo.replace(/\//g, '--'), `.procept-complete-${m.revision ?? 'main'}`);
}

/** HF hub caches we search, procept's own first. */
export function cacheRoots(): string[] {
  const env = process.env;
  const roots = [
    modelsDir(),
    env.HF_HUB_CACHE,
    env.HF_HOME && join(env.HF_HOME, 'hub'),
    join(homedir(), '.cache', 'huggingface', 'hub'),
    '/home/heck2/mvega38/hf-cache/hub',
    '/home/heck2/mvega38/hf-cache',
  ].filter((r): r is string => !!r);
  return [...new Set(roots.map((r) => resolve(r)))];
}

/** Snapshot of the pinned revision is complete: config + every weight shard resolves. */
function snapshotComplete(m: ModelCandidate, root: string): boolean {
  const repoDir = join(root, 'models--' + m.hfRepo.replace(/\//g, '--'));
  let rev = m.revision;
  if (!rev) {
    try {
      rev = readFileSync(join(repoDir, 'refs', 'main'), 'utf8').trim();
    } catch {
      return false;
    }
  }
  const snap = join(repoDir, 'snapshots', rev);
  if (!existsSync(join(snap, 'config.json'))) return false;
  const idx = join(snap, 'model.safetensors.index.json');
  try {
    const shards = new Set(Object.values((JSON.parse(readFileSync(idx, 'utf8')) as { weight_map: Record<string, string> }).weight_map));
    for (const f of shards) statSync(join(snap, f)); // throws on missing / dangling link
    return shards.size > 0;
  } catch {
    return existsSync(join(snap, 'model.safetensors')) && statSync(join(snap, 'model.safetensors')).size > 0;
  }
}

/**
 * Cache root holding a complete copy of this exact revision, or undefined.
 * procept's marker (written after a successful `hf download`) wins; otherwise any
 * known cache with a complete snapshot counts.
 */
export function locateModel(m: ModelCandidate): string | undefined {
  if (existsSync(markerPath(m))) return modelsDir();
  return cacheRoots().find((r) => snapshotComplete(m, r));
}

/** True when a complete copy of this exact revision exists in any known cache. */
export function isDownloaded(m: ModelCandidate): boolean {
  return locateModel(m) !== undefined;
}

/**
 * Bytes of a repo's completed files (snapshot symlinks resolved). Newer huggingface_hub
 * stores blobs in a shared, deduplicated <cache>/blobs dir, so per-repo dirs hold only links.
 */
export function downloadedBytes(repo: string): number {
  const blobs = join(repoCacheDir(repo), 'blobs');
  let total = 0;
  try {
    for (const f of readdirSync(blobs)) {
      try {
        total += statSync(join(blobs, f)).size; // follows the link into the shared store
      } catch {
        /* dangling link / vanished mid-rename */
      }
    }
  } catch {
    /* not started yet */
  }
  return total;
}

/** Real bytes under a dir (symlinks not followed), including partial downloads. */
function dirBytes(dir: string): number {
  let total = 0;
  let entries: string[];
  try {
    entries = readdirSync(dir);
  } catch {
    return 0;
  }
  for (const e of entries) {
    const p = join(dir, e);
    try {
      const st = lstatSync(p);
      if (st.isDirectory()) total += dirBytes(p);
      else if (st.isFile()) total += st.size;
    } catch {
      /* vanished */
    }
  }
  return total;
}

/** Total size of the pinned revision from the HF API (undefined if offline). */
export async function remoteSize(m: ModelCandidate): Promise<number | undefined> {
  const rev = m.revision ?? 'main';
  const headers: Record<string, string> = {};
  if (process.env.HF_TOKEN) headers.Authorization = `Bearer ${process.env.HF_TOKEN}`;
  try {
    const r = await fetch(`https://huggingface.co/api/models/${m.hfRepo}/revision/${rev}?blobs=true`, {
      headers,
      signal: AbortSignal.timeout(15_000),
    });
    if (!r.ok) return undefined;
    const d = (await r.json()) as { siblings?: { size?: number }[] };
    return d.siblings?.reduce((a, s) => a + (s.size ?? 0), 0);
  } catch {
    return undefined;
  }
}

function hfBin(): string {
  return existsSync(paths.hfBin) ? paths.hfBin : 'hf';
}

/**
 * Download (or resume / verify) a model's pinned revision. Progress is reported
 * every `intervalMs` by measuring bytes on disk. Output goes to .procept/download-<repo>.log.
 */
export function downloadModel(
  m: ModelCandidate,
  onProgress?: (p: DownloadProgress) => void,
  intervalMs = 2000,
): DownloadHandle {
  mkdirSync(modelsDir(), { recursive: true });
  const logPath = join(paths.stateDir, `download-${m.hfRepo.replace(/\//g, '--')}.log`);
  const fd = openSync(logPath, 'a');
  const args = ['download', m.hfRepo, '--max-workers', '8'];
  if (m.revision) args.push('--revision', m.revision);
  const child = spawn(hfBin(), args, {
    stdio: ['ignore', fd, fd],
    env: { ...process.env, HF_HUB_CACHE: modelsDir(), HF_XET_HIGH_PERFORMANCE: '1', HF_HUB_OFFLINE: '0' },
  });
  closeSync(fd);

  let total: number | undefined;
  void remoteSize(m).then((t) => (total = t));
  // Progress = what this repo already had + everything written to the cache since we began
  // (partials land in the shared blob store before they are linked into the repo).
  const base = downloadedBytes(m.hfRepo);
  const dirBase = dirBytes(modelsDir());
  const report = () => {
    const done = Math.max(downloadedBytes(m.hfRepo), base + dirBytes(modelsDir()) - dirBase);
    onProgress?.({ repo: m.hfRepo, bytesDone: total ? Math.min(done, total) : done, bytesTotal: total });
  };
  const timer = setInterval(report, intervalMs);
  report();

  let cancelled = false;
  const done = new Promise<void>((resolve, reject) => {
    child.once('error', (e) => {
      clearInterval(timer);
      reject(new Error(`could not run hf (${e.message}); run scripts/setup-vllm.sh`));
    });
    child.once('exit', (code, signal) => {
      clearInterval(timer);
      if (cancelled) return reject(new Error('download cancelled'));
      if (code !== 0) return reject(new Error(`hf download ${m.hfRepo} failed (${signal ?? `exit ${code}`}); see ${logPath}`));
      writeFileSync(markerPath(m), new Date().toISOString() + '\n');
      report();
      resolve();
    });
  });
  return {
    done,
    cancel() {
      cancelled = true;
      child.kill('SIGTERM');
    },
  };
}

export const fmtGB = (b: number) => (b / 1e9).toFixed(1) + ' GB';
