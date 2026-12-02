import { mkdirSync, chmodSync, existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

/** Package root: this file lives at <pkg>/src/core/paths.ts or <pkg>/dist/core/paths.js. */
export const PKG_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');

/** State dir: $PROCEPT_HOME or <pkg>/.procept */
export function stateDir(): string {
  return process.env.PROCEPT_HOME ? resolve(process.env.PROCEPT_HOME) : join(PKG_ROOT, '.procept');
}

/** Create the state dir (mode 0700) if missing and return it. */
export function ensureStateDir(): string {
  const dir = stateDir();
  if (!existsSync(dir)) mkdirSync(dir, { recursive: true, mode: 0o700 });
  try {
    chmodSync(dir, 0o700);
  } catch {
    /* not ours to chmod; ignore */
  }
  return dir;
}

export const paths = {
  get stateDir() {
    return stateDir();
  },
  get apiKey() {
    return join(stateDir(), 'api_key');
  },
  /** Full vLLM server log (API key redacted). */
  get vllmLog() {
    return join(stateDir(), 'vllm.log');
  },
  /** JSON {pid, pgid, port, backend, model, containerId, startedAt}. */
  get serverPidFile() {
    return join(stateDir(), 'vllm.pid.json');
  },
  get cloudflaredLog() {
    return join(stateDir(), 'cloudflared.log');
  },
  get cloudflaredPidFile() {
    return join(stateDir(), 'cloudflared.pid');
  },
  /** Dedicated Python env created by scripts/setup-vllm.sh. */
  get pyenv() {
    return join(stateDir(), 'pyenv');
  },
  get vllmBin() {
    return join(stateDir(), 'pyenv', 'bin', 'vllm');
  },
  get hfBin() {
    return join(stateDir(), 'pyenv', 'bin', 'hf');
  },
  get setupScript() {
    return join(PKG_ROOT, 'scripts', 'setup-vllm.sh');
  },
};

/**
 * Model weights dir (Hugging Face hub-cache layout: models--Org--Name/...).
 * Precedence: $PROCEPT_MODELS_DIR (also set by --models-dir) > <stateDir>/models.
 * Passed to vLLM / hf as HF_HUB_CACHE; HF_HOME is left alone so the user's HF token still works.
 */
export function modelsDir(): string {
  return process.env.PROCEPT_MODELS_DIR ? resolve(process.env.PROCEPT_MODELS_DIR) : join(stateDir(), 'models');
}
