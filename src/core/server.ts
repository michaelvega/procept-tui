import { EventEmitter } from 'node:events';
import { spawn, execFile } from 'node:child_process';
import {
  closeSync,
  existsSync,
  openSync,
  readFileSync,
  readdirSync,
  readSync,
  fstatSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { createConnection } from 'node:net';
import { dirname } from 'node:path';
import type { ModelCandidate, ModelKey, ServerStatus, ServingBackend } from '../types.js';
import { ensureStateDir, modelsDir, paths } from './paths.js';
import { downloadModel, isDownloaded, locateModel, type DownloadHandle } from './download.js';

export const DEFAULT_DOCKER_IMAGE = 'vllm/vllm-openai:latest';
const HOST = '127.0.0.1';
const LOG_TAIL_LINES = 200;
const CONTAINER_NAME = 'procept-vllm';

export interface StartOptions {
  port?: number;
  /** Override the auto-computed --gpu-memory-utilization. */
  gpuMemoryUtilization?: number;
  /** --max-model-len; omitted means vLLM's default for the model. */
  maxModelLen?: number;
  /** Force a backend instead of auto-detecting. */
  backend?: ServingBackend;
  /** Additional raw vLLM flags appended after model.vllmArgs. */
  extraArgs?: string[];
}

export interface VllmServerOptions {
  /** Path to the vllm CLI; defaults to .procept/pyenv/bin/vllm, then `vllm` on PATH. */
  vllmBin?: string;
  /** Status/metrics polling interval. */
  pollMs?: number;
  /** Grace period between SIGTERM and SIGKILL in stop(). */
  stopTimeoutMs?: number;
  /** Default port when start() gets none. */
  port?: number;
}

interface PidFile {
  backend: ServingBackend;
  pid?: number; // python backend: process-group leader
  containerId?: string;
  port: number;
  model?: ModelKey;
  hfRepo?: string;
  gpuIndices: number[];
  startedAt: number;
}

/** Events: 'status' (ServerStatus), 'log' (line: string), 'ready' (), 'exit' (). */
export class VllmServer extends EventEmitter {
  private st: ServerStatus = { phase: 'idle', host: HOST, port: 8000, logTail: [] };
  private apiKey = '';
  private pollTimer?: NodeJS.Timeout;
  private tailTimer?: NodeJS.Timeout;
  private logOffset = 0;
  private partial = '';
  private lastCounters?: { t: number; prompt: number; gen: number };
  private dockerLogs?: ReturnType<typeof spawn>;
  private readonly pollMs: number;
  private readonly stopTimeoutMs: number;
  private readonly vllmBin: string;
  private startedAt = 0;
  private stopping = false;
  private download?: DownloadHandle;
  private readonly defaultPort: number;

  constructor(opts: VllmServerOptions = {}) {
    super();
    this.pollMs = opts.pollMs ?? 2000;
    this.stopTimeoutMs = opts.stopTimeoutMs ?? 30_000;
    this.vllmBin = opts.vllmBin ?? (existsSync(paths.vllmBin) ? paths.vllmBin : 'vllm');
    this.defaultPort = opts.port ?? 8000;
    this.st.port = this.defaultPort;
  }

  status(): ServerStatus {
    return { ...this.st, logTail: [...this.st.logTail], metrics: this.st.metrics && { ...this.st.metrics } };
  }

  /** Seconds since start() (or since the attached server was started). */
  uptimeSec(): number {
    return this.startedAt ? (Date.now() - this.startedAt) / 1000 : 0;
  }

  private update(patch: Partial<ServerStatus>): void {
    this.st = { ...this.st, ...patch };
    this.emit('status', this.status());
  }

  private fail(error: string): void {
    this.update({ phase: 'error', error });
  }

  /** docker backend only if the daemon is reachable by this user. */
  static async detectBackend(): Promise<ServingBackend> {
    const ok = await run('docker', ['ps', '-q']).then(
      (r) => r.code === 0,
      () => false,
    );
    return ok ? 'docker' : 'python';
  }

  async start(model: ModelCandidate, gpuIndices: number[], apiKey: string, opts: StartOptions = {}): Promise<void> {
    if (['downloading', 'starting', 'loading', 'ready'].includes(this.st.phase)) {
      throw new Error(`server already ${this.st.phase}`);
    }
    if (!gpuIndices.length) throw new Error('no GPUs selected');
    if (!apiKey) throw new Error('missing API key');
    ensureStateDir();
    const existing = readPidFile();
    if (existing && (await isAlive(existing))) {
      throw new Error(`a procept vLLM server is already running (${describe(existing)}); attach() or stop() it first`);
    }
    const port = opts.port ?? this.defaultPort;
    if (await portInUse(port)) throw new Error(`port ${port} on 127.0.0.1 is already in use`);

    this.apiKey = apiKey;
    this.stopping = false;
    this.lastCounters = undefined;
    this.startedAt = Date.now();
    // Fetch weights first (pinned revision, into modelsDir()) so vLLM never downloads
    // silently during startup and can run fully offline.
    if (!isDownloaded(model)) {
      this.update({ phase: 'downloading', model: model.key, port, error: undefined, logTail: [], download: { repo: model.hfRepo, bytesDone: 0 } });
      this.download = downloadModel(model, (p) => this.update({ download: p }));
      try {
        await this.download.done;
      } catch (e) {
        this.download = undefined;
        if (this.stopping) return this.update({ phase: 'stopped', download: undefined });
        this.fail(`model download failed: ${(e as Error).message}`);
        throw e;
      }
      this.download = undefined;
      if (this.stopping) return this.update({ phase: 'stopped', download: undefined });
    }

    const hubCache = locateModel(model) ?? modelsDir();
    const backend = opts.backend ?? (await VllmServer.detectBackend());
    this.update({
      download: undefined,
      phase: 'starting',
      backend,
      port,
      model: model.key,
      error: undefined,
      pid: undefined,
      containerId: undefined,
      metrics: undefined,
      logTail: [],
    });

    // Rotate the previous log.
    try {
      if (existsSync(paths.vllmLog)) renameSync(paths.vllmLog, paths.vllmLog + '.1');
    } catch {
      /* ignore */
    }
    writeFileSync(paths.vllmLog, '', { mode: 0o600 });
    this.logOffset = 0;
    this.partial = '';

    const util = opts.gpuMemoryUtilization ?? model.gpuMemoryUtilization ?? (await safeGpuMemoryUtilization(gpuIndices));
    const vargs = buildServeArgs(model, gpuIndices.length, util, opts);
    const header = `# procept: ${backend} backend, GPUs ${gpuIndices.join(',')}, --gpu-memory-utilization ${util}\n`;
    writeFileSync(paths.vllmLog, header, { flag: 'a' });

    try {
      if (backend === 'python') {
        const fd = openSync(paths.vllmLog, 'a');
        const child = spawn(this.vllmBin, ['serve', model.hfRepo, '--host', HOST, '--port', String(port), ...vargs], {
          detached: true, // own process group so stop() can signal the whole tree
          stdio: ['ignore', fd, fd],
          env: {
            ...process.env,
            // The env's bin (ninja, etc.) must be on PATH: vLLM/FlashInfer may JIT-compile kernels.
            PATH: `${dirname(this.vllmBin)}:${process.env.PATH ?? ''}`,
            CUDA_HOME: cudaHome(),
            CUDA_DEVICE_ORDER: 'PCI_BUS_ID', // make indices match nvidia-smi
            CUDA_VISIBLE_DEVICES: gpuIndices.join(','),
            HF_HUB_CACHE: hubCache, // .procept/models (or --models-dir), or wherever the weights were found
            HF_HUB_OFFLINE: '1', // weights are pre-downloaded; never hit the network at startup
            VLLM_API_KEY: apiKey, // via env, not argv: never visible in `ps`
            PYTHONUNBUFFERED: '1',
          },
        });
        closeSync(fd);
        await new Promise<void>((res, rej) => {
          child.once('spawn', () => res());
          child.once('error', rej);
        });
        child.unref();
        writePidFile({ backend, pid: child.pid!, port, model: model.key, hfRepo: model.hfRepo, gpuIndices, startedAt: this.startedAt });
        this.update({ pid: child.pid });
      } else {
        const image = model.dockerImage ?? DEFAULT_DOCKER_IMAGE;
        await run('docker', ['rm', '-f', CONTAINER_NAME]).catch(() => undefined);
        const r = await run(
          'docker',
          [
            'run', '-d', '--name', CONTAINER_NAME,
            '--gpus', `"device=${gpuIndices.join(',')}"`,
            '--ipc=host',
            '-p', `${HOST}:${port}:8000`, // publish on loopback only
            '-e', 'VLLM_API_KEY', // value inherited from our env, not argv
            '-e', 'HF_TOKEN',
            '-e', 'HF_HUB_CACHE=/models',
            '-e', 'HF_HUB_OFFLINE=1',
            '-v', `${hubCache}:/models`,
            image,
            model.hfRepo, '--host', '0.0.0.0', '--port', '8000', ...vargs,
          ],
          { ...process.env, VLLM_API_KEY: apiKey },
        );
        if (r.code !== 0) throw new Error(`docker run failed: ${r.stderr.trim()}`);
        const containerId = r.stdout.trim().slice(0, 12);
        writePidFile({ backend, containerId, port, model: model.key, hfRepo: model.hfRepo, gpuIndices, startedAt: this.startedAt });
        this.update({ containerId });
        this.followDockerLogs(containerId);
      }
    } catch (e) {
      this.fail(`failed to launch vLLM: ${(e as Error).message}`);
      throw e;
    }
    this.beginMonitoring();
  }

  /**
   * Reattach to a server started by a previous procept process (pidfile).
   * Returns false if nothing is running. The API key (default: .procept/api_key) is
   * needed for readiness checks.
   */
  async attach(apiKey?: string): Promise<boolean> {
    const pf = readPidFile();
    if (!pf || !(await isAlive(pf))) {
      if (pf) removePidFile();
      return false;
    }
    if (!apiKey) {
      try {
        apiKey = readFileSync(paths.apiKey, 'utf8').trim();
      } catch {
        apiKey = '';
      }
    }
    this.apiKey = apiKey;
    this.stopping = false;
    this.startedAt = pf.startedAt;
    this.lastCounters = undefined;
    this.update({
      phase: 'starting',
      backend: pf.backend,
      pid: pf.pid,
      containerId: pf.containerId,
      port: pf.port,
      model: pf.model,
      error: undefined,
      logTail: [],
    });
    // Show the last ~64 KiB of the existing log.
    try {
      const size = statSync(paths.vllmLog).size;
      this.logOffset = Math.max(0, size - 64 * 1024);
    } catch {
      this.logOffset = 0;
    }
    this.partial = '';
    if (pf.backend === 'docker' && pf.containerId) this.followDockerLogs(pf.containerId, true);
    this.beginMonitoring();
    return true;
  }

  /** Stop polling but leave the server running (e.g. TUI exit). */
  detach(): void {
    if (this.pollTimer) clearInterval(this.pollTimer);
    if (this.tailTimer) clearInterval(this.tailTimer);
    this.pollTimer = this.tailTimer = undefined;
    this.dockerLogs?.kill();
    this.dockerLogs = undefined;
  }

  /** SIGTERM the process group (or docker stop), SIGKILL after the timeout. */
  async stop(): Promise<void> {
    this.stopping = true;
    if (this.download) {
      this.download.cancel(); // start() sees `stopping` and settles to 'stopped'
      return;
    }
    const pf = readPidFile();
    const backend = pf?.backend ?? this.st.backend;
    const pid = pf?.pid ?? this.st.pid;
    const cid = pf?.containerId ?? this.st.containerId;
    if (backend === 'docker' && cid) {
      await run('docker', ['stop', '-t', String(Math.ceil(this.stopTimeoutMs / 1000)), cid]).catch(() => undefined);
      await run('docker', ['rm', '-f', cid]).catch(() => undefined);
    } else if (pid && (await isAlive({ backend: 'python', pid } as PidFile))) {
      signalGroup(pid, 'SIGTERM');
      const deadline = Date.now() + this.stopTimeoutMs;
      while (Date.now() < deadline && groupAlive(pid)) await sleep(500);
      if (groupAlive(pid)) signalGroup(pid, 'SIGKILL');
      // give the driver a moment to release VRAM
      for (let i = 0; i < 20 && groupAlive(pid); i++) await sleep(250);
    }
    this.readNewLog();
    this.detach();
    removePidFile();
    this.update({ phase: 'stopped', pid: undefined, containerId: undefined, metrics: undefined });
    this.emit('exit');
  }

  // ---------------------------------------------------------------- internals

  private followDockerLogs(cid: string, fromTail = false): void {
    const fd = openSync(paths.vllmLog, 'a');
    this.dockerLogs = spawn('docker', ['logs', '-f', ...(fromTail ? ['--since', '1s'] : []), cid], {
      stdio: ['ignore', fd, fd],
    });
    closeSync(fd);
    this.dockerLogs.unref();
  }

  private beginMonitoring(): void {
    this.detach();
    this.tailTimer = setInterval(() => this.readNewLog(), 500);
    this.pollTimer = setInterval(() => void this.poll(), this.pollMs);
    void this.poll();
  }

  private readNewLog(): void {
    let fd: number | undefined;
    try {
      fd = openSync(paths.vllmLog, 'r');
      const size = fstatSync(fd).size;
      if (size < this.logOffset) this.logOffset = 0; // rotated
      if (size === this.logOffset) return;
      const len = Math.min(size - this.logOffset, 1 << 20);
      const buf = Buffer.alloc(len);
      readSync(fd, buf, 0, len, this.logOffset);
      this.logOffset += len;
      const text = this.partial + buf.toString('utf8');
      const lines = text.split(/\r\n|\n|\r/); // \r: tqdm progress bars
      this.partial = lines.pop() ?? '';
      const clean = lines.map((l) => this.redact(stripAnsi(l))).filter((l) => l.trim().length);
      if (!clean.length) return;
      for (const l of clean) this.emit('log', l);
      const tail = [...this.st.logTail, ...clean].slice(-LOG_TAIL_LINES);
      const patch: Partial<ServerStatus> = { logTail: tail };
      if (this.st.phase === 'starting' && clean.some((l) => LOADING_RE.test(l))) patch.phase = 'loading';
      const fatal = clean.find((l) => FATAL_RE.test(l));
      if (fatal && this.st.phase !== 'ready') patch.error = fatal.trim();
      this.update(patch);
    } catch {
      /* log not there yet */
    } finally {
      if (fd !== undefined) closeSync(fd);
    }
  }

  private redact(s: string): string {
    return this.apiKey ? s.split(this.apiKey).join('sk-procept-***') : s;
  }

  private async poll(): Promise<void> {
    if (this.stopping) return;
    const pf = readPidFile();
    const alive = pf ? await isAlive(pf) : false;
    if (!alive) {
      if (this.st.phase !== 'stopped' && this.st.phase !== 'error' && this.st.phase !== 'idle') {
        this.readNewLog();
        this.detach();
        removePidFile();
        const hint = this.st.error ? `: ${this.st.error}` : '';
        this.fail(`vLLM exited unexpectedly${hint} (see ${paths.vllmLog})`);
        this.emit('exit');
      }
      return;
    }
    const base = `http://${HOST}:${this.st.port}`;
    if (this.st.phase !== 'ready') {
      const health = await httpGet(`${base}/health`);
      if (health?.status !== 200) return;
      const models = await httpGet(`${base}/v1/models`, this.apiKey);
      if (models?.status === 200) {
        this.update({ phase: 'ready', error: undefined });
        this.emit('ready');
      } else if (models?.status === 401) {
        this.fail('server is up but rejected our API key (key rotated since start? restart the server)');
      }
      return;
    }
    const m = await httpGet(`${base}/metrics`, this.apiKey);
    if (m?.status === 200) this.updateMetrics(m.body);
  }

  private updateMetrics(text: string): void {
    const p = parsePrometheus(text);
    const now = Date.now();
    const prompt = p.get('vllm:prompt_tokens_total') ?? 0;
    const gen = p.get('vllm:generation_tokens_total') ?? 0;
    let promptTokensPerSec: number | undefined;
    let genTokensPerSec: number | undefined;
    if (this.lastCounters) {
      const dt = (now - this.lastCounters.t) / 1000;
      if (dt > 0) {
        promptTokensPerSec = Math.max(0, (prompt - this.lastCounters.prompt) / dt);
        genTokensPerSec = Math.max(0, (gen - this.lastCounters.gen) / dt);
      }
    }
    this.lastCounters = { t: now, prompt, gen };
    const cache = p.get('vllm:kv_cache_usage_perc') ?? p.get('vllm:gpu_cache_usage_perc');
    this.update({
      metrics: {
        runningRequests: p.get('vllm:num_requests_running'),
        waitingRequests: p.get('vllm:num_requests_waiting'),
        gpuCacheUsagePct: cache === undefined ? undefined : cache * 100,
        promptTokensPerSec,
        genTokensPerSec,
      },
    });
  }
}

// ------------------------------------------------------------------ helpers

const LOADING_RE =
  /(Loading weights|Starting to load model|Loading model|load_model|Model loading took|Downloading|Loading safetensors|Capturing CUDA graph|Initializing a V1 LLM engine|Resolved architecture)/i;
const FATAL_RE = /(CUDA out of memory|OutOfMemoryError|No available memory for the cache blocks|ValueError: .*|RuntimeError: .*|Free memory on device .* is less than desired)/;

/** Prometheus text → metric name → value summed over all label sets. */
export function parsePrometheus(text: string): Map<string, number> {
  const out = new Map<string, number>();
  for (const line of text.split('\n')) {
    if (!line || line.startsWith('#')) continue;
    const m = line.match(/^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([^\s]+)/);
    if (!m) continue;
    const v = Number(m[3]);
    if (!Number.isFinite(v)) continue;
    out.set(m[1], (out.get(m[1]) ?? 0) + v);
  }
  return out;
}

/** Build vLLM flags (excluding repo/host/port). */
export function buildServeArgs(model: ModelCandidate, tp: number, util: number, opts: StartOptions = {}): string[] {
  const args = ['--tensor-parallel-size', String(tp), '--gpu-memory-utilization', util.toFixed(2)];
  const has = (f: string) => model.vllmArgs.includes(f) || (opts.extraArgs ?? []).includes(f);
  if (!has('--served-model-name')) args.push('--served-model-name', ...new Set([model.hfRepo, model.key]));
  if (model.revision && !has('--revision')) args.push('--revision', model.revision);
  if (opts.maxModelLen && !has('--max-model-len')) args.push('--max-model-len', String(opts.maxModelLen));
  args.push(...model.vllmArgs, ...(opts.extraArgs ?? []));
  return args;
}

/**
 * vLLM requires util*total <= free memory at startup on every GPU, so derive it
 * from the tightest selected GPU, keeping ~2 GiB headroom for the other tenants
 * and capping at 0.90.
 */
export async function safeGpuMemoryUtilization(gpuIndices: number[]): Promise<number> {
  const r = await run('nvidia-smi', ['--query-gpu=index,memory.total,memory.free', '--format=csv,noheader,nounits']).catch(
    () => undefined,
  );
  if (!r || r.code !== 0) return 0.85;
  let frac = 0.9;
  for (const line of r.stdout.trim().split('\n')) {
    const [idx, total, free] = line.split(',').map((x) => Number(x.trim()));
    if (!gpuIndices.includes(idx)) continue;
    frac = Math.min(frac, (free - 2048) / total);
  }
  return Math.max(0.05, Math.floor(frac * 100) / 100);
}

function run(cmd: string, args: string[], env?: NodeJS.ProcessEnv): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    execFile(cmd, args, { env: env ?? process.env, timeout: 60_000, maxBuffer: 8 << 20 }, (err, stdout, stderr) => {
      if (err && (err as NodeJS.ErrnoException).code === 'ENOENT') return reject(err);
      const code = err ? (typeof (err as { code?: unknown }).code === 'number' ? ((err as { code: number }).code) : 1) : 0;
      resolve({ code, stdout: String(stdout), stderr: String(stderr) });
    });
  });
}

async function httpGet(url: string, apiKey?: string): Promise<{ status: number; body: string } | undefined> {
  try {
    const res = await fetch(url, {
      headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {},
      signal: AbortSignal.timeout(3000),
    });
    return { status: res.status, body: await res.text() };
  } catch {
    return undefined;
  }
}

function portInUse(port: number): Promise<boolean> {
  return new Promise((resolve) => {
    const s = createConnection({ host: HOST, port });
    s.once('connect', () => {
      s.destroy();
      resolve(true);
    });
    s.once('error', () => resolve(false));
    s.setTimeout(1000, () => {
      s.destroy();
      resolve(false);
    });
  });
}

function readPidFile(): PidFile | undefined {
  try {
    return JSON.parse(readFileSync(paths.serverPidFile, 'utf8')) as PidFile;
  } catch {
    return undefined;
  }
}

function writePidFile(pf: PidFile): void {
  writeFileSync(paths.serverPidFile, JSON.stringify(pf, null, 2), { mode: 0o600 });
}

function removePidFile(): void {
  try {
    unlinkSync(paths.serverPidFile);
  } catch {
    /* ignore */
  }
}

function describe(pf: PidFile): string {
  return pf.backend === 'docker' ? `container ${pf.containerId}` : `pid ${pf.pid}`;
}

/** Alive and really ours (guards against PID reuse by checking the cmdline). */
async function isAlive(pf: PidFile): Promise<boolean> {
  if (pf.backend === 'docker') {
    if (!pf.containerId) return false;
    const r = await run('docker', ['inspect', '-f', '{{.State.Running}}', pf.containerId]).catch(() => undefined);
    return r?.code === 0 && r.stdout.trim() === 'true';
  }
  if (!pf.pid) return false;
  if (!groupAlive(pf.pid)) return false;
  try {
    const cmd = readFileSync(`/proc/${pf.pid}/cmdline`, 'utf8');
    if (cmd) return /vllm|python/i.test(cmd);
  } catch {
    /* leader gone but group members (workers) may remain */
  }
  return true;
}

/** True if any process in the group (pgid == leader pid) still exists. */
function groupAlive(pgid: number): boolean {
  try {
    process.kill(-pgid, 0);
    return true;
  } catch (e) {
    return false; // ESRCH, or EPERM (not our process: never touch it)
  }
}

function signalGroup(pgid: number, sig: NodeJS.Signals): void {
  try {
    process.kill(-pgid, sig);
  } catch {
    /* gone */
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

function stripAnsi(s: string): string {
  // eslint-disable-next-line no-control-regex
  return s.replace(/\x1b\[[0-9;]*[A-Za-z]/g, '');
}

/** CUDA toolkit for any JIT compiles: $CUDA_HOME, else the newest /usr/local/cuda-13.x, else /usr/local/cuda. */
function cudaHome(): string | undefined {
  if (process.env.CUDA_HOME) return process.env.CUDA_HOME;
  try {
    const v = readdirSync('/usr/local')
      .map((d) => /^cuda-(\d+)\.(\d+)$/.exec(d))
      .filter((m): m is RegExpExecArray => !!m && Number(m[1]) >= 13)
      .sort((a, b) => Number(b[1]) - Number(a[1]) || Number(b[2]) - Number(a[2]));
    if (v[0] && existsSync(`/usr/local/${v[0][0]}/bin/nvcc`)) return `/usr/local/${v[0][0]}`;
  } catch {
    /* no /usr/local */
  }
  return existsSync('/usr/local/cuda/bin/nvcc') ? '/usr/local/cuda' : undefined;
}
