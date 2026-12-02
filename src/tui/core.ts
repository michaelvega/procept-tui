// Adapter between the TUI and the core modules (src/core/*).
// All wiring to the real core lives here, so API drift is fixed in one place.
// The real modules are loaded lazily (dynamic import) so `--demo` works even
// when they are missing or broken.
import { EventEmitter } from 'node:events';
import type {
  AccessInfo,
  GpuInfo,
  HardwareReport,
  ModelCandidate,
  ModelKey,
  Selection,
  ServerStatus,
} from '../types.js';

export interface StartOptions {
  port: number;
}

/** Normalized server handle used by the TUI. */
export interface ServerHandle {
  start(model: ModelCandidate, gpuIndices: number[], apiKey: string, opts: StartOptions): Promise<void>;
  /** Resolves true when an already-running server was found and attached. */
  attach(): Promise<boolean>;
  stop(): Promise<void>;
  /** Stop monitoring but leave the server process running. */
  detach(): void;
  status(): ServerStatus;
  /** Subscribe to status changes. Returns an unsubscribe function. */
  onStatus(fn: (s: ServerStatus) => void): () => void;
}

export interface ModelDownloadHandle {
  done: Promise<void>;
  cancel(): void;
}

/** Weight management: detection across HF caches + downloads into the models dir. */
export interface ModelStore {
  list(): ModelCandidate[];
  modelsDir(): string;
  /** Cache root holding a complete copy of the pinned revision, else undefined. */
  locate(m: ModelCandidate): string | undefined;
  download(m: ModelCandidate, onProgress: (p: { bytesDone: number; bytesTotal?: number }) => void): ModelDownloadHandle;
  /** Register a model from the Hub search (persists across launches). */
  add?(m: ModelCandidate): void;
  /** Forget a user-added model (its weights stay on disk). */
  remove?(key: string): void;
}

export type { HubResult } from '../core/hub.js';
import type { HubResult } from '../core/hub.js';
/** Hugging Face Hub search. */
export interface HubApi {
  search(query: string, signal?: AbortSignal): Promise<HubResult[]>;
  /** Pin a valid result to its current commit and build its serving config. */
  toCandidate(r: HubResult): Promise<ModelCandidate>;
}

export interface ChatArgs {
  port: number;
  apiKey: string;
  model: string;
  messages: { role: 'system' | 'user' | 'assistant'; content: string }[];
  thinking: boolean;
  signal?: AbortSignal;
}
export type ChatFn = (
  a: ChatArgs,
  onDelta: (d: { content?: string; reasoning?: string }) => void,
) => Promise<{ completionTokens?: number; finishReason?: string }>;

export type { BenchResult, BenchRow, KvCapacity } from '../core/bench.js';
import type { BenchResult, BenchRow, KvCapacity } from '../core/bench.js';
export interface BenchApi {
  run(
    a: { port: number; apiKey: string; model: string; signal?: AbortSignal },
    onRow: (row: BenchRow) => void,
    onLevelStart: (level: number) => void,
  ): Promise<BenchResult>;
  last(): BenchResult | undefined;
  kv(): KvCapacity;
}

export interface TunnelHandle {
  url: string;
  stop(): Promise<void> | void;
}

export interface Core {
  name: 'real' | 'demo';
  inspectHardware(opts?: { gpus?: number[] }): Promise<HardwareReport>;
  pollGpus(): Promise<GpuInfo[]>;
  selectModel(hw: HardwareReport, override?: ModelKey): Promise<Selection>;
  createServer(opts: { port: number }): ServerHandle;
  getOrCreateApiKey(port: number): Promise<AccessInfo>;
  rotateApiKey(port: number): Promise<AccessInfo>;
  /** Undefined when the core has no tunnel support. */
  startTunnel?: (port: number) => Promise<TunnelHandle>;
  /** Undefined when the core cannot manage weights. */
  models?: ModelStore;
  /** Undefined when the core cannot search the Hub. */
  hub?: HubApi;
  /** Streaming chat against the local server. */
  chat?: ChatFn;
  bench?: BenchApi;
}

/**
 * Wrap any object that looks like VllmServer into a ServerHandle.
 * Tolerates: sync or async methods, attach() returning boolean / status / void
 * (or throwing), and missing EventEmitter support (falls back to polling).
 */
export function wrapServer(raw: any): ServerHandle {
  const bus = new EventEmitter();
  let last = '';
  const emitIfChanged = () => {
    let s: ServerStatus;
    try {
      s = raw.status();
    } catch {
      return;
    }
    const sig = JSON.stringify(s);
    if (sig !== last) {
      last = sig;
      bus.emit('status', s);
    }
  };
  if (typeof raw.on === 'function') {
    try {
      raw.on('status', () => emitIfChanged());
    } catch {
      /* ignore */
    }
  }
  // Always poll as a safety net; cheap because we diff.
  const timer = setInterval(emitIfChanged, 1000);
  timer.unref?.();

  return {
    async start(model, gpuIndices, apiKey, opts) {
      await raw.start(model, gpuIndices, apiKey, opts);
      emitIfChanged();
    },
    async attach() {
      try {
        const r = await raw.attach();
        emitIfChanged();
        if (typeof r === 'boolean') return r;
        if (r && typeof r === 'object' && 'phase' in r) {
          return !['idle', 'stopped', 'error'].includes((r as ServerStatus).phase);
        }
        const p = raw.status()?.phase;
        return p !== undefined && !['idle', 'stopped', 'error'].includes(p);
      } catch {
        return false;
      }
    },
    async stop() {
      await raw.stop();
      emitIfChanged();
    },
    detach() {
      clearInterval(timer);
      try {
        raw.detach?.();
      } catch {
        /* ignore */
      }
    },
    status() {
      return raw.status();
    },
    onStatus(fn) {
      bus.on('status', fn);
      return () => bus.off('status', fn);
    },
  };
}

function normalizeTunnel(r: any): TunnelHandle {
  if (typeof r === 'string') return { url: r, stop: () => {} };
  const url: string = r?.url ?? r?.publicUrl ?? '';
  const stop = async () => {
    if (typeof r?.stop === 'function') await r.stop();
    else if (typeof r?.close === 'function') await r.close();
    else if (typeof r?.kill === 'function') r.kill();
    else if (typeof r?.process?.kill === 'function') r.process.kill();
  };
  return { url, stop };
}

/** Load the real core modules. Throws a readable error if they are missing. */
export async function loadRealCore(): Promise<Core> {
  const [hardware, selector, server, access, models, download, paths] = await Promise.all([
    import('../core/hardware.js'),
    import('../core/selector.js'),
    import('../core/server.js'),
    import('../core/access.js'),
    import('../core/models.js'),
    import('../core/download.js'),
    import('../core/paths.js'),
  ]);
  const { streamChat } = await import('../core/chat.js');
  const bench = await import('../core/bench.js');
  const hub = await import('../core/hub.js');
  const acc: any = access;
  return {
    name: 'real',
    inspectHardware: (opts) => hardware.inspectHardware(opts),
    pollGpus: () => hardware.pollGpus(),
    selectModel: (hw, override) => selector.selectModel(hw, override),
    createServer: (opts) => {
      const Ctor: any = server.VllmServer;
      return wrapServer(new Ctor(opts));
    },
    getOrCreateApiKey: async (port) => await acc.getOrCreateApiKey(port),
    rotateApiKey: async (port) => await acc.rotateApiKey(port),
    startTunnel:
      typeof acc.startCloudflareQuickTunnel === 'function'
        ? async (port: number) => normalizeTunnel(await acc.startCloudflareQuickTunnel(port))
        : undefined,
    models: {
      list: () => {
        const builtin = Object.values(models.MODELS);
        const repos = new Set(builtin.map((m) => m.hfRepo.toLowerCase()));
        return [...builtin, ...hub.loadCustomModels().filter((m) => !repos.has(m.hfRepo.toLowerCase()))];
      },
      modelsDir: () => paths.modelsDir(),
      locate: (m) => download.locateModel(m),
      download: (m, onProgress) => download.downloadModel(m, onProgress, 1000),
      add: (m) => hub.addCustomModel(m),
      remove: (key) => hub.removeCustomModel(key),
    },
    hub: {
      search: (q, signal) => hub.searchHub(q, { signal }),
      toCandidate: (r) => hub.toCandidate(r),
    },
    chat: (a, onDelta) => streamChat(a, onDelta),
    bench: {
      run: (a, onRow, onLevelStart) => bench.runBench(a, onRow, onLevelStart),
      last: () => bench.loadLastBench(),
      kv: () => bench.kvCapacity(),
    },
  };
}
