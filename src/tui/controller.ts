// UI-agnostic state machine that runs the launch flow. Shared by the Ink TUI
// and headless mode so both behave identically.
import { EventEmitter } from 'node:events';
import {
  InsufficientVramError,
  type AccessInfo,
  type GpuInfo,
  type HardwareReport,
  type ModelCandidate,
  type ModelKey,
  type Selection,
  type ServerStatus,
} from '../types.js';
import type { CliArgs } from './args.js';
import type { Core, HubResult, ServerHandle, TunnelHandle } from './core.js';

export type Stage =
  | 'inspecting'
  | 'selecting'
  | 'awaiting-confirm'
  | 'serving' // start requested or attached; see server.phase
  | 'blocked'; // cannot proceed (hardware/selection error)

export interface TunnelState {
  state: 'off' | 'starting' | 'on' | 'error';
  url?: string;
  error?: string;
}

export interface ModelState {
  model: ModelCandidate;
  status: 'missing' | 'queued' | 'downloading' | 'present' | 'error';
  /** Cache root where the complete weights were found. */
  location?: string;
  bytesDone?: number;
  bytesTotal?: number;
  error?: string;
}

export interface ChatTurn {
  role: 'user' | 'assistant';
  content: string;
  reasoning?: string;
  error?: string;
  stats?: { tokens?: number; secs: number };
}

export interface ChatState {
  turns: ChatTurn[];
  streaming: boolean;
  thinking: boolean;
}

export interface BenchState {
  running: boolean;
  level?: number;
  result?: import('./core.js').BenchResult;
  kv?: import('./core.js').KvCapacity;
  error?: string;
}

export interface HubState {
  query: string;
  results: HubResult[];
  searching: boolean;
  /** Query the current results belong to. */
  searched?: string;
  error?: string;
  /** Repo id being pinned/registered. */
  adding?: string;
}

export interface AppState {
  stage: Stage;
  hw?: HardwareReport;
  hwError?: string;
  selection?: Selection;
  selectionError?: { message: string; insufficientVram?: boolean; usableVramGiB?: number };
  attached: boolean;
  server: ServerStatus;
  access?: AccessInfo;
  accessError?: string;
  liveGpus: GpuInfo[];
  gpuPollError?: string;
  tunnel: TunnelState;
  models: ModelState[];
  modelsDir?: string;
  chat: ChatState;
  bench: BenchState;
  hub: HubState;
  notice?: string;
  busy: boolean;
}

const RUNNING_PHASES = new Set(['downloading', 'starting', 'loading', 'ready']);
export const isRunning = (s: ServerStatus) => RUNNING_PHASES.has(s.phase);

const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));

export class Controller extends EventEmitter {
  state: AppState;
  private server: ServerHandle;
  private tunnel?: TunnelHandle;
  private pollTimer?: NodeJS.Timeout;
  private unsub?: () => void;
  private disposed = false;
  private dl?: { key: string; handle: { cancel(): void } };
  private dlQueue?: Promise<void>;
  private dlCancelled = false;

  constructor(private core: Core, private args: CliArgs) {
    super();
    this.server = core.createServer({ port: args.port });
    this.state = {
      stage: 'inspecting',
      attached: false,
      server: safeStatus(this.server, args.port),
      liveGpus: [],
      tunnel: { state: 'off' },
      models: [],
      chat: { turns: [], streaming: false, thinking: false },
      bench: { running: false, result: core.bench?.last(), kv: core.bench?.kv() },
      hub: { query: '', results: [], searching: false },
      busy: false,
    };
    this.unsub = this.server.onStatus((s) => this.onServerStatus(s));
  }

  /** Port of the running/attached server, else the --port flag. */
  get port() {
    return this.state.attached ? this.state.server.port || this.args.port : this.args.port;
  }

  get tunnelSupported() {
    return typeof this.core.startTunnel === 'function';
  }

  private set(p: Partial<AppState>) {
    this.state = { ...this.state, ...p };
    this.emit('change', this.state);
  }

  private onServerStatus(s: ServerStatus) {
    const prev = this.state.server.phase;
    this.set({ server: s });
    if (s.phase !== prev) {
      this.emit('phase', s.phase, prev);
      if (s.phase === 'ready') {
        this.refreshKv(); // vLLM logs its KV-cache size during startup
        this.emit('ready');
      }
    }
  }

  notify(msg: string) {
    this.set({ notice: msg });
  }

  /** Run the launch flow: inspect → attach? → select → access → (auto) start. */
  async init() {
    this.startPolling();
    this.set({ stage: 'inspecting' });
    let hw: HardwareReport;
    try {
      hw = await this.core.inspectHardware(this.args.gpus ? { gpus: this.args.gpus } : undefined);
      this.set({ hw, liveGpus: hw.gpus });
    } catch (e) {
      this.set({ stage: 'blocked', hwError: errMsg(e) });
      return;
    }

    // Weights: detect in any known cache; fetch whatever is missing in the background.
    this.refreshModels();
    if (!this.args.noDownload && this.state.models.some((m) => m.status === 'missing')) void this.downloadMissing();

    const attached = await this.server.attach();
    if (attached) this.set({ attached: true, server: safeStatus(this.server, this.args.port) });

    // Access info is needed for start() and is independent of selection.
    // Loaded after attach() so it reflects an attached server's port.
    void this.loadAccess();

    this.set({ stage: 'selecting' });
    try {
      const selection = await this.core.selectModel(hw, this.args.model);
      this.set({ selection });
    } catch (e) {
      const insufficient = e instanceof InsufficientVramError || (e as any)?.name === 'InsufficientVramError';
      this.set({
        selectionError: {
          message: errMsg(e),
          insufficientVram: insufficient,
          usableVramGiB: insufficient ? (e as any).usableVramGiB ?? hw.usableVramGiB : undefined,
        },
      });
      // An attached server holds VRAM, so a selection failure is expected then.
      this.set({ stage: attached ? 'serving' : 'blocked' });
      return;
    }

    if (attached) {
      this.set({ stage: 'serving', notice: 'Attached to an already-running vLLM server' });
      if (this.state.server.phase === 'ready') this.emit('ready');
      return;
    }
    if (this.args.auto || this.args.headless) {
      await this.start();
    } else {
      this.set({ stage: 'awaiting-confirm' });
    }
  }

  private async loadAccess() {
    try {
      const a = await this.core.getOrCreateApiKey(this.port);
      this.set({ access: withPort(a, this.port), accessError: undefined });
      return this.state.access;
    } catch (e) {
      this.set({ accessError: errMsg(e) });
      return undefined;
    }
  }

  private startPolling() {
    const poll = async () => {
      if (this.disposed) return;
      try {
        const g = await this.core.pollGpus();
        this.set({ liveGpus: g, gpuPollError: undefined });
        if (!isRunning(this.state.server) && !this.state.busy) this.idleUsableGiB = this.liveUsableGiB(g);
      } catch (e) {
        this.set({ gpuPollError: errMsg(e) });
      }
      if (!this.disposed) this.pollTimer = setTimeout(poll, 1500);
    };
    this.pollTimer = setTimeout(poll, 1500);
  }

  canStart() {
    return !!this.state.selection && !!this.state.hw && !isRunning(this.state.server) && !this.state.busy;
  }

  // ------------------------------------------------------------------ models

  refreshModels() {
    const store = this.core.models;
    if (!store) return;
    const prev = new Map(this.state.models.map((m) => [m.model.key, m]));
    const models = store.list().map((model): ModelState => {
      const location = store.locate(model);
      const old = prev.get(model.key);
      if (location) return { model, status: 'present', location, bytesDone: old?.bytesTotal, bytesTotal: old?.bytesTotal };
      if (old && (old.status === 'downloading' || old.status === 'queued')) return old;
      return { model, status: old?.status === 'error' ? 'error' : 'missing', error: old?.error, bytesDone: old?.bytesDone, bytesTotal: old?.bytesTotal };
    });
    this.set({ models, modelsDir: store.modelsDir() });
  }

  private patchModel(key: string, p: Partial<ModelState>) {
    this.set({ models: this.state.models.map((m) => (m.model.key === key ? { ...m, ...p } : m)) });
  }

  /** Download every missing model, one at a time (chosen model first). Idempotent. */
  downloadMissing(): Promise<void> {
    if (!this.core.models) return Promise.resolve();
    this.refreshModels();
    const chosen = this.state.selection?.chosen.key ?? this.args.model;
    const todo = this.state.models
      .filter((m) => m.status === 'missing' || m.status === 'error')
      .filter((m) => !m.model.explicitDownload || m.model.key === chosen)
      .sort((a, b) => Number(b.model.key === chosen) - Number(a.model.key === chosen))
      .map((m) => m.model.key);
    if (!todo.length) {
      if (!this.dlQueue) this.notify('All models already present');
      return this.dlQueue ?? Promise.resolve();
    }
    return this.queueDownloads(todo);
  }

  private dlPending: string[] = [];

  /** Add models to the download queue (one download at a time); starts the worker if idle. */
  private queueDownloads(keys: string[]): Promise<void> {
    const store = this.core.models;
    if (!store) return Promise.resolve();
    for (const key of keys) {
      const st = this.state.models.find((m) => m.model.key === key);
      if (!st || st.status === 'present' || st.status === 'queued' || st.status === 'downloading') continue;
      this.dlPending.push(key);
      this.patchModel(key, { status: 'queued', error: undefined });
    }
    if (this.dlQueue) return this.dlQueue;
    this.dlCancelled = false;
    this.dlQueue = (async () => {
      let key: string | undefined;
      while ((key = this.dlPending.shift())) {
        const m = this.state.models.find((x) => x.model.key === key);
        if (!m) continue;
        if (this.dlCancelled || this.disposed) {
          this.patchModel(key, { status: 'missing' });
          continue;
        }
        const k = key;
        this.patchModel(k, { status: 'downloading', bytesDone: 0 });
        const handle = store.download(m.model, (p) => this.patchModel(k, { bytesDone: p.bytesDone, bytesTotal: p.bytesTotal }));
        this.dl = { key: k, handle };
        try {
          await handle.done;
          this.patchModel(k, { status: 'present', location: store.locate(m.model) ?? store.modelsDir() });
          this.notify(`Downloaded ${m.model.displayName}`);
        } catch (e) {
          this.patchModel(k, this.dlCancelled ? { status: 'missing' } : { status: 'error', error: errMsg(e) });
        } finally {
          this.dl = undefined;
        }
      }
    })().finally(() => {
      this.dlQueue = undefined;
      this.dlPending = [];
      this.refreshModels();
    });
    return this.dlQueue;
  }

  /** Download one model (e.g. the highlighted one). */
  downloadModel(key: string) {
    const st = this.state.models.find((m) => m.model.key === key);
    if (!st) return;
    if (st.status === 'present') return this.notify(`${st.model.displayName} is already downloaded`);
    void this.queueDownloads([key]);
  }

  // --------------------------------------------------------------------- hub

  get hubSupported() {
    return !!this.core.hub;
  }

  private hubAbort?: AbortController;

  private setHub(p: Partial<HubState>) {
    this.set({ hub: { ...this.state.hub, ...p } });
  }

  setHubQuery(query: string) {
    this.setHub({ query });
  }

  /** Search the Hub for `query` (cancels a search still in flight). */
  async searchHub(query = this.state.hub.query) {
    const hub = this.core.hub;
    if (!hub) return this.notify('Hub search is not available');
    const q = query.trim();
    this.hubAbort?.abort();
    if (q.length < 2) return this.setHub({ results: [], searching: false, searched: undefined, error: undefined });
    const ac = (this.hubAbort = new AbortController());
    this.setHub({ searching: true, error: undefined });
    try {
      const results = await hub.search(q, ac.signal);
      if (!ac.signal.aborted) this.setHub({ results, searched: q, searching: false });
    } catch (e) {
      if (!ac.signal.aborted) this.setHub({ searching: false, error: errMsg(e) });
    }
  }

  /** Register a search result as a model (pinned to its current commit) and download it. */
  async addFromHub(r: HubResult) {
    const hub = this.core.hub;
    const store = this.core.models;
    if (!hub || !store?.add) return this.notify('Adding models is not available');
    if (r.invalid) return this.notify(`Can't add ${r.id}: ${r.invalid}`);
    if (this.state.models.some((m) => m.model.hfRepo === r.id && !m.model.custom))
      return this.notify(`${r.id} is already a built-in model`);
    this.setHub({ adding: r.id });
    try {
      const c = await hub.toCandidate(r);
      store.add(c);
      this.refreshModels();
      this.notify(`Added ${r.id} (needs ~${c.minVramGiB} GiB) — downloading`);
      void this.queueDownloads([c.key]);
    } catch (e) {
      this.notify(`Can't add ${r.id}: ${errMsg(e)}`);
    } finally {
      this.setHub({ adding: undefined });
    }
  }

  /** Forget a user-added model. Its weights stay on disk (and are found again if re-added). */
  removeModel(key: string) {
    const st = this.state.models.find((m) => m.model.key === key);
    if (!st?.model.custom || !this.core.models?.remove) return this.notify('Only models added from the Hub search can be removed');
    if (isRunning(this.state.server) && this.state.server.model === key) return this.notify(`${key} is running: kill it first (x)`);
    if (st.status === 'downloading' || st.status === 'queued') return this.notify(`${key} is downloading: cancel it first (c)`);
    this.core.models.remove(key);
    if (this.state.selection?.chosen.key === key) this.set({ selection: undefined });
    this.refreshModels();
    this.notify(`Removed ${key} from the list (weights kept in ${st.location ?? 'the models dir'})`);
  }

  cancelDownloads() {
    if (!this.dlQueue) return this.notify('No download in progress');
    this.dlCancelled = true;
    this.dl?.handle.cancel();
    this.notify('Download cancelled (partial files are kept and resume next time)');
  }

  get downloading() {
    return !!this.dlQueue;
  }

  // -------------------------------------------------------------------- chat

  private chatAbort?: AbortController;

  get chatSupported() {
    return typeof this.core.chat === 'function';
  }

  private setChat(p: Partial<ChatState>) {
    this.set({ chat: { ...this.state.chat, ...p } });
  }

  async sendChat(text: string) {
    const msg = text.trim();
    if (!msg || this.state.chat.streaming) return;
    if (!this.core.chat) return this.notify('Chat is not available');
    if (this.state.server.phase !== 'ready') return this.notify('The model is not ready yet — start it on the Serve tab');
    const access = this.state.access;
    if (!access) return this.notify('No API key loaded');
    const model = this.state.server.model ?? this.state.selection?.chosen.key;
    if (!model) return this.notify('No model selected');

    const history = this.state.chat.turns
      .filter((t) => !t.error && t.content)
      .map((t) => ({ role: t.role, content: t.content }));
    const turns: ChatTurn[] = [...this.state.chat.turns, { role: 'user', content: msg }, { role: 'assistant', content: '' }];
    this.setChat({ turns, streaming: true });

    const idx = turns.length - 1;
    let content = '';
    let reasoning = '';
    let dirty = false;
    const flush = () => {
      if (!dirty) return;
      dirty = false;
      const t = [...this.state.chat.turns];
      t[idx] = { ...t[idx]!, content, reasoning: reasoning || undefined };
      this.setChat({ turns: t });
    };
    const timer = setInterval(flush, 60); // throttle re-renders while tokens stream in
    this.chatAbort = new AbortController();
    const t0 = Date.now();
    try {
      const res = await this.core.chat(
        {
          port: this.state.server.port || this.port,
          apiKey: access.apiKey,
          model,
          messages: [...history, { role: 'user', content: msg }],
          thinking: this.state.chat.thinking,
          signal: this.chatAbort.signal,
        },
        (d) => {
          if (d.content) content += d.content;
          if (d.reasoning) reasoning += d.reasoning;
          dirty = true;
        },
      );
      dirty = true;
      flush();
      const t = [...this.state.chat.turns];
      t[idx] = { ...t[idx]!, stats: { tokens: res.completionTokens, secs: (Date.now() - t0) / 1000 } };
      this.setChat({ turns: t });
    } catch (e) {
      dirty = true;
      flush();
      const aborted = this.chatAbort?.signal.aborted;
      const t = [...this.state.chat.turns];
      t[idx] = { ...t[idx]!, error: aborted ? 'stopped' : errMsg(e) };
      this.setChat({ turns: t });
    } finally {
      clearInterval(timer);
      this.chatAbort = undefined;
      this.setChat({ streaming: false });
    }
  }

  cancelChat() {
    this.chatAbort?.abort();
  }

  clearChat() {
    if (this.state.chat.streaming) this.cancelChat();
    this.setChat({ turns: [] });
  }

  toggleThinking() {
    this.setChat({ thinking: !this.state.chat.thinking });
    this.notify(`Thinking ${this.state.chat.thinking ? 'on' : 'off'} for the next message`);
  }

  // ------------------------------------------------------------------- bench

  private benchAbort?: AbortController;

  private setBench(p: Partial<BenchState>) {
    this.set({ bench: { ...this.state.bench, ...p } });
  }

  refreshKv() {
    if (this.core.bench) this.setBench({ kv: this.core.bench.kv() });
  }

  async runBench() {
    const api = this.core.bench;
    if (!api) return this.notify('Benchmark not available');
    if (this.state.bench.running) return;
    if (this.state.server.phase !== 'ready') return this.notify('The model is not ready — start it on the Serve tab');
    const access = this.state.access;
    const model = this.state.server.model ?? this.state.selection?.chosen.key;
    if (!access || !model) return this.notify('No API key or model yet');
    this.benchAbort = new AbortController();
    const prev = this.state.bench.result;
    const rows: import('./core.js').BenchRow[] = [];
    this.setBench({ running: true, error: undefined, kv: api.kv(), result: { model, at: new Date().toISOString(), outputTokens: 256, prompt: '', rows } });
    try {
      const result = await api.run(
        { port: this.state.server.port || this.port, apiKey: access.apiKey, model, signal: this.benchAbort.signal },
        (row) => {
          rows.push(row);
          this.setBench({ result: { ...this.state.bench.result!, rows: [...rows] } });
        },
        (level) => this.setBench({ level }),
      );
      this.setBench({ result });
      this.notify('Benchmark finished (saved to .procept/bench.json)');
    } catch (e) {
      const cancelled = this.benchAbort?.signal.aborted;
      this.setBench({ result: rows.length ? this.state.bench.result : prev, error: cancelled ? undefined : errMsg(e) });
      if (cancelled) this.notify('Benchmark cancelled');
    } finally {
      this.benchAbort = undefined;
      this.setBench({ running: false, level: undefined });
    }
  }

  cancelBench() {
    this.benchAbort?.abort();
  }

  async start() {
    const { selection, hw } = this.state;
    if (!selection || !hw) {
      this.notify('Cannot start: no model selected');
      return;
    }
    if (isRunning(this.state.server)) {
      this.notify('Server is already running');
      return;
    }
    const access = this.state.access ?? (await this.loadAccess());
    if (!access) {
      this.notify(`Cannot start: no API key (${this.state.accessError ?? 'unknown error'})`);
      return;
    }
    // If the chosen model is being fetched by the Models tab, wait for it rather than
    // starting a second download inside the server.
    const st = this.state.models.find((m) => m.model.key === selection.chosen.key);
    if (this.dlQueue && st && (st.status === 'downloading' || st.status === 'queued')) {
      this.set({ stage: 'serving', notice: `Waiting for ${selection.chosen.displayName} weights to finish downloading…` });
      await this.dlQueue;
      const after = this.state.models.find((m) => m.model.key === selection.chosen.key);
      if (after?.status !== 'present') {
        this.notify(`Cannot start: ${selection.chosen.displayName} weights are not downloaded`);
        return;
      }
    }
    this.set({ stage: 'serving', busy: true, notice: `Starting ${selection.chosen.displayName}…` });
    try {
      await this.server.start(selection.chosen, hw.selectedGpuIndices, access.apiKey, { port: this.args.port });
    } catch (e) {
      this.set({ server: { ...this.state.server, phase: 'error', error: errMsg(e) }, notice: `Start failed: ${errMsg(e)}` });
    } finally {
      this.set({ busy: false });
    }
  }

  async stop() {
    if (this.state.busy && this.state.server.phase !== 'downloading') return;
    this.set({ busy: true, notice: 'Stopping server…' });
    try {
      await this.server.stop();
      const wasAttached = this.state.attached;
      this.set({ notice: 'Server stopped', attached: false });
      if (wasAttached && this.port !== this.state.server.port) void this.loadAccess();
    } catch (e) {
      this.set({ notice: `Stop failed: ${errMsg(e)}` });
    } finally {
      this.set({ busy: false, server: safeStatus(this.server, this.args.port) });
    }
  }

  /** Key of the model that is running (or selected, when nothing runs). */
  currentModelKey(): ModelKey | undefined {
    return (this.state.server.model as ModelKey | undefined) ?? this.state.selection?.chosen.key;
  }

  /** Usable VRAM (GiB) on the serving GPUs right now: the tightest GPU's free memory × GPU count. */
  private liveUsableGiB(gpus = this.state.liveGpus): number | undefined {
    const idx = this.state.hw?.selectedGpuIndices ?? [];
    const sel = gpus.filter((g) => idx.includes(g.index));
    if (!sel.length || sel.length !== idx.length) return undefined;
    return (Math.min(...sel.map((g) => g.memoryFreeMiB)) * sel.length) / 1024;
  }

  /** Usable VRAM last seen while none of our models was running (what a new model can count on). */
  private idleUsableGiB?: number;

  /**
   * VRAM (GiB) a model could use if started now. When a model is running, the VRAM it holds
   * counts as available because starting another stops it first. vLLM grabs most of the free
   * memory, so that is estimated from the last idle reading, or at least the running model's tier.
   */
  projectedVramGiB(): number | undefined {
    const live = this.liveUsableGiB();
    if (live === undefined) return this.state.hw?.usableVramGiB;
    if (!isRunning(this.state.server)) return live;
    const cur = this.state.models.find((m) => m.model.key === this.currentModelKey())?.model;
    return Math.max(this.idleUsableGiB ?? 0, live + (cur?.minVramGiB ?? 0));
  }

  /** Why `key` can't be started (replacing whatever runs), or undefined if it can. */
  switchBlocker(key: ModelKey): string | undefined {
    const target = this.state.models.find((m) => m.model.key === key);
    if (!target) return 'unknown model';
    if (isRunning(this.state.server) && this.state.server.model === key) return 'it is already running';
    if (target.status !== 'present') return 'its weights are not downloaded (d downloads them)';
    if (this.state.busy || this.state.server.phase === 'downloading') return 'busy, try again in a moment';
    if (!this.state.hw) return 'hardware not inspected yet';
    const vram = this.projectedVramGiB();
    if (vram !== undefined && vram < target.model.minVramGiB)
      return `not enough VRAM: needs ${target.model.minVramGiB} GiB, ~${vram.toFixed(1)} GiB available${isRunning(this.state.server) ? ' even after stopping the current model' : ''}`;
    return undefined;
  }

  /** Stop the running model (freeing its VRAM) if any, then start `key`. */
  async switchModel(key: ModelKey) {
    const why = this.switchBlocker(key);
    if (why) return this.notify(`Can't start ${key}: ${why}`);
    const target = this.state.models.find((m) => m.model.key === key)!.model;
    const prevSelection = this.state.selection;
    const from = isRunning(this.state.server) ? this.state.server.model : undefined;
    if (from) {
      this.cancelChat();
      this.cancelBench();
      await this.stop();
      if (isRunning(this.state.server)) return this.notify('Switch aborted: the current model did not stop');
      // Re-check against real numbers now that its VRAM is released (other users may hold some).
      const free = await this.settledUsableGiB();
      if (free !== undefined && free < target.minVramGiB) {
        this.notify(`Only ${free.toFixed(1)} GiB free after stopping ${from}; ${target.displayName} needs ${target.minVramGiB} GiB — restarting ${from}`);
        if (prevSelection) await this.start();
        return;
      }
    }
    this.set({
      selection: {
        chosen: target,
        reason: from ? `Switched manually from ${from} to ${target.displayName}.` : `Started manually: ${target.displayName}.`,
        llmfit: this.state.selection?.llmfit ?? [],
      },
      selectionError: undefined,
      bench: { ...this.state.bench, kv: undefined }, // KV capacity belonged to the old model
    });
    await this.start();
  }

  /** Poll the GPUs until freed memory stops changing (driver release lags process exit). */
  private async settledUsableGiB(): Promise<number | undefined> {
    let last: number | undefined;
    for (let i = 0; i < 8; i++) {
      try {
        const g = await this.core.pollGpus();
        this.set({ liveGpus: g });
        const v = this.liveUsableGiB(g);
        if (v !== undefined && last !== undefined && Math.abs(v - last) < 0.25) return v;
        last = v;
      } catch {
        return last;
      }
      await new Promise((r) => setTimeout(r, 750));
    }
    return last;
  }

  async restart() {
    if (isRunning(this.state.server)) await this.stop();
    await this.start();
  }

  async rotateKey() {
    try {
      const a = await this.core.rotateApiKey(this.port);
      this.set({ access: withPort(a, this.port), notice: 'API key rotated' + (isRunning(this.state.server) ? ' — restart the server (r) to apply it' : '') });
    } catch (e) {
      this.set({ notice: `Rotate failed: ${errMsg(e)}` });
    }
  }

  async toggleTunnel() {
    if (!this.core.startTunnel) {
      this.notify('Cloudflare tunnel not supported by this build');
      return;
    }
    if (this.state.tunnel.state === 'starting') return;
    if (this.tunnel) {
      const t = this.tunnel;
      this.tunnel = undefined;
      try {
        await t.stop();
      } catch {
        /* ignore */
      }
      this.set({ tunnel: { state: 'off' }, access: this.state.access && { ...this.state.access, cloudflareUrl: undefined } });
      return;
    }
    this.set({ tunnel: { state: 'starting' } });
    try {
      const t = await this.core.startTunnel(this.port);
      this.tunnel = t;
      this.set({ tunnel: { state: 'on', url: t.url }, access: this.state.access && { ...this.state.access, cloudflareUrl: t.url } });
    } catch (e) {
      this.set({ tunnel: { state: 'error', error: errMsg(e) } });
    }
  }

  /** Tear down. With stopServer=false the server keeps running detached. */
  async dispose(stopServer: boolean) {
    this.disposed = true;
    this.cancelChat();
    this.cancelBench();
    if (this.dlQueue) {
      this.dlCancelled = true;
      this.dl?.handle.cancel();
    }
    if (this.pollTimer) clearTimeout(this.pollTimer);
    if (this.tunnel) {
      try {
        await this.tunnel.stop();
      } catch {
        /* ignore */
      }
    }
    if (stopServer && isRunning(this.state.server)) {
      try {
        await this.server.stop();
      } catch {
        /* ignore */
      }
    }
    if (!stopServer || !isRunning(this.state.server)) this.server.detach();
    this.unsub?.();
  }
}

function safeStatus(server: ServerHandle, port: number): ServerStatus {
  try {
    return server.status() ?? { phase: 'idle', host: '127.0.0.1', port, logTail: [] };
  } catch {
    return { phase: 'idle', host: '127.0.0.1', port, logTail: [] };
  }
}

/** If access info was generated for a different port, rewrite it for ours. */
function withPort(a: AccessInfo, port: number): AccessInfo {
  let old: number;
  try {
    old = Number(new URL(a.localUrl).port || 80);
  } catch {
    return a;
  }
  if (!old || old === port) return a;
  const fix = (s: string) =>
    s.replace(new RegExp(`\\b${old}:(127\\.0\\.0\\.1|localhost):${old}\\b`, 'g'), `${port}:$1:${port}`)
      .replace(new RegExp(`(127\\.0\\.0\\.1|localhost):${old}\\b`, 'g'), `$1:${port}`);
  return { ...a, localUrl: fix(a.localUrl), sshTunnelCommand: fix(a.sshTunnelCommand), exampleCurl: fix(a.exampleCurl) };
}
