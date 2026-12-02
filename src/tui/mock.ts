// Mock core for `--demo`: realistic fake hardware, selection, server and access
// so the UI can be rendered without GPUs, llmfit, vLLM or cloudflared.
import { EventEmitter } from 'node:events';
import os from 'node:os';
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
import { wrapServer, type Core } from './core.js';

const CANDIDATES: Record<ModelKey, ModelCandidate> = {
  'inkling-2-mini': {
    key: 'inkling-2-mini',
    hfRepo: 'procept/Inkling-2-Mini',
    displayName: 'Inkling-2-Mini',
    quantization: 'nvfp4',
    minVramGiB: 24,
    vllmArgs: ['--max-model-len', '32768'],
  },
  'qwen3.8-27b-4bit': {
    key: 'qwen3.8-27b-4bit',
    hfRepo: 'Qwen/Qwen3.8-27B-AWQ',
    displayName: 'Qwen3.8-27B (4-bit AWQ)',
    quantization: 'awq',
    minVramGiB: 32,
    vllmArgs: ['--quantization', 'awq', '--max-model-len', '32768'],
  },
  'qwen3.5-0.8b-wsp': {
    key: 'qwen3.5-0.8b-wsp',
    hfRepo: 'RikiyaT/Qwen3.5-0.8B-weight-space-programming',
    displayName: 'Qwen3.5-0.8B Weight-Space-Programming (BF16, test model)',
    quantization: 'none (bfloat16)',
    minVramGiB: 6,
    vllmArgs: ['--max-model-len', '32768', '--language-model-only'],
  },
  'qwen3.8-flash-next-nvfp4': {
    key: 'qwen3.8-flash-next-nvfp4',
    hfRepo: 'nvidia/Qwen3.8-Flash-Next-NVFP4',
    displayName: 'Qwen3.8-Flash-Next NVFP4',
    quantization: 'modelopt (NVFP4)',
    minVramGiB: 90,
    explicitDownload: true,
    vllmArgs: ['--max-model-len', '32768', '--max-num-seqs', '8'],
  },
};

export interface MockOptions {
  lowVram?: boolean;
  /** Pretend a server is already running so attach() succeeds. */
  running?: boolean;
}

const rand = (a: number, b: number) => a + Math.random() * (b - a);

export function createMockCore(opts: MockOptions = {}): Core {
  const totalMiB = opts.lowVram ? 16384 : 24564;
  let gpus: GpuInfo[] = [0, 1, 2].map((i) => ({
    index: i,
    name: opts.lowVram ? 'NVIDIA RTX A4000' : i < 2 ? 'NVIDIA GeForce RTX 4090' : 'NVIDIA RTX A2000',
    memoryTotalMiB: i < 2 ? totalMiB : 12288,
    memoryUsedMiB: 300 + i * 50,
    memoryFreeMiB: (i < 2 ? totalMiB : 12288) - 300 - i * 50,
    utilizationPct: 0,
    temperatureC: 34 + i,
    powerW: 25 + i * 3,
  }));
  let serving = new Set<number>();
  let loadFrac = 0; // 0..1 how much of the model is loaded into VRAM

  const tick = () => {
    gpus = gpus.map((g) => {
      const active = serving.has(g.index);
      const used = active ? Math.round(300 + loadFrac * (g.memoryTotalMiB * 0.9 - 300)) : 300 + g.index * 50;
      const util = active && loadFrac >= 1 ? Math.round(rand(35, 98)) : active ? Math.round(rand(5, 20)) : 0;
      return {
        ...g,
        memoryUsedMiB: used,
        memoryFreeMiB: g.memoryTotalMiB - used,
        utilizationPct: util,
        temperatureC: Math.round(34 + util * 0.4),
        powerW: Math.round(25 + util * 3.5),
      };
    });
  };

  class MockServer extends EventEmitter {
    private s: ServerStatus;
    private timers: NodeJS.Timeout[] = [];
    constructor(port: number) {
      super();
      this.s = { phase: 'idle', host: '127.0.0.1', port, logTail: [] };
    }
    private set(p: Partial<ServerStatus>) {
      this.s = { ...this.s, ...p };
      this.emit('status', this.s);
    }
    private log(line: string) {
      const ts = new Date().toISOString().slice(11, 19);
      this.set({ logTail: [...this.s.logTail, `${ts} ${line}`].slice(-200) });
    }
    private later(ms: number, fn: () => void) {
      const t = setTimeout(fn, ms);
      this.timers.push(t);
    }
    async start(model: ModelCandidate, gpuIndices: number[], _apiKey: string) {
      this.timers.forEach(clearTimeout);
      this.timers = [];
      serving = new Set(gpuIndices);
      loadFrac = 0;
      this.set({ phase: 'starting', backend: 'docker', model: model.key, pid: undefined, error: undefined, metrics: undefined });
      this.log(`docker run vllm/vllm-openai --model ${model.hfRepo} --tensor-parallel-size ${gpuIndices.length} --host 127.0.0.1 --port ${this.s.port}`);
      this.later(700, () => {
        this.set({ phase: 'loading', pid: 40000 + Math.floor(Math.random() * 9999), containerId: 'c0ffee12ab34' });
        this.log('INFO Initializing an LLM engine (v0.11.0)');
      });
      for (let i = 1; i <= 5; i++) {
        this.later(700 + i * 350, () => {
          loadFrac = i / 5;
          this.log(`INFO Loading safetensors checkpoint shards: ${i * 20}% Completed | ${i}/5`);
        });
      }
      this.later(2700, () => this.log('INFO Capturing CUDA graphs ...'));
      this.later(3000, () => {
        this.log(`INFO Uvicorn running on http://127.0.0.1:${this.s.port}`);
        this.set({ phase: 'ready' });
        this.metricsLoop();
      });
    }
    private metricsLoop() {
      const t = setInterval(() => {
        if (this.s.phase !== 'ready') return clearInterval(t);
        const running = Math.floor(rand(0, 6));
        this.set({
          metrics: {
            runningRequests: running,
            waitingRequests: Math.floor(rand(0, 2)),
            gpuCacheUsagePct: rand(5, 60),
            promptTokensPerSec: running ? rand(200, 2400) : 0,
            genTokensPerSec: running ? rand(40, 320) : 0,
          },
        });
        if (Math.random() < 0.5) this.log(`INFO 127.0.0.1 - "POST /v1/chat/completions HTTP/1.1" 200 OK`);
      }, 1000);
      this.timers.push(t);
    }
    async attach() {
      if (!opts.running) return false;
      opts.running = false;
      serving = new Set([0, 1]);
      loadFrac = 1;
      this.set({ phase: 'ready', backend: 'docker', model: 'qwen3.8-27b-4bit', pid: 31337, containerId: 'deadbeef0001' });
      this.log('attached to running container deadbeef0001');
      this.metricsLoop();
      return true;
    }
    detach() {
      this.timers.forEach((t) => clearTimeout(t));
    }
    async stop() {
      this.timers.forEach((t) => clearTimeout(t));
      this.timers = [];
      this.log('Stopping server...');
      serving = new Set();
      loadFrac = 0;
      this.set({ phase: 'stopped', pid: undefined, containerId: undefined, metrics: undefined });
    }
    status() {
      return this.s;
    }
  }

  let key = 'sk-procept-' + Math.random().toString(36).slice(2, 14) + Math.random().toString(36).slice(2, 14);
  let port = 8000;
  const access = (): AccessInfo => {
    const host = os.hostname();
    const user = os.userInfo().username;
    return {
      apiKey: key,
      apiKeyPath: `${os.homedir()}/.config/procept-tui/api_key`,
      localUrl: `http://127.0.0.1:${port}/v1`,
      sshTunnelCommand: `ssh -N -L ${port}:127.0.0.1:${port} ${user}@${host}`,
      exampleCurl:
        `curl http://127.0.0.1:${port}/v1/chat/completions -H "Authorization: Bearer ${key}" ` +
        `-H "Content-Type: application/json" -d '{"model":"default","messages":[{"role":"user","content":"Hello"}]}'`,
    };
  };

  return {
    name: 'demo',
    async inspectHardware(o) {
      await new Promise((r) => setTimeout(r, 400));
      tick();
      const sel = o?.gpus?.length ? o.gpus : [0, 1];
      const usable = gpus.filter((g) => sel.includes(g.index)).reduce((a, g) => a + g.memoryFreeMiB, 0) / 1024;
      return {
        hostname: os.hostname(),
        cpuCores: os.cpus().length,
        ramTotalGiB: os.totalmem() / 1024 ** 3,
        gpus,
        selectedGpuIndices: sel,
        usableVramGiB: opts.lowVram ? Math.min(usable, 15.5) : usable,
      };
    },
    async pollGpus() {
      tick();
      return gpus;
    },
    async selectModel(hw, override) {
      await new Promise((r) => setTimeout(r, 400));
      if (hw.usableVramGiB < 24) throw new InsufficientVramError(hw.usableVramGiB);
      const llmfit = [
        { model: 'inkling-2-mini' as const, fits: true, score: 0.81, estVramGiB: 19.4, estTokensPerSec: 142, runMode: 'gpu (TP=2)' },
        { model: 'qwen3.8-27b-4bit' as const, fits: true, score: 0.88, estVramGiB: 21.7, estTokensPerSec: 96, runMode: 'gpu (TP=2)' },
      ];
      const key: ModelKey = override ?? 'qwen3.8-27b-4bit';
      return {
        chosen: CANDIDATES[key],
        reason: override
          ? `Forced by --model ${override}`
          : `Both fit in ${hw.usableVramGiB.toFixed(1)} GiB; Qwen3.8-27B has the higher llmfit score (0.88 vs 0.81)`,
        llmfit,
      } satisfies Selection;
    },
    createServer(o) {
      port = o.port;
      return wrapServer(new MockServer(o.port));
    },
    async getOrCreateApiKey() {
      return access();
    },
    async rotateApiKey() {
      key = 'sk-procept-' + Math.random().toString(36).slice(2, 14) + Math.random().toString(36).slice(2, 14);
      return access();
    },
    models: (() => {
      const have = new Set<string>(['inkling-2-mini']); // demo: one present, one missing
      const custom: ModelCandidate[] = []; // demo: Hub additions live in memory only
      return {
        list: () => [...Object.values(CANDIDATES), ...custom],
        add: (m: ModelCandidate) => {
          if (!custom.some((c) => c.key === m.key)) custom.push(m);
        },
        remove: (key: string) => {
          const i = custom.findIndex((c) => c.key === key);
          if (i >= 0) custom.splice(i, 1);
        },
        modelsDir: () => '/demo/.procept/models',
        locate: (m: ModelCandidate) => (have.has(m.key) ? '/demo/.procept/models' : undefined),
        download(m: ModelCandidate, onProgress: (p: { bytesDone: number; bytesTotal?: number }) => void) {
          const total = 19.5e9;
          let done = 0;
          let timer: NodeJS.Timeout;
          let reject!: (e: Error) => void;
          const p = new Promise<void>((res, rej) => {
            reject = rej;
            timer = setInterval(() => {
              done = Math.min(total, done + rand(0.6e9, 1.2e9));
              onProgress({ bytesDone: done, bytesTotal: total });
              if (done >= total) {
                clearInterval(timer);
                have.add(m.key);
                res();
              }
            }, 400);
          });
          return { done: p, cancel: () => { clearInterval(timer); reject(new Error('cancelled')); } };
        },
      };
    })(),
    // Demo searches the real Hub (read-only) but registers results in memory.
    hub: {
      search: async (q, signal) => (await import('../core/hub.js')).searchHub(q, { signal }),
      toCandidate: async (r) => (await import('../core/hub.js')).toCandidate(r),
    },
    async chat(a, onDelta) {
      const last = a.messages[a.messages.length - 1]?.content ?? '';
      const thought = a.thinking ? `The user said "${last.slice(0, 40)}". I should answer briefly and helpfully.` : '';
      const answer = `(demo) You said: "${last}". This is a mock reply from ${a.model}, streamed word by word so you can see the chat UI working.`;
      const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
      for (const w of thought.split(/(?<= )/)) {
        if (a.signal?.aborted) throw new Error('aborted');
        onDelta({ reasoning: w });
        await sleep(30);
      }
      let n = 0;
      for (const w of answer.split(/(?<= )/)) {
        if (a.signal?.aborted) throw new Error('aborted');
        onDelta({ content: w });
        n++;
        await sleep(45);
      }
      return { completionTokens: n * 2, finishReason: 'stop' };
    },
    bench: {
      async run(a, onRow, onLevelStart) {
        const rows = [];
        for (const [c, tot, per] of [[1, 34, 34], [16, 402, 25.1], [64, 585, 9.1]] as const) {
          onLevelStart(c);
          await new Promise((r) => setTimeout(r, 700));
          if (a.signal?.aborted) throw new Error('cancelled');
          const row = { concurrency: c, ok: c, failed: 0, totalTokens: c * 256, wallSecs: (c * 256) / tot, totalTps: tot, perRequestTps: per, meanLatencySecs: 256 / per, contextUsed: 278 };
          rows.push(row);
          onRow(row);
        }
        return { model: a.model, at: new Date().toISOString(), outputTokens: 256, prompt: 'demo', rows };
      },
      last: () => undefined,
      kv: () => ({ kvTokens: 308019, maxModelLen: 65536, maxConcurrencyAtFullContext: 4.7 }),
    },
    async startTunnel() {
      await new Promise((r) => setTimeout(r, 800));
      return { url: 'https://quiet-river-demo-1234.trycloudflare.com', stop: () => {} };
    },
  };
}
