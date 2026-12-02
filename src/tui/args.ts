import type { ModelKey } from '../types.js';

export interface CliArgs {
  auto: boolean;
  model?: ModelKey;
  gpus?: number[];
  port: number;
  headless: boolean;
  keepServer: boolean;
  showKey: boolean;
  demo: boolean;
  demoLowVram: boolean;
  demoRunning: boolean;
  tab?: number;
  modelsDir?: string;
  noDownload: boolean;
  help: boolean;
}

const MODELS: ModelKey[] = ['inkling-2-mini', 'qwen3.8-27b-4bit', 'qwen3.5-0.8b-wsp', 'qwen3.8-flash-next-nvfp4'];

export const USAGE = `procept-tui — inspect GPUs, pick a model via llmfit, serve it with vLLM, monitor it.

Usage: procept-tui [options]
       procept-tui download [inkling-2-mini | qwen3.8-27b-4bit | qwen3.5-0.8b-wsp | qwen3.8-flash-next-nvfp4 | all] [--models-dir <path>]

  --auto                 start vLLM without waiting for Enter
  --model <key>          force model: ${MODELS.join(' | ')}
  --gpus <list>          GPU indices to use, e.g. 0,1
  --port <n>             local port for vLLM (default 8000, bound to 127.0.0.1)
  --headless             no TUI; print JSON status lines (implies --auto)
  --keep-server          headless: leave vLLM running on SIGINT/SIGTERM
  --show-key             headless: print the full API key (default: masked)
  --tab <1-7>            initial tab
  --models-dir <path>    where model weights live (default .procept/models; env PROCEPT_MODELS_DIR)
  --no-download          don't auto-download missing models on launch (d on the Models tab does)
  --demo                 use a mock core (no GPUs needed)
  --demo-lowvram         demo with <24 GiB of VRAM
  --demo-running         demo with a server already running (attach)
  -h, --help             show this help
`;

export function parseArgs(argv: string[]): CliArgs {
  const a: CliArgs = {
    auto: false,
    port: 8000,
    headless: false,
    keepServer: false,
    showKey: false,
    demo: false,
    demoLowVram: false,
    demoRunning: false,
    noDownload: false,
    help: false,
  };
  const fail = (msg: string): never => {
    throw new Error(`${msg}\n\n${USAGE}`);
  };
  for (let i = 0; i < argv.length; i++) {
    let arg = argv[i]!;
    let val: string | undefined;
    const eq = arg.indexOf('=');
    if (arg.startsWith('--') && eq > 0) {
      val = arg.slice(eq + 1);
      arg = arg.slice(0, eq);
    }
    const next = () => val ?? argv[++i] ?? fail(`Missing value for ${arg}`);
    switch (arg) {
      case '--auto': a.auto = true; break;
      case '--headless': a.headless = true; break;
      case '--keep-server': a.keepServer = true; break;
      case '--show-key': a.showKey = true; break;
      case '--demo': a.demo = true; break;
      case '--demo-lowvram': a.demo = a.demoLowVram = true; break;
      case '--demo-running': a.demo = a.demoRunning = true; break;
      case '-h': case '--help': a.help = true; break;
      case '--model': {
        const m = next();
        if (!MODELS.includes(m as ModelKey)) fail(`Unknown model "${m}"`);
        a.model = m as ModelKey;
        break;
      }
      case '--gpus': {
        const list = next().split(',').map((s) => s.trim()).filter(Boolean).map(Number);
        if (!list.length || list.some((n) => !Number.isInteger(n) || n < 0)) fail('Invalid --gpus list');
        a.gpus = list;
        break;
      }
      case '--port': {
        const p = Number(next());
        if (!Number.isInteger(p) || p < 1 || p > 65535) fail('Invalid --port');
        a.port = p;
        break;
      }
      case '--models-dir': a.modelsDir = next(); break;
      case '--no-download': a.noDownload = true; break;
      case '--tab': {
        const t = Number(next());
        if (![1, 2, 3, 4, 5, 6, 7].includes(t)) fail('Invalid --tab');
        a.tab = t;
        break;
      }
      default:
        fail(`Unknown option ${arg}`);
    }
  }
  return a;
}
