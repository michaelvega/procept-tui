#!/usr/bin/env node
import { render } from 'ink';
import { parseArgs, USAGE, type CliArgs } from './tui/args.js';
import { loadRealCore, type Core } from './tui/core.js';
import { Controller, isRunning } from './tui/controller.js';
import { runHeadless } from './tui/headless.js';
import { App, type ExitResult } from './tui/App.js';

async function downloadCmd(argv: string[]): Promise<number> {
  const di = argv.indexOf('--models-dir');
  if (di >= 0) process.env.PROCEPT_MODELS_DIR = argv[di + 1];
  const want = argv.find((a, i) => !a.startsWith('--') && argv[i - 1] !== '--models-dir') ?? 'all';
  const [{ MODELS }, dl, { modelsDir }] = await Promise.all([
    import('./core/models.js'),
    import('./core/download.js'),
    import('./core/paths.js'),
  ]);
  const list = Object.values(MODELS).filter((m) => (want === 'all' ? !m.explicitDownload : m.key === want));
  if (!list.length) {
    process.stderr.write(`Unknown model "${want}"\n\n${USAGE}`);
    return 64;
  }
  process.stdout.write(`Models dir: ${modelsDir()}\n`);
  for (const m of list) {
    const tag = `${m.key} (${m.hfRepo}@${m.revision?.slice(0, 7) ?? 'main'})`;
    let last = '';
    const h = dl.downloadModel(m, (p) => {
      const line = `  ${tag}: ${dl.fmtGB(p.bytesDone)}${p.bytesTotal ? ` / ${dl.fmtGB(p.bytesTotal)}` : ''}`;
      if (line !== last) process.stdout.write((process.stdout.isTTY ? '\r' : '') + line + (process.stdout.isTTY ? '' : '\n'));
      last = line;
    }, 5000);
    process.once('SIGINT', () => h.cancel());
    try {
      await h.done;
      process.stdout.write(`\n  ${tag}: complete\n`);
    } catch (e) {
      process.stderr.write(`\n  ${tag}: ${(e as Error).message}\n`);
      return 1;
    }
  }
  return 0;
}

async function main() {
  if (process.argv[2] === 'download') return downloadCmd(process.argv.slice(3));
  let args: CliArgs;
  try {
    args = parseArgs(process.argv.slice(2));
  } catch (e) {
    process.stderr.write((e as Error).message + '\n');
    return 64;
  }
  if (args.modelsDir) process.env.PROCEPT_MODELS_DIR = args.modelsDir;
  if (args.help) {
    process.stdout.write(USAGE);
    return 0;
  }

  let core: Core;
  if (args.demo) {
    const { createMockCore } = await import('./tui/mock.js');
    core = createMockCore({ lowVram: args.demoLowVram, running: args.demoRunning });
  } else {
    try {
      core = await loadRealCore();
    } catch (e) {
      process.stderr.write(`Failed to load core modules: ${(e as Error).message}\nTry --demo to preview the UI.\n`);
      return 1;
    }
  }

  const interactive = !!process.stdin.isTTY && !!process.stdout.isTTY;
  if (!args.headless && !interactive) {
    process.stderr.write('procept-tui: not a TTY, falling back to --headless\n');
    args.headless = true;
  }

  const controller = new Controller(core, args);

  if (args.headless) return runHeadless(controller, args);

  let result: ExitResult = { stopped: false, detached: false };
  const app = render(
    <App controller={controller} initialTab={(args.tab ?? 1) - 1} onExit={(r) => (result = r)} />,
    { exitOnCtrlC: false },
  );
  void controller.init().catch((e) => controller.notify(`Launch failed: ${(e as Error).message}`));
  await app.waitUntilExit();

  const st = controller.state.server;
  if (result.detached || (isRunning(st) && !result.stopped)) {
    process.stdout.write(
      `vLLM left running on http://${st.host}:${st.port}` +
        (st.pid ? ` (pid ${st.pid})` : '') +
        (st.containerId ? ` (container ${st.containerId.slice(0, 12)})` : '') +
        `. Run procept-tui again to reattach.\n`,
    );
  } else if (result.stopped) {
    process.stdout.write('vLLM server stopped.\n');
  }
  return 0;
}

main().then(
  (code) => process.exit(code),
  (e) => {
    process.stderr.write(`procept-tui: ${e?.stack ?? e}\n`);
    process.exit(1);
  },
);
