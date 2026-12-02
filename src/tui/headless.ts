// Headless mode: same flow as the TUI, but prints one JSON object per line.
// Suitable for plain ssh, nohup, systemd, or piping into jq.
import type { CliArgs } from './args.js';
import { isRunning, type Controller } from './controller.js';
import { maskKey } from './util.js';

const out = (event: string, data: Record<string, unknown> = {}) =>
  process.stdout.write(JSON.stringify({ ts: new Date().toISOString(), event, ...data }) + '\n');

export async function runHeadless(c: Controller, args: CliArgs): Promise<number> {
  let lastLog: string | undefined;
  let lastDlPct = -1;
  let lastPhase: string | undefined;
  let sentHw = false;
  let sentSel = false;
  let sentAccessKey: string | undefined;

  const onChange = () => {
    const s = c.state;
    if (!sentHw && (s.hw || s.hwError)) {
      sentHw = true;
      out('hardware', s.hw ? { hardware: s.hw } : { error: s.hwError });
    }
    if (!sentSel && (s.selection || s.selectionError)) {
      sentSel = true;
      if (s.selection)
        out('selection', {
          model: s.selection.chosen.key,
          hfRepo: s.selection.chosen.hfRepo,
          reason: s.selection.reason,
          llmfit: s.selection.llmfit.map(({ raw: _raw, ...r }) => r),
        });
      else out('selection_error', s.selectionError!);
    }
    if (s.access && s.access.apiKey !== sentAccessKey) {
      sentAccessKey = s.access.apiKey;
      const { apiKey, ...rest } = s.access;
      const hide = (v: string) => (args.showKey ? v : v.split(apiKey).join(maskKey(apiKey)));
      out('access', {
        ...rest,
        apiKey: hide(apiKey),
        exampleCurl: hide(rest.exampleCurl),
        hint: args.showKey ? undefined : `full key: cat ${rest.apiKeyPath} (or pass --show-key)`,
      });
    }
    const st = s.server;
    if (st.phase === 'downloading' && st.download?.bytesTotal) {
      const pct = Math.floor((10 * st.download.bytesDone) / st.download.bytesTotal) * 10;
      if (pct !== lastDlPct) {
        lastDlPct = pct;
        out('download', { repo: st.download.repo, pct, bytesDone: st.download.bytesDone, bytesTotal: st.download.bytesTotal });
      }
    }
    if (st.phase !== lastPhase) {
      lastPhase = st.phase;
      out('status', { phase: st.phase, backend: st.backend, model: st.model, host: st.host, port: st.port, pid: st.pid, containerId: st.containerId, error: st.error });
    }
    // Emit only log lines we haven't printed yet.
    const tail = st.logTail;
    let start = 0;
    if (lastLog !== undefined) {
      const idx = tail.lastIndexOf(lastLog);
      start = idx >= 0 ? idx + 1 : 0;
    }
    for (const line of tail.slice(start)) out('log', { line });
    if (tail.length) lastLog = tail[tail.length - 1];
  };
  c.on('change', onChange);

  const statsTimer = setInterval(() => {
    const s = c.state;
    const sel = s.hw?.selectedGpuIndices ?? [];
    out('stats', {
      phase: s.server.phase,
      metrics: s.server.metrics,
      gpus: s.liveGpus
        .filter((g) => sel.length === 0 || sel.includes(g.index))
        .map((g) => ({ index: g.index, util: g.utilizationPct, memUsedMiB: g.memoryUsedMiB, memTotalMiB: g.memoryTotalMiB })),
    });
  }, 10_000);

  let resolveDone!: (code: number) => void;
  const done = new Promise<number>((r) => (resolveDone = r));
  let shuttingDown = false;
  const shutdown = async (sig: string) => {
    if (shuttingDown) return;
    shuttingDown = true;
    const stop = !args.keepServer;
    out('shutdown', { signal: sig, stoppingServer: stop && isRunning(c.state.server) });
    clearInterval(statsTimer);
    await c.dispose(stop);
    resolveDone(0);
  };
  process.on('SIGINT', () => void shutdown('SIGINT'));
  process.on('SIGTERM', () => void shutdown('SIGTERM'));

  await c.init();
  onChange();
  if (c.state.stage === 'blocked') {
    out('fatal', { error: c.state.hwError ?? c.state.selectionError?.message });
    clearInterval(statsTimer);
    await c.dispose(false);
    return 2;
  }
  return done;
}
