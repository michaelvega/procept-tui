import { useEffect, useRef, useState } from 'react';
import { Box, Text, useApp, useInput } from 'ink';
import Spinner from 'ink-spinner';
import { isRunning, type Controller } from './controller.js';
import { useControllerState, useTerminalSize } from './hooks.js';
import { HardwareTab } from './tabs/HardwareTab.js';
import { ServeTab } from './tabs/ServeTab.js';
import { ModelsTab } from './tabs/ModelsTab.js';
import { HubSearch } from './tabs/HubSearch.js';
import { MonitorTab } from './tabs/MonitorTab.js';
import { AccessTab, remoteCommands } from './tabs/AccessTab.js';
import { ChatTab } from './tabs/ChatTab.js';
import { BenchTab } from './tabs/BenchTab.js';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { phaseColor } from './util.js';

const TABS = ['Hardware & Model', 'Models', 'Serve', 'Monitor', 'Chat', 'Remote Access', 'Benchmark'] as const;
const SHORT_TABS = ['HW', 'Models', 'Serve', 'Mon', 'Chat', 'Remote', 'Bench'] as const;
const T = { hw: 0, models: 1, serve: 2, monitor: 3, chat: 4, access: 5, bench: 6 } as const;

/** Copy to the local clipboard via OSC 52 (works over SSH in most terminals; tmux needs set-clipboard on). */
function osc52(text: string) {
  const seq = `\x1b]52;c;${Buffer.from(text).toString('base64')}\x07`;
  process.stdout.write(process.env.TMUX ? `\x1bPtmux;\x1b${seq}\x1b\\` : seq);
}
type Prompt = null | 'quit' | 'rotate' | 'switch' | 'stop';

export interface ExitResult {
  stopped: boolean;
  detached: boolean;
}

export function App({
  controller,
  initialTab = 0,
  onExit,
}: {
  controller: Controller;
  initialTab?: number;
  onExit: (r: ExitResult) => void;
}) {
  const s = useControllerState(controller);
  const { exit } = useApp();
  const { columns, rows } = useTerminalSize();
  const [tab, setTab] = useState(initialTab);
  const [prompt, setPrompt] = useState<Prompt>(null);
  const [reveal, setReveal] = useState(false);
  const [showAll, setShowAll] = useState(false);
  const [modelCursor, setModelCursor] = useState(0);
  const [searchOpen, setSearchOpen] = useState(false);
  const [hubCursor, setHubCursor] = useState(0);
  // Mirror the query in a ref: several keystrokes can arrive between renders.
  const hubQueryRef = useRef('');
  const setHubQuery = (v: string) => {
    hubQueryRef.current = v;
    controller.setHubQuery(v);
  };
  const [quitting, setQuitting] = useState(false);
  const [chatInput, _setChatInput] = useState('');
  // Mirror in a ref: several keystrokes can arrive between renders (paste, fast typing).
  const chatInputRef = useRef('');
  const setChatInput = (v: string | ((p: string) => string)) => {
    chatInputRef.current = typeof v === 'function' ? v(chatInputRef.current) : v;
    _setChatInput(chatInputRef.current);
  };
  const [chatScroll, setChatScroll] = useState(0);
  const switchedToMonitor = useRef(false);

  useEffect(() => {
    const onReady = () => {
      if (!switchedToMonitor.current) {
        switchedToMonitor.current = true;
        setTab((t) => (t <= T.serve ? T.monitor : t)); // don't yank the user out of Chat / Remote
      }
    };
    // Show the log while the server starts (e.g. with --auto), unless the user moved away.
    const onPhase = (phase: string) => {
      if (phase === 'starting' || phase === 'downloading') setTab((t) => (t === T.hw || t === T.models ? T.serve : t));
    };
    controller.on('ready', onReady);
    controller.on('phase', onPhase);
    return () => {
      controller.off('ready', onReady);
      controller.off('phase', onPhase);
    };
  }, [controller]);

  // Search the Hub as you type (debounced).
  useEffect(() => {
    if (!searchOpen) return;
    const q = s.hub.query.trim();
    if (q === (s.hub.searched ?? '')) return;
    const t = setTimeout(() => {
      setHubCursor(0);
      void controller.searchHub(q);
    }, 450);
    return () => clearTimeout(t);
  }, [s.hub.query, searchOpen, controller]);

  // Auto-clear notices.
  useEffect(() => {
    if (!s.notice) return;
    const t = setTimeout(() => controller.notify(''), 5000);
    return () => clearTimeout(t);
  }, [s.notice, controller]);

  const quit = async (stopServer: boolean) => {
    setQuitting(true);
    setPrompt(null);
    const running = isRunning(controller.state.server);
    await controller.dispose(stopServer);
    onExit({ stopped: stopServer && running, detached: !stopServer && running });
    exit();
  };

  useInput((input, key) => {
    if (quitting) return;
    if (prompt === 'quit') {
      // Enter / s / a second Ctrl+C = stop & free VRAM (recommended); k = keep it running.
      if (key.return || input === 's' || input === 'y' || (key.ctrl && input === 'c')) void quit(true);
      else if (input === 'k' || input === 'd' || input === 'n') void quit(false);
      else if (key.escape) setPrompt(null);
      return;
    }
    if (prompt === 'switch') {
      setPrompt(null);
      const target = controller.state.models[modelCursor]?.model.key;
      if ((input === 'y' || key.return) && target) {
        setTab(T.serve);
        void controller.switchModel(target);
      }
      return;
    }
    if (prompt === 'stop') {
      setPrompt(null);
      if (input === 'y' || key.return) void controller.stop();
      return;
    }
    if (prompt === 'rotate') {
      if (input === 'y') {
        setPrompt(null);
        void controller.rotateKey();
      } else setPrompt(null);
      return;
    }

    const searching = tab === T.models && searchOpen;
    const wantsQuit = (key.ctrl && input === 'c') || (input === 'q' && tab !== T.chat && !searching);
    if (wantsQuit) {
      if (isRunning(controller.state.server)) setPrompt('quit');
      else void quit(false);
      return;
    }
    if (tab === T.chat) {
      // The chat input owns the keyboard; only Tab / ←→ switch tabs from here.
      if (key.rightArrow || key.tab) return setTab((t) => (t + 1) % TABS.length);
      if (key.leftArrow) return setTab((t) => (t + TABS.length - 1) % TABS.length);
      if (key.escape) return controller.cancelChat();
      if (key.pageUp || key.upArrow) return setChatScroll((v) => v + (key.pageUp ? 10 : 1));
      if (key.pageDown || key.downArrow) return setChatScroll((v) => Math.max(0, v - (key.pageDown ? 10 : 1)));
      if (key.ctrl && input === 'l') return controller.clearChat();
      if (key.ctrl && input === 't') return controller.toggleThinking();
      const send = () => {
        const text = chatInputRef.current;
        if (controller.state.chat.streaming || !text.trim()) return;
        void controller.sendChat(text);
        setChatInput('');
        setChatScroll(0);
      };
      if (key.return) return send();
      if (key.backspace || key.delete) return setChatInput((v) => v.slice(0, -1));
      if (key.ctrl && input === 'u') return setChatInput('');
      if (input && !key.ctrl && !key.meta) {
        // Pasted chunks may carry the Enter with them: a trailing newline sends.
        const endsWithNewline = /[\r\n]$/.test(input);
        setChatInput((v) => v + input.replace(/[\r\n]+$/, '').replace(/[\r\n]+/g, ' '));
        if (endsWithNewline) send();
      }
      return;
    }
    if (searching) {
      // The search box owns the keyboard; Esc returns to the models list.
      const results = controller.state.hub.results;
      if (key.escape) return setSearchOpen(false);
      if (key.tab) return setTab((t) => (t + 1) % TABS.length);
      if (key.upArrow) return setHubCursor((c) => Math.max(0, c - 1));
      if (key.downArrow) return setHubCursor((c) => Math.min(Math.max(0, results.length - 1), c + 1));
      if (key.pageUp) return setHubCursor((c) => Math.max(0, c - 10));
      if (key.pageDown) return setHubCursor((c) => Math.min(Math.max(0, results.length - 1), c + 10));
      if (key.return) {
        const q = hubQueryRef.current.trim();
        if (q !== (controller.state.hub.searched ?? '')) {
          setHubCursor(0);
          return void controller.searchHub(q);
        }
        const r = results[hubCursor];
        if (!r) return;
        const existing = controller.state.models.findIndex((m) => m.model.hfRepo.toLowerCase() === r.id.toLowerCase());
        if (existing >= 0) {
          setModelCursor(existing);
          setSearchOpen(false);
          return;
        }
        if (r.invalid) return controller.notify(`Can't add ${r.id}: ${r.invalid}`);
        void controller.addFromHub(r).then(() => {
          const i = controller.state.models.findIndex((m) => m.model.hfRepo === r.id);
          if (i >= 0) {
            setModelCursor(i);
            setSearchOpen(false);
          }
        });
        return;
      }
      if (key.backspace || key.delete) return setHubQuery(hubQueryRef.current.slice(0, -1));
      if (key.ctrl && input === 'u') return setHubQuery('');
      if (input && !key.ctrl && !key.meta && !key.leftArrow && !key.rightArrow)
        return setHubQuery(hubQueryRef.current + input.replace(/[\r\n]+/g, ''));
      return;
    }
    if (input >= '1' && input <= String(TABS.length)) return setTab(Number(input) - 1);
    if (key.rightArrow || key.tab) return setTab((t) => (t + 1) % TABS.length);
    if (key.leftArrow) return setTab((t) => (t + TABS.length - 1) % TABS.length);
    if (key.return && s.stage === 'awaiting-confirm' && tab !== T.models) {
      setTab(T.serve);
      void controller.start();
      return;
    }

    if (tab === T.models) {
      const n = controller.state.models.length;
      if (key.upArrow) setModelCursor((c) => (c + n - 1) % Math.max(1, n));
      else if (key.downArrow) setModelCursor((c) => (c + 1) % Math.max(1, n));
      else if (key.return || input === 's' || input === 'w') {
        const target = controller.state.models[modelCursor]?.model.key;
        const why = target ? controller.switchBlocker(target) : 'no model highlighted';
        if (why) controller.notify(`Can't start ${target ?? ''}: ${why}`);
        else if (isRunning(controller.state.server)) setPrompt('switch'); // it kills the running model: confirm
        else {
          setTab(T.serve);
          void controller.switchModel(target!);
        }
      } else if (input === 'x' || input === 'k') {
        if (isRunning(controller.state.server)) setPrompt('stop');
        else controller.notify('No model is running');
      } else if (input === '/') {
        if (!controller.hubSupported) return controller.notify('Hub search is not available');
        setSearchOpen(true);
      } else if (input === 'd') {
        const m = controller.state.models[modelCursor];
        if (m && m.status !== 'present') controller.downloadModel(m.model.key);
        else void controller.downloadMissing();
      } else if (input === 'D') void controller.downloadMissing();
      else if (input === '-') {
        const m = controller.state.models[modelCursor];
        if (m) {
          controller.removeModel(m.model.key);
          setModelCursor((c) => Math.min(c, Math.max(0, controller.state.models.length - 1)));
        }
      }
      else if (input === 'c') controller.cancelDownloads();
      else if (input === 'f') {
        controller.refreshModels();
        controller.notify('Rescanned model caches');
      }
    } else if (tab === T.serve) {
      if (input === 's') {
        if (controller.canStart()) void controller.start();
        else controller.notify(isRunning(s.server) ? 'Server is already running' : 'Cannot start yet');
      } else if (input === 'x') {
        if (isRunning(s.server)) void controller.stop();
        else controller.notify('Server is not running');
      } else if (input === 'r') void controller.restart();
    } else if (tab === T.monitor) {
      if (input === 'a') setShowAll((v) => !v);
    } else if (tab === T.bench) {
      if (input === 'b') void controller.runBench();
      else if (input === 'x') controller.cancelBench();
    } else if (tab === T.access) {
      if (input === 'y') {
        const a = controller.state.access;
        const block = a && remoteCommands(controller.state, a.apiKey);
        if (!block) return controller.notify('Access info not loaded yet');
        osc52(block + '\n');
        try {
          writeFileSync(join(a.apiKeyPath, '..', 'remote-access.txt'), block + '\n', { mode: 0o600 });
        } catch {
          /* best effort */
        }
        controller.notify('Copied to clipboard (OSC 52) · also in .procept/remote-access.txt');
      } else if (input === 'k') setReveal((v) => !v);
      else if (input === 'R') setPrompt('rotate');
      else if (input === 'c') void controller.toggleTunnel();
    }
  });

  const width = Math.max(40, columns);
  const height = Math.max(12, rows - 1); // leave 1 row so Ink doesn't scroll
  const bodyHeight = height - 5; // header (2) + footer (3)
  const innerW = width - 2;

  const hints: Record<number, string> = {
    0: s.stage === 'awaiting-confirm' ? 'Enter start' : '',
    [T.models]: searchOpen
      ? 'type to search · ↑↓ pick · Enter add & download · Esc back to models'
      : `/ search HF · ↑↓ pick · Enter start${isRunning(s.server) ? '/switch · x kill' : ''} · d download${controller.downloading ? ' · c cancel' : ''} · f rescan`,
    [T.serve]: 's start · x stop · r restart',
    [T.monitor]: `a ${showAll ? 'selected GPUs' : 'all GPUs'}`,
    [T.bench]: s.bench.running ? 'x cancel' : 'b run 1 / 16 / 64 at once',
    [T.chat]: 'Enter send · Esc stop · ↑↓/PgUp scroll · ^T thinking · ^L clear · Tab/←→ tabs',
    [T.access]: `y copy commands · k ${reveal ? 'hide' : 'reveal'} key · R rotate · c tunnel`,
  };

  return (
    <Box flexDirection="column" width={width} height={height} overflow="hidden">
      {/* Every section has a fixed height and flexShrink=0: if any of them could grow or shrink,
          a tall tab would push the frame past the terminal height and scroll the header away. */}
      {/* Header */}
      <Box paddingX={1} height={1} flexShrink={0} overflow="hidden">
        <Text bold color="magenta">{width >= 70 ? '◆ procept-tui  ' : '◆ '}</Text>
        {(width >= 122 ? TABS : SHORT_TABS).map((name, i) => (
          <Text key={name} wrap="truncate" {...(i === tab ? { backgroundColor: 'magenta', color: 'white', bold: true } : { dimColor: true })}>
            {` ${i + 1} ${name} `}
          </Text>
        ))}
        <Box flexGrow={1} />
        <Text wrap="truncate">
          {(s.server.phase === 'downloading' || s.server.phase === 'starting' || s.server.phase === 'loading') && (
            <Text color="yellow">
              <Spinner />{' '}
            </Text>
          )}
          <Text color={phaseColor(s.server.phase)}>● {s.server.phase}</Text>
        </Text>
      </Box>
      <Box height={1} flexShrink={0}>
        <Text dimColor wrap="truncate">{'─'.repeat(width)}</Text>
      </Box>

      {/* Body */}
      <Box flexDirection="column" flexShrink={0} paddingX={1} overflow="hidden" height={bodyHeight}>
        {/* flexShrink=0: let overflow clip the bottom instead of squashing rows */}
        <Box flexDirection="column" flexShrink={0}>
        {tab === T.hw && <HardwareTab s={s} width={innerW} />}
        {tab === T.models && searchOpen && <HubSearch s={s} width={innerW} height={bodyHeight} cursor={hubCursor} vramGiB={controller.projectedVramGiB()} />}
        {tab === T.models && !searchOpen && <ModelsTab s={s} width={innerW} cursor={modelCursor} blocker={(k) => controller.switchBlocker(k)} current={controller.currentModelKey()} vramGiB={controller.projectedVramGiB()} height={bodyHeight} />}
        {tab === T.serve && <ServeTab s={s} height={bodyHeight} width={innerW} />}
        {tab === T.monitor && <MonitorTab s={s} width={innerW} showAll={showAll} />}
        {tab === T.bench && <BenchTab s={s} width={innerW} />}
        {tab === T.chat && <ChatTab s={s} input={chatInput} scroll={chatScroll} width={innerW} height={bodyHeight} />}
        {tab === T.access && <AccessTab s={s} reveal={reveal} tunnelSupported={controller.tunnelSupported} width={innerW} />}
        </Box>
      </Box>

      {/* Footer */}
      <Box height={1} flexShrink={0}>
        <Text dimColor wrap="truncate">{'─'.repeat(width)}</Text>
      </Box>
      <Box paddingX={1} height={2} flexShrink={0} flexDirection="column" overflow="hidden">
        {quitting ? (
          <Text color="yellow">
            <Spinner /> Shutting down…
          </Text>
        ) : prompt === 'quit' ? (
          <>
            <Text color="yellow" bold wrap="truncate-end">
              {s.server.phase === 'downloading'
                ? 'Quit? The model download will stop (it resumes next time).'
                : `Quit? ${s.server.model ?? 'The model'} is still running on this machine and holding GPU memory.`}
            </Text>
            <Text wrap="truncate-end">
              <Text color="green" bold>[Enter/s] stop it & free VRAM (recommended)</Text>
              {s.server.phase !== 'downloading' && <Text>  ·  [k] keep it running — reattach next launch</Text>}
              <Text dimColor>  ·  [Esc] cancel</Text>
            </Text>
          </>
        ) : prompt === 'switch' ? (
          <>
            <Text color="yellow" bold wrap="truncate-end">
              {isRunning(s.server)
                ? `Stop ${s.server.model} (frees its VRAM, ends active requests) and start ${s.models[modelCursor]?.model.key}?`
                : `Start ${s.models[modelCursor]?.model.key}?`}
            </Text>
            <Text>
              <Text color="green" bold>[y/Enter] switch</Text>
              <Text dimColor>  ·  any other key cancels</Text>
            </Text>
          </>
        ) : prompt === 'stop' ? (
          <>
            <Text color="yellow" bold wrap="truncate-end">
              {`Kill ${s.server.model ?? 'the running model'}? Active requests end and its VRAM is freed.`}
            </Text>
            <Text>
              <Text color="red" bold>[y/Enter] kill it</Text>
              <Text dimColor>  ·  any other key cancels</Text>
            </Text>
          </>
        ) : prompt === 'rotate' ? (
          <Text color="yellow" bold wrap="truncate-end">
            Rotate the API key? Old key stops working after restart. [y] yes · any other key cancels
          </Text>
        ) : (
          <>
            <Text wrap="truncate-end">
              {tab !== T.chat && !(tab === T.models && searchOpen) && <Text dimColor>1-7/←→ tabs · </Text>}
              {hints[tab] && <Text>{hints[tab]} · </Text>}
              <Text dimColor>{tab === T.chat || (tab === T.models && searchOpen) ? '^C quit' : 'q quit'}</Text>
            </Text>
            <Text color="cyan" wrap="truncate-end">
              {s.notice ?? ''}
            </Text>
          </>
        )}
      </Box>
    </Box>
  );
}
