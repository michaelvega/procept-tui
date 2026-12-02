import { Box, Text } from 'ink';
import Spinner from 'ink-spinner';
import type { AppState, ChatTurn } from '../controller.js';

interface Line {
  text: string;
  color?: string;
  dim?: boolean;
  bold?: boolean;
}

/** Hard-wrap text to `width` columns, preserving explicit newlines. */
function wrap(text: string, width: number): string[] {
  const out: string[] = [];
  for (const para of text.split('\n')) {
    if (!para) {
      out.push('');
      continue;
    }
    let line = '';
    for (const word of para.split(/(\s+)/)) {
      if (line.length + word.length <= width) {
        line += word;
        continue;
      }
      if (line.trim()) out.push(line.trimEnd());
      line = word.trimStart();
      while (line.length > width) {
        out.push(line.slice(0, width));
        line = line.slice(width);
      }
    }
    out.push(line.trimEnd());
  }
  return out;
}

const MAX_REASONING_LINES = 6;

function turnLines(t: ChatTurn, width: number, last: boolean, streaming: boolean): Line[] {
  const lines: Line[] = [];
  if (t.role === 'user') {
    wrap(t.content, width - 2).forEach((l, i) => lines.push({ text: (i ? '  ' : '› ') + l, color: 'cyan', bold: i === 0 }));
    return lines;
  }
  if (t.reasoning) {
    const r = wrap(t.reasoning.trim(), width - 4);
    const shown = r.slice(-MAX_REASONING_LINES);
    lines.push({ text: `  ┊ thinking${r.length > shown.length ? ` (last ${shown.length} of ${r.length} lines)` : ''}`, dim: true });
    shown.forEach((l) => lines.push({ text: '  ┊ ' + l, dim: true }));
  }
  if (t.content) wrap(t.content.replace(/^\n+/, ''), width - 2).forEach((l) => lines.push({ text: '  ' + l }));
  else if (last && streaming && !t.reasoning) lines.push({ text: '  …', dim: true });
  if (t.error) lines.push({ text: `  [${t.error}]`, color: t.error === 'stopped' ? 'yellow' : 'red' });
  if (t.stats) {
    const tps = t.stats.tokens && t.stats.secs ? ` · ${(t.stats.tokens / t.stats.secs).toFixed(1)} tok/s` : '';
    lines.push({ text: `  ${t.stats.tokens ?? '?'} tokens in ${t.stats.secs.toFixed(1)}s${tps}`, dim: true });
  }
  return lines;
}

export function ChatTab({
  s,
  input,
  scroll,
  width,
  height,
}: {
  s: AppState;
  input: string;
  scroll: number;
  width: number;
  height: number;
}) {
  const c = s.chat;
  const ready = s.server.phase === 'ready';
  const model = s.server.model ?? s.selection?.chosen.key ?? '—';
  const all: Line[] = [];
  c.turns.forEach((t, i) => {
    if (i) all.push({ text: '' });
    all.push(...turnLines(t, width, i === c.turns.length - 1, c.streaming));
  });

  const inputLines = wrap(input, width - 3);
  const viewH = Math.max(3, height - 2 - inputLines.length - 1);
  const maxScroll = Math.max(0, all.length - viewH);
  const off = Math.min(scroll, maxScroll);
  const view = all.slice(Math.max(0, all.length - viewH - off), all.length - off);

  return (
    <Box flexDirection="column">
      <Text>
        <Text bold>Chat </Text>
        <Text dimColor>with </Text>
        {model}
        <Text dimColor>  · thinking </Text>
        <Text color={c.thinking ? 'green' : 'gray'}>{c.thinking ? 'on' : 'off'}</Text>
        {c.streaming && (
          <Text color="yellow">
            {'  '}
            <Spinner /> generating (Esc stops)
          </Text>
        )}
        {off > 0 && <Text color="yellow">{`  ↑ scrolled ${off} lines (PgDn)`}</Text>}
      </Text>
      <Box flexDirection="column" height={viewH}>
        {!ready && c.turns.length === 0 ? (
          <Text color="yellow">The model is not running yet. Start it on the Serve tab (3), then chat here.</Text>
        ) : view.length === 0 ? (
          <Text dimColor>Type a message and press Enter. Everything stays on this machine (127.0.0.1).</Text>
        ) : (
          view.map((l, i) => (
            <Text key={i} color={l.color} dimColor={l.dim} bold={l.bold} wrap="truncate-end">
              {l.text || ' '}
            </Text>
          ))
        )}
      </Box>
      <Text dimColor>{'─'.repeat(width)}</Text>
      {inputLines.map((l, i) => (
        <Text key={i}>
          <Text color="magenta" bold>
            {i === 0 ? '❯ ' : '  '}
          </Text>
          {l}
          {i === inputLines.length - 1 && <Text color="magenta">█</Text>}
        </Text>
      ))}
    </Box>
  );
}
