import { Box, Text } from 'ink';
import Spinner from 'ink-spinner';
import type { AppState } from '../controller.js';

const pad = (s: string, n: number) => s.padStart(n);
const READING_TPS = 8; // typical human reading speed in tokens/s, for context
const fmtTok = (n?: number) =>
  n === undefined
    ? '—'
    : n >= 1024 && n % 1024 === 0
      ? `${n / 1024}k` // model limits are powers of two: 65536 → 64k
      : n >= 10_000
        ? `${Math.round(n / 1000)}k`
        : n >= 1000
          ? `${(n / 1000).toFixed(1)}k`
          : String(n);

export function BenchTab({ s, width }: { s: AppState; width: number }) {
  const b = s.bench;
  const ready = s.server.phase === 'ready';
  const res = b.result;
  const kv = b.kv;
  const barW = Math.max(8, Math.min(30, width - 92));
  /** Largest context every one of `c` simultaneous requests could have: KV cache split c ways, capped at the model limit. */
  const maxCtxEach = (c: number) =>
    kv?.kvTokens ? Math.min(kv.maxModelLen ?? Infinity, Math.floor(kv.kvTokens / c)) : undefined;
  const maxTps = Math.max(1, ...(res?.rows.map((r) => r.totalTps) ?? [1]));

  return (
    <Box flexDirection="column">
      <Text>
        <Text bold>Concurrency benchmark </Text>
        {b.running ? (
          <Text color="yellow">
            <Spinner /> running {b.level ? `${b.level} at once` : ''}… (x cancels)
          </Text>
        ) : ready ? (
          <Text dimColor>press b to run (takes ~1 min)</Text>
        ) : (
          <Text color="yellow">start the model on the Serve tab (3) to run it</Text>
        )}
      </Text>
      {res && (
        <Text dimColor wrap="truncate-end">
          {res.model} · {res.outputTokens}-token replies, short prompt, thinking off · {new Date(res.at).toLocaleString()}
        </Text>
      )}
      {b.error && <Text color="red">{b.error}</Text>}

      <Box flexDirection="column" marginTop={1}>
        <Text bold>
          {pad('at once', 8)}  {pad('total tok/s', 12)}  {pad('per request', 12)}  {pad('reply time', 11)}  {pad('ok', 7)}  {pad('ctx used', 9)}  {pad('max ctx each', 12)}  throughput
        </Text>
        {(res?.rows ?? []).map((r) => {
          const filled = Math.round((r.totalTps / maxTps) * barW);
          const userColor = r.perRequestTps >= READING_TPS * 2 ? 'green' : r.perRequestTps >= READING_TPS ? 'yellow' : 'red';
          return (
            <Text key={r.concurrency}>
              {pad(String(r.concurrency), 8)}  {pad(r.totalTps.toFixed(0), 12)}{'  '}
              <Text color={userColor}>{pad(r.perRequestTps.toFixed(1), 12)}</Text>  {pad(r.meanLatencySecs.toFixed(1) + 's', 11)}{'  '}
              <Text color={r.failed ? 'red' : undefined}>{pad(`${r.ok}/${r.concurrency}`, 7)}</Text>{'  '}
              {pad(fmtTok(r.contextUsed), 9)}{'  '}
              <Text color="magenta">{pad(fmtTok(maxCtxEach(r.concurrency)), 12)}</Text>{'  '}
              <Text color="cyan">{'█'.repeat(filled)}</Text>
              <Text dimColor>{'░'.repeat(barW - filled)}</Text>
            </Text>
          );
        })}
        {!res && !b.running && <Text dimColor>{'   '}no results yet</Text>}
      </Box>

      <Box flexDirection="column" marginTop={1}>
        <Text dimColor wrap="wrap">
          total tok/s = all requests combined (server throughput) · per request = how fast each person's reply streams
          (green ≥ 2× reading speed, yellow ≥ reading speed ≈ {READING_TPS} tok/s, red slower) · reply time = one{' '}
          {res?.outputTokens ?? 256}-token answer · ctx used = prompt + reply tokens per request in this test · max ctx
          each = the longest conversation every request could have at that concurrency (KV cache ÷ requests, capped at
          the model's {kv?.maxModelLen ? fmtTok(kv.maxModelLen) : ''} limit)
        </Text>
      </Box>

      <Box flexDirection="column" marginTop={1} borderStyle="round" borderColor="gray" paddingX={1}>
        <Text bold>Capacity (conversation memory / KV cache)</Text>
        {kv?.kvTokens ? (
          <>
            <Text>
              {kv.kvTokens.toLocaleString()} tokens shared by all active conversations
              {kv.maxModelLen && kv.maxConcurrencyAtFullContext !== undefined && (
                <Text dimColor>
                  {' '}
                  · ≈{kv.maxConcurrencyAtFullContext.toFixed(1)} full {Math.round(kv.maxModelLen / 1024)}k-token chats at once
                </Text>
              )}
            </Text>
            <Text dimColor>
              e.g. ≈{Math.floor(kv.kvTokens / 2000)} chats of 2k tokens, ≈{Math.floor(kv.kvTokens / 8000)} of 8k, ≈
              {Math.floor(kv.kvTokens / 32000)} of 32k. Beyond that, requests queue (Monitor → waiting) rather than fail.
            </Text>
          </>
        ) : (
          <Text dimColor>shown once the server has started (read from its log)</Text>
        )}
      </Box>
    </Box>
  );
}
