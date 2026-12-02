// Concurrency benchmark against the local vLLM server, plus KV-cache capacity from its log.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { paths } from './paths.js';

export interface BenchRow {
  concurrency: number;
  ok: number;
  failed: number;
  totalTokens: number;
  wallSecs: number;
  /** Aggregate generation throughput (all requests). */
  totalTps: number;
  /** Mean per-request generation speed = what one user sees. */
  perRequestTps: number;
  /** Mean time for one full reply. */
  meanLatencySecs: number;
  /** Mean context actually used per request (prompt + completion tokens). */
  contextUsed?: number;
}

export interface BenchResult {
  model: string;
  at: string; // ISO time
  outputTokens: number;
  prompt: string;
  rows: BenchRow[];
}

export interface KvCapacity {
  kvTokens?: number;
  maxModelLen?: number;
  maxConcurrencyAtFullContext?: number;
}

export interface BenchArgs {
  port: number;
  apiKey: string;
  model: string;
  levels?: number[];
  outputTokens?: number;
  signal?: AbortSignal;
}

const PROMPT = 'Write a long story about a lighthouse keeper.';
const benchFile = () => join(paths.stateDir, 'bench.json');

async function one(a: BenchArgs, maxTokens: number): Promise<{ tokens: number; prompt: number; secs: number }> {
  const t0 = performance.now();
  const r = await fetch(`http://127.0.0.1:${a.port}/v1/chat/completions`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${a.apiKey}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: a.model,
      messages: [{ role: 'user', content: PROMPT }],
      max_tokens: maxTokens,
      ignore_eos: true, // fixed-length replies so runs are comparable
      chat_template_kwargs: { enable_thinking: false },
    }),
    signal: a.signal,
  });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const d = (await r.json()) as { usage?: { completion_tokens?: number; prompt_tokens?: number } };
  return { tokens: d.usage?.completion_tokens ?? 0, prompt: d.usage?.prompt_tokens ?? 0, secs: (performance.now() - t0) / 1000 };
}

/** Run each concurrency level in turn; onRow fires as each level finishes. */
export async function runBench(a: BenchArgs, onRow?: (row: BenchRow, level: number) => void, onLevelStart?: (level: number) => void): Promise<BenchResult> {
  const levels = a.levels ?? [1, 16, 64];
  const outputTokens = a.outputTokens ?? 256;
  const rows: BenchRow[] = [];
  for (const c of levels) {
    if (a.signal?.aborted) throw new Error('cancelled');
    onLevelStart?.(c);
    const t0 = performance.now();
    const res = await Promise.allSettled(Array.from({ length: c }, () => one(a, outputTokens)));
    const wallSecs = (performance.now() - t0) / 1000;
    if (a.signal?.aborted) throw new Error('cancelled');
    const ok = res.filter((r): r is PromiseFulfilledResult<{ tokens: number; prompt: number; secs: number }> => r.status === 'fulfilled').map((r) => r.value);
    const totalTokens = ok.reduce((s, r) => s + r.tokens, 0);
    const row: BenchRow = {
      concurrency: c,
      ok: ok.length,
      failed: c - ok.length,
      totalTokens,
      wallSecs,
      totalTps: totalTokens / wallSecs,
      perRequestTps: ok.length ? ok.reduce((s, r) => s + r.tokens / r.secs, 0) / ok.length : 0,
      meanLatencySecs: ok.length ? ok.reduce((s, r) => s + r.secs, 0) / ok.length : 0,
      contextUsed: ok.length ? Math.round(ok.reduce((s, r) => s + r.prompt + r.tokens, 0) / ok.length) : undefined,
    };
    rows.push(row);
    onRow?.(row, c);
  }
  const result: BenchResult = { model: a.model, at: new Date().toISOString(), outputTokens, prompt: PROMPT, rows };
  try {
    writeFileSync(benchFile(), JSON.stringify(result, null, 2) + '\n');
  } catch {
    /* best effort */
  }
  return result;
}

export function loadLastBench(): BenchResult | undefined {
  try {
    return existsSync(benchFile()) ? (JSON.parse(readFileSync(benchFile(), 'utf8')) as BenchResult) : undefined;
  } catch {
    return undefined;
  }
}

/** KV-cache capacity as reported by vLLM at startup (from .procept/vllm.log). */
export function kvCapacity(): KvCapacity {
  let log = '';
  try {
    log = readFileSync(paths.vllmLog, 'utf8');
  } catch {
    return {};
  }
  const kv = /GPU KV cache size: ([\d,]+) tokens/.exec(log);
  const mc = /Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x/.exec(log);
  const num = (s?: string) => (s ? Number(s.replace(/,/g, '')) : undefined);
  return { kvTokens: num(kv?.[1]), maxModelLen: num(mc?.[1]), maxConcurrencyAtFullContext: mc ? Number(mc[2]) : undefined };
}
