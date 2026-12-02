import type { ServerPhase } from '../types.js';

export const pad = (s: string, n: number) => (s.length >= n ? s.slice(0, n) : s + ' '.repeat(n - s.length));
export const padL = (s: string, n: number) => (s.length >= n ? s.slice(0, n) : ' '.repeat(n - s.length) + s);
export const gib = (mib: number) => (mib / 1024).toFixed(1);
export const fmt = (n: number | undefined, digits = 0, suffix = '') =>
  n === undefined || Number.isNaN(n) ? '—' : `${n.toFixed(digits)}${suffix}`;

export function bar(frac: number, width: number) {
  const w = Math.max(1, width);
  const f = Math.max(0, Math.min(1, frac || 0));
  const full = Math.round(f * w);
  return { filled: '█'.repeat(full), empty: '░'.repeat(w - full) };
}

export const levelColor = (frac: number) => (frac >= 0.9 ? 'red' : frac >= 0.7 ? 'yellow' : 'green');

export function maskKey(key: string) {
  if (key.length <= 10) return '•'.repeat(key.length);
  return key.slice(0, 6) + '•'.repeat(Math.min(24, key.length - 10)) + key.slice(-4);
}

export const phaseColor = (p: ServerPhase) =>
  ({ idle: 'gray', downloading: 'cyan', starting: 'yellow', loading: 'yellow', ready: 'green', error: 'red', stopped: 'gray' })[p] ?? 'white';
