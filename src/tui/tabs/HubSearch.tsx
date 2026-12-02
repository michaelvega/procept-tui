import { Box, Text } from 'ink';
import Spinner from 'ink-spinner';
import type { AppState } from '../controller.js';
import { pad, padL } from '../util.js';

const compact = (n: number) =>
  n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(n);

function params(p?: number) {
  if (!p) return '?';
  return p >= 1e9 ? `${(p / 1e9).toFixed(p < 1e10 ? 2 : 1)}B` : `${Math.round(p / 1e6)}M`;
}

/** Main dtype by parameter count (e.g. BF16, or U32 for packed int4). */
function mainDtype(by?: Record<string, number>) {
  if (!by) return '';
  return Object.entries(by).sort((a, b) => b[1] - a[1])[0]?.[0] ?? '';
}

export function HubSearch({
  s,
  width,
  height,
  cursor,
  vramGiB,
}: {
  s: AppState;
  width: number;
  height: number;
  cursor: number;
  /** VRAM a model could use if started now. */
  vramGiB?: number;
}) {
  const h = s.hub;
  const added = new Set(s.models.map((m) => m.model.hfRepo.toLowerCase()));
  const listRows = Math.max(1, height - 6);
  const first = Math.max(0, Math.min(cursor - Math.floor(listRows / 2), h.results.length - listRows));
  const shown = h.results.slice(first, first + listRows);
  const idW = Math.max(20, width - 36);
  const sel = h.results[cursor];

  return (
    <Box flexDirection="column">
      <Text wrap="truncate-end">
        <Text bold color="magenta">Search Hugging Face </Text>
        <Text color="cyan" bold>❯ </Text>
        {h.query}
        <Text color="cyan">█</Text>
        {h.searching && (
          <Text color="yellow">
            {'  '}
            <Spinner /> searching…
          </Text>
        )}
        {h.adding && (
          <Text color="yellow">
            {'  '}
            <Spinner /> adding {h.adding}…
          </Text>
        )}
      </Text>
      <Text dimColor wrap="truncate-end">
        Repos with safetensors weights, most downloaded first. ✔ = your vLLM can serve it · VRAM is an estimate
        {vramGiB !== undefined ? ` (you have ~${vramGiB.toFixed(0)} GiB)` : ''}
      </Text>
      <Text> </Text>
      {h.error ? (
        <Text color="red" wrap="wrap">{h.error}</Text>
      ) : !h.searched ? (
        <Text dimColor>{h.query.trim().length < 2 ? 'Type a model name or org/repo id…' : ' '}</Text>
      ) : !h.results.length ? (
        <Text dimColor>No models with safetensors weights match "{h.searched}".</Text>
      ) : (
        shown.map((r, j) => {
          const i = first + j;
          const focused = i === cursor;
          const fits = r.estVramGiB !== undefined && vramGiB !== undefined ? r.estVramGiB <= vramGiB : undefined;
          const isAdded = added.has(r.id.toLowerCase());
          return (
            <Text key={r.id} wrap="truncate-end" inverse={focused}>
              <Text color="cyan">{focused ? '▶' : ' '}</Text>
              {r.invalid ? <Text color="red"> ✘ </Text> : isAdded ? <Text color="magenta"> ● </Text> : <Text color="green"> ✔ </Text>}
              <Text dimColor={!!r.invalid}>{pad(r.id, idW)}</Text>
              <Text dimColor>{padL(params(r.totalParams), 7)} {pad(mainDtype(r.paramsByDtype), 5)}</Text>
              <Text color={r.invalid ? 'gray' : fits === false ? 'yellow' : fits ? 'green' : undefined}>
                {padL(r.estVramGiB !== undefined ? `~${r.estVramGiB} GiB` : '', 9)}
              </Text>
              <Text dimColor>{padL('↓' + compact(r.downloads), 8)}</Text>
            </Text>
          );
        })
      )}
      {sel && (
        <Box marginTop={1} flexDirection="column">
          <Text dimColor wrap="truncate-end">
            {sel.pipeline ?? 'no pipeline tag'} · {sel.architectures.join(', ') || 'no architecture'}
            {sel.gated ? ' · gated' : ''} · ♥{compact(sel.likes)}
          </Text>
          {sel.invalid ? (
            <Text color="red" wrap="truncate-end">Can't serve: {sel.invalid}</Text>
          ) : added.has(sel.id.toLowerCase()) ? (
            <Text color="magenta" wrap="truncate-end">Already in your models list (Esc to go back to it)</Text>
          ) : (
            <Text color="green" wrap="truncate-end">
              Enter → add {sel.id} and download it
              {vramGiB !== undefined && sel.estVramGiB !== undefined && sel.estVramGiB > vramGiB
                ? ` (needs ~${sel.estVramGiB} GiB: more than is available now)`
                : ''}
            </Text>
          )}
        </Box>
      )}
    </Box>
  );
}
