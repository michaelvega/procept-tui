import { Box, Text } from 'ink';
import Spinner from 'ink-spinner';
import type { AppState, ModelState } from '../controller.js';
import type { ModelKey } from '../../types.js';

const gb = (b?: number) => (b === undefined ? '?' : (b / 1e9).toFixed(1));

export function ModelsTab({
  s,
  width,
  cursor,
  blocker,
  current,
  vramGiB,
  height,
}: {
  s: AppState;
  width: number;
  cursor: number;
  blocker: (k: ModelKey) => string | undefined;
  current?: ModelKey;
  /** VRAM a model could use if started now (counting what the running one would free). */
  vramGiB?: number;
  height: number;
}) {
  if (!s.models.length) return <Text dimColor>Model store unavailable.</Text>;
  const running = s.server.phase !== 'idle' && s.server.phase !== 'stopped' && s.server.phase !== 'error';
  return (
    <Box flexDirection="column">
      <Text>
        <Text bold>Models dir </Text>
        {s.modelsDir ?? '—'}
      </Text>
      <Text dimColor wrap="truncate-end">Weights are searched for in this dir and the usual Hugging Face caches; missing ones download here.</Text>
      <Text wrap="truncate-end">
        <Text bold>VRAM for a model </Text>
        {vramGiB === undefined ? '—' : `~${vramGiB.toFixed(1)} GiB`}
        <Text dimColor>
          {running ? `  (free now + what stopping ${s.server.model} releases)` : '  (free on the serving GPUs)'}
        </Text>
      </Text>
      {/* ~7 rows per model card; keep the highlighted one on screen */}
      {(() => {
        const fit = Math.max(1, Math.floor((height - 5) / 7));
        const first = Math.max(0, Math.min(cursor - fit + 1, s.models.length - fit));
        return first > 0 ? <Text dimColor>{`  ↑ ${first} more`}</Text> : null;
      })()}
      {windowed(s.models, cursor, Math.max(1, Math.floor((height - 5) / 7))).map(([m, i]) => (
        <ModelRow
          key={m.model.key}
          m={m}
          current={m.model.key === current}
          running={running && m.model.key === s.server.model}
          focused={i === cursor}
          anyRunning={running}
          blocker={blocker(m.model.key)}
          width={width}
          modelsDir={s.modelsDir}
        />
      ))}
      {(() => {
        const fit = Math.max(1, Math.floor((height - 5) / 7));
        const first = Math.max(0, Math.min(cursor - fit + 1, s.models.length - fit));
        const rest = s.models.length - first - fit;
        return rest > 0 ? <Text dimColor>{`  ↓ ${rest} more`}</Text> : null;
      })()}
    </Box>
  );
}

function windowed<T>(items: T[], cursor: number, fit: number): [T, number][] {
  const first = Math.max(0, Math.min(cursor - fit + 1, items.length - fit));
  return items.slice(first, first + fit).map((m, j) => [m, first + j]);
}

function ModelRow({
  m,
  current,
  running,
  focused,
  blocker,
  anyRunning,
  width,
  modelsDir,
}: {
  anyRunning: boolean;
  m: ModelState;
  current: boolean;
  running: boolean;
  focused: boolean;
  blocker?: string;
  width: number;
  modelsDir?: string;
}) {
  const barW = Math.max(10, Math.min(50, width - 40));
  const frac = m.bytesTotal ? Math.min(1, (m.bytesDone ?? 0) / m.bytesTotal) : 0;
  const filled = Math.round(frac * barW);
  const badge = {
    present: <Text color="green">✔ present</Text>,
    missing: <Text color="yellow">✘ missing</Text>,
    queued: <Text color="cyan">… queued</Text>,
    downloading: (
      <Text color="cyan">
        <Spinner /> downloading
      </Text>
    ),
    error: <Text color="red">✘ error</Text>,
  }[m.status];
  return (
    <Box flexDirection="column" borderStyle={focused ? 'bold' : 'round'} borderColor={focused ? 'cyan' : current ? 'magenta' : 'gray'} paddingX={1} marginTop={1}>
      <Text wrap="truncate-end">
        <Text color="cyan">{focused ? '▶ ' : '  '}</Text>
        <Text bold>{m.model.displayName}</Text>
        {current && <Text color="magenta">{running ? '  ← running' : '  ← selected'}</Text>}
        {m.model.custom && <Text color="blue">  hub</Text>}
        <Text dimColor>{m.model.custom ? `  ~${m.model.minVramGiB} GiB est.` : `  ${m.model.minVramGiB} GiB tier`}</Text>
        {'  '}
        {badge}
      </Text>
      <Text dimColor wrap="truncate-end">
        {m.model.hfRepo}@{m.model.revision?.slice(0, 7) ?? 'main'} · {m.model.quantization}
      </Text>
      {m.status === 'present' && (
        <Text dimColor wrap="truncate-end">
          in {m.location}
          {m.location && modelsDir && m.location !== modelsDir ? '  (found in an existing HF cache)' : ''}
        </Text>
      )}
      {(m.status === 'downloading' || m.status === 'queued' || (m.status === 'missing' && m.bytesDone)) && (
        <Text>
          <Text color="cyan">{'█'.repeat(filled)}</Text>
          <Text dimColor>{'░'.repeat(barW - filled)}</Text>{' '}
          {gb(m.bytesDone ?? 0)} / {gb(m.bytesTotal)} GB{m.bytesTotal ? ` (${Math.round(frac * 100)}%)` : ''}
        </Text>
      )}
      {focused &&
        (running ? (
          <Text color="yellow" wrap="truncate-end">x → kill it and free its VRAM</Text>
        ) : m.status === 'missing' || m.status === 'error' ? (
          <Text color="yellow" wrap="truncate-end">
            d → download it{m.model.custom ? ' · - remove from list' : ''}
          </Text>
        ) : blocker ? (
          <Text dimColor wrap="truncate-end">Enter start: unavailable — {blocker}{m.model.custom ? ' · - remove from list' : ''}</Text>
        ) : (
          <Text color="green" wrap="truncate-end">
            Enter → {anyRunning ? 'stop the running model, free its VRAM and ' : ''}start this model
            {m.model.custom ? <Text dimColor> · - remove from list</Text> : null}
          </Text>
        ))}
      {m.status === 'error' && (
        <Text color="red" wrap="truncate-end">
          {m.error}
        </Text>
      )}
    </Box>
  );
}
