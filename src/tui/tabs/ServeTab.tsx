import { Box, Text } from 'ink';
import Spinner from 'ink-spinner';
import type { AppState } from '../controller.js';
import { phaseColor } from '../util.js';

export function ServeTab({ s, height, width }: { s: AppState; height: number; width: number }) {
  const st = s.server;
  const busy = st.phase === 'downloading' || st.phase === 'starting' || st.phase === 'loading';
  const logLines = Math.max(3, height - (st.error ? 8 : 7));
  const tail = st.logTail.slice(-logLines);
  return (
    <Box flexDirection="column">
      <Text>
        <Text bold>Phase   </Text>
        {busy && (
          <Text color="yellow">
            <Spinner />{' '}
          </Text>
        )}
        <Text color={phaseColor(st.phase)} bold>
          {st.phase.toUpperCase()}
        </Text>
        {s.attached && <Text dimColor>  (attached)</Text>}
        {s.stage === 'awaiting-confirm' && <Text color="yellow">  — press Enter or s to start</Text>}
      </Text>
      {st.phase === 'downloading' && st.download && <DownloadBar d={st.download} width={width} />}
      {st.error && (
        <Text color="red" wrap="wrap">
          <Text bold>Error   </Text>
          {st.error}
        </Text>
      )}
      <Text>
        <Text bold>Backend </Text>
        {st.backend ?? '—'}
        <Text bold>{'    '}Model </Text>
        {st.model ?? s.selection?.chosen.key ?? '—'}
      </Text>
      <Text>
        <Text bold>Listen  </Text>
        {st.host}:{st.port}
        <Text bold>{'    '}PID </Text>
        {st.pid ?? '—'}
        {st.containerId && (
          <>
            <Text bold>{'    '}Container </Text>
            {st.containerId.slice(0, 12)}
          </>
        )}
      </Text>
      <Box
        flexDirection="column"
        borderStyle="round"
        borderColor="gray"
        paddingX={1}
        marginTop={1}
        height={logLines + 2}
        width={width}
      >
        {tail.length === 0 ? (
          <Text dimColor>(no log output yet)</Text>
        ) : (
          tail.map((l, i) => (
            <Text key={i} wrap="truncate-end" color={/error|traceback/i.test(l) ? 'red' : /warn/i.test(l) ? 'yellow' : undefined}>
              {l}
            </Text>
          ))
        )}
      </Box>
    </Box>
  );
}

function DownloadBar({ d, width }: { d: NonNullable<AppState['server']['download']>; width: number }) {
  const gb = (b: number) => (b / 1e9).toFixed(1);
  const frac = d.bytesTotal ? Math.min(1, d.bytesDone / d.bytesTotal) : 0;
  const barW = Math.max(10, Math.min(40, width - 50));
  const filled = Math.round(frac * barW);
  return (
    <Text>
      <Text bold>Weights </Text>
      <Text color="cyan">{'█'.repeat(filled)}</Text>
      <Text dimColor>{'░'.repeat(barW - filled)}</Text>{' '}
      {gb(d.bytesDone)}{d.bytesTotal ? ` / ${gb(d.bytesTotal)} GB (${Math.round(frac * 100)}%)` : ' GB'}
      <Text dimColor>  {d.repo} — x cancels</Text>
    </Text>
  );
}
