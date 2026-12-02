import { Box, Text } from 'ink';
import type { AppState } from '../controller.js';
import { bar, fmt, gib, levelColor, pad, padL } from '../util.js';

function Bar({ label, frac, text, width }: { label: string; frac: number; text: string; width: number }) {
  const b = bar(frac, width);
  return (
    <Text>
      {pad(label, 6)}
      <Text color={levelColor(frac)}>{b.filled}</Text>
      <Text dimColor>{b.empty}</Text> {text}
    </Text>
  );
}

export function MonitorTab({ s, width, showAll }: { s: AppState; width: number; showAll: boolean }) {
  const sel = s.hw?.selectedGpuIndices ?? [];
  const gpus = s.liveGpus.filter((g) => showAll || sel.length === 0 || sel.includes(g.index));
  const barW = Math.max(10, Math.min(60, width - 30));
  const m = s.server.metrics;
  return (
    <Box flexDirection="column">
      <Text dimColor>
        {showAll ? 'All GPUs' : `Selected GPUs [${sel.join(', ')}]`} · refreshed every 1.5s
        {s.gpuPollError ? '' : ''}
      </Text>
      {s.gpuPollError && <Text color="red">GPU poll failed: {s.gpuPollError}</Text>}
      {gpus.map((g) => {
        const memFrac = g.memoryTotalMiB ? g.memoryUsedMiB / g.memoryTotalMiB : 0;
        return (
          <Box key={g.index} flexDirection="column" marginTop={1}>
            <Text bold color={sel.includes(g.index) ? 'cyan' : undefined}>
              GPU {g.index} · {g.name}
              <Text dimColor>
                {g.temperatureC !== undefined ? `  ${Math.round(g.temperatureC)}°C` : ''}
                {g.powerW !== undefined ? `  ${Math.round(g.powerW)} W` : ''}
              </Text>
            </Text>
            <Bar label="util" frac={g.utilizationPct / 100} text={padL(`${g.utilizationPct}%`, 4)} width={barW} />
            <Bar label="mem" frac={memFrac} text={`${gib(g.memoryUsedMiB)}/${gib(g.memoryTotalMiB)} GiB`} width={barW} />
          </Box>
        );
      })}
      <Box flexDirection="column" borderStyle="round" borderColor="gray" paddingX={1} marginTop={1}>
        <Text bold>
          vLLM metrics{' '}
          <Text dimColor>({s.server.phase === 'ready' ? 'live' : `server ${s.server.phase}`})</Text>
        </Text>
        {m ? (
          <>
            <Text>
              requests  running <Text bold>{fmt(m.runningRequests)}</Text>   waiting <Text bold>{fmt(m.waitingRequests)}</Text>
            </Text>
            <Bar
              label="KV$"
              frac={(m.gpuCacheUsagePct ?? 0) / 100}
              text={fmt(m.gpuCacheUsagePct, 1, '%')}
              width={Math.max(10, barW - 4)}
            />
            <Text>
              tokens/s  prompt <Text bold>{fmt(m.promptTokensPerSec, 1)}</Text>   generation{' '}
              <Text bold>{fmt(m.genTokensPerSec, 1)}</Text>
            </Text>
          </>
        ) : (
          <Text dimColor>No metrics yet</Text>
        )}
      </Box>
    </Box>
  );
}
