import { Box, Text } from 'ink';
import Spinner from 'ink-spinner';
import type { LlmfitResult, ModelKey } from '../../types.js';
import type { AppState } from '../controller.js';
import { fmt, gib, pad, padL } from '../util.js';

const MODEL_LABEL: Record<string, string> = {
  'inkling-2-mini': 'Inkling-2-Mini',
  'qwen3.8-27b-4bit': 'Qwen3.8-27B (4-bit)',
};

function FitCard({ model, r, chosen, width }: { model: ModelKey; r?: LlmfitResult; chosen: boolean; width: number }) {
  return (
    <Box flexDirection="column" borderStyle="round" borderColor={chosen ? 'green' : 'gray'} paddingX={1} width={width}>
      <Text bold color={chosen ? 'green' : undefined} wrap="truncate-end">
        {chosen ? '★ ' : ''}
        {MODEL_LABEL[model]}
      </Text>
      {!r ? (
        <Text dimColor>no llmfit result</Text>
      ) : r.error ? (
        <Text color="red" wrap="truncate-end">error: {r.error}</Text>
      ) : (
        <>
          <Text>
            fits      <Text color={r.fits ? 'green' : 'red'} bold>{r.fits ? 'yes' : 'no'}</Text>
          </Text>
          <Text>score     {fmt(r.score, r.score !== undefined && r.score > 1 ? 1 : 2)}</Text>
          <Text>est VRAM  {fmt(r.estVramGiB, 1, ' GiB')}</Text>
          <Text>tok/s     {fmt(r.estTokensPerSec, 0)}</Text>
          <Text wrap="truncate-end">run mode  {r.runMode ?? '—'}</Text>
        </>
      )}
    </Box>
  );
}

export function HardwareTab({ s, width }: { s: AppState; width: number }) {
  const { hw, selection, selectionError } = s;
  if (s.hwError) {
    return (
      <Box borderStyle="round" borderColor="red" paddingX={1} flexDirection="column">
        <Text color="red" bold>Hardware inspection failed</Text>
        <Text color="red">{s.hwError}</Text>
      </Box>
    );
  }
  if (!hw) {
    return (
      <Text>
        <Text color="cyan"><Spinner /></Text> Inspecting hardware…
      </Text>
    );
  }
  const gpus = s.liveGpus.length ? s.liveGpus : hw.gpus;
  const nameW = Math.max(12, Math.min(32, width - 52));
  const cardW = Math.max(24, Math.min(40, Math.floor((width - 4) / 2)));
  return (
    <Box flexDirection="column">
      <Text>
        <Text bold>Host </Text>
        {hw.hostname}
        <Text dimColor>  │  </Text>
        <Text bold>CPU </Text>
        {hw.cpuCores} cores
        <Text dimColor>  │  </Text>
        <Text bold>RAM </Text>
        {hw.ramTotalGiB.toFixed(1)} GiB
      </Text>
      <Box flexDirection="column" marginTop={1}>
        <Text bold underline>
          {'  ' + pad('#', 3) + pad('GPU', nameW) + padL('Total', 9) + padL('Used', 9) + padL('Free', 9) + padL('Util', 6) + padL('Temp', 6)}
        </Text>
        {gpus.length === 0 && <Text color="yellow">  No NVIDIA GPUs detected</Text>}
        {gpus.map((g) => {
          const sel = hw.selectedGpuIndices.includes(g.index);
          return (
            <Text key={g.index} color={sel ? 'cyan' : undefined} bold={sel} dimColor={!sel}>
              {(sel ? '▶ ' : '  ') +
                pad(String(g.index), 3) +
                pad(g.name, nameW) +
                padL(gib(g.memoryTotalMiB) + 'G', 9) +
                padL(gib(g.memoryUsedMiB) + 'G', 9) +
                padL(gib(g.memoryFreeMiB) + 'G', 9) +
                padL(g.utilizationPct + '%', 6) +
                padL(g.temperatureC !== undefined ? Math.round(g.temperatureC) + 'C' : '—', 6)}
            </Text>
          );
        })}
      </Box>
      <Text>
        <Text bold>Usable VRAM </Text>
        <Text color={hw.usableVramGiB >= 24 ? 'green' : 'red'} bold>
          {hw.usableVramGiB.toFixed(1)} GiB
        </Text>
        <Text dimColor> free on selected GPUs [{hw.selectedGpuIndices.join(', ')}] · minimum 24 GiB</Text>
      </Text>

      {selectionError ? (
        <Box borderStyle="double" borderColor="red" paddingX={1} marginTop={1} flexDirection="column">
          <Text color="red" bold>
            {selectionError.insufficientVram ? '✖ NOT ENOUGH VRAM' : '✖ Model selection failed'}
          </Text>
          <Text color="red">{selectionError.message}</Text>
          {selectionError.insufficientVram && (
            <Text color="red" dimColor>
              Free GPU memory (stop other jobs) or pick more GPUs with --gpus, e.g. --gpus 0,1
            </Text>
          )}
          {s.attached && <Text color="yellow">A vLLM server is already running and holds VRAM — this is expected.</Text>}
        </Box>
      ) : !selection ? (
        <Text>
          <Text color="cyan"><Spinner /></Text> Running llmfit on candidates…
        </Text>
      ) : (
        <Box flexDirection="column" marginTop={1}>
          <Text bold>llmfit</Text>
          <Box>
            {(['inkling-2-mini', 'qwen3.8-27b-4bit'] as ModelKey[]).map((m) => (
              <FitCard
                key={m}
                model={m}
                r={selection.llmfit.find((r) => r.model === m)}
                chosen={selection.chosen.key === m}
                width={cardW}
              />
            ))}
          </Box>
          <Text>
            <Text bold>Chosen </Text>
            <Text color="green" bold>{selection.chosen.displayName}</Text>
            <Text dimColor>  {selection.chosen.hfRepo} · {selection.chosen.quantization}</Text>
          </Text>
          <Text wrap="wrap">
            <Text bold>Reason </Text>
            {selection.reason}
          </Text>
        </Box>
      )}
      {s.stage === 'awaiting-confirm' && (
        <Box marginTop={1}>
          <Text color="black" backgroundColor="yellow" bold>
            {' Press Enter to start vLLM with this model '}
          </Text>
        </Box>
      )}
    </Box>
  );
}
