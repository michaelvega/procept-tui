import { Box, Text } from 'ink';
import Spinner from 'ink-spinner';
import type { AppState } from '../controller.js';
import { maskKey } from '../util.js';

/**
 * The commands to run on a remote machine (laptop), as one copy-pasteable block.
 * With `key` masked, it is safe to show on screen; `y` copies the real one.
 */
export function remoteCommands(s: AppState, key: string): string | undefined {
  const a = s.access;
  if (!a) return undefined;
  const model = s.server.model ?? s.selection?.chosen.key ?? 'qwen3.8-27b-4bit';
  return [
    '# 1) On your laptop: open the SSH tunnel (leave this running)',
    a.sshTunnelCommand,
    '',
    '# 2) In a second terminal on your laptop:',
    'export OPENAI_BASE_URL=http://127.0.0.1:8000/v1',
    `export OPENAI_API_KEY=${key}`,
    'curl -s $OPENAI_BASE_URL/chat/completions \\',
    '  -H "Authorization: Bearer $OPENAI_API_KEY" \\',
    '  -H "Content-Type: application/json" \\',
    `  -d '{"model":"${model}","messages":[{"role":"user","content":"Hello!"}]}'`,
  ].join('\n');
}

export function AccessTab({
  s,
  reveal,
  tunnelSupported,
  width,
}: {
  s: AppState;
  reveal: boolean;
  tunnelSupported: boolean;
  width: number;
}) {
  const a = s.access;
  if (s.accessError && !a) return <Text color="red">Could not load API key: {s.accessError}</Text>;
  if (!a) {
    return (
      <Text>
        <Text color="cyan">
          <Spinner />
        </Text>{' '}
        Loading access info…
      </Text>
    );
  }
  const t = s.tunnel;
  const block = remoteCommands(s, reveal ? a.apiKey : maskKey(a.apiKey))!;
  return (
    <Box flexDirection="column">
      <Text>
        <Text bold>API key   </Text>
        <Text color={reveal ? 'yellow' : undefined}>{reveal ? a.apiKey : maskKey(a.apiKey)}</Text>
        <Text dimColor>  (k {reveal ? 'hide' : 'reveal'} · R rotate)</Text>
      </Text>
      <Text>
        <Text bold>Key file  </Text>
        {a.apiKeyPath} <Text dimColor>(0600)</Text>
      </Text>
      <Text>
        <Text bold>Server    </Text>
        {a.localUrl} <Text dimColor>(bound to 127.0.0.1 only — reachable remotely only through the SSH tunnel + key)</Text>
      </Text>

      <Box marginTop={1}>
        <Text wrap="wrap">
          <Text bold>Copy &amp; paste on your laptop</Text>
          <Text dimColor>
            {'  '}y copies it with the real key{reveal ? '' : ' (shown masked; k reveals)'} · saved to{' '}
            {a.apiKeyPath.replace(/api_key$/, 'remote-access.txt')}
          </Text>
        </Text>
      </Box>
      {/* No border / indent so a mouse selection copies clean commands. */}
      {block.split('\n').map((l, i) => (
        <Text key={i} color={l.startsWith('#') ? 'gray' : 'cyan'} wrap="wrap">
          {l || ' '}
        </Text>
      ))}
      <Text dimColor wrap="wrap">
        Off-campus you may need the Georgia Tech VPN to reach {a.sshTunnelCommand.split('@').pop()} over SSH.
      </Text>

      <Box flexDirection="column" marginTop={1} borderStyle="round" borderColor={t.state === 'on' ? 'yellow' : 'gray'} paddingX={1} width={Math.min(width, 110)}>
        <Text>
          <Text bold>Cloudflare quick tunnel </Text>
          {!tunnelSupported ? (
            <Text dimColor>not available</Text>
          ) : t.state === 'starting' ? (
            <Text color="yellow">
              <Spinner /> starting…
            </Text>
          ) : t.state === 'on' ? (
            <Text color="green" bold>
              ON
            </Text>
          ) : t.state === 'error' ? (
            <Text color="red">error</Text>
          ) : (
            <Text dimColor>off</Text>
          )}
          {tunnelSupported && <Text dimColor>  (c toggle)</Text>}
        </Text>
        {t.state === 'on' && t.url && <Text color="cyan">{t.url}/v1</Text>}
        {t.state === 'error' && <Text color="red">{t.error}</Text>}
        <Text dimColor wrap="wrap">
          Alternative to SSH: a public URL (no VPN needed). Every request still needs the API key (Authorization: Bearer …).
        </Text>
      </Box>
    </Box>
  );
}
