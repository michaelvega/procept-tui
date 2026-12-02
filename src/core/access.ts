import { randomBytes } from 'node:crypto';
import { chmodSync, existsSync, openSync, readFileSync, writeFileSync, closeSync, createWriteStream } from 'node:fs';
import { spawn } from 'node:child_process';
import { homedir, hostname, userInfo } from 'node:os';
import { join } from 'node:path';
import type { AccessInfo } from '../types.js';
import { ensureStateDir, paths } from './paths.js';

export const DEFAULT_PORT = 8000;
export const PUBLIC_HOSTNAME = 'heck-srv2.ece.gatech.edu';

function newKey(): string {
  return `sk-procept-${randomBytes(32).toString('base64url')}`;
}

function writeKey(key: string): void {
  ensureStateDir();
  // Create with 0600 from the start, then enforce in case the file pre-existed.
  const fd = openSync(paths.apiKey, 'w', 0o600);
  try {
    writeFileSync(fd, key + '\n');
  } finally {
    closeSync(fd);
  }
  chmodSync(paths.apiKey, 0o600);
}

function readKey(): string | undefined {
  if (!existsSync(paths.apiKey)) return undefined;
  const k = readFileSync(paths.apiKey, 'utf8').trim();
  try {
    chmodSync(paths.apiKey, 0o600);
  } catch {
    /* ignore */
  }
  return k.startsWith('sk-procept-') && k.length > 20 ? k : undefined;
}

function fqdn(): string {
  const h = hostname();
  if (h.includes('.')) return h;
  return h === 'heck-srv2' ? PUBLIC_HOSTNAME : h;
}

export function buildAccessInfo(apiKey: string, port = DEFAULT_PORT, cloudflareUrl?: string): AccessInfo {
  const user = userInfo().username;
  const localUrl = `http://127.0.0.1:${port}`;
  return {
    apiKey,
    apiKeyPath: paths.apiKey,
    localUrl,
    sshTunnelCommand: `ssh -N -L 8000:127.0.0.1:${port} ${user}@${fqdn()}`,
    exampleCurl:
      `curl http://127.0.0.1:8000/v1/chat/completions \\\n` +
      `  -H "Authorization: Bearer ${apiKey}" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"model":"<served-model>","messages":[{"role":"user","content":"Hello!"}]}'`,
    cloudflareUrl,
  };
}

/** Load the API key from .procept/api_key, creating a fresh 256-bit key if absent. */
export function getOrCreateApiKey(port = DEFAULT_PORT): AccessInfo {
  let key = readKey();
  if (!key) {
    key = newKey();
    writeKey(key);
  }
  return buildAccessInfo(key, port);
}

/** Replace the key. A running server keeps the old key until restarted. */
export function rotateApiKey(port = DEFAULT_PORT): AccessInfo {
  const key = newKey();
  writeKey(key);
  return buildAccessInfo(key, port);
}

export interface QuickTunnel {
  url: string;
  pid: number;
  stop(): void;
}

/**
 * OPTIONAL: expose 127.0.0.1:<port> publicly through a Cloudflare quick tunnel
 * (random *.trycloudflare.com URL). The vLLM API key still protects every
 * /v1 endpoint, but /health and /metrics become publicly reachable. Only call
 * when the user explicitly opts in.
 */
export function startCloudflareQuickTunnel(
  port: number,
  opts: { binary?: string; timeoutMs?: number } = {},
): Promise<QuickTunnel> {
  const bin = opts.binary ?? join(homedir(), '.local', 'bin', 'cloudflared');
  ensureStateDir();
  const logStream = createWriteStream(paths.cloudflaredLog, { flags: 'a' });
  const child = spawn(bin, ['tunnel', '--no-autoupdate', '--url', `http://127.0.0.1:${port}`], {
    stdio: ['ignore', 'pipe', 'pipe'],
    detached: true,
  });
  return new Promise((resolve, reject) => {
    let done = false;
    const stop = () => {
      try {
        if (child.pid) process.kill(-child.pid, 'SIGTERM');
      } catch {
        /* already gone */
      }
    };
    const timer = setTimeout(() => {
      if (done) return;
      done = true;
      stop();
      reject(new Error('cloudflared did not report a trycloudflare URL in time'));
    }, opts.timeoutMs ?? 30_000);
    const onData = (buf: Buffer) => {
      const s = buf.toString();
      logStream.write(s);
      const m = s.match(/https:\/\/[a-z0-9-]+\.trycloudflare\.com/);
      if (m && !done) {
        done = true;
        clearTimeout(timer);
        if (child.pid) writeFileSync(paths.cloudflaredPidFile, String(child.pid));
        resolve({ url: m[0], pid: child.pid!, stop });
      }
    };
    child.stdout!.on('data', onData);
    child.stderr!.on('data', onData);
    child.on('error', (e) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      reject(e);
    });
    child.on('exit', (code) => {
      logStream.end();
      if (done) return;
      done = true;
      clearTimeout(timer);
      reject(new Error(`cloudflared exited with code ${code}; see ${paths.cloudflaredLog}`));
    });
  });
}
