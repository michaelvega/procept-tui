// Shared contract between core modules and the TUI. Change only with care:
// several modules are developed in parallel against these types.

export interface GpuInfo {
  index: number;
  name: string;
  memoryTotalMiB: number;
  memoryUsedMiB: number;
  memoryFreeMiB: number;
  utilizationPct: number;
  temperatureC?: number;
  powerW?: number;
}

export interface HardwareReport {
  hostname: string;
  cpuCores: number;
  ramTotalGiB: number;
  gpus: GpuInfo[];
  /** GPUs chosen for serving (indices into gpus). */
  selectedGpuIndices: number[];
  /** Sum of FREE VRAM across selected GPUs, in GiB. Drives model choice. */
  usableVramGiB: number;
}

export type BuiltinModelKey = 'inkling-2-mini' | 'qwen3.8-27b-4bit' | 'qwen3.5-0.8b-wsp' | 'qwen3.8-flash-next-nvfp4';
/** A built-in key, or the HF repo id of a model added from the Hub search. */
export type ModelKey = BuiltinModelKey | (string & {});

export interface ModelCandidate {
  key: ModelKey;
  hfRepo: string;
  displayName: string;
  quantization: string; // e.g. "nvfp4", "awq", "compressed-tensors"
  /** Extra vLLM CLI flags needed for this model. */
  vllmArgs: string[];
  /** Pinned HF commit SHA, so every machine serves identical weights. */
  revision?: string;
  /** Docker image tag if this model needs a non-default vLLM image. */
  dockerImage?: string;
  /** Usable VRAM this model's tier needs (selection rule). Lower = smaller model. */
  minVramGiB: number;
  /** Overrides the --gpu-memory-utilization derived from free VRAM. */
  gpuMemoryUtilization?: number;
  /** Too big to fetch unasked: skipped by launch auto-download and `download all` unless chosen. */
  explicitDownload?: boolean;
  /** Added by the user from the Hub search (stored in .procept/custom-models.json). */
  custom?: boolean;
}

export interface LlmfitResult {
  model: ModelKey;
  fits: boolean;
  score?: number;
  estVramGiB?: number;
  estTokensPerSec?: number;
  runMode?: string;
  raw?: unknown; // raw llmfit JSON for the details view
  error?: string;
}

export interface Selection {
  chosen: ModelCandidate;
  reason: string;
  llmfit: LlmfitResult[];
}

/** Thrown when usable VRAM < 24 GiB. */
export class InsufficientVramError extends Error {
  constructor(public usableVramGiB: number) {
    super(`Need at least 24 GiB of usable VRAM, found ${usableVramGiB.toFixed(1)} GiB`);
    this.name = 'InsufficientVramError';
  }
}

export type ServerPhase = 'idle' | 'downloading' | 'starting' | 'loading' | 'ready' | 'error' | 'stopped';
export type ServingBackend = 'docker' | 'python';

export interface ServerStatus {
  phase: ServerPhase;
  backend?: ServingBackend;
  pid?: number;
  containerId?: string;
  host: string; // always 127.0.0.1 — never bind publicly
  port: number;
  model?: ModelKey;
  logTail: string[];
  error?: string;
  /** Present while phase === 'downloading'. */
  download?: { repo: string; bytesDone: number; bytesTotal?: number };
  metrics?: {
    runningRequests?: number;
    waitingRequests?: number;
    gpuCacheUsagePct?: number;
    promptTokensPerSec?: number;
    genTokensPerSec?: number;
  };
}

export interface AccessInfo {
  apiKey: string;
  apiKeyPath: string; // file with 0600 perms
  localUrl: string;
  sshTunnelCommand: string; // what the user runs on their laptop
  exampleCurl: string;
  cloudflareUrl?: string; // optional, only if user enables it
}
