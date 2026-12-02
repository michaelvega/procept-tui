// Minimal streaming client for the local vLLM OpenAI-compatible chat endpoint.

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface ChatRequest {
  port: number;
  apiKey: string;
  model: string;
  messages: ChatMessage[];
  /** Qwen3-style reasoning toggle (chat_template_kwargs.enable_thinking). */
  thinking: boolean;
  maxTokens?: number;
  signal?: AbortSignal;
}

export interface ChatDelta {
  content?: string;
  reasoning?: string;
}

export interface ChatResult {
  completionTokens?: number;
  promptTokens?: number;
  finishReason?: string;
}

/** Stream a chat completion; calls onDelta for every content / reasoning chunk. */
export async function streamChat(req: ChatRequest, onDelta: (d: ChatDelta) => void): Promise<ChatResult> {
  const r = await fetch(`http://127.0.0.1:${req.port}/v1/chat/completions`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${req.apiKey}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: req.model,
      messages: req.messages,
      stream: true,
      stream_options: { include_usage: true },
      max_tokens: req.maxTokens ?? 4096,
      chat_template_kwargs: { enable_thinking: req.thinking },
    }),
    signal: req.signal,
  });
  if (!r.ok || !r.body) {
    const text = await r.text().catch(() => '');
    throw new Error(`HTTP ${r.status}: ${text.slice(0, 300) || r.statusText}`);
  }
  const result: ChatResult = {};
  const decoder = new TextDecoder();
  let buf = '';
  for await (const chunk of r.body as unknown as AsyncIterable<Uint8Array>) {
    buf += decoder.decode(chunk, { stream: true });
    let nl: number;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (data === '[DONE]') return result;
      let j: any;
      try {
        j = JSON.parse(data);
      } catch {
        continue;
      }
      if (j.usage) {
        result.completionTokens = j.usage.completion_tokens;
        result.promptTokens = j.usage.prompt_tokens;
      }
      const c = j.choices?.[0];
      if (!c) continue;
      if (c.finish_reason) result.finishReason = c.finish_reason;
      const d = c.delta ?? {};
      const reasoning = d.reasoning_content ?? d.reasoning;
      if (d.content || reasoning) onDelta({ content: d.content || undefined, reasoning: reasoning || undefined });
    }
  }
  return result;
}
