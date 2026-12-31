/**
 * Robust SSE streaming parser and /api/query/stream client.
 *
 * Uses fetch + ReadableStream + TextDecoder({ stream: true }) to buffer chunks
 * and split complete SSE frames on blank lines (\n\n or \r\n\r\n), correctly
 * handling arbitrary chunk boundaries, multi-line `data:` fields, comments,
 * and AbortSignal cancellation.
 */

import type { QueryRequest, SseEvent } from '../types/api';
import { getApiSettings } from '../utils/apiSettings';
import { ApiError } from './client';

export interface ParsedSseFrame {
  event: string;
  data: string;
}

/**
 * Parse a single raw SSE frame (lines between frame separators).
 * Returns null for empty or comment-only frames.
 */
export function parseRawSseFrame(rawFrame: string): ParsedSseFrame | null {
  const lines = rawFrame.split('\n');
  let eventName = 'message';
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(':')) {
      continue;
    }

    const colonIdx = line.indexOf(':');
    const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
    let value = colonIdx === -1 ? '' : line.slice(colonIdx + 1);
    if (value.startsWith(' ')) {
      value = value.slice(1);
    }

    if (field === 'event') {
      eventName = value;
    } else if (field === 'data') {
      dataLines.push(value);
    }
  }

  if (dataLines.length === 0) {
    return null;
  }

  return {
    event: eventName,
    data: dataLines.join('\n'),
  };
}

/**
 * Convert a parsed SSE frame into a strongly-typed KAG-Pro SseEvent.
 */
export function decodeSseEvent(frame: ParsedSseFrame): SseEvent | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(frame.data);
  } catch {
    if (frame.event === 'error') {
      return { type: 'error', data: { message: frame.data } };
    }
    return null;
  }

  const dataObj =
    parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : {};

  switch (frame.event) {
    case 'thought':
      return {
        type: 'thought',
        data: dataObj as unknown as Extract<SseEvent, { type: 'thought' }>['data'],
      };
    case 'reasoning_delta':
      return {
        type: 'reasoning_delta',
        data: { content: String(dataObj.content ?? '') },
      };
    case 'answer_delta':
      return {
        type: 'answer_delta',
        data: { content: String(dataObj.content ?? '') },
      };
    case 'answer_revised':
      return {
        type: 'answer_revised',
        data: dataObj as unknown as Extract<SseEvent, { type: 'answer_revised' }>['data'],
      };
    case 'meta':
      return {
        type: 'meta',
        data: dataObj as unknown as Extract<SseEvent, { type: 'meta' }>['data'],
      };
    case 'diagnosis':
      return {
        type: 'diagnosis',
        data: dataObj as unknown as Extract<SseEvent, { type: 'diagnosis' }>['data'],
      };
    case 'error':
      return {
        type: 'error',
        data: { message: String(dataObj.message ?? '流式请求发生错误') },
      };
    case 'done':
      return { type: 'done', data: dataObj };
    default:
      return null;
  }
}

/**
 * Async generator that reads a byte ReadableStream and yields decoded SseEvents.
 */
export async function* parseSseStream(
  stream: ReadableStream<Uint8Array>,
  signal?: AbortSignal,
): AsyncGenerator<SseEvent, void, void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const onAbort = () => {
    void reader.cancel().catch(() => {});
  };

  if (signal) {
    if (signal.aborted) {
      onAbort();
      return;
    }
    signal.addEventListener('abort', onAbort, { once: true });
  }

  try {
    while (true) {
      if (signal?.aborted) {
        break;
      }

      const { done, value } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        break;
      }

      // Normalize CRLF -> LF so frame splitting handles both \r\n\r\n and \n\n
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');

      let separatorIdx = buffer.indexOf('\n\n');
      while (separatorIdx !== -1) {
        const rawFrame = buffer.slice(0, separatorIdx);
        buffer = buffer.slice(separatorIdx + 2);

        const frame = parseRawSseFrame(rawFrame);
        if (frame) {
          const event = decodeSseEvent(frame);
          if (event) {
            yield event;
          }
        }

        separatorIdx = buffer.indexOf('\n\n');
      }
    }

    // Flush any remaining trailing frame without trailing \n\n
    const trailing = buffer.replace(/\r\n/g, '\n').trim();
    if (trailing && !signal?.aborted) {
      const frame = parseRawSseFrame(trailing);
      if (frame) {
        const event = decodeSseEvent(frame);
        if (event) {
          yield event;
        }
      }
    }
  } finally {
    if (signal) {
      signal.removeEventListener('abort', onAbort);
    }
    reader.releaseLock();
  }
}

export interface StreamQueryCallbacks {
  onEvent: (event: SseEvent) => void;
}

/**
 * Execute POST /api/query/stream and dispatch each SSE event via `onEvent`.
 * Resolves cleanly with `{ aborted: true }` when stopped via `signal`.
 */
export async function streamQuery(
  request: QueryRequest,
  callbacks: StreamQueryCallbacks,
  signal?: AbortSignal,
): Promise<{ aborted: boolean }> {
  let response: Response;
  try {
    const bodyPayload: Record<string, unknown> = {
      question: request.question,
      show_reasoning: Boolean(request.show_reasoning),
      verify: request.verify ?? true,
      history: request.history ?? [],
    };
    if (request.mode) {
      bodyPayload.mode = request.mode;
    }
    if (request.guided_context) {
      bodyPayload.guided_context = request.guided_context;
    }

    const apiSettings = getApiSettings();
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    };
    if (apiSettings.apiKey) {
      headers['X-LLM-API-Key'] = apiSettings.apiKey;
      bodyPayload.llm_base_url = apiSettings.baseUrl;
      bodyPayload.llm_model = apiSettings.model;
    }

    response = await fetch('/api/query/stream', {
      method: 'POST',
      headers,
      body: JSON.stringify(bodyPayload),
      signal,
    });
  } catch (err) {
    if (signal?.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
      return { aborted: true };
    }
    throw err;
  }

  if (!response.ok) {
    let detail = response.statusText || `HTTP ${response.status}`;
    try {
      const json = (await response.json()) as { detail?: string; message?: string };
      if (json.detail) detail = json.detail;
      else if (json.message) detail = json.message;
    } catch {
      // keep statusText
    }
    throw new ApiError(response.status, detail);
  }

  if (!response.body) {
    throw new ApiError(500, '服务器未返回流式响应体');
  }

  try {
    for await (const event of parseSseStream(response.body, signal)) {
      if (signal?.aborted) {
        return { aborted: true };
      }
      callbacks.onEvent(event);
    }
  } catch (err) {
    if (signal?.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
      return { aborted: true };
    }
    throw err;
  }

  return { aborted: Boolean(signal?.aborted) };
}
