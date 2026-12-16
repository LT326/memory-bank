import { ApiError, responseToApiError } from "./http";
import type {
  ChatRequest,
  DeltaEventPayload,
  DoneEventPayload,
  ErrorEventPayload,
  RecallEventPayload,
  SessionEventPayload,
} from "./types";

export class SseParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SseParseError";
  }
}

export class ChatStreamInterruptedError extends Error {
  constructor(message = "连接中断，本轮回复未保存") {
    super(message);
    this.name = "ChatStreamInterruptedError";
  }
}

export interface SseParser {
  push(chunk: string): void;
  end(): void;
}

export function createSseParser(onEvent: (event: string, data: unknown) => void): SseParser {
  let buffer = "";
  let pendingCr = false;

  function processFrame(rawFrame: string): void {
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of rawFrame.split("\n")) {
      if (line === "" || line.startsWith(":")) {
        continue;
      }
      const colon = line.indexOf(":");
      const field = colon === -1 ? line : line.slice(0, colon);
      let value = colon === -1 ? "" : line.slice(colon + 1);
      if (value.startsWith(" ")) {
        value = value.slice(1);
      }
      if (field === "event") {
        eventName = value;
      } else if (field === "data") {
        dataLines.push(value);
      }
    }
    if (dataLines.length === 0) {
      return;
    }
    const rawData = dataLines.join("\n");
    let parsed: unknown;
    try {
      parsed = JSON.parse(rawData);
    } catch {
      throw new SseParseError(`SSE data 不是合法 JSON：${rawData.slice(0, 80)}`);
    }
    onEvent(eventName, parsed);
  }

  function drain(final: boolean): void {
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      if (frame.trim()) {
        processFrame(frame);
      }
      boundary = buffer.indexOf("\n\n");
    }
    if (final) {
      const rest = buffer;
      buffer = "";
      if (rest.trim()) {
        processFrame(rest);
      }
    }
  }

  return {
    push(chunk: string): void {
      let text = chunk;
      if (pendingCr) {
        text = `\r${text}`;
        pendingCr = false;
      }
      if (text.endsWith("\r")) {
        pendingCr = true;
        text = text.slice(0, -1);
      }
      text = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
      buffer += text;
      drain(false);
    },
    end(): void {
      if (pendingCr) {
        buffer += "\n";
        pendingCr = false;
      }
      drain(true);
    },
  };
}

export interface ChatHandlers {
  onSession?: (payload: SessionEventPayload) => void;
  onRecall?: (payload: RecallEventPayload) => void;
  onReasoning?: (payload: DeltaEventPayload) => void;
  onContent?: (payload: DeltaEventPayload) => void;
  onDone?: (payload: DoneEventPayload) => void;
  onError?: (payload: ErrorEventPayload) => void;
}

function isAbortError(error: unknown): boolean {
  return (
    typeof error === "object" &&
    error !== null &&
    "name" in error &&
    (error as { name?: unknown }).name === "AbortError"
  );
}

export async function streamChat(
  payload: ChatRequest,
  handlers: ChatHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let response: Response;
  try {
    response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (error) {
    if (isAbortError(error)) {
      throw error;
    }
    throw new ApiError(0, "无法连接后端服务，请检查网络或后端是否启动");
  }

  if (!response.ok) {
    throw await responseToApiError(response);
  }
  if (!response.body) {
    throw new SseParseError("响应没有可读取的流");
  }

  let terminal = false;
  const parser = createSseParser((eventName, data) => {
    switch (eventName) {
      case "session":
        handlers.onSession?.(data as SessionEventPayload);
        break;
      case "recall":
        handlers.onRecall?.(data as RecallEventPayload);
        break;
      case "reasoning":
        handlers.onReasoning?.(data as DeltaEventPayload);
        break;
      case "content":
        handlers.onContent?.(data as DeltaEventPayload);
        break;
      case "done":
        terminal = true;
        handlers.onDone?.(data as DoneEventPayload);
        break;
      case "error":
        terminal = true;
        handlers.onError?.(data as ErrorEventPayload);
        break;
      default:
        break;
    }
  });

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  try {
    while (true) {
      let chunk: ReadableStreamReadResult<Uint8Array>;
      try {
        chunk = await reader.read();
      } catch (error) {
        if (isAbortError(error)) {
          throw error;
        }
        throw new ChatStreamInterruptedError();
      }
      if (chunk.done) {
        break;
      }
      parser.push(decoder.decode(chunk.value, { stream: true }));
    }
    const tail = decoder.decode();
    if (tail) {
      parser.push(tail);
    }
    parser.end();
  } catch (error) {
    await reader.cancel().catch(() => {});
    throw error;
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // 忽略释放锁失败
    }
  }

  if (!terminal && !signal?.aborted) {
    throw new ChatStreamInterruptedError();
  }
}
