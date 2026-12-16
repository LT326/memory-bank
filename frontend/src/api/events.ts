import type { MemoryUpdatedPayload } from "./types";

export interface MemoryEventHandlers {
  onReady?: () => void;
  onMemoryUpdated?: (payload: MemoryUpdatedPayload) => void;
  onError?: () => void;
}

export interface MemoryEventSource {
  onerror: ((event: Event) => unknown) | null;
  addEventListener(type: string, listener: (event: MessageEvent) => void): void;
  close(): void;
}

export type MemoryEventSourceFactory = (url: string) => MemoryEventSource;

export const MEMORY_EVENTS_URL = "/api/memory/events";

function isMemoryUpdatedPayload(value: unknown): value is MemoryUpdatedPayload {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const record = value as Record<string, unknown>;
  if (Object.keys(record).length !== 6) {
    return false;
  }
  const statusOk =
    record.status === "done" || record.status === "failed" || record.status === "partial";
  const summaryOk = record.summary_version === null || typeof record.summary_version === "number";
  return (
    typeof record.turn_id === "number" &&
    statusOk &&
    typeof record.added === "number" &&
    typeof record.updated === "number" &&
    typeof record.retracted === "number" &&
    summaryOk
  );
}

export function connectMemoryEvents(
  handlers: MemoryEventHandlers,
  factory?: MemoryEventSourceFactory,
): () => void {
  const create =
    factory ??
    ((url: string) => new EventSource(url) as unknown as MemoryEventSource);
  let source: MemoryEventSource;
  try {
    source = create(MEMORY_EVENTS_URL);
  } catch (error) {
    console.warn("memory events 连接创建失败", error);
    return () => {};
  }

  let closed = false;

  const readyListener = () => {
    if (closed) {
      return;
    }
    try {
      handlers.onReady?.();
    } catch (error) {
      console.warn("ready 回调异常", error);
    }
  };

  const updatedListener = (event: MessageEvent) => {
    if (closed) {
      return;
    }
    try {
      const parsed: unknown = JSON.parse(String(event.data));
      if (!isMemoryUpdatedPayload(parsed)) {
        console.warn("memory_updated payload 格式不合法", parsed);
        return;
      }
      handlers.onMemoryUpdated?.(parsed);
    } catch (error) {
      console.warn("memory_updated 处理失败", error);
    }
  };

  source.addEventListener("ready", readyListener);
  source.addEventListener("memory_updated", updatedListener);
  source.onerror = () => {
    if (closed) {
      return;
    }
    try {
      handlers.onError?.();
    } catch (error) {
      console.warn("error 回调异常", error);
    }
  };

  return () => {
    if (closed) {
      return;
    }
    closed = true;
    source.onerror = null;
    try {
      source.close();
    } catch {
      // 忽略关闭异常
    }
  };
}
