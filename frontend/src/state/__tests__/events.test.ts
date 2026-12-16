import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { connectMemoryEvents } from "../../api/events";
import type { MemoryUpdatedPayload } from "../../api/types";
import MemoryActivityBar from "../../components/MemoryActivityBar.vue";
import { formatLocalDateTime } from "../../utils/format";
import {
  applyMemoryUpdated,
  memoryState,
  resetMemoryStore,
  retryFailedMemory,
  startMemoryEvents,
  stopMemoryEvents,
} from "../memoryStore";
import { resetSessionStore, sessionState } from "../sessionStore";

function mockResponse(body: unknown, status = 200, statusText = ""): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText,
    text: async () => (body === null ? "" : JSON.stringify(body)),
  } as unknown as Response;
}

class FakeEventSource {
  static instances: FakeEventSource[] = [];
  readonly url: string;
  onerror: ((event: Event) => unknown) | null = null;
  closed = false;
  private listeners = new Map<string, Array<(event: MessageEvent) => void>>();

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  addEventListener(type: string, listener: (event: MessageEvent) => void): void {
    const list = this.listeners.get(type) ?? [];
    list.push(listener);
    this.listeners.set(type, list);
  }

  emit(type: string, data?: unknown): void {
    const payload = data === undefined ? "" : typeof data === "string" ? data : JSON.stringify(data);
    const event = new MessageEvent(type, { data: payload });
    for (const listener of this.listeners.get(type) ?? []) {
      listener(event);
    }
  }

  triggerError(): void {
    this.onerror?.(new Event("error"));
  }

  close(): void {
    this.closed = true;
  }
}

function installFetchMock() {
  const fetchMock = vi.fn().mockImplementation(async (url: string) => {
    if (url.startsWith("/api/memory/profile")) {
      return mockResponse({ items: [] });
    }
    if (url === "/api/sessions") {
      return mockResponse({ items: [] });
    }
    if (url.startsWith("/api/memory/short-term")) {
      return mockResponse({ session_id: 5, window: [], summary: null, summary_version: null });
    }
    if (url.startsWith("/api/memory/reflection")) {
      return mockResponse({ session_id: 5, latest: null, versions: [] });
    }
    if (url.startsWith("/api/memory/search")) {
      return mockResponse({ query: "x", queries: ["x"], time_range: null, items: [] });
    }
    return mockResponse({});
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("connectMemoryEvents", () => {
  beforeEach(() => {
    FakeEventSource.instances = [];
    vi.stubGlobal("EventSource", FakeEventSource);
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("连接 /api/memory/events，分发 ready / memory_updated，忽略坏数据，卸载关闭", () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    const handlers = {
      onReady: vi.fn(),
      onMemoryUpdated: vi.fn(),
      onError: vi.fn(),
    };
    const cleanup = connectMemoryEvents(handlers);
    expect(FakeEventSource.instances).toHaveLength(1);
    const source = FakeEventSource.instances[0];
    expect(source.url).toBe("/api/memory/events");

    source.emit("ready");
    expect(handlers.onReady).toHaveBeenCalledTimes(1);

    const payload: MemoryUpdatedPayload = {
      turn_id: 12,
      status: "done",
      added: 2,
      updated: 1,
      retracted: 0,
      summary_version: 3,
    };
    source.emit("memory_updated", payload);
    expect(handlers.onMemoryUpdated).toHaveBeenCalledWith(payload);

    source.emit("memory_updated", "{bad json");
    source.emit("memory_updated", { turn_id: 1, status: "done" });
    expect(handlers.onMemoryUpdated).toHaveBeenCalledTimes(1);
    expect(warnSpy).toHaveBeenCalled();

    source.triggerError();
    expect(handlers.onError).toHaveBeenCalledTimes(1);

    cleanup();
    expect(source.closed).toBe(true);
    source.emit("ready");
    source.emit("memory_updated", payload);
    source.triggerError();
    expect(handlers.onReady).toHaveBeenCalledTimes(1);
    expect(handlers.onMemoryUpdated).toHaveBeenCalledTimes(1);
    expect(handlers.onError).toHaveBeenCalledTimes(1);
  });

  it("回调抛异常只打 console.warn 不影响后续", () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    const cleanup = connectMemoryEvents({
      onReady: () => {
        throw new Error("boom");
      },
    });
    const source = FakeEventSource.instances[0];
    expect(() => source.emit("ready")).not.toThrow();
    expect(warnSpy).toHaveBeenCalled();
    cleanup();
  });
});

describe("memoryStore events", () => {
  let fetchMock: ReturnType<typeof installFetchMock>;

  beforeEach(() => {
    resetMemoryStore();
    resetSessionStore();
    FakeEventSource.instances = [];
    vi.stubGlobal("EventSource", FakeEventSource);
    vi.restoreAllMocks();
    fetchMock = installFetchMock();
  });

  afterEach(() => {
    resetMemoryStore();
    resetSessionStore();
    vi.unstubAllGlobals();
  });

  it("首次 ready 仅置实时连接，断线后二次 ready 触发四路刷新补偿", async () => {
    sessionState.currentSessionId = 5;
    startMemoryEvents();
    const source = FakeEventSource.instances[0];
    expect(memoryState.eventsStatus).toBe("connecting");

    source.emit("ready");
    expect(memoryState.eventsStatus).toBe("connected");
    await flushPromises();
    expect(fetchMock).not.toHaveBeenCalled();

    source.triggerError();
    expect(memoryState.eventsStatus).toBe("reconnecting");

    source.emit("ready");
    expect(memoryState.eventsStatus).toBe("connected");
    await flushPromises();
    const urls = fetchMock.mock.calls.map((call) => String(call[0]));
    expect(urls).toContain("/api/memory/profile");
    expect(urls).toContain("/api/sessions");
    expect(urls).toContain("/api/memory/short-term?session_id=5");
    expect(urls).toContain("/api/memory/reflection?session_id=5");
  });

  it("重复 start 不重复连接，stop 关闭且可重新连接", () => {
    startMemoryEvents();
    startMemoryEvents();
    expect(FakeEventSource.instances).toHaveLength(1);
    stopMemoryEvents();
    expect(FakeEventSource.instances[0].closed).toBe(true);
    expect(memoryState.eventsStatus).toBe("connecting");
    startMemoryEvents();
    expect(FakeEventSource.instances).toHaveLength(2);
    stopMemoryEvents();
  });

  it("memory_updated 更新活动条状态并广播刷新，不重跑手动搜索；failed/partial 设横幅", async () => {
    sessionState.currentSessionId = 5;
    startMemoryEvents();
    const source = FakeEventSource.instances[0];
    source.emit("ready");
    fetchMock.mockClear();

    source.emit("memory_updated", {
      turn_id: 12,
      status: "done",
      added: 2,
      updated: 1,
      retracted: 0,
      summary_version: 3,
    });
    await flushPromises();

    expect(memoryState.lastMemoryEvent?.payload).toEqual({
      turn_id: 12,
      status: "done",
      added: 2,
      updated: 1,
      retracted: 0,
      summary_version: 3,
    });
    expect(memoryState.lastMemoryEvent?.receivedAt).toBeTruthy();
    expect(memoryState.memoryFailure).toBeNull();
    const urls = fetchMock.mock.calls.map((call) => String(call[0]));
    expect(urls).toContain("/api/memory/profile");
    expect(urls).toContain("/api/sessions");
    expect(urls).toContain("/api/memory/short-term?session_id=5");
    expect(urls).toContain("/api/memory/reflection?session_id=5");
    expect(urls.some((url) => url.startsWith("/api/memory/search"))).toBe(false);

    source.emit("memory_updated", {
      turn_id: 13,
      status: "failed",
      added: 0,
      updated: 0,
      retracted: 0,
      summary_version: null,
    });
    expect(memoryState.memoryFailure).toEqual({ turnId: 13, status: "failed" });

    source.emit("memory_updated", {
      turn_id: 14,
      status: "partial",
      added: 1,
      updated: 0,
      retracted: 0,
      summary_version: null,
    });
    expect(memoryState.memoryFailure).toEqual({ turnId: 14, status: "partial" });

    source.emit("memory_updated", {
      turn_id: 14,
      status: "done",
      added: 1,
      updated: 0,
      retracted: 0,
      summary_version: null,
    });
    expect(memoryState.memoryFailure).toBeNull();
    await flushPromises();
  });

  it("applyMemoryUpdated 可被直接调用并触发广播", async () => {
    sessionState.currentSessionId = null;
    fetchMock.mockClear();
    applyMemoryUpdated({
      turn_id: 7,
      status: "done",
      added: 1,
      updated: 0,
      retracted: 0,
      summary_version: null,
    });
    await flushPromises();
    const urls = fetchMock.mock.calls.map((call) => String(call[0]));
    expect(urls).toContain("/api/memory/profile");
    expect(urls).toContain("/api/sessions");
    expect(urls.some((url) => url.includes("short-term"))).toBe(false);
    expect(urls.some((url) => url.includes("reflection"))).toBe(false);
  });

  it("retryFailedMemory POST 重试、成功文案、清横幅、空 requeued 与失败重试", async () => {
    let retryCall = 0;
    fetchMock.mockImplementation(async (url: string) => {
      if (url.startsWith("/api/memory/retry/")) {
        retryCall += 1;
        if (retryCall === 1) {
          return mockResponse({
            turn_id: 21,
            requeued: ["extract", "resolve", "fact_index", "embed"],
          });
        }
        if (retryCall === 2) {
          return mockResponse({ turn_id: 22, requeued: [] });
        }
        if (retryCall === 3) {
          return mockResponse({ detail: "turn not found" }, 404, "Not Found");
        }
        if (retryCall === 4) {
          throw new TypeError("Failed to fetch");
        }
        return mockResponse({ turn_id: 25, requeued: ["extract"] });
      }
      return mockResponse({});
    });

    memoryState.memoryFailure = { turnId: 21, status: "failed" };
    await retryFailedMemory();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/memory/retry/21");
    expect(init.method).toBe("POST");
    expect(init.body).toBeUndefined();
    expect(memoryState.retryMessage).toBe("已重新入队：extract / resolve / fact_index / embed");
    expect(memoryState.memoryFailure).toBeNull();

    memoryState.memoryFailure = { turnId: 22, status: "partial" };
    await retryFailedMemory();
    expect(memoryState.retryMessage).toBe("已重新入队：无需重试");
    expect(memoryState.memoryFailure).toBeNull();

    memoryState.memoryFailure = { turnId: 23, status: "failed" };
    await retryFailedMemory();
    expect(memoryState.retryError).toBe("任务不存在或已清理");
    expect(memoryState.memoryFailure).toEqual({ turnId: 23, status: "failed" });
    expect(memoryState.retryLoading).toBe(false);

    await retryFailedMemory();
    expect(memoryState.retryError).toBe("无法连接后端服务，请检查网络或后端是否启动");
    expect(memoryState.memoryFailure).toEqual({ turnId: 23, status: "failed" });

    await retryFailedMemory();
    expect(memoryState.retryError).toBeNull();
    expect(memoryState.retryMessage).toBe("已重新入队：extract");
    expect(memoryState.memoryFailure).toBeNull();
  });

  it("MemoryActivityBar 展示连接状态、事件行、摘要版本与失败重试", async () => {
    fetchMock.mockImplementation(async (url: string) => {
      if (url.startsWith("/api/memory/retry/")) {
        return mockResponse({ turn_id: 13, requeued: ["extract"] });
      }
      return mockResponse({});
    });
    const wrapper = mount(MemoryActivityBar);

    expect(wrapper.get('[data-testid="events-status"]').text()).toBe("连接中…");
    memoryState.eventsStatus = "connected";
    await wrapper.vm.$nextTick();
    expect(wrapper.get('[data-testid="events-status"]').text()).toBe("实时连接");
    memoryState.eventsStatus = "reconnecting";
    await wrapper.vm.$nextTick();
    expect(wrapper.get('[data-testid="events-status"]').text()).toBe("重连中…");

    memoryState.eventsStatus = "connected";
    memoryState.lastMemoryEvent = {
      payload: {
        turn_id: 12,
        status: "done",
        added: 2,
        updated: 1,
        retracted: 0,
        summary_version: null,
      },
      receivedAt: "2026-12-16T11:00:00+08:00",
    };
    await wrapper.vm.$nextTick();
    expect(wrapper.get('[data-testid="memory-event-line"]').text()).toBe(
      "第 12 轮记忆已更新：新增 2 · 更新 1 · 撤回 0",
    );
    expect(wrapper.get('[data-testid="memory-event-time"]').text()).toBe(
      formatLocalDateTime("2026-12-16T11:00:00+08:00"),
    );

    memoryState.lastMemoryEvent = {
      payload: {
        turn_id: 12,
        status: "done",
        added: 0,
        updated: 0,
        retracted: 1,
        summary_version: 3,
      },
      receivedAt: "2026-12-16T11:00:00+08:00",
    };
    await wrapper.vm.$nextTick();
    expect(wrapper.get('[data-testid="memory-event-line"]').text()).toBe(
      "第 12 轮记忆已更新：新增 0 · 更新 0 · 撤回 1 · 摘要 v3",
    );

    memoryState.memoryFailure = { turnId: 13, status: "failed" };
    await wrapper.vm.$nextTick();
    const banner = wrapper.get('[data-testid="memory-failure-banner"]');
    expect(banner.text()).toContain("本轮记忆处理失败，可重试");
    expect(banner.text()).toContain("第 13 轮");
    const retryButton = wrapper.get('[data-testid="memory-retry-button"]');
    expect(retryButton.text()).toBe("重试");
    await retryButton.trigger("click");
    await flushPromises();
    expect(wrapper.find('[data-testid="memory-failure-banner"]').exists()).toBe(false);
    expect(wrapper.get('[data-testid="retry-message"]').text()).toBe("已重新入队：extract");
    wrapper.unmount();
  });
});
