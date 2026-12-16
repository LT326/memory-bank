import { flushPromises, mount, type VueWrapper } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { ShortTermResponse, SummaryItem, WindowMessage } from "../../api/types";
import { resetMemoryStore, refreshShortTerm } from "../../state/memoryStore";
import { resetSessionStore, sessionState } from "../../state/sessionStore";
import { formatLocalDateTime } from "../../utils/format";
import ShortTermTab from "../tabs/ShortTermTab.vue";

function mockResponse(body: unknown, status = 200, statusText = ""): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText,
    text: async () => (body === null ? "" : JSON.stringify(body)),
  } as unknown as Response;
}

function makeSummary(overrides: Partial<SummaryItem> = {}): SummaryItem {
  return {
    version: 2,
    range_start: 5,
    range_end: 8,
    topic: "聊了 Balatro 与周末爬山",
    open_items: "周末去哪里爬山",
    tone: "轻松",
    stale: false,
    stale_reason: null,
    created_at: "2026-12-16T10:30:00+08:00",
    ...overrides,
  };
}

function makeWindow(startTurn = 3, endTurn = 10): WindowMessage[] {
  const items: WindowMessage[] = [];
  for (let turn = startTurn; turn <= endTurn; turn += 1) {
    items.push({
      turn_id: 100 + turn,
      turn_index: turn,
      role: "user",
      content: `第${turn}轮用户消息\n第二行`,
    });
    items.push({
      turn_id: 100 + turn,
      turn_index: turn,
      role: "assistant",
      content: `第${turn}轮助手回复`,
    });
  }
  return items;
}

function makeShortTermResponse(overrides: Partial<ShortTermResponse> = {}): ShortTermResponse {
  return {
    session_id: 7,
    window: makeWindow(),
    summary: makeSummary({ stale: true, stale_reason: 99 }),
    summary_version: 2,
    ...overrides,
  };
}

describe("ShortTermTab", () => {
  let wrapper: VueWrapper | null = null;

  beforeEach(() => {
    resetMemoryStore();
    resetSessionStore();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    wrapper?.unmount();
    wrapper = null;
    resetMemoryStore();
    resetSessionStore();
    vi.unstubAllGlobals();
  });

  it("未选会话时显示引导且不发请求", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(ShortTermTab);
    await flushPromises();

    expect(fetchMock).not.toHaveBeenCalled();
    expect(wrapper.get('[data-testid="short-term-no-session"]').text()).toBe(
      "请先在左侧选择或开始一个会话",
    );
    expect(wrapper.get('[data-testid="short-term-refresh"]').attributes("disabled")).toBeDefined();
  });

  it("展示摘要版本、字段、stale 警示与 16 条窗口并保留换行", async () => {
    sessionState.currentSessionId = 7;
    const fetchMock = vi.fn().mockResolvedValue(mockResponse(makeShortTermResponse()));
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(ShortTermTab);
    await flushPromises();

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0][0])).toBe("/api/memory/short-term?session_id=7");
    expect(wrapper.get('[data-testid="short-term-version"]').text()).toBe("当前摘要版本 v2");
    expect(wrapper.get('[data-testid="summary-version"]').text()).toBe("v2");
    expect(wrapper.get('[data-testid="summary-range"]').text()).toContain("5–8");
    expect(wrapper.get('[data-testid="summary-created-at"]').text()).toBe(
      formatLocalDateTime("2026-12-16T10:30:00+08:00"),
    );
    expect(wrapper.get('[data-field="topic"]').text()).toBe("聊了 Balatro 与周末爬山");
    expect(wrapper.get('[data-field="open_items"]').text()).toBe("周末去哪里爬山");
    expect(wrapper.get('[data-field="tone"]').text()).toBe("轻松");
    expect(wrapper.get('[data-testid="summary-stale"]').text()).toBe(
      "摘要已失效，等待重算（原因 fact #99）",
    );

    const messages = wrapper.findAll('[data-testid="window-message"]');
    expect(messages).toHaveLength(16);
    const turnIndices = messages.map((node) => Number(node.attributes("data-turn-index")));
    expect(turnIndices).toEqual([3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10]);
    expect(turnIndices).not.toContain(1);
    expect(turnIndices).not.toContain(2);
    expect(messages[0].text()).toContain("第 3 轮 · 用户");
    expect(messages[0].text()).toContain("第3轮用户消息\n第二行");
    expect(messages[1].text()).toContain("第 3 轮 · 助手");
    expect(messages[15].text()).toContain("第 10 轮 · 助手");
  });

  it("stale_reason 为 null 时不拼原因；无摘要显示空态", async () => {
    sessionState.currentSessionId = 7;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        mockResponse(
          makeShortTermResponse({
            summary: makeSummary({ version: 1, stale: true, stale_reason: null }),
            summary_version: 1,
          }),
        ),
      ),
    );

    wrapper = mount(ShortTermTab);
    await flushPromises();
    expect(wrapper.get('[data-testid="summary-stale"]').text()).toBe("摘要已失效，等待重算");
    expect(wrapper.get('[data-testid="summary-stale"]').text()).not.toContain("原因");
    wrapper.unmount();

    resetMemoryStore();
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        mockResponse({ session_id: 7, window: [], summary: null, summary_version: null }),
      ),
    );
    wrapper = mount(ShortTermTab);
    await flushPromises();

    expect(wrapper.get('[data-testid="short-term-version"]').text()).toBe("暂无摘要");
    expect(wrapper.get('[data-testid="summary-empty"]').text()).toBe(
      "暂无滚动摘要（溢出攒够一批后生成）",
    );
    expect(wrapper.get('[data-testid="window-empty"]').text()).toBe("窗口为空");
    expect(wrapper.find('[data-testid="summary-card"]').exists()).toBe(false);
  });

  it("404 显示会话不存在，加载失败显示错误并可重试成功", async () => {
    sessionState.currentSessionId = 5;
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(mockResponse({ detail: "session not found" }, 404, "Not Found"))
      .mockResolvedValueOnce(mockResponse({ detail: "服务异常" }, 500, "Internal Server Error"))
      .mockResolvedValueOnce(mockResponse(makeShortTermResponse({ session_id: 5 })));
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(ShortTermTab);
    await flushPromises();
    expect(wrapper.get('[data-testid="short-term-error"]').text()).toContain("会话不存在");

    await wrapper.get('[data-testid="short-term-retry"]').trigger("click");
    await flushPromises();
    expect(wrapper.get('[data-testid="short-term-error"]').text()).toContain("服务异常");

    await wrapper.get('[data-testid="short-term-retry"]').trigger("click");
    await flushPromises();
    expect(wrapper.find('[data-testid="short-term-error"]').exists()).toBe(false);
    expect(wrapper.get('[data-testid="short-term-version"]').text()).toBe("当前摘要版本 v2");
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });

  it("其他会话的刷新错误不会串到当前会话面板", async () => {
    sessionState.currentSessionId = 7;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("session_id=8")) {
          return Promise.resolve(mockResponse({ detail: "session not found" }, 404, "Not Found"));
        }
        return Promise.resolve(mockResponse(makeShortTermResponse()));
      }),
    );

    wrapper = mount(ShortTermTab);
    await flushPromises();
    expect(wrapper.get('[data-testid="short-term-version"]').text()).toBe("当前摘要版本 v2");

    await refreshShortTerm(8);
    await flushPromises();
    expect(wrapper.find('[data-testid="short-term-error"]').exists()).toBe(false);
    expect(wrapper.text()).not.toContain("会话不存在");

    sessionState.currentSessionId = 8;
    await wrapper.vm.$nextTick();
    await flushPromises();
    expect(wrapper.get('[data-testid="short-term-error"]').text()).toContain("会话不存在");
  });

  it("加载中显示指示，切换会话重新请求，刷新按钮复用当前会话", async () => {
    sessionState.currentSessionId = 7;
    let resolveFirst!: (response: Response) => void;
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.includes("session_id=7")) {
        return new Promise<Response>((resolve) => {
          resolveFirst = resolve;
        });
      }
      if (url.includes("session_id=8")) {
        return Promise.resolve(
          mockResponse(
            makeShortTermResponse({
              session_id: 8,
              summary_version: 3,
              summary: makeSummary({ version: 3, stale: false, stale_reason: null }),
              window: makeWindow(8, 8),
            }),
          ),
        );
      }
      return Promise.resolve(mockResponse(makeShortTermResponse()));
    });
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(ShortTermTab);
    await wrapper.vm.$nextTick();
    expect(wrapper.get('[data-testid="short-term-loading"]').text()).toBe("加载中…");

    resolveFirst(mockResponse(makeShortTermResponse()));
    await flushPromises();
    expect(wrapper.get('[data-testid="short-term-version"]').text()).toBe("当前摘要版本 v2");

    sessionState.currentSessionId = 8;
    await wrapper.vm.$nextTick();
    await flushPromises();
    expect(String(fetchMock.mock.calls[1][0])).toBe("/api/memory/short-term?session_id=8");
    expect(wrapper.get('[data-testid="short-term-version"]').text()).toBe("当前摘要版本 v3");
    expect(wrapper.findAll('[data-testid="window-message"]')).toHaveLength(2);

    await wrapper.get('[data-testid="short-term-refresh"]').trigger("click");
    await flushPromises();
    expect(String(fetchMock.mock.calls[2][0])).toBe("/api/memory/short-term?session_id=8");

    const callCount = fetchMock.mock.calls.length;
    sessionState.currentSessionId = null;
    await wrapper.vm.$nextTick();
    expect(wrapper.get('[data-testid="short-term-no-session"]').text()).toBe(
      "请先在左侧选择或开始一个会话",
    );
    expect(fetchMock).toHaveBeenCalledTimes(callCount);
  });
});
