import { flushPromises, mount, type VueWrapper } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { ReflectionResponse, ReflectionVersion } from "../../api/types";
import { resetMemoryStore, refreshReflection } from "../../state/memoryStore";
import { resetSessionStore, sessionState } from "../../state/sessionStore";
import { formatLocalDateTime } from "../../utils/format";
import ReflectionTab from "../tabs/ReflectionTab.vue";

function mockResponse(body: unknown, status = 200, statusText = ""): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText,
    text: async () => (body === null ? "" : JSON.stringify(body)),
  } as unknown as Response;
}

function makeVersion(version: number, overrides: Partial<ReflectionVersion> = {}): ReflectionVersion {
  return {
    id: 100 + version,
    version,
    range_start: 1,
    range_end: version * 2,
    content: `第${version}版画像第一行\n第${version}版画像第二行`,
    stale: false,
    stale_reason: null,
    created_at: `2026-12-16T1${version}:00:00+08:00`,
    ...overrides,
  };
}

function makeReflectionResponse(overrides: Partial<ReflectionResponse> = {}): ReflectionResponse {
  const v3 = makeVersion(3, {
    range_start: 1,
    range_end: 10,
    content: "最新画像第一行\n最新画像第二行",
    stale: true,
    stale_reason: 88,
  });
  const v2 = makeVersion(2, {
    range_start: 1,
    range_end: 5,
    content: "第二版画像\n第二版第二行",
    stale: true,
    stale_reason: 77,
  });
  const v1 = makeVersion(1, { range_start: 1, range_end: 3, content: "第一版画像\n第一版第二行" });
  return { session_id: 3, latest: v3, versions: [v3, v2, v1], ...overrides };
}

describe("ReflectionTab", () => {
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

    wrapper = mount(ReflectionTab);
    await flushPromises();

    expect(fetchMock).not.toHaveBeenCalled();
    expect(wrapper.get('[data-testid="reflection-no-session"]').text()).toBe(
      "请先在左侧选择或开始一个会话",
    );
    expect(wrapper.get('[data-testid="reflection-refresh"]').attributes("disabled")).toBeDefined();
  });

  it("最新版置顶展开带 stale 警示，历史版本按序折叠可展开查看内容与 stale_reason", async () => {
    sessionState.currentSessionId = 3;
    const fetchMock = vi.fn().mockResolvedValue(mockResponse(makeReflectionResponse()));
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(ReflectionTab);
    await flushPromises();

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0][0])).toBe("/api/memory/reflection?session_id=3");

    expect(wrapper.get('[data-testid="reflection-latest-version"]').text()).toBe("v3");
    expect(wrapper.get('[data-testid="reflection-latest-range"]').text()).toContain("1–10");
    expect(wrapper.get('[data-testid="reflection-latest-time"]').text()).toBe(
      formatLocalDateTime("2026-12-16T13:00:00+08:00"),
    );
    const latestContent = wrapper.get('[data-testid="reflection-latest-content"]').element.textContent ?? "";
    expect(latestContent).toContain("最新画像第一行");
    expect(latestContent).toContain("最新画像第二行");
    expect(latestContent).toContain("\n");
    expect(wrapper.get('[data-testid="reflection-latest-stale"]').text()).toBe(
      "摘要已失效，等待重算（原因 fact #88）",
    );

    const historyItems = wrapper.findAll('[data-testid="reflection-history-item"]');
    expect(historyItems).toHaveLength(2);
    expect(historyItems.map((item) => item.attributes("data-version"))).toEqual(["2", "1"]);
    expect(historyItems[0].text()).toContain("版本 v2");
    expect(historyItems[0].text()).toContain("覆盖区间 1–5");
    expect(historyItems[0].text()).toContain("失效");
    expect(historyItems[1].text()).toContain("版本 v1");
    expect(historyItems[1].text()).toContain("覆盖区间 1–3");
    expect(historyItems[1].text()).not.toContain("失效");
    expect(wrapper.findAll('[data-testid="reflection-history-body"]')).toHaveLength(0);

    await historyItems[0].get('[data-testid="reflection-history-toggle"]').trigger("click");
    expect(wrapper.findAll('[data-testid="reflection-history-body"]')).toHaveLength(1);
    const v2Body = historyItems[0].get('[data-testid="reflection-history-body"]');
    expect(v2Body.text()).toContain("第二版画像");
    expect(v2Body.text()).toContain("第二版第二行");
    expect(v2Body.get('[data-testid="reflection-history-stale-reason"]').text()).toBe(
      "stale_reason：77",
    );
    expect(v2Body.get('[data-testid="reflection-history-stale-warning"]').text()).toBe(
      "摘要已失效，等待重算（原因 fact #77）",
    );

    await historyItems[1].get('[data-testid="reflection-history-toggle"]').trigger("click");
    const v1Body = historyItems[1].get('[data-testid="reflection-history-body"]');
    expect(v1Body.text()).toContain("第一版画像");
    expect(v1Body.text()).toContain("第一版第二行");
    expect(v1Body.get('[data-testid="reflection-history-stale-reason"]').text()).toBe(
      "stale_reason：—",
    );
    expect(v1Body.find('[data-testid="reflection-history-stale-warning"]').exists()).toBe(false);

    await historyItems[0].get('[data-testid="reflection-history-toggle"]').trigger("click");
    expect(historyItems[0].find('[data-testid="reflection-history-body"]').exists()).toBe(false);
    expect(historyItems[1].find('[data-testid="reflection-history-body"]').exists()).toBe(true);
  });

  it("其他会话的刷新错误不会串到当前会话面板", async () => {
    sessionState.currentSessionId = 3;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("session_id=8")) {
          return Promise.resolve(mockResponse({ detail: "session not found" }, 404, "Not Found"));
        }
        return Promise.resolve(mockResponse(makeReflectionResponse()));
      }),
    );

    wrapper = mount(ReflectionTab);
    await flushPromises();
    expect(wrapper.get('[data-testid="reflection-latest-version"]').text()).toBe("v3");

    await refreshReflection(8);
    await flushPromises();
    expect(wrapper.find('[data-testid="reflection-error"]').exists()).toBe(false);
    expect(wrapper.text()).not.toContain("会话不存在");

    sessionState.currentSessionId = 8;
    await wrapper.vm.$nextTick();
    await flushPromises();
    expect(wrapper.get('[data-testid="reflection-error"]').text()).toContain("会话不存在");
  });

  it("无版本时显示空态", async () => {
    sessionState.currentSessionId = 3;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(mockResponse({ session_id: 3, latest: null, versions: [] })),
    );

    wrapper = mount(ReflectionTab);
    await flushPromises();

    expect(wrapper.get('[data-testid="reflection-empty"]').text()).toBe(
      "暂无反思画像（每 10 轮生成）",
    );
    expect(wrapper.find('[data-testid="reflection-latest"]').exists()).toBe(false);
  });

  it("404 显示会话不存在，失败可重试，切换会话重新请求并重置展开状态", async () => {
    sessionState.currentSessionId = 4;
    const session4 = {
      session_id: 4,
      latest: makeVersion(1, { id: 401, content: "会话四画像", stale: false }),
      versions: [
        makeVersion(2, { id: 402, content: "会话四旧版", stale: false }),
        makeVersion(1, { id: 401, content: "会话四画像", stale: false }),
      ],
    };
    const session6 = {
      session_id: 6,
      latest: makeVersion(4, { id: 601, content: "会话六画像", stale: false }),
      versions: [makeVersion(4, { id: 601, content: "会话六画像", stale: false })],
    };
    let calls = 0;
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      calls += 1;
      if (url.includes("session_id=4")) {
        if (calls === 1) {
          return Promise.resolve(mockResponse({ detail: "服务异常" }, 500, "Internal Server Error"));
        }
        return Promise.resolve(mockResponse(session4));
      }
      if (url.includes("session_id=6")) {
        return Promise.resolve(mockResponse(session6));
      }
      return Promise.resolve(mockResponse({ detail: "session not found" }, 404, "Not Found"));
    });
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(ReflectionTab);
    await flushPromises();
    expect(wrapper.get('[data-testid="reflection-error"]').text()).toContain("服务异常");

    await wrapper.get('[data-testid="reflection-retry"]').trigger("click");
    await flushPromises();
    expect(wrapper.find('[data-testid="reflection-error"]').exists()).toBe(false);
    expect(wrapper.get('[data-testid="reflection-latest-content"]').text()).toContain("会话四画像");

    await wrapper.get('[data-testid="reflection-history-toggle"]').trigger("click");
    expect(wrapper.find('[data-testid="reflection-history-body"]').exists()).toBe(true);

    sessionState.currentSessionId = 6;
    await wrapper.vm.$nextTick();
    await flushPromises();
    expect(String(fetchMock.mock.calls.at(-1)?.[0])).toBe("/api/memory/reflection?session_id=6");
    expect(wrapper.get('[data-testid="reflection-latest-content"]').text()).toContain("会话六画像");
    expect(wrapper.find('[data-testid="reflection-history-body"]').exists()).toBe(false);

    await wrapper.get('[data-testid="reflection-refresh"]').trigger("click");
    await flushPromises();
    expect(String(fetchMock.mock.calls.at(-1)?.[0])).toBe("/api/memory/reflection?session_id=6");

    fetchMock.mockResolvedValueOnce(mockResponse({ detail: "session not found" }, 404, "Not Found"));
    sessionState.currentSessionId = 9;
    await wrapper.vm.$nextTick();
    await flushPromises();
    expect(wrapper.get('[data-testid="reflection-error"]').text()).toContain("会话不存在");
  });
});
