import { flushPromises, mount, type VueWrapper } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { SearchItem } from "../../api/types";
import { resetMemoryStore } from "../../state/memoryStore";
import { formatLocalDateTime, formatTimeRange } from "../../utils/format";
import SearchTab from "../tabs/SearchTab.vue";

function mockResponse(body: unknown, status = 200, statusText = ""): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText,
    text: async () => (body === null ? "" : JSON.stringify(body)),
  } as unknown as Response;
}

function makeSearchItem(overrides: Partial<SearchItem> = {}): SearchItem {
  return {
    pk: 1,
    kind: "chunk",
    text: "用户最近在玩 Balatro，周末喜欢去爬山",
    session_id: 3,
    turn_id: 7,
    created_at: Math.floor(new Date(2026, 11, 16, 10, 0, 0).getTime() / 1000),
    dense_cosine: 0.81234,
    bm25: 3.14159,
    bm25_raw: null,
    paths: ["dense", "sparse"],
    best_rank: 1,
    rrf: 0.032787,
    final: 0.04918,
    in_time_range: false,
    kept_by_floor: true,
    annotation: null,
    selected: true,
    ...overrides,
  };
}

describe("SearchTab", () => {
  let wrapper: VueWrapper | null = null;

  beforeEach(() => {
    resetMemoryStore();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    wrapper?.unmount();
    wrapper = null;
    resetMemoryStore();
    vi.unstubAllGlobals();
  });

  it("Enter 提交后展示结果头部、全部候选、分数与标记，长文可展开收起", async () => {
    const start = new Date(2026, 11, 15, 0, 0, 0);
    const end = new Date(2026, 11, 15, 23, 59, 59);
    const timeRange: [number, number] = [
      Math.floor(start.getTime() / 1000),
      Math.floor(end.getTime() / 1000),
    ];
    const longText = `${"这是一段很长的候选原文，用于验证展开收起功能。".repeat(8)}结尾`;
    const items = [
      makeSearchItem({
        pk: 11,
        kind: "chunk",
        selected: true,
        kept_by_floor: true,
        in_time_range: true,
        paths: ["dense", "sparse"],
        best_rank: 1,
      }),
      makeSearchItem({
        pk: 12,
        kind: "fact",
        text: longText,
        selected: false,
        kept_by_floor: false,
        dense_cosine: null,
        bm25: null,
        bm25_raw: 2.5,
        paths: ["sparse_raw"],
        best_rank: 4,
        rrf: 0.012345,
        final: 0.012345,
        annotation: "该轮部分信息已被后续否认/更新",
      }),
    ];
    const fetchMock = vi.fn().mockResolvedValue(
      mockResponse({
        query: "爬山",
        queries: ["爬山", "去爬山"],
        time_range: timeRange,
        items,
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(SearchTab);
    expect(wrapper.get(".hint-text").text()).toContain("手动搜索不触发改写、不写召回计数");

    await wrapper.get('[data-testid="search-input"]').setValue("爬山");
    await wrapper.get('[data-testid="search-input"]').trigger("keydown", { key: "Enter" });
    await flushPromises();

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0][0])).toBe(
      `/api/memory/search?q=${encodeURIComponent("爬山")}`,
    );

    expect(wrapper.get('[data-testid="search-query"]').text()).toBe("爬山");
    expect(wrapper.get('[data-testid="search-queries"]').text()).toBe("爬山 / 去爬山");
    expect(wrapper.get('[data-testid="search-time-range"]').text()).toBe(
      formatTimeRange(timeRange),
    );
    expect(wrapper.get('[data-testid="search-time-range"]').text()).not.toBe("无时间窗");
    expect(wrapper.get('[data-testid="search-counts"]').text()).toBe(
      "候选 2 条 · top-k 入选 1 条 · 未过门槛 1 条",
    );

    const cards = wrapper.findAll('[data-testid="search-recall-card"]');
    expect(cards).toHaveLength(2);
    expect(cards.map((card) => card.attributes("data-kind"))).toEqual(["chunk", "fact"]);
    expect(cards[0].attributes("data-selected")).toBe("true");
    expect(cards[0].attributes("data-kept-by-floor")).toBe("true");
    expect(cards[0].classes()).toContain("recall-card-selected");
    expect(cards[0].classes()).not.toContain("recall-card-rejected");
    expect(cards[1].attributes("data-selected")).toBe("false");
    expect(cards[1].attributes("data-kept-by-floor")).toBe("false");
    expect(cards[1].classes()).toContain("recall-card-rejected");
    expect(cards[1].classes()).not.toContain("recall-card-selected");

    expect(cards[0].text()).toContain("chunk 情景片段");
    expect(cards[1].text()).toContain("fact 档案事实");
    expect(cards[0].text()).toContain("时间窗内");
    expect(cards[0].text()).toContain("top-k 入选");
    expect(cards[0].text()).not.toContain("未过门槛");
    expect(cards[1].text()).toContain("未过门槛");
    expect(cards[1].text()).not.toContain("top-k 入选");
    expect(cards[1].text()).not.toContain("时间窗内");

    expect(cards[0].get('[data-score="dense"]').text()).toBe("0.8123");
    expect(cards[0].get('[data-score="bm25"]').text()).toBe("3.1416");
    expect(cards[0].get('[data-score="bm25_raw"]').text()).toBe("—");
    expect(cards[0].get('[data-score="rrf"]').text()).toBe("0.032787");
    expect(cards[0].get('[data-score="final"]').text()).toBe("0.049180");
    expect(cards[1].get('[data-score="dense"]').text()).toBe("—");
    expect(cards[1].get('[data-score="bm25"]').text()).toBe("—");
    expect(cards[1].get('[data-score="bm25_raw"]').text()).toBe("2.5000");

    expect(cards[0].get('[data-testid="recall-card-meta"]').text()).toContain("turn #7");
    expect(cards[0].get('[data-testid="recall-card-meta"]').text()).toContain("session #3");
    expect(cards[0].get('[data-testid="recall-card-meta"]').text()).toContain(
      formatLocalDateTime(items[0].created_at),
    );
    expect(cards[0].get('[data-testid="recall-paths"]').text()).toContain("dense / sparse");
    expect(cards[0].get('[data-testid="recall-best-rank"]').text()).toContain("1");
    expect(cards[1].get('[data-testid="recall-best-rank"]').text()).toContain("4");
    expect(cards[0].find('[data-testid="recall-card-annotation"]').exists()).toBe(false);
    expect(cards[1].get('[data-testid="recall-card-annotation"]').text()).toBe(
      "该轮部分信息已被后续否认/更新",
    );

    const longCard = cards[1];
    expect(longCard.get('[data-testid="recall-card-text"]').text()).toContain("…");
    expect(longCard.get('[data-testid="recall-card-text"]').text()).not.toBe(longText);
    const toggle = longCard.get('[data-testid="recall-text-toggle"]');
    expect(toggle.text()).toBe("展开全文");
    await toggle.trigger("click");
    expect(longCard.get('[data-testid="recall-card-text"]').text()).toBe(longText);
    expect(toggle.text()).toBe("收起");
    await toggle.trigger("click");
    expect(longCard.get('[data-testid="recall-card-text"]').text()).toContain("…");
  });

  it("time_range 为 null 显示无时间窗，无候选显示未找到候选", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(
        mockResponse({ query: "不存在", queries: ["不存在"], time_range: null, items: [] }),
      );
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(SearchTab);
    await wrapper.get('[data-testid="search-input"]').setValue("不存在");
    await wrapper.get("form").trigger("submit");
    await flushPromises();

    expect(wrapper.get('[data-testid="search-time-range"]').text()).toBe("无时间窗");
    expect(wrapper.get('[data-testid="search-counts"]').text()).toBe(
      "候选 0 条 · top-k 入选 0 条 · 未过门槛 0 条",
    );
    expect(wrapper.get('[data-testid="search-empty"]').text()).toBe("未找到候选");
    expect(wrapper.findAll('[data-testid="search-recall-card"]')).toHaveLength(0);
  });

  it("空串与纯空白不发请求并提示请输入检索词", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(SearchTab);
    const input = wrapper.get('[data-testid="search-input"]');
    await input.setValue("   ");
    await input.trigger("keydown", { key: "Enter" });
    await flushPromises();

    expect(fetchMock).not.toHaveBeenCalled();
    expect(wrapper.get('[data-testid="search-error"]').text()).toContain("请输入检索词");
    expect(wrapper.find('[data-testid="search-retry"]').exists()).toBe(false);

    await input.setValue("");
    await wrapper.get("form").trigger("submit");
    await flushPromises();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("请求中禁用输入与按钮并显示检索中", async () => {
    let resolveFetch!: (response: Response) => void;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(
        () =>
          new Promise<Response>((resolve) => {
            resolveFetch = resolve;
          }),
      ),
    );

    wrapper = mount(SearchTab);
    await wrapper.get('[data-testid="search-input"]').setValue("爬山");
    await wrapper.get("form").trigger("submit");
    await wrapper.vm.$nextTick();

    expect(wrapper.get('[data-testid="search-loading"]').text()).toBe("检索中…");
    expect(wrapper.get('[data-testid="search-input"]').attributes("disabled")).toBeDefined();
    expect(wrapper.get('[data-testid="search-button"]').attributes("disabled")).toBeDefined();

    resolveFetch(
      mockResponse({
        query: "爬山",
        queries: ["爬山"],
        time_range: null,
        items: [makeSearchItem()],
      }),
    );
    await flushPromises();

    expect(wrapper.find('[data-testid="search-loading"]').exists()).toBe(false);
    expect(wrapper.get('[data-testid="search-input"]').attributes("disabled")).toBeUndefined();
    expect(wrapper.get('[data-testid="search-button"]').attributes("disabled")).toBeUndefined();
    expect(wrapper.findAll('[data-testid="search-recall-card"]')).toHaveLength(1);
  });

  it("503 显示检索服务暂不可用，点击重试后成功渲染", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(mockResponse({ detail: "search unavailable" }, 503, "Service Unavailable"))
      .mockResolvedValueOnce(
        mockResponse({
          query: "爬山",
          queries: ["爬山"],
          time_range: null,
          items: [makeSearchItem()],
        }),
      );
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(SearchTab);
    await wrapper.get('[data-testid="search-input"]').setValue("爬山");
    await wrapper.get('[data-testid="search-input"]').trigger("keydown", { key: "Enter" });
    await flushPromises();

    expect(wrapper.get('[data-testid="search-error"]').text()).toContain("检索服务暂不可用");
    await wrapper.get('[data-testid="search-retry"]').trigger("click");
    await flushPromises();

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(String(fetchMock.mock.calls[1][0])).toBe(
      `/api/memory/search?q=${encodeURIComponent("爬山")}`,
    );
    expect(wrapper.find('[data-testid="search-error"]').exists()).toBe(false);
    expect(wrapper.findAll('[data-testid="search-recall-card"]')).toHaveLength(1);
  });

  it("422 显示后端 detail，网络错误显示可读提示并均可重试", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        mockResponse({ detail: "q 不能为空" }, 422, "Unprocessable Entity"),
      )
      .mockRejectedValueOnce(new TypeError("Failed to fetch"));
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(SearchTab);
    const input = wrapper.get('[data-testid="search-input"]');
    await input.setValue("爬山");
    await input.trigger("keydown", { key: "Enter" });
    await flushPromises();
    expect(wrapper.get('[data-testid="search-error"]').text()).toContain("q 不能为空");
    expect(wrapper.find('[data-testid="search-retry"]').exists()).toBe(true);

    await wrapper.get('[data-testid="search-retry"]').trigger("click");
    await flushPromises();
    expect(wrapper.get('[data-testid="search-error"]').text()).toContain(
      "无法连接后端服务，请检查网络或后端是否启动",
    );
    expect(wrapper.find('[data-testid="search-retry"]').exists()).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});
