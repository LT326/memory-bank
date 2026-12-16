import { flushPromises, mount, type VueWrapper } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { FactItem, FactStatus } from "../../api/types";
import { formatLocalDateTime } from "../../utils/format";
import { resetMemoryStore } from "../../state/memoryStore";
import ProfileTab from "../tabs/ProfileTab.vue";

function mockResponse(body: unknown, status = 200, statusText = ""): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText,
    text: async () => (body === null ? "" : JSON.stringify(body)),
  } as unknown as Response;
}

function makeFact(id: number, status: FactStatus, overrides: Partial<FactItem> = {}): FactItem {
  const base: FactItem = {
    id,
    subject: "user",
    predicate: "name",
    object: "小明",
    text: `用户 名字 小明 ${id}`,
    status,
    retracted_at: status === "retracted" ? "2026-12-16T11:30:00+08:00" : null,
    supersedes_id: null,
    evidence_turn_id: 42,
    evidence_quote: `证据原句 ${id}`,
    created_at: "2026-12-16T10:00:00+08:00",
    updated_at: "2026-12-16T10:05:00+08:00",
    last_confirmed_at: "2026-12-16T10:01:00+08:00",
    last_recalled_at: null,
    confirm_count: 2,
    recall_count: 1,
  };
  return { ...base, ...overrides };
}

describe("ProfileTab", () => {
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

  it("渲染三种状态：active 默认展开详情，其余灰显折叠且可展开看证据", async () => {
    const facts = [
      makeFact(3, "active", { evidence_quote: "我叫小明" }),
      makeFact(2, "superseded", { evidence_quote: "我住在杭州" }),
      makeFact(1, "retracted", { evidence_quote: "我喜欢吃苹果" }),
    ];
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(mockResponse({ items: facts })));

    wrapper = mount(ProfileTab);
    await flushPromises();

    const cards = wrapper.findAll('[data-testid="fact-card"]');
    expect(cards).toHaveLength(3);
    expect(cards.map((card) => card.attributes("data-status"))).toEqual([
      "active",
      "superseded",
      "retracted",
    ]);
    expect(cards.map((card) => card.get('[data-testid="fact-status"]').text())).toEqual([
      "有效",
      "已替代",
      "已撤回",
    ]);

    const activeCard = cards[0];
    expect(activeCard.classes()).not.toContain("fact-card-inactive");
    expect(activeCard.find('[data-testid="fact-details"]').exists()).toBe(true);
    expect(activeCard.get('[data-field="evidence_quote"]').text()).toBe("我叫小明");
    expect(activeCard.get('[data-field="created_at"]').text()).toBe(
      formatLocalDateTime(facts[0].created_at),
    );
    expect(activeCard.get('[data-field="last_recalled_at"]').text()).toBe("—");
    expect(activeCard.get('[data-field="retracted_at"]').text()).toBe("—");
    expect(activeCard.get('[data-field="supersedes_id"]').text()).toBe("—");

    const supersededCard = cards[1];
    expect(supersededCard.classes()).toContain("fact-card-inactive");
    expect(supersededCard.find('[data-testid="fact-details"]').exists()).toBe(false);
    expect(supersededCard.find('[data-testid="delete-button"]').exists()).toBe(false);
    await supersededCard.get('[data-testid="fact-toggle"]').trigger("click");
    expect(supersededCard.get('[data-field="evidence_quote"]').text()).toBe("我住在杭州");

    const retractedCard = cards[2];
    expect(retractedCard.classes()).toContain("fact-card-inactive");
    expect(retractedCard.find('[data-testid="delete-button"]').exists()).toBe(false);
    await retractedCard.get('[data-testid="fact-toggle"]').trigger("click");
    expect(retractedCard.get('[data-field="evidence_quote"]').text()).toBe("我喜欢吃苹果");
    expect(retractedCard.get('[data-field="retracted_at"]').text()).toBe(
      formatLocalDateTime(facts[2].retracted_at),
    );
  });

  it("筛选切换请求带 status 参数并更新卡片数量", async () => {
    const all = [
      makeFact(3, "active"),
      makeFact(2, "superseded"),
      makeFact(1, "retracted"),
    ];
    const fetchMock = vi.fn().mockImplementation(async (url: string) => {
      if (url === "/api/memory/profile?status=retracted") {
        return mockResponse({ items: [all[2]] });
      }
      if (url === "/api/memory/profile?status=active") {
        return mockResponse({ items: [all[0]] });
      }
      return mockResponse({ items: all });
    });
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(ProfileTab);
    await flushPromises();
    expect(wrapper.findAll('[data-testid="fact-card"]')).toHaveLength(3);

    await wrapper.get('[data-testid="profile-filter-retracted"]').trigger("click");
    await flushPromises();
    expect(String(fetchMock.mock.calls[1][0])).toBe("/api/memory/profile?status=retracted");
    let cards = wrapper.findAll('[data-testid="fact-card"]');
    expect(cards).toHaveLength(1);
    expect(cards[0].attributes("data-status")).toBe("retracted");

    await wrapper.get('[data-testid="profile-filter-active"]').trigger("click");
    await flushPromises();
    expect(String(fetchMock.mock.calls[2][0])).toBe("/api/memory/profile?status=active");
    cards = wrapper.findAll('[data-testid="fact-card"]');
    expect(cards).toHaveLength(1);
    expect(cards[0].attributes("data-status")).toBe("active");

    await wrapper.get('[data-testid="profile-filter-all"]').trigger("click");
    await flushPromises();
    expect(String(fetchMock.mock.calls[3][0])).toBe("/api/memory/profile");
    expect(wrapper.findAll('[data-testid="fact-card"]')).toHaveLength(3);
  });

  it("撤回需内联二次确认：取消不发请求，确认后原地替换为已撤回灰显卡片", async () => {
    const active = makeFact(1, "active");
    const superseded = makeFact(2, "superseded");
    const updated = makeFact(1, "retracted", {
      retracted_at: "2026-12-16T12:00:00+08:00",
    });
    const fetchMock = vi.fn().mockImplementation(async (_url: string, init?: RequestInit) => {
      if (init?.method === "DELETE") {
        return mockResponse(updated);
      }
      return mockResponse({ items: [active, superseded] });
    });
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(ProfileTab);
    await flushPromises();
    const card = wrapper.get('[data-testid="fact-card"][data-fact-id="1"]');

    await card.get('[data-testid="delete-button"]').trigger("click");
    expect(card.find('[data-testid="confirm-delete"]').exists()).toBe(true);
    expect(card.find('[data-testid="cancel-delete"]').exists()).toBe(true);

    await card.get('[data-testid="cancel-delete"]').trigger("click");
    expect(card.find('[data-testid="confirm-delete"]').exists()).toBe(false);
    expect(card.find('[data-testid="delete-button"]').exists()).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await card.get('[data-testid="delete-button"]').trigger("click");
    await card.get('[data-testid="confirm-delete"]').trigger("click");
    await flushPromises();

    expect(fetchMock).toHaveBeenCalledTimes(2);
    const [url, init] = fetchMock.mock.calls[1] as [string, RequestInit];
    expect(url).toBe("/api/memory/profile/1");
    expect(init.method).toBe("DELETE");

    const updatedCard = wrapper.get('[data-testid="fact-card"][data-fact-id="1"]');
    expect(updatedCard.attributes("data-status")).toBe("retracted");
    expect(updatedCard.classes()).toContain("fact-card-inactive");
    expect(updatedCard.get('[data-testid="fact-status"]').text()).toBe("已撤回");
    expect(updatedCard.find('[data-testid="delete-button"]').exists()).toBe(false);
    expect(updatedCard.find('[data-testid="fact-details"]').exists()).toBe(false);
    await updatedCard.get('[data-testid="fact-toggle"]').trigger("click");
    expect(updatedCard.get('[data-field="retracted_at"]').text()).toBe(
      formatLocalDateTime(updated.retracted_at),
    );
    expect(wrapper.get('[data-testid="profile-notice"]').text()).toBe("已撤回该事实");
  });

  it.each([409, 404])("撤回遇到 %s 显示状态已变化并刷新列表", async (status) => {
    let getCalls = 0;
    const fetchMock = vi.fn().mockImplementation(async (_url: string, init?: RequestInit) => {
      if (init?.method === "DELETE") {
        return mockResponse({ detail: "fact not active" }, status, "Conflict");
      }
      getCalls += 1;
      return mockResponse({ items: getCalls === 1 ? [makeFact(1, "active")] : [] });
    });
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(ProfileTab);
    await flushPromises();
    await wrapper.get('[data-testid="delete-button"]').trigger("click");
    await wrapper.get('[data-testid="confirm-delete"]').trigger("click");
    await flushPromises();

    expect(wrapper.get('[data-testid="profile-notice"]').text()).toBe(
      "该事实状态已变化，已刷新列表",
    );
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(String(fetchMock.mock.calls[2][0])).toBe("/api/memory/profile");
    expect(wrapper.findAll('[data-testid="fact-card"]')).toHaveLength(0);
    expect(wrapper.get('[data-testid="profile-empty"]').text()).toBe("暂无档案事实");
  });

  it("撤回网络错误显示可读错误，按钮可重试成功", async () => {
    const active = makeFact(1, "active");
    const updated = makeFact(1, "retracted");
    let deleteCalls = 0;
    const fetchMock = vi.fn().mockImplementation(async (_url: string, init?: RequestInit) => {
      if (init?.method === "DELETE") {
        deleteCalls += 1;
        if (deleteCalls === 1) {
          throw new TypeError("Failed to fetch");
        }
        return mockResponse(updated);
      }
      return mockResponse({ items: [active] });
    });
    vi.stubGlobal("fetch", fetchMock);

    wrapper = mount(ProfileTab);
    await flushPromises();
    await wrapper.get('[data-testid="delete-button"]').trigger("click");
    await wrapper.get('[data-testid="confirm-delete"]').trigger("click");
    await flushPromises();

    expect(wrapper.get('[data-testid="profile-action-error"]').text()).toBe(
      "无法连接后端服务，请检查网络或后端是否启动",
    );
    const card = wrapper.get('[data-testid="fact-card"][data-fact-id="1"]');
    expect(card.find('[data-testid="confirm-delete"]').exists()).toBe(true);
    expect(card.get('[data-testid="confirm-delete"]').attributes("disabled")).toBeUndefined();

    await card.get('[data-testid="confirm-delete"]').trigger("click");
    await flushPromises();
    expect(wrapper.find('[data-testid="profile-action-error"]').exists()).toBe(false);
    expect(
      wrapper.get('[data-testid="fact-card"][data-fact-id="1"]').attributes("data-status"),
    ).toBe("retracted");
  });

  it("未知状态原样显示并带 status-unknown 样式", async () => {
    const weird = makeFact(1, "active", {
      status: "paused" as FactStatus,
      text: "未知状态事实",
    });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(mockResponse({ items: [weird] })));

    wrapper = mount(ProfileTab);
    await flushPromises();

    const card = wrapper.get('[data-testid="fact-card"]');
    expect(card.attributes("data-status")).toBe("paused");
    const badge = card.get('[data-testid="fact-status"]');
    expect(badge.text()).toBe("paused");
    expect(badge.classes()).toContain("status-unknown");
  });

  it("空态与加载失败重试", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(mockResponse({ items: [] })));
    wrapper = mount(ProfileTab);
    await flushPromises();
    expect(wrapper.get('[data-testid="profile-empty"]').text()).toBe("暂无档案事实");
    wrapper.unmount();

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(mockResponse({ detail: "服务异常" }, 500, "Internal Server Error"))
      .mockResolvedValueOnce(mockResponse({ items: [makeFact(1, "active")] }));
    vi.stubGlobal("fetch", fetchMock);
    resetMemoryStore();

    wrapper = mount(ProfileTab);
    await flushPromises();
    expect(wrapper.get('[data-testid="profile-error"]').text()).toContain("服务异常");

    await wrapper.get('[data-testid="profile-retry"]').trigger("click");
    await flushPromises();
    expect(wrapper.find('[data-testid="profile-error"]').exists()).toBe(false);
    expect(wrapper.findAll('[data-testid="fact-card"]')).toHaveLength(1);
  });
});
