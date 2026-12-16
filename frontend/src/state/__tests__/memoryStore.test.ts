import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { FactItem, FactStatus } from "../../api/types";
import { statusLabel } from "../../utils/format";
import {
  memoryState,
  refreshProfile,
  refreshReflection,
  refreshShortTerm,
  resetMemoryStore,
  runSearch,
  setProfileFilter,
  withdrawFact,
} from "../memoryStore";

function mockResponse(body: unknown, status = 200, statusText = ""): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText,
    text: async () => (body === null ? "" : JSON.stringify(body)),
  } as unknown as Response;
}

function makeFact(id: number, status: FactStatus, overrides: Partial<FactItem> = {}): FactItem {
  return {
    id,
    subject: "user",
    predicate: "name",
    object: "小明",
    text: `用户 名字 小明 ${id}`,
    status,
    retracted_at: status === "retracted" ? "2026-12-16T10:00:00+08:00" : null,
    supersedes_id: null,
    evidence_turn_id: 1,
    evidence_quote: "证据",
    created_at: "2026-12-16T10:00:00+08:00",
    updated_at: "2026-12-16T10:00:00+08:00",
    last_confirmed_at: "2026-12-16T10:00:00+08:00",
    last_recalled_at: null,
    confirm_count: 1,
    recall_count: 0,
    ...overrides,
  };
}

describe("memoryStore profile", () => {
  beforeEach(() => {
    resetMemoryStore();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    resetMemoryStore();
    vi.unstubAllGlobals();
  });

  it("refreshProfile 默认加载全部状态并保持服务端顺序", async () => {
    const items = [
      makeFact(3, "active"),
      makeFact(2, "superseded"),
      makeFact(1, "retracted"),
    ];
    const fetchMock = vi.fn().mockResolvedValue(mockResponse({ items }));
    vi.stubGlobal("fetch", fetchMock);

    await refreshProfile();

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0][0])).toBe("/api/memory/profile");
    expect(memoryState.profileFilter).toBe("all");
    expect(memoryState.profileItems.map((item) => item.id)).toEqual([3, 2, 1]);
    expect(memoryState.profileLoading).toBe(false);
    expect(memoryState.profileError).toBeNull();
  });

  it("setProfileFilter 带 status 参数重新请求并清空旧列表", async () => {
    const fetchMock = vi
      .fn()
      .mockImplementation(async (url: string) =>
        url.includes("status=retracted")
          ? mockResponse({ items: [makeFact(1, "retracted")] })
          : mockResponse({ items: [] }),
      );
    vi.stubGlobal("fetch", fetchMock);

    await setProfileFilter("retracted");

    expect(String(fetchMock.mock.calls[0][0])).toBe("/api/memory/profile?status=retracted");
    expect(memoryState.profileFilter).toBe("retracted");
    expect(memoryState.profileItems.map((item) => item.id)).toEqual([1]);
  });

  it("迟到的旧筛选响应不会覆盖新筛选结果", async () => {
    let resolveFirst!: (response: Response) => void;
    let resolveSecond!: (response: Response) => void;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("status=active")) {
          return new Promise<Response>((resolve) => {
            resolveFirst = resolve;
          });
        }
        return new Promise<Response>((resolve) => {
          resolveSecond = resolve;
        });
      }),
    );

    const first = refreshProfile("active");
    const second = refreshProfile("retracted");
    resolveSecond(mockResponse({ items: [makeFact(1, "retracted")] }));
    await second;
    expect(memoryState.profileItems.map((item) => item.id)).toEqual([1]);

    resolveFirst(mockResponse({ items: [makeFact(3, "active")] }));
    await first;
    expect(memoryState.profileFilter).toBe("retracted");
    expect(memoryState.profileItems.map((item) => item.id)).toEqual([1]);
    expect(memoryState.profileLoading).toBe(false);
  });

  it("加载失败记录错误文案，重试成功后清除", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(mockResponse({ detail: "数据库不可用" }, 500, "Internal Server Error"))
      .mockResolvedValueOnce(mockResponse({ items: [makeFact(1, "active")] }));
    vi.stubGlobal("fetch", fetchMock);

    await refreshProfile();
    expect(memoryState.profileError).toBe("数据库不可用");
    expect(memoryState.profileLoading).toBe(false);
    expect(memoryState.profileItems).toEqual([]);

    await refreshProfile();
    expect(memoryState.profileError).toBeNull();
    expect(memoryState.profileItems).toHaveLength(1);
  });

  it("withdrawFact 成功后原地替换为返回的 retracted 行", async () => {
    memoryState.profileItems = [makeFact(1, "active"), makeFact(2, "superseded")];
    const updated = makeFact(1, "retracted", {
      retracted_at: "2026-12-16T11:00:00+08:00",
    });
    const fetchMock = vi.fn().mockResolvedValue(mockResponse(updated));
    vi.stubGlobal("fetch", fetchMock);

    const result = await withdrawFact(1);

    expect(result).toEqual({ ok: true, item: updated });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0][0])).toBe("/api/memory/profile/1");
    expect((fetchMock.mock.calls[0][1] as RequestInit).method).toBe("DELETE");
    expect(memoryState.profileItems.map((item) => item.id)).toEqual([1, 2]);
    expect(memoryState.profileItems[0].status).toBe("retracted");
    expect(memoryState.profileItems[0].retracted_at).toBe("2026-12-16T11:00:00+08:00");
  });

  it("active 筛选下撤回成功后从当前列表移除该卡片", async () => {
    memoryState.profileFilter = "active";
    memoryState.profileItems = [makeFact(1, "active"), makeFact(2, "active")];
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(mockResponse(makeFact(1, "retracted"))));

    const result = await withdrawFact(1);

    expect(result.ok).toBe(true);
    expect(memoryState.profileItems.map((item) => item.id)).toEqual([2]);
  });

  it("撤回成功会作废在途的旧列表刷新，避免旧 active 行覆盖结果", async () => {
    memoryState.profileItems = [makeFact(1, "active")];
    let resolveRefresh!: (response: Response) => void;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((_url: string, init?: RequestInit) => {
        if (init?.method === "DELETE") {
          return Promise.resolve(mockResponse(makeFact(1, "retracted")));
        }
        return new Promise<Response>((resolve) => {
          resolveRefresh = resolve;
        });
      }),
    );

    const refreshPromise = refreshProfile();
    const result = await withdrawFact(1);
    expect(result.ok).toBe(true);
    expect(memoryState.profileItems[0].status).toBe("retracted");

    resolveRefresh(mockResponse({ items: [makeFact(1, "active")] }));
    await refreshPromise;
    expect(memoryState.profileItems[0].status).toBe("retracted");
    expect(memoryState.profileLoading).toBe(false);
  });

  it.each([409, 404])("withdrawFact 遇到 %s 提示状态已变化并刷新列表", async (status) => {
    memoryState.profileItems = [makeFact(1, "active")];
    const fetchMock = vi.fn().mockImplementation((_url: string, init?: RequestInit) => {
      if (init?.method === "DELETE") {
        return Promise.resolve(mockResponse({ detail: "fact not active" }, status, "Conflict"));
      }
      return Promise.resolve(mockResponse({ items: [] }));
    });
    vi.stubGlobal("fetch", fetchMock);

    const result = await withdrawFact(1);

    expect(result).toEqual({
      ok: false,
      conflict: true,
      message: "该事实状态已变化，已刷新列表",
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(String(fetchMock.mock.calls[1][0])).toBe("/api/memory/profile");
    expect(memoryState.profileItems).toEqual([]);
  });

  it("withdrawFact 网络错误返回可读错误且不改列表", async () => {
    memoryState.profileItems = [makeFact(1, "active")];
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));

    const result = await withdrawFact(1);

    expect(result).toEqual({
      ok: false,
      conflict: false,
      message: "无法连接后端服务，请检查网络或后端是否启动",
    });
    expect(memoryState.profileItems).toHaveLength(1);
    expect(memoryState.profileItems[0].status).toBe("active");
  });

  it("statusLabel 映射三种状态并原样返回未知值", () => {
    expect(statusLabel("active")).toBe("有效");
    expect(statusLabel("superseded")).toBe("已替代");
    expect(statusLabel("retracted")).toBe("已撤回");
    expect(statusLabel("paused")).toBe("paused");
  });
});

describe("memoryStore search", () => {
  beforeEach(() => {
    resetMemoryStore();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    resetMemoryStore();
    vi.unstubAllGlobals();
  });

  it("空查询不发请求并设置请输入检索词", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    await runSearch("   ");

    expect(fetchMock).not.toHaveBeenCalled();
    expect(memoryState.searchError).toBe("请输入检索词");
    expect(memoryState.searchLastQuery).toBe("");
    expect(memoryState.searchResult).toBeNull();
  });

  it("runSearch 成功保存结果，503/422/网络错误映射不同文案", async () => {
    const result = { query: "爬山", queries: ["爬山"], time_range: null, items: [] };
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(mockResponse(result))
      .mockResolvedValueOnce(mockResponse({ detail: "search unavailable" }, 503, "Service Unavailable"))
      .mockResolvedValueOnce(mockResponse({ detail: "q 不能为空" }, 422, "Unprocessable Entity"))
      .mockRejectedValueOnce(new TypeError("Failed to fetch"));
    vi.stubGlobal("fetch", fetchMock);

    await runSearch("  爬山 ");
    expect(memoryState.searchLastQuery).toBe("爬山");
    expect(String(fetchMock.mock.calls[0][0])).toBe(
      `/api/memory/search?q=${encodeURIComponent("爬山")}`,
    );
    expect(memoryState.searchResult).toEqual(result);
    expect(memoryState.searchError).toBeNull();

    await runSearch("爬山");
    expect(memoryState.searchError).toBe("检索服务暂不可用");
    expect(memoryState.searchResult).toBeNull();

    await runSearch("爬山");
    expect(memoryState.searchError).toBe("q 不能为空");

    await runSearch("爬山");
    expect(memoryState.searchError).toBe("无法连接后端服务，请检查网络或后端是否启动");
    expect(memoryState.searchLoading).toBe(false);
  });

  it("迟到的旧搜索响应不会覆盖新搜索", async () => {
    let resolveFirst!: (response: Response) => void;
    let resolveSecond!: (response: Response) => void;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes(encodeURIComponent("旧词"))) {
          return new Promise<Response>((resolve) => {
            resolveFirst = resolve;
          });
        }
        return new Promise<Response>((resolve) => {
          resolveSecond = resolve;
        });
      }),
    );

    const first = runSearch("旧词");
    const second = runSearch("新词");
    resolveSecond(mockResponse({ query: "新词", queries: ["新词"], time_range: null, items: [] }));
    await second;
    expect(memoryState.searchResult?.query).toBe("新词");

    resolveFirst(mockResponse({ query: "旧词", queries: ["旧词"], time_range: null, items: [] }));
    await first;
    expect(memoryState.searchResult?.query).toBe("新词");
    expect(memoryState.searchLoading).toBe(false);
  });
});

describe("memoryStore shortTerm/reflection", () => {
  beforeEach(() => {
    resetMemoryStore();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    resetMemoryStore();
    vi.unstubAllGlobals();
  });

  it("refreshShortTerm 成功/404/stale 会话响应处理", async () => {
    let resolveFirst!: (response: Response) => void;
    let resolveSecond!: (response: Response) => void;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("session_id=1")) {
          return new Promise<Response>((resolve) => {
            resolveFirst = resolve;
          });
        }
        if (url.includes("session_id=2")) {
          return new Promise<Response>((resolve) => {
            resolveSecond = resolve;
          });
        }
        return Promise.resolve(mockResponse({ detail: "session not found" }, 404, "Not Found"));
      }),
    );

    const first = refreshShortTerm(1);
    const second = refreshShortTerm(2);
    resolveSecond(
      mockResponse({ session_id: 2, window: [], summary: null, summary_version: null }),
    );
    await second;
    expect(memoryState.shortTermSessionId).toBe(2);
    expect(memoryState.shortTermData?.session_id).toBe(2);

    resolveFirst(mockResponse({ session_id: 1, window: [], summary: null, summary_version: 9 }));
    await first;
    expect(memoryState.shortTermSessionId).toBe(2);
    expect(memoryState.shortTermData?.session_id).toBe(2);
    expect(memoryState.shortTermLoading).toBe(false);

    await refreshShortTerm(9);
    expect(memoryState.shortTermError).toBe("会话不存在");
    expect(memoryState.shortTermData).toBeNull();
  });

  it("refreshReflection 成功/404/stale 会话响应处理", async () => {
    let resolveFirst!: (response: Response) => void;
    let resolveSecond!: (response: Response) => void;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.includes("session_id=1")) {
          return new Promise<Response>((resolve) => {
            resolveFirst = resolve;
          });
        }
        if (url.includes("session_id=2")) {
          return new Promise<Response>((resolve) => {
            resolveSecond = resolve;
          });
        }
        return Promise.resolve(mockResponse({ detail: "session not found" }, 404, "Not Found"));
      }),
    );

    const first = refreshReflection(1);
    const second = refreshReflection(2);
    resolveSecond(mockResponse({ session_id: 2, latest: null, versions: [] }));
    await second;
    expect(memoryState.reflectionSessionId).toBe(2);
    expect(memoryState.reflectionData?.session_id).toBe(2);

    resolveFirst(mockResponse({ session_id: 1, latest: null, versions: [] }));
    await first;
    expect(memoryState.reflectionSessionId).toBe(2);
    expect(memoryState.reflectionData?.session_id).toBe(2);
    expect(memoryState.reflectionLoading).toBe(false);

    await refreshReflection(9);
    expect(memoryState.reflectionError).toBe("会话不存在");
    expect(memoryState.reflectionData).toBeNull();
  });
});
