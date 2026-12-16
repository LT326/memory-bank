import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError, apiFetch } from "../http";

function jsonResponse(body: unknown, init: ResponseInit = {}): Response {
  return new Response(JSON.stringify(body), {
    status: init.status ?? 200,
    statusText: init.statusText ?? "",
    headers: { "Content-Type": "application/json", ...(init.headers ?? {}) },
  });
}

describe("apiFetch", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("解析成功响应并设置默认请求头", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ items: [1, 2] }));
    vi.stubGlobal("fetch", fetchMock);

    const result = await apiFetch<{ items: number[] }>("/api/sessions");

    expect(result).toEqual({ items: [1, 2] });
    const [path, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(path).toBe("/api/sessions");
    const headers = new Headers(init.headers);
    expect(headers.get("Accept")).toBe("application/json");
    expect(headers.get("Content-Type")).toBeNull();
  });

  it("带 body 时补 Content-Type，且不覆盖调用方头", async () => {
    const fetchMock = vi.fn().mockImplementation(async () => jsonResponse({ ok: true }));
    vi.stubGlobal("fetch", fetchMock);

    await apiFetch("/api/chat", { method: "POST", body: "{}" });
    let headers = new Headers((fetchMock.mock.calls[0] as [string, RequestInit])[1].headers);
    expect(headers.get("Content-Type")).toBe("application/json");

    fetchMock.mockClear();
    await apiFetch("/api/chat", {
      method: "POST",
      body: "{}",
      headers: { "Content-Type": "application/vnd.test+json", Accept: "text/event-stream" },
    });
    headers = new Headers((fetchMock.mock.calls[0] as [string, RequestInit])[1].headers);
    expect(headers.get("Content-Type")).toBe("application/vnd.test+json");
    expect(headers.get("Accept")).toBe("text/event-stream");
  });

  it("非 2xx 且 detail 为字符串时抛出 ApiError", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ detail: "session not found" }, { status: 404 })));

    await expect(apiFetch("/api/sessions/999")).rejects.toMatchObject({
      name: "ApiError",
      status: 404,
      detail: "session not found",
      message: "session not found",
    });
  });

  it("非 2xx 且 detail 为校验错误数组时拼接 msg", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        jsonResponse(
          {
            detail: [
              { loc: ["body", "message"], msg: "message 不能为空" },
              { loc: ["body", "session_id"], msg: "Input should be a valid integer" },
            ],
          },
          { status: 422 },
        ),
      ),
    );

    await expect(apiFetch("/api/chat", { method: "POST", body: "{}" })).rejects.toMatchObject({
      status: 422,
      detail: "message 不能为空；Input should be a valid integer",
    });
  });

  it("非 2xx 且响应不是 JSON 时回退 statusText 或中文兜底", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response("<html>bad gateway</html>", { status: 502, statusText: "Bad Gateway" })),
    );
    await expect(apiFetch("/api/health")).rejects.toMatchObject({ status: 502, detail: "Bad Gateway" });

    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("", { status: 500, statusText: "" })));
    await expect(apiFetch("/api/health")).rejects.toMatchObject({
      status: 500,
      detail: "请求失败（HTTP 500）",
    });
  });

  it("非 2xx 时 detail 为空白或对象回退 statusText", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(jsonResponse({ detail: "   " }, { status: 400, statusText: "Bad Request" })),
    );
    await expect(apiFetch("/api/x")).rejects.toMatchObject({ status: 400, detail: "Bad Request" });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(jsonResponse({ detail: { nested: true } }, { status: 409, statusText: "Conflict" })),
    );
    await expect(apiFetch("/api/x")).rejects.toMatchObject({ status: 409, detail: "Conflict" });
  });

  it("204 与空响应体返回 undefined", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 204 })));
    await expect(apiFetch("/api/memory/profile/1", { method: "DELETE" })).resolves.toBeUndefined();

    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("", { status: 200 })));
    await expect(apiFetch("/api/empty")).resolves.toBeUndefined();
  });

  it("成功响应但非 JSON 时抛出 ApiError", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("not-json", { status: 200 })));

    await expect(apiFetch("/api/sessions")).rejects.toMatchObject({
      name: "ApiError",
      status: 200,
      detail: "服务端返回了无法解析的数据",
    });
  });

  it("网络异常转为中文 ApiError(status=0)", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));

    await expect(apiFetch("/api/sessions")).rejects.toSatisfy((error: unknown) => {
      expect(error).toBeInstanceOf(ApiError);
      expect(error).toMatchObject({
        status: 0,
        detail: "无法连接后端服务，请检查网络或后端是否启动",
      });
      return true;
    });
  });

  it("AbortError 原样抛出不被包装", async () => {
    const abortError = new DOMException("aborted", "AbortError");
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(abortError));

    await expect(apiFetch("/api/sessions")).rejects.toBe(abortError);
  });
});
