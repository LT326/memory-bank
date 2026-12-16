import { afterEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "../http";
import {
  ChatStreamInterruptedError,
  SseParseError,
  createSseParser,
  streamChat,
} from "../sse";

const encoder = new TextEncoder();

function streamResponse(chunks: Array<string | Uint8Array>): Response {
  const encoded = chunks.map((chunk) => (typeof chunk === "string" ? encoder.encode(chunk) : chunk));
  let index = 0;
  const body = {
    getReader() {
      return {
        async read() {
          if (index >= encoded.length) {
            return { done: true, value: undefined };
          }
          return { done: false, value: encoded[index++] };
        },
        async cancel() {},
        releaseLock() {},
      };
    },
  };
  return { ok: true, status: 200, statusText: "OK", body } as unknown as Response;
}

function errorResponse(status: number, statusText: string, body: unknown): Response {
  return {
    ok: false,
    status,
    statusText,
    text: async () => JSON.stringify(body),
  } as unknown as Response;
}

function brokenStreamResponse(firstChunk: string, readError: unknown): Response {
  const encoded = encoder.encode(firstChunk);
  let sent = false;
  const body = {
    getReader() {
      return {
        async read() {
          if (!sent) {
            sent = true;
            return { done: false, value: encoded };
          }
          throw readError;
        },
        async cancel() {},
        releaseLock() {},
      };
    },
  };
  return { ok: true, status: 200, statusText: "OK", body } as unknown as Response;
}

function parseAll(chunks: string[]): Array<[string, unknown]> {
  const events: Array<[string, unknown]> = [];
  const parser = createSseParser((event, data) => events.push([event, data]));
  for (const chunk of chunks) {
    parser.push(chunk);
  }
  parser.end();
  return events;
}

describe("createSseParser", () => {
  it("解析单帧 event 与 data", () => {
    expect(parseAll(['event: session\ndata: {"session_id":1}\n\n'])).toEqual([
      ["session", { session_id: 1 }],
    ]);
  });

  it("单 chunk 多帧按顺序分发", () => {
    const events = parseAll([
      'event: content\ndata: {"delta":"你"}\n\nevent: content\ndata: {"delta":"好"}\n\n',
    ]);
    expect(events).toEqual([
      ["content", { delta: "你" }],
      ["content", { delta: "好" }],
    ]);
  });

  it("跨 chunk 切帧可与后续帧拼接", () => {
    const events = parseAll([
      'event: content\ndata: {"del',
      'ta":"你"}\n\nevent: done\ndata: {"finish_reason":"stop"}\n\n',
    ]);
    expect(events).toEqual([
      ["content", { delta: "你" }],
      ["done", { finish_reason: "stop" }],
    ]);
  });

  it("兼容 CRLF 且 \\r 与 \\n 被切到两个 chunk", () => {
    const events = parseAll([
      "event: content\r",
      "\ndata: {\"delta\":\"a\"}\r\n\r",
      "\nevent: done\r\ndata: {}\r\n\r\n",
    ]);
    expect(events).toEqual([
      ["content", { delta: "a" }],
      ["done", {}],
    ]);
  });

  it("多行 data 用换行拼接后解析 JSON，注释行被忽略", () => {
    const events = parseAll([
      ': ping\n\nevent: recall\ndata: {"queries":\ndata: ["a","b"]}\n\n',
    ]);
    expect(events).toEqual([
      ["recall", { queries: ["a", "b"] }],
    ]);
  });

  it("data 字段前可无空格，缺省事件名为 message", () => {
    expect(parseAll(["data:{\"ok\":true}\n\n"])).toEqual([["message", { ok: true }]]);
  });

  it("坏 JSON 抛出 SseParseError 且不静默", () => {
    const parser = createSseParser(() => {});
    expect(() => parser.push("event: content\ndata: {bad json\n\n")).toThrow(SseParseError);
  });

  it("end() 处理末尾没有空行分隔的残留帧", () => {
    const events: Array<[string, unknown]> = [];
    const parser = createSseParser((event, data) => events.push([event, data]));
    parser.push('event: done\ndata: {"ok":true}');
    expect(events).toEqual([]);
    parser.end();
    expect(events).toEqual([["done", { ok: true }]]);
  });
});

describe("streamChat", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("POST /api/chat 并按事件名分发到 handlers", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      streamResponse([
        'event: session\ndata: {"session_id":1,"turn_id":2,"turn_index":1}\n\n',
        'event: recall\ndata: {"queries":["香蕉"],"time_range":null,"items":[]}\n\n',
        'event: reasoning\ndata: {"delta":"想"}\n\n',
        'event: content\ndata: {"delta":"你好"}\n\n',
        'event: done\ndata: {"session_id":1,"turn_id":2,"turn_index":1,"finish_reason":"stop","reasoning_ms":100,"elapsed_ms":200,"usage":null}\n\n',
      ]),
    );
    vi.stubGlobal("fetch", fetchMock);

    const handlers = {
      onSession: vi.fn(),
      onRecall: vi.fn(),
      onReasoning: vi.fn(),
      onContent: vi.fn(),
      onDone: vi.fn(),
      onError: vi.fn(),
    };
    const controller = new AbortController();
    await streamChat(
      { session_id: null, message: "你好", deep_thinking: true },
      handlers,
      controller.signal,
    );

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/chat");
    expect(init.method).toBe("POST");
    expect(init.signal).toBe(controller.signal);
    const headers = new Headers(init.headers);
    expect(headers.get("Content-Type")).toBe("application/json");
    expect(headers.get("Accept")).toBe("text/event-stream");
    expect(JSON.parse(String(init.body))).toEqual({
      session_id: null,
      message: "你好",
      deep_thinking: true,
    });

    expect(handlers.onSession).toHaveBeenCalledWith({ session_id: 1, turn_id: 2, turn_index: 1 });
    expect(handlers.onRecall).toHaveBeenCalledWith({ queries: ["香蕉"], time_range: null, items: [] });
    expect(handlers.onReasoning).toHaveBeenCalledWith({ delta: "想" });
    expect(handlers.onContent).toHaveBeenCalledWith({ delta: "你好" });
    expect(handlers.onDone).toHaveBeenCalledWith({
      session_id: 1,
      turn_id: 2,
      turn_index: 1,
      finish_reason: "stop",
      reasoning_ms: 100,
      elapsed_ms: 200,
      usage: null,
    });
    expect(handlers.onError).not.toHaveBeenCalled();
  });

  it("跨 chunk 截断的中文 UTF-8 能正确拼回", async () => {
    const contentFrame = 'event: content\ndata: {"delta":"你好世界"}\n\n';
    const doneFrame =
      'event: done\ndata: {"session_id":1,"turn_id":2,"turn_index":1,"finish_reason":"stop","reasoning_ms":0,"elapsed_ms":1,"usage":null}\n\n';
    const bytes = encoder.encode(`${contentFrame}${doneFrame}`);
    const cut = bytes.indexOf(0xe4) + 1;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(streamResponse([bytes.slice(0, cut), bytes.slice(cut)])),
    );
    const onContent = vi.fn();
    const onDone = vi.fn();
    await streamChat(
      { message: "你好" },
      {
        onContent,
        onDone,
      },
    );
    expect(onContent).toHaveBeenCalledWith({ delta: "你好世界" });
    expect(onDone).toHaveBeenCalledTimes(1);
  });

  it("未知事件名被忽略", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        streamResponse([
          'event: ping\ndata: {"x":1}\n\n',
          'event: done\ndata: {"session_id":1,"turn_id":2,"turn_index":1,"finish_reason":"stop","reasoning_ms":0,"elapsed_ms":1,"usage":null}\n\n',
        ]),
      ),
    );
    const onDone = vi.fn();
    await streamChat({ message: "hi" }, { onDone });
    expect(onDone).toHaveBeenCalledTimes(1);
  });

  it("非 2xx 读取 {detail} 抛 ApiError", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(errorResponse(404, "Not Found", { detail: "session not found" })),
    );
    await expect(streamChat({ session_id: 99, message: "hi" }, {})).rejects.toSatisfy(
      (error: unknown) => {
        expect(error).toBeInstanceOf(ApiError);
        expect(error).toMatchObject({ status: 404, detail: "session not found" });
        return true;
      },
    );
  });

  it("网络异常转为中文 ApiError", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    await expect(streamChat({ message: "hi" }, {})).rejects.toMatchObject({
      status: 0,
      detail: "无法连接后端服务，请检查网络或后端是否启动",
    });
  });

  it("流未收到 done/error 就结束按连接中断抛错", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(streamResponse(['event: content\ndata: {"delta":"半截"}\n\n'])),
    );
    const onContent = vi.fn();
    await expect(streamChat({ message: "hi" }, { onContent })).rejects.toBeInstanceOf(
      ChatStreamInterruptedError,
    );
    expect(onContent).toHaveBeenCalledWith({ delta: "半截" });
  });

  it("读流中途传输异常按连接中断抛错", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        brokenStreamResponse('event: content\ndata: {"delta":"半截"}\n\n', new TypeError("network error")),
      ),
    );
    const onContent = vi.fn();
    await expect(streamChat({ message: "hi" }, { onContent })).rejects.toBeInstanceOf(
      ChatStreamInterruptedError,
    );
    expect(onContent).toHaveBeenCalledWith({ delta: "半截" });
  });

  it("读流中途 AbortError 原样抛出", async () => {
    const abortError = new DOMException("aborted", "AbortError");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(brokenStreamResponse("", abortError)));
    await expect(streamChat({ message: "hi" }, {})).rejects.toBe(abortError);
  });

  it("error 事件视为终态，流结束后不再抛中断错", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        streamResponse(['event: error\ndata: {"code":"upstream_error","message":"x"}\n\n']),
      ),
    );
    const onError = vi.fn();
    await expect(streamChat({ message: "hi" }, { onError })).resolves.toBeUndefined();
    expect(onError).toHaveBeenCalledWith({ code: "upstream_error", message: "x" });
  });

  it("响应体坏 JSON 抛 SseParseError", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(streamResponse(["event: content\ndata: {bad\n\n"])),
    );
    await expect(streamChat({ message: "hi" }, {})).rejects.toBeInstanceOf(SseParseError);
  });

  it("响应没有 body 抛 SseParseError", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({ ok: true, status: 200, body: null } as unknown as Response),
    );
    await expect(streamChat({ message: "hi" }, {})).rejects.toBeInstanceOf(SseParseError);
  });

  it("AbortError 原样抛出", async () => {
    const abortError = new DOMException("aborted", "AbortError");
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(abortError));
    await expect(streamChat({ message: "hi" }, {})).rejects.toBe(abortError);
  });
});
