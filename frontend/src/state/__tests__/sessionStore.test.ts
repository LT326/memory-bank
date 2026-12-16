import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError } from "../../api/http";
import type { ChatHandlers } from "../../api/sse";
import { ChatStreamInterruptedError, SseParseError } from "../../api/sse";
import type { ChatRequest } from "../../api/types";

const mocks = vi.hoisted(() => ({
  fetchSessions: vi.fn(),
  fetchHistory: vi.fn(),
  fetchPersona: vi.fn(),
  streamChat: vi.fn(),
}));

vi.mock("../../api/endpoints", () => ({
  fetchSessions: mocks.fetchSessions,
  fetchHistory: mocks.fetchHistory,
  fetchPersona: mocks.fetchPersona,
}));

vi.mock("../../api/sse", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../api/sse")>();
  return { ...actual, streamChat: mocks.streamChat };
});

import {
  bootstrapChat,
  cancelChatStream,
  loadPersonaDefault,
  mapChatErrorCode,
  resetSessionStore,
  selectSession,
  sendMessage,
  sessionState,
  setDeepThinking,
  startNewSession,
} from "../sessionStore";

interface CapturedStream {
  payload: ChatRequest;
  handlers: ChatHandlers;
  signal?: AbortSignal;
}

function deferredStream(): {
  captured: CapturedStream;
  resolve: () => void;
  reject: (error: unknown) => void;
} {
  let captured!: CapturedStream;
  let resolve!: () => void;
  let reject!: (error: unknown) => void;
  mocks.streamChat.mockImplementation(
    (payload: ChatRequest, handlers: ChatHandlers, signal?: AbortSignal) => {
      captured = { payload, handlers, signal };
      return new Promise<void>((res, rej) => {
        resolve = res;
        reject = rej;
      });
    },
  );
  return {
    get captured() {
      return captured;
    },
    get resolve() {
      return resolve;
    },
    get reject() {
      return reject;
    },
  };
}

describe("sessionStore", () => {
  beforeEach(() => {
    resetSessionStore();
    vi.clearAllMocks();
    mocks.fetchSessions.mockResolvedValue({ items: [] });
    mocks.fetchPersona.mockResolvedValue({
      name: "小忆",
      personality: "温和",
      style: "简洁",
      relationship: "朋友",
      deep_thinking: true,
    });
    mocks.fetchHistory.mockResolvedValue({ session_id: 1, turns: [] });
  });

  afterEach(() => {
    resetSessionStore();
    vi.useRealTimers();
  });

  it("完整走通 session→recall→reasoning→content→done 序列", async () => {
    const deferred = deferredStream();
    const pending = sendMessage("  你好  ");

    expect(sessionState.streaming).toBe(true);
    expect(sessionState.turns).toHaveLength(1);
    expect(sessionState.turns[0].userText).toBe("你好");
    expect(sessionState.turns[0].status).toBe("streaming");
    expect(deferred.captured.payload).toEqual({
      session_id: null,
      message: "你好",
      deep_thinking: true,
    });

    deferred.captured.handlers.onSession?.({ session_id: 5, turn_id: 10, turn_index: 1 });
    expect(sessionState.currentSessionId).toBe(5);
    expect(sessionState.turns[0].turnId).toBe(10);
    expect(sessionState.turns[0].turnIndex).toBe(1);

    deferred.captured.handlers.onRecall?.({
      queries: ["香蕉"],
      time_range: null,
      items: [],
    });
    deferred.captured.handlers.onReasoning?.({ delta: "想" });
    deferred.captured.handlers.onReasoning?.({ delta: "一下" });
    deferred.captured.handlers.onContent?.({ delta: "你" });
    deferred.captured.handlers.onContent?.({ delta: "好" });

    const turn = sessionState.turns[0];
    expect(turn.reasoningText).toBe("想一下");
    expect(turn.assistantText).toBe("你好");
    expect(turn.recall).toEqual({ queries: ["香蕉"], time_range: null, items: [] });

    deferred.captured.handlers.onDone?.({
      session_id: 5,
      turn_id: 10,
      turn_index: 1,
      finish_reason: "stop",
      reasoning_ms: 1234,
      elapsed_ms: 2345,
      usage: null,
    });
    deferred.resolve();
    await pending;

    expect(sessionState.streaming).toBe(false);
    expect(turn.status).toBe("done");
    expect(turn.reasoningMs).toBe(1234);
    expect(turn.elapsedMs).toBe(2345);
    expect(turn.error).toBeNull();
    expect(mocks.fetchSessions.mock.calls.length).toBeGreaterThanOrEqual(2);
  });

  it("已有会话发送时 session_id 与 deep_thinking 显式传值", async () => {
    sessionState.currentSessionId = 7;
    setDeepThinking(false);
    let capturedPayload: ChatRequest | null = null;
    mocks.streamChat.mockImplementation(async (payload: ChatRequest, handlers: ChatHandlers) => {
      capturedPayload = payload;
      handlers.onDone?.({
        session_id: 7,
        turn_id: 20,
        turn_index: 3,
        finish_reason: "stop",
        reasoning_ms: 0,
        elapsed_ms: 100,
        usage: null,
      });
    });

    await sendMessage("继续");

    expect(capturedPayload).toEqual({
      session_id: 7,
      message: "继续",
      deep_thinking: false,
    });
    expect(sessionState.turns[0].status).toBe("done");
  });

  it.each([
    ["upstream_error", "脱敏消息", "上游生成失败"],
    ["finish_reason_length", "生成未正常结束", "生成未正常结束"],
    ["persistence_error", "本轮保存失败", "本轮保存失败"],
    ["custom_code", "自定义说明", "自定义说明"],
  ])("服务端 error 事件 %s 映射为中文并清空半截回复", async (code, rawMessage, expected) => {
    mocks.streamChat.mockImplementation(async (_payload: ChatRequest, handlers: ChatHandlers) => {
      handlers.onContent?.({ delta: "半截内容" });
      handlers.onError?.({ code, message: rawMessage });
    });

    await sendMessage("你好");

    const turn = sessionState.turns[0];
    expect(turn.status).toBe("error");
    expect(turn.assistantText).toBe("");
    expect(turn.error).toEqual({ code, message: expected });
    expect(sessionState.streaming).toBe(false);
  });

  it.each([
    [new ApiError(404, "session not found"), "会话不存在"],
    [new ApiError(409, "turn conflict"), "发送冲突，请重试"],
    [new ApiError(422, "message 不能为空"), "message 不能为空"],
    [new ApiError(0, "无法连接后端服务，请检查网络或后端是否启动"), "无法连接后端服务，请检查网络或后端是否启动"],
    [new ChatStreamInterruptedError(), "连接中断，本轮回复未保存"],
    [new SseParseError("bad json"), "响应解析失败，本轮回复未保存"],
  ])("异常 %s 转为错误气泡状态", async (error, expectedMessage) => {
    mocks.streamChat.mockRejectedValue(error);
    await sendMessage("你好");
    const turn = sessionState.turns[0];
    expect(turn.status).toBe("error");
    expect(turn.assistantText).toBe("");
    expect(turn.error?.message).toBe(expectedMessage);
    expect(sessionState.streaming).toBe(false);
  });

  it("cancelChatStream 中止流式请求并按连接中断处理", async () => {
    let capturedSignal: AbortSignal | undefined;
    mocks.streamChat.mockImplementation(
      (_payload: ChatRequest, _handlers: ChatHandlers, signal?: AbortSignal) => {
        capturedSignal = signal;
        return new Promise<void>((_resolve, reject) => {
          signal?.addEventListener("abort", () => {
            reject(new DOMException("aborted", "AbortError"));
          });
        });
      },
    );

    const pending = sendMessage("你好");
    expect(capturedSignal?.aborted).toBe(false);
    cancelChatStream();
    expect(capturedSignal?.aborted).toBe(true);
    await pending;

    expect(sessionState.turns[0].status).toBe("error");
    expect(sessionState.turns[0].error?.message).toBe("连接中断，本轮回复未保存");
    expect(sessionState.streaming).toBe(false);
  });

  it("空消息不发请求，流式期间锁定并发发送与切换会话", async () => {
    await sendMessage("   ");
    expect(mocks.streamChat).not.toHaveBeenCalled();
    expect(sessionState.turns).toHaveLength(0);

    const deferred = deferredStream();
    const pending = sendMessage("第一轮");
    await sendMessage("并发消息");
    await selectSession(9);
    startNewSession();
    expect(mocks.streamChat).toHaveBeenCalledTimes(1);
    expect(sessionState.turns).toHaveLength(1);
    expect(sessionState.turns[0].userText).toBe("第一轮");
    expect(sessionState.currentSessionId).toBeNull();
    expect(mocks.fetchHistory).not.toHaveBeenCalled();

    deferred.captured.handlers.onSession?.({ session_id: 3, turn_id: 4, turn_index: 1 });
    deferred.captured.handlers.onDone?.({
      session_id: 3,
      turn_id: 4,
      turn_index: 1,
      finish_reason: "stop",
      reasoning_ms: 0,
      elapsed_ms: 10,
      usage: null,
    });
    deferred.resolve();
    await pending;
    expect(sessionState.streaming).toBe(false);
  });

  it("selectSession 加载历史并把历史消息映射为完成气泡", async () => {
    mocks.fetchHistory.mockResolvedValue({
      session_id: 7,
      turns: [
        {
          id: 1,
          turn_index: 1,
          created_at: "2026-12-16T10:00:00+08:00",
          messages: [
            { id: 11, role: "user", content: "问", reasoning_content: null, created_at: "t1" },
            { id: 12, role: "assistant", content: "答", reasoning_content: "想", created_at: "t2" },
          ],
        },
        {
          id: 2,
          turn_index: 2,
          created_at: "t3",
          messages: [
            { id: 13, role: "user", content: "问2", reasoning_content: null, created_at: "t4" },
          ],
        },
      ],
    });

    await selectSession(7);

    expect(sessionState.currentSessionId).toBe(7);
    expect(sessionState.loadingHistory).toBe(false);
    expect(sessionState.historyError).toBeNull();
    expect(sessionState.turns).toEqual([
      {
        key: "history-1",
        turnId: 1,
        turnIndex: 1,
        userText: "问",
        assistantText: "答",
        reasoningText: "想",
        status: "done",
        reasoningMs: null,
        elapsedMs: null,
        recall: null,
        error: null,
        historical: true,
      },
      {
        key: "history-2",
        turnId: 2,
        turnIndex: 2,
        userText: "问2",
        assistantText: "",
        reasoningText: "",
        status: "done",
        reasoningMs: null,
        elapsedMs: null,
        recall: null,
        error: null,
        historical: true,
      },
    ]);

    startNewSession();
    expect(sessionState.currentSessionId).toBeNull();
    expect(sessionState.turns).toEqual([]);
  });

  it("selectSession 404 显示会话不存在", async () => {
    mocks.fetchHistory.mockRejectedValue(new ApiError(404, "session not found"));
    await selectSession(99);
    expect(sessionState.historyError).toBe("会话不存在");
    expect(sessionState.turns).toEqual([]);
    expect(sessionState.loadingHistory).toBe(false);
  });

  it("bootstrap 加载会话列表与 persona 默认开关，persona 失败回退 true", async () => {
    mocks.fetchSessions.mockResolvedValue({
      items: [{ id: 1, title: "会话一", created_at: "t", updated_at: "t" }],
    });
    mocks.fetchPersona.mockResolvedValue({
      name: "小忆",
      personality: "温和",
      style: "简洁",
      relationship: "朋友",
      deep_thinking: false,
    });

    await bootstrapChat();
    expect(sessionState.sessions).toHaveLength(1);
    expect(sessionState.deepThinkingEnabled).toBe(false);
    expect(sessionState.personaLoaded).toBe(true);

    mocks.fetchPersona.mockRejectedValue(new Error("network"));
    await loadPersonaDefault();
    expect(sessionState.deepThinkingEnabled).toBe(true);
  });

  it("mapChatErrorCode 直接映射已知错误码", () => {
    expect(mapChatErrorCode("upstream_error")).toBe("上游生成失败");
    expect(mapChatErrorCode("finish_reason_content_filter")).toBe("生成未正常结束");
    expect(mapChatErrorCode("persistence_error")).toBe("本轮保存失败");
    expect(mapChatErrorCode("other", "后端说明")).toBe("后端说明");
    expect(mapChatErrorCode("other")).toBe("生成失败");
  });
});
