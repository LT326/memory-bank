import { flushPromises, mount } from "@vue/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { nextTick } from "vue";

import type { ChatHandlers } from "../../api/sse";
import type { ChatRequest, RecallItem } from "../../api/types";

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

import ChatMessage from "../ChatMessage.vue";
import ChatPanel from "../ChatPanel.vue";
import { resetSessionStore, sessionState } from "../../state/sessionStore";

const persona = {
  name: "小忆",
  personality: "温和",
  style: "简洁",
  relationship: "朋友",
  deep_thinking: true,
};

const recallItem: RecallItem = {
  pk: 11,
  kind: "chunk",
  text: "用户喜欢香蕉",
  session_id: 1,
  turn_id: 3,
  created_at: 1700000000,
  dense_cosine: 0.81234,
  bm25: null,
  bm25_raw: null,
  paths: ["dense"],
  best_rank: 1,
  rrf: 0.032787,
  final: 0.04918,
  in_time_range: false,
  kept_by_floor: false,
  annotation: "该轮部分信息已被后续否认",
};

interface Deferred {
  captured: { payload: ChatRequest; handlers: ChatHandlers };
  resolve: () => void;
}

function mockDeferredStream(): Deferred {
  const deferred = {} as Deferred;
  mocks.streamChat.mockImplementation((payload: ChatRequest, handlers: ChatHandlers) => {
    deferred.captured = { payload, handlers };
    return new Promise<void>((resolve) => {
      deferred.resolve = resolve;
    });
  });
  return deferred;
}

describe("ChatPanel", () => {
  beforeEach(() => {
    resetSessionStore();
    vi.clearAllMocks();
    mocks.fetchSessions.mockResolvedValue({ items: [] });
    mocks.fetchPersona.mockResolvedValue({ ...persona });
    mocks.fetchHistory.mockResolvedValue({ session_id: 1, turns: [] });
  });

  afterEach(() => {
    resetSessionStore();
    vi.useRealTimers();
  });

  it("挂载后加载会话列表并回显标题，开关初值取 persona", async () => {
    mocks.fetchSessions.mockResolvedValue({
      items: [
        { id: 1, title: "聊过的会话", created_at: "t", updated_at: "t" },
        { id: 2, title: "   ", created_at: "t", updated_at: "t" },
      ],
    });
    mocks.fetchPersona.mockResolvedValue({ ...persona, deep_thinking: false });

    const wrapper = mount(ChatPanel);
    await flushPromises();

    const items = wrapper.findAll('[data-testid="session-item"]');
    expect(items).toHaveLength(2);
    expect(items[0].text()).toBe("聊过的会话");
    expect(items[1].text()).toBe("未命名会话");
    expect((wrapper.get('[data-testid="thinking-toggle"]').element as HTMLInputElement).checked).toBe(
      false,
    );
    wrapper.unmount();
  });

  it("流式发送：思考折叠计时、召回明细、done 耗时", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval", "Date"] });
    vi.setSystemTime(new Date(2026, 0, 1, 10, 0, 0));
    const deferred = mockDeferredStream();

    const wrapper = mount(ChatPanel);
    await flushPromises();

    const input = wrapper.get('[data-testid="chat-input"]');
    await input.setValue("你好");
    await input.trigger("keydown", { key: "Enter", shiftKey: false, isComposing: false });
    await nextTick();

    expect(mocks.streamChat).toHaveBeenCalledTimes(1);
    expect(deferred.captured.payload).toEqual({
      session_id: null,
      message: "你好",
      deep_thinking: true,
    });
    expect((input.element as HTMLTextAreaElement).disabled).toBe(true);
    expect(wrapper.get('[data-testid="user-bubble"]').text()).toBe("你好");

    deferred.captured.handlers.onSession?.({ session_id: 5, turn_id: 10, turn_index: 1 });
    deferred.captured.handlers.onRecall?.({
      queries: ["香蕉"],
      time_range: null,
      items: [recallItem],
    });
    deferred.captured.handlers.onReasoning?.({ delta: "让我" });
    deferred.captured.handlers.onReasoning?.({ delta: "想想" });
    await nextTick();

    expect(wrapper.get('[data-testid="reasoning-header"]').text()).toBe("思考中…（0.0 秒）");
    expect(wrapper.find('[data-testid="reasoning-body"]').exists()).toBe(false);
    await wrapper.get('[data-testid="reasoning-header"]').trigger("click");
    expect(wrapper.get('[data-testid="reasoning-body"]').text()).toBe("让我想想");

    vi.advanceTimersByTime(500);
    await nextTick();
    expect(wrapper.get('[data-testid="reasoning-header"]').text()).toBe("思考中…（0.5 秒）");

    deferred.captured.handlers.onContent?.({ delta: "你喜欢" });
    await nextTick();
    expect(wrapper.get('[data-testid="reasoning-header"]').text()).toBe("已思考 0.5 秒");
    expect(wrapper.get('[data-testid="assistant-bubble"]').text()).toContain("你喜欢");

    deferred.captured.handlers.onContent?.({ delta: "香蕉" });
    await nextTick();
    expect(wrapper.get('[data-testid="assistant-bubble"]').text()).toContain("你喜欢香蕉");

    expect(wrapper.get('[data-testid="recall-header"]').text()).toBe("本轮召回明细（1 条）");
    await wrapper.get('[data-testid="recall-header"]').trigger("click");
    const recallBody = wrapper.get('[data-testid="recall-body"]');
    expect(recallBody.text()).toContain("检索式：香蕉");
    expect(recallBody.text()).toContain("时间窗：无时间窗");
    expect(wrapper.get('[data-testid="recall-scores"]').text()).toBe(
      "dense=0.8123 bm25=— bm25_raw=— rrf=0.032787 final=0.049180",
    );
    const recallItemEl = wrapper.get('[data-testid="recall-item"]');
    expect(recallItemEl.text()).toContain("chunk 情景");
    expect(recallItemEl.text()).toContain("turn #3");
    expect(recallItemEl.text()).toContain("未过门槛");
    expect(recallItemEl.text()).toContain("该轮部分信息已被后续否认");

    deferred.captured.handlers.onDone?.({
      session_id: 5,
      turn_id: 10,
      turn_index: 1,
      finish_reason: "stop",
      reasoning_ms: 800,
      elapsed_ms: 1500,
      usage: null,
    });
    deferred.resolve();
    await flushPromises();
    await nextTick();

    expect(wrapper.get('[data-testid="reasoning-header"]').text()).toBe("已思考 0.8 秒");
    expect(wrapper.get('[data-testid="elapsed"]').text()).toBe("用时 1.5 秒");
    expect((input.element as HTMLTextAreaElement).disabled).toBe(false);
    wrapper.unmount();
  });

  it("错误事件显示错误气泡，不渲染 assistant 气泡并解锁输入", async () => {
    mocks.streamChat.mockImplementation(async (_payload: ChatRequest, handlers: ChatHandlers) => {
      handlers.onSession?.({ session_id: 5, turn_id: 10, turn_index: 1 });
      handlers.onContent?.({ delta: "半截" });
      handlers.onError?.({ code: "upstream_error", message: "上游生成失败" });
    });

    const wrapper = mount(ChatPanel);
    await flushPromises();
    await wrapper.get('[data-testid="chat-input"]').setValue("你好");
    await wrapper.get("form").trigger("submit");
    await flushPromises();

    expect(wrapper.get('[data-testid="error-bubble"]').text()).toBe("上游生成失败");
    expect(wrapper.find('[data-testid="assistant-bubble"]').exists()).toBe(false);
    expect(
      (wrapper.get('[data-testid="chat-input"]').element as HTMLTextAreaElement).disabled,
    ).toBe(false);
    expect(sessionState.streaming).toBe(false);
    wrapper.unmount();
  });

  it("关闭深度思考开关后请求传 deep_thinking=false", async () => {
    mocks.streamChat.mockImplementation(async (_payload: ChatRequest, handlers: ChatHandlers) => {
      handlers.onDone?.({
        session_id: 1,
        turn_id: 2,
        turn_index: 1,
        finish_reason: "stop",
        reasoning_ms: 0,
        elapsed_ms: 120,
        usage: null,
      });
    });

    const wrapper = mount(ChatPanel);
    await flushPromises();
    await wrapper.get('[data-testid="thinking-toggle"]').setValue(false);
    await wrapper.get('[data-testid="chat-input"]').setValue("简单聊聊");
    await wrapper.get("form").trigger("submit");
    await flushPromises();

    expect(mocks.streamChat).toHaveBeenCalledTimes(1);
    const payload = mocks.streamChat.mock.calls[0][0] as ChatRequest;
    expect(payload).toEqual({ session_id: null, message: "简单聊聊", deep_thinking: false });
    wrapper.unmount();
  });

  it("点击会话加载历史：思考块默认折叠、可展开，历史不显示耗时", async () => {
    mocks.fetchSessions.mockResolvedValue({
      items: [{ id: 7, title: "历史会话", created_at: "t", updated_at: "t" }],
    });
    mocks.fetchHistory.mockResolvedValue({
      session_id: 7,
      turns: [
        {
          id: 21,
          turn_index: 1,
          created_at: "t",
          messages: [
            { id: 1, role: "user", content: "第一问", reasoning_content: null, created_at: "t" },
            {
              id: 2,
              role: "assistant",
              content: "第一答",
              reasoning_content: "历史思维链",
              created_at: "t",
            },
          ],
        },
        {
          id: 22,
          turn_index: 2,
          created_at: "t",
          messages: [
            { id: 3, role: "user", content: "第二问", reasoning_content: null, created_at: "t" },
            { id: 4, role: "assistant", content: "第二答", reasoning_content: null, created_at: "t" },
          ],
        },
      ],
    });

    const wrapper = mount(ChatPanel);
    await flushPromises();
    await wrapper.get('[data-testid="session-item"]').trigger("click");
    await flushPromises();

    expect(wrapper.findAll('[data-testid="user-bubble"]').map((node) => node.text())).toEqual([
      "第一问",
      "第二问",
    ]);
    expect(wrapper.findAll('[data-testid="assistant-bubble"]').map((node) => node.text())).toEqual([
      "第一答",
      "第二答",
    ]);
    expect(wrapper.findAll('[data-testid="reasoning-block"]')).toHaveLength(1);
    expect(wrapper.get('[data-testid="reasoning-header"]').text()).toBe("思考内容（点击展开）");
    expect(wrapper.find('[data-testid="reasoning-body"]').exists()).toBe(false);
    await wrapper.get('[data-testid="reasoning-header"]').trigger("click");
    expect(wrapper.get('[data-testid="reasoning-body"]').text()).toBe("历史思维链");
    expect(wrapper.findAll('[data-testid="elapsed"]')).toHaveLength(0);
    wrapper.unmount();
  });

  it("空消息与 Shift+Enter 不发送，Enter 才发送", async () => {
    mocks.streamChat.mockImplementation(async () => {});
    const wrapper = mount(ChatPanel);
    await flushPromises();
    const input = wrapper.get('[data-testid="chat-input"]');

    await input.setValue("   ");
    await input.trigger("keydown", { key: "Enter", shiftKey: false, isComposing: false });
    await input.setValue("测试");
    await input.trigger("keydown", { key: "Enter", shiftKey: true, isComposing: false });
    expect(mocks.streamChat).not.toHaveBeenCalled();

    await input.trigger("keydown", { key: "Enter", shiftKey: false, isComposing: false });
    await nextTick();
    expect(mocks.streamChat).toHaveBeenCalledTimes(1);
    wrapper.unmount();
  });

  it("ChatMessage 在 done 前先收到 content 时用本地冻结耗时收成已思考", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval", "Date"] });
    vi.setSystemTime(new Date(2026, 0, 1, 10, 0, 0));
    const turn = {
      key: "t1",
      turnId: 1,
      turnIndex: 1,
      userText: "你好",
      assistantText: "",
      reasoningText: "",
      status: "streaming" as const,
      reasoningMs: null,
      elapsedMs: null,
      recall: null,
      error: null,
      historical: false,
    };
    const wrapper = mount(ChatMessage, { props: { turn: { ...turn } } });

    await wrapper.setProps({ turn: { ...turn, reasoningText: "想一下" } });
    await nextTick();
    expect(wrapper.get('[data-testid="reasoning-header"]').text()).toBe("思考中…（0.0 秒）");
    vi.advanceTimersByTime(300);
    await nextTick();
    expect(wrapper.get('[data-testid="reasoning-header"]').text()).toBe("思考中…（0.3 秒）");

    await wrapper.setProps({ turn: { ...turn, reasoningText: "想一下", assistantText: "答" } });
    await nextTick();
    expect(wrapper.get('[data-testid="reasoning-header"]').text()).toBe("已思考 0.3 秒");
    wrapper.unmount();
  });
});
