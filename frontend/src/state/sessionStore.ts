import { reactive } from "vue";

import { fetchHistory, fetchPersona, fetchSessions } from "../api/endpoints";
import { ApiError } from "../api/http";
import {
  ChatStreamInterruptedError,
  SseParseError,
  streamChat,
} from "../api/sse";
import type {
  HistoryResponse,
  Persona,
  RecallEventPayload,
  Session,
} from "../api/types";

export interface ChatError {
  code: string;
  message: string;
}

export interface ChatTurn {
  key: string;
  turnId: number | null;
  turnIndex: number | null;
  userText: string;
  assistantText: string;
  reasoningText: string;
  status: "streaming" | "done" | "error";
  reasoningMs: number | null;
  elapsedMs: number | null;
  recall: RecallEventPayload | null;
  error: ChatError | null;
  historical: boolean;
}

export interface SessionState {
  sessions: Session[];
  currentSessionId: number | null;
  turns: ChatTurn[];
  streaming: boolean;
  loadingSessions: boolean;
  sessionsError: string | null;
  loadingHistory: boolean;
  historyError: string | null;
  deepThinkingEnabled: boolean;
  personaLoaded: boolean;
}

function createInitialState(): SessionState {
  return {
    sessions: [],
    currentSessionId: null,
    turns: [],
    streaming: false,
    loadingSessions: false,
    sessionsError: null,
    loadingHistory: false,
    historyError: null,
    deepThinkingEnabled: true,
    personaLoaded: false,
  };
}

export const sessionState = reactive<SessionState>(createInitialState());

let activeController: AbortController | null = null;
let turnCounter = 0;

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.detail;
  }
  if (error instanceof Error && error.message) {
    return error.message;
  }
  return "请求失败，请稍后重试";
}

function isAbortError(error: unknown): boolean {
  return (
    typeof error === "object" &&
    error !== null &&
    "name" in error &&
    (error as { name?: unknown }).name === "AbortError"
  );
}

export function mapChatErrorCode(code: string, fallback?: string): string {
  if (code === "upstream_error") {
    return "上游生成失败";
  }
  if (code.startsWith("finish_reason_")) {
    return "生成未正常结束";
  }
  if (code === "persistence_error") {
    return "本轮保存失败";
  }
  if (code === "stream_interrupted") {
    return "连接中断，本轮回复未保存";
  }
  const trimmed = fallback?.trim();
  return trimmed ? trimmed : "生成失败";
}

function mapHttpError(error: ApiError): string {
  if (error.status === 404) {
    return "会话不存在";
  }
  if (error.status === 409) {
    return "发送冲突，请重试";
  }
  if (error.status === 422) {
    return error.detail;
  }
  return error.detail || "请求失败，请稍后重试";
}

function normalizeRecall(payload: RecallEventPayload): RecallEventPayload {
  return {
    queries: Array.isArray(payload.queries) ? payload.queries : [],
    time_range:
      Array.isArray(payload.time_range) && payload.time_range.length === 2
        ? (payload.time_range as [number, number])
        : null,
    items: Array.isArray(payload.items) ? payload.items : [],
  };
}

function mapHistoryTurns(response: HistoryResponse): ChatTurn[] {
  const turns: ChatTurn[] = [];
  for (const turn of response.turns) {
    const userMessage = turn.messages.find((message) => message.role === "user");
    const assistantMessage = turn.messages.find((message) => message.role === "assistant");
    if (!userMessage && !assistantMessage) {
      continue;
    }
    turns.push({
      key: `history-${turn.id}`,
      turnId: turn.id,
      turnIndex: turn.turn_index,
      userText: userMessage?.content ?? "",
      assistantText: assistantMessage?.content ?? "",
      reasoningText: assistantMessage?.reasoning_content ?? "",
      status: "done",
      reasoningMs: null,
      elapsedMs: null,
      recall: null,
      error: null,
      historical: true,
    });
  }
  return turns;
}

export async function loadSessions(): Promise<void> {
  sessionState.loadingSessions = true;
  sessionState.sessionsError = null;
  try {
    const response = await fetchSessions();
    sessionState.sessions = response.items;
  } catch (error) {
    sessionState.sessionsError = errorMessage(error);
  } finally {
    sessionState.loadingSessions = false;
  }
}

export async function loadPersonaDefault(): Promise<void> {
  try {
    const persona: Persona = await fetchPersona();
    sessionState.deepThinkingEnabled = Boolean(persona.deep_thinking);
  } catch {
    sessionState.deepThinkingEnabled = true;
  } finally {
    sessionState.personaLoaded = true;
  }
}

export async function bootstrapChat(): Promise<void> {
  await Promise.all([loadSessions(), loadPersonaDefault()]);
}

export function setDeepThinking(value: boolean): void {
  sessionState.deepThinkingEnabled = value;
}

export async function selectSession(sessionId: number): Promise<void> {
  if (sessionState.streaming) {
    return;
  }
  sessionState.currentSessionId = sessionId;
  sessionState.loadingHistory = true;
  sessionState.historyError = null;
  sessionState.turns = [];
  try {
    const response = await fetchHistory(sessionId);
    if (sessionState.currentSessionId !== sessionId) {
      return;
    }
    sessionState.turns = mapHistoryTurns(response);
  } catch (error) {
    if (sessionState.currentSessionId === sessionId) {
      sessionState.historyError =
        error instanceof ApiError && error.status === 404
          ? "会话不存在"
          : errorMessage(error);
    }
  } finally {
    if (sessionState.currentSessionId === sessionId) {
      sessionState.loadingHistory = false;
    }
  }
}

export function startNewSession(): void {
  if (sessionState.streaming) {
    return;
  }
  sessionState.currentSessionId = null;
  sessionState.turns = [];
  sessionState.historyError = null;
  sessionState.loadingHistory = false;
}

export function cancelChatStream(): void {
  activeController?.abort();
  activeController = null;
}

export function resetSessionStore(): void {
  activeController?.abort();
  activeController = null;
  turnCounter = 0;
  Object.assign(sessionState, createInitialState());
}

export async function sendMessage(rawMessage: string): Promise<void> {
  const message = rawMessage.trim();
  if (!message || sessionState.streaming) {
    return;
  }

  const controller = new AbortController();
  activeController = controller;
  sessionState.streaming = true;
  const requestSessionId = sessionState.currentSessionId;
  const deepThinking = sessionState.deepThinkingEnabled;

  sessionState.turns.push({
    key: `turn-${++turnCounter}`,
    turnId: null,
    turnIndex: null,
    userText: message,
    assistantText: "",
    reasoningText: "",
    status: "streaming",
    reasoningMs: null,
    elapsedMs: null,
    recall: null,
    error: null,
    historical: false,
  });
  const currentTurn = sessionState.turns[sessionState.turns.length - 1];

  try {
    await streamChat(
      { session_id: requestSessionId, message, deep_thinking: deepThinking },
      {
        onSession(data) {
          currentTurn.turnId = data.turn_id;
          currentTurn.turnIndex = data.turn_index;
          if (sessionState.currentSessionId === null) {
            sessionState.currentSessionId = data.session_id;
          }
          void loadSessions();
        },
        onRecall(data) {
          currentTurn.recall = normalizeRecall(data);
        },
        onReasoning(data) {
          if (typeof data.delta === "string") {
            currentTurn.reasoningText += data.delta;
          }
        },
        onContent(data) {
          if (typeof data.delta === "string") {
            currentTurn.assistantText += data.delta;
          }
        },
        onDone(data) {
          currentTurn.turnId = data.turn_id;
          currentTurn.turnIndex = data.turn_index;
          currentTurn.status = "done";
          currentTurn.reasoningMs = typeof data.reasoning_ms === "number" ? data.reasoning_ms : 0;
          currentTurn.elapsedMs = typeof data.elapsed_ms === "number" ? data.elapsed_ms : 0;
          if (sessionState.currentSessionId === null) {
            sessionState.currentSessionId = data.session_id;
          }
        },
        onError(data) {
          currentTurn.status = "error";
          currentTurn.assistantText = "";
          currentTurn.error = {
            code: data.code,
            message: mapChatErrorCode(data.code, data.message),
          };
        },
      },
      controller.signal,
    );
  } catch (error) {
    currentTurn.status = "error";
    currentTurn.assistantText = "";
    if (error instanceof ApiError) {
      currentTurn.error = {
        code: error.status === 0 ? "network_error" : `http_${error.status}`,
        message: mapHttpError(error),
      };
    } else if (error instanceof ChatStreamInterruptedError || isAbortError(error)) {
      currentTurn.error = {
        code: "stream_interrupted",
        message: "连接中断，本轮回复未保存",
      };
    } else if (error instanceof SseParseError) {
      currentTurn.error = {
        code: "invalid_response",
        message: "响应解析失败，本轮回复未保存",
      };
    } else {
      currentTurn.error = {
        code: "unknown_error",
        message: errorMessage(error),
      };
    }
  } finally {
    if (activeController === controller) {
      activeController = null;
    }
    sessionState.streaming = false;
  }

  if (currentTurn.status === "done") {
    await loadSessions();
  }
}
