import { reactive } from "vue";

import {
  deleteFact,
  fetchProfile,
  fetchReflection,
  fetchShortTerm,
  retryMemoryTurn,
  searchMemory,
} from "../api/endpoints";
import { connectMemoryEvents } from "../api/events";
import { ApiError } from "../api/http";
import type {
  FactItem,
  FactStatus,
  MemoryUpdatedPayload,
  ReflectionResponse,
  SearchResponse,
  ShortTermResponse,
} from "../api/types";
import { loadSessions, sessionState } from "./sessionStore";

export type ProfileFilter = "all" | FactStatus;
export type EventsStatus = "connecting" | "connected" | "reconnecting";

export interface MemoryState {
  profileItems: FactItem[];
  profileFilter: ProfileFilter;
  profileLoading: boolean;
  profileError: string | null;
  searchResult: SearchResponse | null;
  searchLoading: boolean;
  searchError: string | null;
  searchLastQuery: string;
  shortTermData: ShortTermResponse | null;
  shortTermSessionId: number | null;
  shortTermLoading: boolean;
  shortTermError: string | null;
  reflectionData: ReflectionResponse | null;
  reflectionSessionId: number | null;
  reflectionLoading: boolean;
  reflectionError: string | null;
  eventsStatus: EventsStatus;
  lastMemoryEvent: { payload: MemoryUpdatedPayload; receivedAt: string } | null;
  memoryFailure: { turnId: number; status: "failed" | "partial" } | null;
  retryLoading: boolean;
  retryMessage: string | null;
  retryError: string | null;
}

function createInitialState(): MemoryState {
  return {
    profileItems: [],
    profileFilter: "all",
    profileLoading: false,
    profileError: null,
    searchResult: null,
    searchLoading: false,
    searchError: null,
    searchLastQuery: "",
    shortTermData: null,
    shortTermSessionId: null,
    shortTermLoading: false,
    shortTermError: null,
    reflectionData: null,
    reflectionSessionId: null,
    reflectionLoading: false,
    reflectionError: null,
    eventsStatus: "connecting",
    lastMemoryEvent: null,
    memoryFailure: null,
    retryLoading: false,
    retryMessage: null,
    retryError: null,
  };
}

export const memoryState = reactive<MemoryState>(createInitialState());

let profileRequestSeq = 0;
let searchRequestSeq = 0;
let shortTermRequestSeq = 0;
let reflectionRequestSeq = 0;
let closeEvents: (() => void) | null = null;
let readyCount = 0;

function errorText(error: unknown): string {
  if (error instanceof ApiError) {
    return error.detail;
  }
  if (error instanceof Error && error.message) {
    return error.message;
  }
  return "加载档案失败，请稍后重试";
}

export async function refreshProfile(filter?: ProfileFilter): Promise<void> {
  if (filter !== undefined) {
    memoryState.profileFilter = filter;
  }
  const seq = ++profileRequestSeq;
  memoryState.profileLoading = true;
  memoryState.profileError = null;
  try {
    const response = await fetchProfile(
      memoryState.profileFilter === "all" ? undefined : memoryState.profileFilter,
    );
    if (seq !== profileRequestSeq) {
      return;
    }
    memoryState.profileItems = response.items;
  } catch (error) {
    if (seq !== profileRequestSeq) {
      return;
    }
    memoryState.profileError = errorText(error);
  } finally {
    if (seq === profileRequestSeq) {
      memoryState.profileLoading = false;
    }
  }
}

export async function setProfileFilter(filter: ProfileFilter): Promise<void> {
  if (filter !== memoryState.profileFilter) {
    memoryState.profileFilter = filter;
    memoryState.profileItems = [];
    memoryState.profileError = null;
  }
  await refreshProfile(filter);
}

export type WithdrawResult =
  | { ok: true; item: FactItem }
  | { ok: false; conflict: boolean; message: string };

export async function withdrawFact(factId: number): Promise<WithdrawResult> {
  try {
    const updated = await deleteFact(factId);
    const index = memoryState.profileItems.findIndex((item) => item.id === factId);
    if (index !== -1) {
      if (memoryState.profileFilter !== "all" && updated.status !== memoryState.profileFilter) {
        memoryState.profileItems.splice(index, 1);
      } else {
        memoryState.profileItems.splice(index, 1, updated);
      }
    }
    profileRequestSeq += 1;
    memoryState.profileLoading = false;
    return { ok: true, item: updated };
  } catch (error) {
    if (error instanceof ApiError && (error.status === 409 || error.status === 404)) {
      await refreshProfile();
      return {
        ok: false,
        conflict: true,
        message: "该事实状态已变化，已刷新列表",
      };
    }
    return {
      ok: false,
      conflict: false,
      message:
        error instanceof ApiError && error.detail ? error.detail : "撤回失败，请稍后重试",
    };
  }
}

export async function runSearch(rawQuery: string): Promise<void> {
  const query = rawQuery.trim();
  const seq = ++searchRequestSeq;
  if (!query) {
    memoryState.searchLastQuery = "";
    memoryState.searchResult = null;
    memoryState.searchError = "请输入检索词";
    memoryState.searchLoading = false;
    return;
  }
  memoryState.searchLastQuery = query;
  memoryState.searchLoading = true;
  memoryState.searchError = null;
  memoryState.searchResult = null;
  try {
    const response = await searchMemory(query);
    if (seq !== searchRequestSeq) {
      return;
    }
    memoryState.searchResult = response;
  } catch (error) {
    if (seq !== searchRequestSeq) {
      return;
    }
    memoryState.searchResult = null;
    if (error instanceof ApiError) {
      memoryState.searchError = error.status === 503 ? "检索服务暂不可用" : error.detail;
    } else if (error instanceof Error && error.message) {
      memoryState.searchError = error.message;
    } else {
      memoryState.searchError = "检索失败，请稍后重试";
    }
  } finally {
    if (seq === searchRequestSeq) {
      memoryState.searchLoading = false;
    }
  }
}

function sessionScopedError(error: unknown, fallback: string): string {
  if (error instanceof ApiError) {
    return error.status === 404 ? "会话不存在" : error.detail;
  }
  if (error instanceof Error && error.message) {
    return error.message;
  }
  return fallback;
}

export async function refreshShortTerm(sessionId: number): Promise<void> {
  const seq = ++shortTermRequestSeq;
  if (memoryState.shortTermSessionId !== sessionId) {
    memoryState.shortTermData = null;
  }
  memoryState.shortTermSessionId = sessionId;
  memoryState.shortTermLoading = true;
  memoryState.shortTermError = null;
  try {
    const response = await fetchShortTerm(sessionId);
    if (seq !== shortTermRequestSeq) {
      return;
    }
    memoryState.shortTermData = response;
  } catch (error) {
    if (seq !== shortTermRequestSeq) {
      return;
    }
    memoryState.shortTermData = null;
    memoryState.shortTermError = sessionScopedError(error, "加载短期记忆失败，请稍后重试");
  } finally {
    if (seq === shortTermRequestSeq) {
      memoryState.shortTermLoading = false;
    }
  }
}

export async function refreshReflection(sessionId: number): Promise<void> {
  const seq = ++reflectionRequestSeq;
  if (memoryState.reflectionSessionId !== sessionId) {
    memoryState.reflectionData = null;
  }
  memoryState.reflectionSessionId = sessionId;
  memoryState.reflectionLoading = true;
  memoryState.reflectionError = null;
  try {
    const response = await fetchReflection(sessionId);
    if (seq !== reflectionRequestSeq) {
      return;
    }
    memoryState.reflectionData = response;
  } catch (error) {
    if (seq !== reflectionRequestSeq) {
      return;
    }
    memoryState.reflectionData = null;
    memoryState.reflectionError = sessionScopedError(error, "加载反思画像失败，请稍后重试");
  } finally {
    if (seq === reflectionRequestSeq) {
      memoryState.reflectionLoading = false;
    }
  }
}

export async function refreshAllForEvent(sessionId: number | null): Promise<void> {
  const tasks: Array<Promise<unknown>> = [refreshProfile(), loadSessions()];
  if (sessionId !== null) {
    tasks.push(refreshShortTerm(sessionId), refreshReflection(sessionId));
  }
  await Promise.allSettled(tasks);
}

export function applyMemoryUpdated(payload: MemoryUpdatedPayload): void {
  memoryState.lastMemoryEvent = {
    payload,
    receivedAt: new Date().toISOString(),
  };
  if (payload.status === "failed" || payload.status === "partial") {
    memoryState.memoryFailure = {
      turnId: payload.turn_id,
      status: payload.status,
    };
  } else if (
    payload.status === "done" &&
    memoryState.memoryFailure?.turnId === payload.turn_id
  ) {
    memoryState.memoryFailure = null;
  }
  void refreshAllForEvent(sessionState.currentSessionId);
}

export function startMemoryEvents(): void {
  if (closeEvents !== null) {
    return;
  }
  readyCount = 0;
  memoryState.eventsStatus = "connecting";
  closeEvents = connectMemoryEvents({
    onReady() {
      readyCount += 1;
      memoryState.eventsStatus = "connected";
      if (readyCount > 1) {
        void refreshAllForEvent(sessionState.currentSessionId);
      }
    },
    onMemoryUpdated(payload) {
      applyMemoryUpdated(payload);
    },
    onError() {
      memoryState.eventsStatus = "reconnecting";
    },
  });
}

export function stopMemoryEvents(): void {
  if (closeEvents !== null) {
    const close = closeEvents;
    closeEvents = null;
    close();
  }
  readyCount = 0;
  memoryState.eventsStatus = "connecting";
}

export async function retryFailedMemory(): Promise<void> {
  const failure = memoryState.memoryFailure;
  if (!failure || memoryState.retryLoading) {
    return;
  }
  memoryState.retryLoading = true;
  memoryState.retryError = null;
  memoryState.retryMessage = null;
  try {
    const result = await retryMemoryTurn(failure.turnId);
    memoryState.retryMessage = `已重新入队：${
      result.requeued.length > 0 ? result.requeued.join(" / ") : "无需重试"
    }`;
    memoryState.memoryFailure = null;
  } catch (error) {
    if (error instanceof ApiError) {
      memoryState.retryError = error.status === 404 ? "任务不存在或已清理" : error.detail;
    } else if (error instanceof Error && error.message) {
      memoryState.retryError = error.message;
    } else {
      memoryState.retryError = "重试失败，请稍后重试";
    }
  } finally {
    memoryState.retryLoading = false;
  }
}

export function resetMemoryStore(): void {
  if (closeEvents !== null) {
    const close = closeEvents;
    closeEvents = null;
    close();
  }
  readyCount = 0;
  profileRequestSeq += 1;
  searchRequestSeq += 1;
  shortTermRequestSeq += 1;
  reflectionRequestSeq += 1;
  Object.assign(memoryState, createInitialState());
}
