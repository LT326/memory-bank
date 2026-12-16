import { reactive } from "vue";

import {
  deleteFact,
  fetchProfile,
  fetchReflection,
  fetchShortTerm,
  searchMemory,
} from "../api/endpoints";
import { ApiError } from "../api/http";
import type {
  FactItem,
  FactStatus,
  ReflectionResponse,
  SearchResponse,
  ShortTermResponse,
} from "../api/types";

export type ProfileFilter = "all" | FactStatus;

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
  };
}

export const memoryState = reactive<MemoryState>(createInitialState());

let profileRequestSeq = 0;
let searchRequestSeq = 0;
let shortTermRequestSeq = 0;
let reflectionRequestSeq = 0;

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

export function resetMemoryStore(): void {
  profileRequestSeq += 1;
  searchRequestSeq += 1;
  shortTermRequestSeq += 1;
  reflectionRequestSeq += 1;
  Object.assign(memoryState, createInitialState());
}
