import { reactive } from "vue";

import { deleteFact, fetchProfile, searchMemory } from "../api/endpoints";
import { ApiError } from "../api/http";
import type { FactItem, FactStatus, SearchResponse } from "../api/types";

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
  };
}

export const memoryState = reactive<MemoryState>(createInitialState());

let profileRequestSeq = 0;
let searchRequestSeq = 0;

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

export function resetMemoryStore(): void {
  profileRequestSeq += 1;
  searchRequestSeq += 1;
  Object.assign(memoryState, createInitialState());
}
