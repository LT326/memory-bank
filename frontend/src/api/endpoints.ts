import { apiFetch } from "./http";
import type {
  FactItem,
  FactStatus,
  HistoryResponse,
  Persona,
  PersonaPayload,
  ProfileResponse,
  ReflectionResponse,
  RetryResponse,
  SearchResponse,
  SessionsResponse,
  ShortTermResponse,
} from "./types";

export function fetchSessions(): Promise<SessionsResponse> {
  return apiFetch<SessionsResponse>("/api/sessions");
}

export function fetchHistory(sessionId: number): Promise<HistoryResponse> {
  return apiFetch<HistoryResponse>(`/api/history/${sessionId}`);
}

export function fetchPersona(): Promise<Persona> {
  return apiFetch<Persona>("/api/persona");
}

export function fetchProfile(status?: FactStatus): Promise<ProfileResponse> {
  const query = status ? `?status=${encodeURIComponent(status)}` : "";
  return apiFetch<ProfileResponse>(`/api/memory/profile${query}`);
}

export function deleteFact(id: number): Promise<FactItem> {
  return apiFetch<FactItem>(`/api/memory/profile/${id}`, { method: "DELETE" });
}

export function searchMemory(q: string): Promise<SearchResponse> {
  return apiFetch<SearchResponse>(`/api/memory/search?q=${encodeURIComponent(q)}`);
}

export function fetchShortTerm(sessionId: number): Promise<ShortTermResponse> {
  return apiFetch<ShortTermResponse>(`/api/memory/short-term?session_id=${sessionId}`);
}

export function fetchReflection(sessionId: number): Promise<ReflectionResponse> {
  return apiFetch<ReflectionResponse>(`/api/memory/reflection?session_id=${sessionId}`);
}

export function savePersona(payload: PersonaPayload): Promise<Persona> {
  return apiFetch<Persona>("/api/persona", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
}

export function retryMemoryTurn(turnId: number): Promise<RetryResponse> {
  return apiFetch<RetryResponse>(`/api/memory/retry/${turnId}`, { method: "POST" });
}
