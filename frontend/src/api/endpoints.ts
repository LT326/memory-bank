import { apiFetch } from "./http";
import type {
  FactItem,
  FactStatus,
  HistoryResponse,
  Persona,
  ProfileResponse,
  SearchResponse,
  SessionsResponse,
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
