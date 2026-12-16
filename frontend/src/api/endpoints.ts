import { apiFetch } from "./http";
import type { HistoryResponse, Persona, SessionsResponse } from "./types";

export function fetchSessions(): Promise<SessionsResponse> {
  return apiFetch<SessionsResponse>("/api/sessions");
}

export function fetchHistory(sessionId: number): Promise<HistoryResponse> {
  return apiFetch<HistoryResponse>(`/api/history/${sessionId}`);
}

export function fetchPersona(): Promise<Persona> {
  return apiFetch<Persona>("/api/persona");
}
