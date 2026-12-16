export type FactStatus = "active" | "superseded" | "retracted";

export interface Session {
  id: number;
  title: string | null;
  created_at: string;
  updated_at: string;
}

export interface SessionsResponse {
  items: Session[];
}

export interface SessionCreateRequest {
  title?: string | null;
}

export interface MessageItem {
  id: number;
  role: string;
  content: string;
  reasoning_content: string | null;
  created_at: string;
}

export interface TurnItem {
  id: number;
  turn_index: number;
  created_at: string;
  messages: MessageItem[];
}

export interface HistoryResponse {
  session_id: number;
  turns: TurnItem[];
}

export interface FactItem {
  id: number;
  subject: string;
  predicate: string;
  object: string;
  text: string;
  status: FactStatus;
  retracted_at: string | null;
  supersedes_id: number | null;
  evidence_turn_id: number;
  evidence_quote: string;
  created_at: string;
  updated_at: string;
  last_confirmed_at: string;
  last_recalled_at: string | null;
  confirm_count: number;
  recall_count: number;
}

export interface ProfileResponse {
  items: FactItem[];
}

export interface SummaryItem {
  version: number;
  range_start: number;
  range_end: number;
  topic: string;
  open_items: string;
  tone: string;
  stale: boolean;
  stale_reason: number | null;
  created_at: string;
}

export interface WindowMessage {
  turn_id: number;
  turn_index: number;
  role: string;
  content: string;
}

export interface ShortTermResponse {
  session_id: number;
  window: WindowMessage[];
  summary: SummaryItem | null;
  summary_version: number | null;
}

export interface ReflectionVersion {
  id: number;
  version: number;
  range_start: number;
  range_end: number;
  content: string;
  stale: boolean;
  stale_reason: number | null;
  created_at: string;
}

export interface ReflectionResponse {
  session_id: number;
  latest: ReflectionVersion | null;
  versions: ReflectionVersion[];
}

export interface RecallItem {
  pk: number;
  kind: string;
  text: string;
  session_id: number;
  turn_id: number;
  created_at: number;
  dense_cosine: number | null;
  bm25: number | null;
  bm25_raw: number | null;
  paths: string[];
  best_rank: number | null;
  rrf: number;
  final: number;
  in_time_range: boolean;
  kept_by_floor: boolean;
  annotation: string | null;
}

export interface SearchItem extends RecallItem {
  selected: boolean;
}

export interface SearchResponse {
  query: string;
  queries: string[];
  time_range: [number, number] | null;
  items: SearchItem[];
}

export type JobStatus = "pending" | "running" | "done" | "failed" | "partial";

export interface JobItem {
  id: number;
  task_type: string;
  session_id: number;
  turn_id: number | null;
  stage: string | null;
  range_start: number | null;
  range_end: number | null;
  trigger_turn_id: number | null;
  status: JobStatus;
  attempts: number;
  error: string | null;
  heartbeat_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface JobsResponse {
  items: JobItem[];
}

export interface RetryResponse {
  turn_id: number;
  requeued: string[];
}

export interface Persona {
  name: string;
  personality: string;
  style: string;
  relationship: string;
  deep_thinking: boolean;
}

export interface PersonaPayload {
  name: string;
  personality: string;
  style: string;
  relationship: string;
  deep_thinking: boolean;
}

export interface ChatRequest {
  session_id?: number | null;
  message: string;
  deep_thinking?: boolean | null;
}

export interface SessionEventPayload {
  session_id: number;
  turn_id: number;
  turn_index: number;
}

export interface RecallEventPayload {
  queries: string[];
  time_range: [number, number] | null;
  items: RecallItem[];
}

export interface DeltaEventPayload {
  delta: string;
}

export interface UsageInfo {
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
  prompt_cache_hit_tokens?: number;
  prompt_cache_miss_tokens?: number;
  [key: string]: unknown;
}

export interface DoneEventPayload {
  session_id: number;
  turn_id: number;
  turn_index: number;
  finish_reason: string;
  reasoning_ms: number;
  elapsed_ms: number;
  usage: UsageInfo | null;
}

export interface ErrorEventPayload {
  code: string;
  message: string;
}

export type ChatStreamEvent =
  | { event: "session"; data: SessionEventPayload }
  | { event: "recall"; data: RecallEventPayload }
  | { event: "reasoning"; data: DeltaEventPayload }
  | { event: "content"; data: DeltaEventPayload }
  | { event: "done"; data: DoneEventPayload }
  | { event: "error"; data: ErrorEventPayload };

export type MemoryUpdatedStatus = "done" | "failed" | "partial";

export interface MemoryUpdatedPayload {
  turn_id: number;
  status: MemoryUpdatedStatus;
  added: number;
  updated: number;
  retracted: number;
  summary_version: number | null;
}

export interface LastTurnResponse {
  session_id: number;
  turn_id: number;
  turn_index: number;
  created_at: string;
  model: string;
  deep_thinking: boolean;
  queries: string[];
  time_range: [number, number] | null;
  messages: Array<Record<string, unknown>>;
  sections: Record<string, string>;
  date_reminder: string;
  recalls: RecallItem[];
  dropped_recall_pks: number[];
  reasoning_ms: number | null;
  elapsed_ms: number | null;
  finish_reason: string | null;
  usage: UsageInfo | null;
}

export interface HealthCheck {
  ok: boolean;
  latency_ms: number;
  error?: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  checks: Record<string, HealthCheck>;
}
