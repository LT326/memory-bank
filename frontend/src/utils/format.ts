import type { RecallItem } from "../api/types";

export function formatScore(value: number | null | undefined, digits: number): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return value.toFixed(digits);
}

export function formatDuration(ms: number): string {
  const safe = Number.isFinite(ms) && ms > 0 ? ms : 0;
  return `${(safe / 1000).toFixed(1)} 秒`;
}

function pad2(value: number): string {
  return String(value).padStart(2, "0");
}

export function formatLocalDateTime(value: string | number | null | undefined): string {
  if (value === null || value === undefined || value === "") {
    return "—";
  }
  const date = typeof value === "number" ? new Date(value * 1000) : new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "—";
  }
  const datePart = `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())}`;
  const timePart = `${pad2(date.getHours())}:${pad2(date.getMinutes())}:${pad2(date.getSeconds())}`;
  return `${datePart} ${timePart}`;
}

export function formatTimeRange(range: [number, number] | null): string {
  if (!range) {
    return "无时间窗";
  }
  return `${formatLocalDateTime(range[0])} ~ ${formatLocalDateTime(range[1])}`;
}

export function statusLabel(status: string): string {
  if (status === "active") {
    return "有效";
  }
  if (status === "superseded") {
    return "已替代";
  }
  if (status === "retracted") {
    return "已撤回";
  }
  return status;
}

export function recallScores(item: RecallItem): Array<{ label: string; value: string }> {
  return [
    { label: "dense", value: formatScore(item.dense_cosine, 4) },
    { label: "bm25", value: formatScore(item.bm25, 4) },
    { label: "bm25_raw", value: formatScore(item.bm25_raw, 4) },
    { label: "rrf", value: formatScore(item.rrf, 6) },
    { label: "final", value: formatScore(item.final, 6) },
  ];
}

export function staleWarning(staleReason: number | null): string {
  if (staleReason === null) {
    return "摘要已失效，等待重算";
  }
  return `摘要已失效，等待重算（原因 fact #${staleReason}）`;
}
