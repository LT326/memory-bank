import { describe, expect, it } from "vitest";

import type { RecallItem } from "../../api/types";
import {
  formatDuration,
  formatLocalDateTime,
  formatScore,
  formatTimeRange,
  recallScores,
  staleWarning,
  statusLabel,
} from "../format";

describe("format utils", () => {
  it("formatScore 保留位数并将 null/undefined/NaN 显示为破折号", () => {
    expect(formatScore(0.812345, 4)).toBe("0.8123");
    expect(formatScore(0.0327874, 6)).toBe("0.032787");
    expect(formatScore(0, 4)).toBe("0.0000");
    expect(formatScore(null, 4)).toBe("—");
    expect(formatScore(undefined, 6)).toBe("—");
    expect(formatScore(Number.NaN, 4)).toBe("—");
  });

  it("formatDuration 秒保留一位小数并兜底非正数", () => {
    expect(formatDuration(1500)).toBe("1.5 秒");
    expect(formatDuration(100)).toBe("0.1 秒");
    expect(formatDuration(0)).toBe("0.0 秒");
    expect(formatDuration(-50)).toBe("0.0 秒");
    expect(formatDuration(Number.NaN)).toBe("0.0 秒");
  });

  it("formatLocalDateTime 按本地时区输出 YYYY-MM-DD HH:mm:ss，空值与非法值显示破折号", () => {
    const local = new Date(2026, 11, 16, 9, 5, 7);
    expect(formatLocalDateTime(local.toISOString())).toBe("2026-12-16 09:05:07");
    expect(formatLocalDateTime(Math.floor(local.getTime() / 1000))).toBe("2026-12-16 09:05:07");
    expect(formatLocalDateTime(null)).toBe("—");
    expect(formatLocalDateTime(undefined)).toBe("—");
    expect(formatLocalDateTime("")).toBe("—");
    expect(formatLocalDateTime("not-a-date")).toBe("—");
  });

  it("formatTimeRange 展示本地起止时间，null 显示无时间窗", () => {
    const start = new Date(2026, 11, 15, 0, 0, 0);
    const end = new Date(2026, 11, 15, 23, 59, 59);
    expect(formatTimeRange(null)).toBe("无时间窗");
    expect(formatTimeRange([Math.floor(start.getTime() / 1000), Math.floor(end.getTime() / 1000)])).toBe(
      "2026-12-15 00:00:00 ~ 2026-12-15 23:59:59",
    );
  });

  it("statusLabel 映射三种状态并原样返回未知值", () => {
    expect(statusLabel("active")).toBe("有效");
    expect(statusLabel("superseded")).toBe("已替代");
    expect(statusLabel("retracted")).toBe("已撤回");
    expect(statusLabel("paused")).toBe("paused");
  });

  it("recallScores 固定五路分数顺序与精度，null 显示破折号", () => {
    const item: RecallItem = {
      pk: 1,
      kind: "chunk",
      text: "文本",
      session_id: 1,
      turn_id: 1,
      created_at: 1700000000,
      dense_cosine: 0.81234,
      bm25: 3.14159,
      bm25_raw: null,
      paths: ["dense"],
      best_rank: 1,
      rrf: 0.032787,
      final: 0.04918,
      in_time_range: false,
      kept_by_floor: true,
      annotation: null,
    };
    expect(recallScores(item)).toEqual([
      { label: "dense", value: "0.8123" },
      { label: "bm25", value: "3.1416" },
      { label: "bm25_raw", value: "—" },
      { label: "rrf", value: "0.032787" },
      { label: "final", value: "0.049180" },
    ]);
  });

  it("staleWarning 有原因时拼 fact id，无原因时不拼", () => {
    expect(staleWarning(99)).toBe("摘要已失效，等待重算（原因 fact #99）");
    expect(staleWarning(null)).toBe("摘要已失效，等待重算");
  });
});
