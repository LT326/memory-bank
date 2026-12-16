import { describe, expect, it } from "vitest";

import {
  formatDuration,
  formatLocalDateTime,
  formatScore,
  formatTimeRange,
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
});
