export const TABS = [
  "profile",
  "short_term",
  "search",
  "reflection",
  "persona",
] as const;

export type TabKey = (typeof TABS)[number];

export const TAB_LABELS: Record<TabKey, string> = {
  profile: "用户档案",
  short_term: "短期记忆",
  search: "情景检索",
  reflection: "反思画像",
  persona: "人设设置",
};
