export type ReadingLevel = "guided" | "complete" | "research";

const READING_LEVEL_KEY = "deep-into-transformer:reading-level";

export const READING_LEVELS: Array<{
  id: ReadingLevel;
  title: string;
  short: string;
  description: string;
}> = [
  {
    id: "guided",
    title: "第一次读",
    short: "补桥 + 例子",
    description: "显示初级入口和逐项例子；公式下潜保持收起。默认从这里开始。",
  },
  {
    id: "complete",
    title: "完整学习",
    short: "主线 + 术语",
    description: "隐藏额外补桥，保留完整正文；需要时自己展开数学与工程下潜。",
  },
  {
    id: "research",
    title: "研究下潜",
    short: "公式全展开",
    description: "显示完整正文，并自动展开公式、工程边界与研究级补充。",
  },
];

export function readRememberedReadingLevel(): ReadingLevel {
  try {
    const stored = window.localStorage.getItem(READING_LEVEL_KEY);
    if (stored === "guided" || stored === "complete" || stored === "research") {
      return stored;
    }
  } catch {
    // 阅读分层是增强功能；存储不可用时保持默认入口。
  }
  return "guided";
}

export function rememberReadingLevel(level: ReadingLevel) {
  try {
    window.localStorage.setItem(READING_LEVEL_KEY, level);
  } catch {
    // 不影响正文阅读。
  }
}
