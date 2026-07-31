import type { Matrix } from "@dit/math";

/**
 * ONE sentence for the whole mini-course — guide, attention lab, mask lab.
 * Hand-crafted Q/K/V (not trained): when query = "it", mass lands on "cat".
 *
 * Paper dims are huge; we keep d_k tiny so numbers stay readable.
 */

export const DEMO_META = {
  paper_d_model: 512,
  paper_d_k: 64,
  teach_d_k: 2,
} as const;

/**
 * 贯穿例句：
 *   The cat slept because it was tired.
 *   那只猫睡着了，因为它太累了。
 *
 * 教学钩子：读到 it（它）时，人会回指 cat（猫）——自注意力要学会类似的「看谁」。
 */
export const STORY = {
  id: "cat-it-tired",
  en: "The cat slept because it was tired.",
  zh: "那只猫睡着了，因为它太累了。",
  /** Word pieces we treat as tokens in this demo */
  tokens: ["The", "cat", "slept", "because", "it", "was", "tired"] as const,
  /** 每个词的中文提示（不是严格翻译对齐，只为扫读） */
  gloss: ["那只", "猫", "睡着了", "因为", "它", "很", "累"] as const,
  /** 故事焦点：代词 it */
  focusIndex: 4,
  /** 人直觉上 it 应主要看向 cat */
  focusTargetIndex: 1,
  why: "读到 it（它）时，正常人会把它连回前面的 cat（猫），而不是凭空理解「它」。模型要用「互相看」的计算，做出类似的选择。",
} as const;

export type StoryToken = (typeof STORY.tokens)[number];

/** @deprecated use STORY.tokens — kept as alias so old imports keep working during edit */
export const DEMO_TOKENS = STORY.tokens;
export const MASK_TOKENS = STORY.tokens;

/**
 * d_k = 2 教学向量。
 * Key 大致分两簇：实体/代词偏向第 0 维，动词/状态偏向第 1 维。
 * Query of "it" ≈ 指物 → 与 "cat" 的 Key 最合拍。
 */
export const DEMO_Q: Matrix = [
  /* The   */ [0.3, 0.2],
  /* cat   */ [0.95, 0.05],
  /* slept */ [0.15, 0.9],
  /* because*/ [0.4, 0.35],
  /* it    */ [1.0, 0.05], // 提问：我在找「指谁」
  /* was   */ [0.2, 0.75],
  /* tired */ [0.1, 0.95],
];

export const DEMO_K: Matrix = [
  /* The   */ [0.25, 0.15],
  /* cat   */ [1.0, 0.0], // 标签：我是实体「猫」
  /* slept */ [0.1, 1.0],
  /* because*/ [0.35, 0.3],
  /* it    */ [0.85, 0.1],
  /* was   */ [0.15, 0.8],
  /* tired */ [0.05, 1.0],
];

/** Value：略作区分，混合结果能看出「掺进了谁的信息」 */
export const DEMO_V: Matrix = [
  [0.1, 0.0],
  [1.0, 0.0], // cat 的内容
  [0.0, 1.0],
  [0.2, 0.2],
  [0.7, 0.1],
  [0.1, 0.6],
  [0.0, 0.9],
];

/** Mask / attention labs share the same matrices */
export const MASK_LAB_Q = DEMO_Q;
export const MASK_LAB_K = DEMO_K;
export const MASK_LAB_V = DEMO_V;
