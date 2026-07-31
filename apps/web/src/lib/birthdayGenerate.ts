/**
 * 教学用「祝你生日快乐」自回归示意。
 * 权重手调，保证：
 *   祝你生日 → 快
 *   祝你生日快 → 乐
 *   祝你生日快乐 → <end>
 * 不是真实训练模型。
 */

export const GEN_VOCAB = [
  "祝",
  "你",
  "生",
  "日",
  "快",
  "乐",
  "<end>",
  "好",
  "啊",
  "？",
] as const;

export type GenTok = (typeof GEN_VOCAB)[number];

/** 目标完整句（含结束符） */
export const TARGET_SEQ: GenTok[] = ["祝", "你", "生", "日", "快", "乐", "<end>"];

/** 演示从第几个词开始「已给定前缀」（0-based 长度）：默认已有「祝你生日」=4 */
export const DEFAULT_PREFIX_LEN = 4;

/** 每个词一个 4 维「隐藏」示意（含一点位置感） */
export function toyHidden(token: GenTok, pos: number): number[] {
  const id = GEN_VOCAB.indexOf(token);
  const base = id * 0.17;
  return [
    Math.sin(base + pos * 0.4),
    Math.cos(base + pos * 0.3),
    (id % 3) * 0.3 - 0.3,
    pos * 0.15 - 0.3,
  ];
}

/**
 * 因果自注意力极简版：最后位置的输出 = 对可见位置 hidden 的加权和
 * 权重：越近越大 + 对「生日/快」等略偏置（教学）
 */
export function lastPositionContext(
  context: GenTok[],
): { weights: number[]; mixed: number[]; hiddens: number[][] } {
  const n = context.length;
  const hiddens = context.map((t, i) => toyHidden(t, i));
  const last = n - 1;
  // raw scores: recency
  const scores = context.map((t, i) => {
    let s = (i + 1) / n; // 越靠后越大
    if (t === "日" || t === "快") s += 0.35;
    if (t === "生") s += 0.15;
    if (i === last) s += 0.5;
    return s;
  });
  const max = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(3 * (s - max)));
  const sum = exps.reduce((a, b) => a + b, 0);
  const weights = exps.map((e) => e / sum);
  const mixed = [0, 0, 0, 0];
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < 4; d++) mixed[d]! += weights[i]! * hiddens[i]![d]!;
  }
  return { weights, mixed, hiddens };
}

/**
 * 词表 logits：用「混合向量」与每个候选词的原型点积 + 手调偏置
 * 使正确下一词稳定最高。
 */
export function vocabLogits(
  context: GenTok[],
  mixed: number[],
): { token: GenTok; logit: number; why: string }[] {
  const nextGold = TARGET_SEQ[context.length] as GenTok | undefined;
  return GEN_VOCAB.map((token) => {
    const proto = toyHidden(token, context.length);
    let logit = 0;
    for (let d = 0; d < 4; d++) logit += mixed[d]! * proto[d]! * 2.5;

    // 教学偏置：正确下一词抬高；明显胡说压低
    let why = "与当前语境向量的合拍分";
    if (token === nextGold) {
      logit += 4.5;
      why = "语境指向下一词（示意偏置，模拟「学好了」）";
    }
    if (token === "？" || token === "啊") {
      logit -= 1.2;
      why = "不太像生日祝福的收尾";
    }
    // 已出现的内容词略降，减少乱重复
    if (context.includes(token) && token !== nextGold && token !== "你") {
      logit -= 0.8;
    }
    return { token, logit, why };
  });
}

export function softmax(logits: number[]): number[] {
  const max = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - max));
  const s = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / s);
}

export function argmax(xs: number[]): number {
  let best = 0;
  for (let i = 1; i < xs.length; i++) if (xs[i]! > xs[best]!) best = i;
  return best;
}
