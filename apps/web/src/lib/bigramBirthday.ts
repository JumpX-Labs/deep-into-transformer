/** 透明的字符 Bigram。调用方显式交入语料与词表，避免暗藏演示常量。 */

export type BigramModel = {
  vocab: string[];
  /** count[prev][next] */
  counts: Record<string, Record<string, number>>;
  /** 行和 */
  rowSum: Record<string, number>;
  corpus: string[];
  bos: string;
};

export type BigramTicket = {
  lineIndex: number;
  pairIndex: number;
  line: string;
  previous: string;
  next: string;
};

/** 把每行拆成有方向的相邻 Token 票据；pairIndex 指向 previous 在 [BOS, ...line] 中的位置。 */
export function extractBigramTickets(corpus: string[], bos = "<BOS>"): BigramTicket[] {
  return corpus.flatMap((line, lineIndex) => {
    const tokens = [bos, ...line];
    return tokens.slice(0, -1).map((previous, pairIndex) => ({
      lineIndex,
      pairIndex,
      line,
      previous,
      next: tokens[pairIndex + 1]!,
    }));
  });
}

export function buildBigram(
  corpus: string[],
  vocabulary?: string[],
  bos = "<BOS>",
): BigramModel {
  const counts: Record<string, Record<string, number>> = {};
  const vocabSet = new Set<string>();

  for (const line of corpus) {
    const chars = [bos, ...line];
    for (const c of chars) vocabSet.add(c);
  }

  for (const ticket of extractBigramTickets(corpus, bos)) {
    counts[ticket.previous] ??= {};
    counts[ticket.previous]![ticket.next] =
      (counts[ticket.previous]![ticket.next] ?? 0) + 1;
  }

  const rowSum: Record<string, number> = {};
  for (const a of Object.keys(counts)) {
    rowSum[a] = Object.values(counts[a]!).reduce((s, n) => s + n, 0);
  }

  return {
    vocab: [...vocabSet].sort(),
    ...(vocabulary ? { vocab: [...vocabulary] } : {}),
    counts,
    rowSum,
    corpus: [...corpus],
    bos,
  };
}

/** 最大似然 P(next|prev)；没有观察过的上一 Token 不伪造概率。 */
export function nextProbs(
  model: BigramModel,
  prev: string,
): { token: string; p: number; count: number }[] {
  const row = model.counts[prev];
  if (!row || !model.rowSum[prev]) {
    return [];
  }
  const sum = model.rowSum[prev]!;
  return Object.entries(row)
    .map(([token, count]) => ({ token, p: count / sum, count }))
    .sort((a, b) => b.p - a.p);
}

export type BigramSequenceTerm = {
  previous: string;
  next: string;
  count: number;
  rowTotal: number;
  probability: number;
};

/** 按 Bigram 条件概率为一段文本逐相邻对计分；包含 BOS → 首 Token。 */
export function scoreBigramSequence(model: BigramModel, text: string): {
  terms: BigramSequenceTerm[];
  probability: number;
} {
  const tokens = [model.bos, ...text];
  const terms = tokens.slice(0, -1).map((previous, index) => {
    const next = tokens[index + 1]!;
    const count = model.counts[previous]?.[next] ?? 0;
    const rowTotal = model.rowSum[previous] ?? 0;
    return {
      previous,
      next,
      count,
      rowTotal,
      probability: rowTotal > 0 ? count / rowTotal : 0,
    };
  });
  return {
    terms,
    probability: terms.reduce((product, term) => product * term.probability, 1),
  };
}

export function sampleFrom(
  dist: { token: string; p: number }[],
  temperature = 1,
  random: () => number = Math.random,
): string {
  if (!dist.length) return "？";
  if (temperature <= 0.05) return dist[0]!.token;
  const logits = dist.map(
    (d) => Math.log(Math.max(d.p, Number.MIN_VALUE)) / temperature,
  );
  const max = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - max));
  const z = exps.reduce((a, b) => a + b, 0);
  let r = random() * z;
  for (let i = 0; i < dist.length; i++) {
    r -= exps[i]!;
    if (r <= 0) return dist[i]!.token;
  }
  return dist[dist.length - 1]!.token;
}

export function temperatureDistribution<T extends { token: string; p: number }>(
  dist: T[],
  temperature: number,
): Array<T & { adjustedP: number }> {
  if (!dist.length) return [];
  const safeTemperature = Math.max(temperature, 0.05);
  const logits = dist.map(
    (item) =>
      Math.log(Math.max(item.p, Number.MIN_VALUE)) / safeTemperature,
  );
  const maximum = Math.max(...logits);
  const exponents = logits.map((value) => Math.exp(value - maximum));
  const total = exponents.reduce((sum, value) => sum + value, 0);
  return dist
    .map((item, index) => ({ ...item, adjustedP: exponents[index]! / total }))
    .sort((left, right) => right.adjustedP - left.adjustedP);
}

/** 以 2 为底的 Shannon entropy；0 概率项按极限贡献 0。 */
export function entropyBits(probabilities: number[]): number {
  return probabilities.reduce(
    (sum, probability) =>
      probability > 0 ? sum - probability * Math.log2(probability) : sum,
    0,
  );
}

export function lastChar(prefix: string): string {
  const chars = [...prefix];
  return chars[chars.length - 1] ?? "";
}
