export type XorPoint = {
  x1: 0 | 1;
  x2: 0 | 1;
  /** 0 = 红类，1 = 绿类。 */
  target: 0 | 1;
};

/** C10 的 XOR：相同为红，不同为绿。不是语言数据。 */
export const XOR_POINTS: XorPoint[] = [
  { x1: 0, x2: 0, target: 0 },
  { x1: 0, x2: 1, target: 1 },
  { x1: 1, x2: 0, target: 1 },
  { x1: 1, x2: 1, target: 0 },
];

export const relu = (value: number) => Math.max(0, value);

/** 一颗线性单元：一条 x₁ + x₂ = 0.5 的边界，必错右上角。 */
export function singleLineScore(point: Pick<XorPoint, "x1" | "x2">): number {
  return point.x1 + point.x2 - 0.5;
}

/**
 * 两个真实 ReLU 隐藏单元。
 * h₁ 在 x₁+x₂ 超过 0.5 时打开；h₂ 只在超过 1.5 时打开。
 * 输出把“h₁ 打开且 h₂ 没打开”的中间带判为绿类，正好实现 XOR。
 */
export function xorMlpForward(point: Pick<XorPoint, "x1" | "x2">) {
  const firstPreActivation = point.x1 + point.x2 - 0.5;
  const secondPreActivation = point.x1 + point.x2 - 1.5;
  const h1 = relu(firstPreActivation);
  const h2 = relu(secondPreActivation);
  const score = h1 - 3 * h2 - 0.25;
  return {
    firstPreActivation,
    secondPreActivation,
    h1,
    h2,
    score,
    prediction: score >= 0 ? 1 as const : 0 as const,
  };
}

export function binaryPrediction(score: number): 0 | 1 {
  return score >= 0 ? 1 : 0;
}

export function accuracy(points: XorPoint[], predict: (point: XorPoint) => 0 | 1) {
  return points.filter((point) => predict(point) === point.target).length;
}
