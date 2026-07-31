export type PerceptronPoint = {
  x1: number;
  x2: number;
  /** 1 = 绿色目标，-1 = 红色目标。 */
  label: 1 | -1;
};

export type PerceptronParameters = {
  w1: number;
  w2: number;
  b: number;
};

/** C09 的小型、线性可分教学数据；不是 NLP 语料。 */
export const C09_POINTS: PerceptronPoint[] = [
  { x1: 0.7, x2: 0.8, label: 1 },
  { x1: 0.85, x2: 0.6, label: 1 },
  { x1: 0.6, x2: 0.9, label: 1 },
  { x1: 0.75, x2: 0.55, label: 1 },
  { x1: 0.2, x2: 0.25, label: -1 },
  { x1: 0.15, x2: 0.4, label: -1 },
  { x1: 0.35, x2: 0.2, label: -1 },
  { x1: 0.25, x2: 0.35, label: -1 },
];

/** 故意让所有绿色点落在红侧，作为 C09 的起点。 */
export const C09_START: PerceptronParameters = { w1: 0.25, w2: 0.25, b: -0.5 };
export const C09_WORKING: PerceptronParameters = { w1: 1, w2: 1, b: -1 };

export function perceptronScore(
  point: Pick<PerceptronPoint, "x1" | "x2">,
  parameters: PerceptronParameters,
): number {
  return parameters.w1 * point.x1 + parameters.w2 * point.x2 + parameters.b;
}

export function perceptronPrediction(score: number): 1 | -1 {
  return score >= 0 ? 1 : -1;
}

export function perceptronAccuracy(
  points: PerceptronPoint[],
  parameters: PerceptronParameters,
): number {
  return points.filter(
    (point) => perceptronPrediction(perceptronScore(point, parameters)) === point.label,
  ).length / points.length;
}
