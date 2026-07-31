/** 单个训练位置的负对数似然；probability 必须严格位于 (0, 1]。 */
export function negativeLogLikelihood(probability: number): number {
  if (!(probability > 0 && probability <= 1)) {
    throw new Error("target probability must be in (0, 1]");
  }
  return -Math.log(probability);
}

/** 多个有效 Token 位置的平均负对数似然。 */
export function meanNegativeLogLikelihood(probabilities: number[]): number {
  if (probabilities.length === 0) {
    throw new Error("at least one target probability is required");
  }
  return probabilities.reduce(
    (sum, probability) => sum + negativeLogLikelihood(probability),
    0,
  ) / probabilities.length;
}
