export type ScalarTrainingConfig = {
  input: number;
  target: 0 | 1;
  learningRate: number;
};

export const C12_CONFIG: ScalarTrainingConfig = {
  input: 2,
  target: 1,
  learningRate: 0.1,
};

export function sigmoid(value: number) {
  return 1 / (1 + Math.exp(-value));
}

export function binaryCrossEntropy(probability: number, target: 0 | 1) {
  return -(
    target * Math.log(probability) +
    (1 - target) * Math.log(1 - probability)
  );
}

export function scalarForward(
  weight: number,
  config: ScalarTrainingConfig = C12_CONFIG,
) {
  const score = weight * config.input;
  const probability = sigmoid(score);
  const loss = binaryCrossEntropy(probability, config.target);
  return { weight, score, probability, loss };
}

/** 把 dL/dp、dp/dz、dz/dw 沿同一次 forward 的计算链相乘。 */
export function scalarBackward(
  weight: number,
  config: ScalarTrainingConfig = C12_CONFIG,
) {
  const forward = scalarForward(weight, config);
  const dLossDProbability =
    (forward.probability - config.target) /
    (forward.probability * (1 - forward.probability));
  const dProbabilityDScore =
    forward.probability * (1 - forward.probability);
  const dScoreDWeight = config.input;
  const gradient =
    dLossDProbability * dProbabilityDScore * dScoreDWeight;
  return {
    ...forward,
    dLossDProbability,
    dProbabilityDScore,
    dScoreDWeight,
    gradient,
    simplifiedGradient:
      (forward.probability - config.target) * config.input,
  };
}

export function sgdUpdate(
  weight: number,
  gradient: number,
  learningRate = C12_CONFIG.learningRate,
) {
  return weight - learningRate * gradient;
}

/** 用左右各挪 epsilon 的 Loss 差，数值检查解析梯度方向。 */
export function finiteDifferenceGradient(
  weight: number,
  epsilon = 0.001,
  config: ScalarTrainingConfig = C12_CONFIG,
) {
  const left = scalarForward(weight - epsilon, config);
  const right = scalarForward(weight + epsilon, config);
  return {
    epsilon,
    left,
    right,
    gradient: (right.loss - left.loss) / (2 * epsilon),
  };
}
