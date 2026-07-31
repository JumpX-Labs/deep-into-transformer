import { describe, expect, it } from "vitest";
import { buildBigram, lastChar, nextProbs } from "./bigramBirthday";
import { encodeForTinyModel, runTinyCausalLm, tinyModelPack } from "./tinyCausalLm";

const totalVariation = (left: number[], right: number[]) =>
  0.5 * left.reduce(
    (sum, probability, index) => sum + Math.abs(probability - right[index]!),
    0,
  );

describe("C13 same-task model comparison", () => {
  const left = "机器正在学习";
  const right = "我喜欢学习";

  it("uses two known-token contexts with the same final token", () => {
    expect(lastChar(left)).toBe("习");
    expect(lastChar(right)).toBe("习");
    expect(encodeForTinyModel(left).every((token) => token.known)).toBe(true);
    expect(encodeForTinyModel(right).every((token) => token.known)).toBe(true);
  });

  it("forces Bigram to return exactly the same row", () => {
    const model = buildBigram(tinyModelPack.training.trainCorpus);
    expect(nextProbs(model, lastChar(left))).toEqual(
      nextProbs(model, lastChar(right)),
    );
  });

  it("gets different full distributions from the frozen Transformer", () => {
    const leftResult = runTinyCausalLm(left);
    const rightResult = runTinyCausalLm(right);
    const leftProbabilities = leftResult.probabilities.at(-1)!;
    const rightProbabilities = rightResult.probabilities.at(-1)!;
    expect(totalVariation(leftProbabilities, rightProbabilities)).toBeGreaterThan(0.1);
  });
});
