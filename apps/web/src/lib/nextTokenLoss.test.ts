import { describe, expect, it } from "vitest";
import { runTinyCausalLm, tinyModelPack } from "./tinyCausalLm";
import {
  meanNegativeLogLikelihood,
  negativeLogLikelihood,
} from "./nextTokenLoss";

describe("C11 next-token loss", () => {
  it("turns higher target probability into lower loss", () => {
    expect(negativeLogLikelihood(0.1)).toBeCloseTo(2.302585, 6);
    expect(negativeLogLikelihood(0.5)).toBeCloseTo(0.693147, 6);
    expect(negativeLogLikelihood(0.9)).toBeCloseTo(0.105361, 6);
  });

  it("averages the loss over several token positions", () => {
    expect(meanNegativeLogLikelihood([0.5, 0.25])).toBeCloseTo(1.039721, 6);
  });

  it("uses the real frozen tiny Transformer probability for 祝你生日快 → 乐", () => {
    const result = runTinyCausalLm("祝你生日快");
    const targetId = tinyModelPack.tokenizer.tokens.indexOf("乐");
    const probability = result.probabilities.at(-1)![targetId]!;
    expect(probability).toBeGreaterThan(0.999);
    expect(negativeLogLikelihood(probability)).toBeLessThan(0.001);
  });
});
