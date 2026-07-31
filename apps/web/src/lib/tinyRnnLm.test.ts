import { describe, expect, it } from "vitest";
import { runTinyRnn, tinyRnnPack } from "@/lib/tinyRnnLm";

describe("tiny trained RNN", () => {
  it("ships real training provenance", () => {
    expect(tinyRnnPack.manifest.trained).toBe(true);
    expect(tinyRnnPack.manifest.mock).toBe(false);
    expect(tinyRnnPack.training.corpus).toHaveLength(34);
    expect(tinyRnnPack.training.history.at(-1)!.loss).toBeLessThan(
      tinyRnnPack.training.history[0]!.loss,
    );
  });

  it("reuses one recurrent model while changing hidden state over time", () => {
    const steps = runTinyRnn("祝你生日快");
    expect(steps).toHaveLength(6);
    expect(steps[0]!.hidden).toHaveLength(tinyRnnPack.config.d_model);
    expect(steps[0]!.recurrentContribution.every((value) => value === 0)).toBe(
      true,
    );
    for (const step of steps) {
      for (let index = 0; index < tinyRnnPack.config.d_model; index += 1) {
        const recurrentDot = tinyRnnPack.weights.recurrentWeight[index]!
          .reduce(
            (sum, weight, hiddenIndex) =>
              sum + weight * step.previousHidden[hiddenIndex]!,
            0,
          );
        expect(step.recurrentContribution[index]).toBeCloseTo(recurrentDot, 12);
        expect(step.preActivation[index]).toBeCloseTo(
          step.inputContribution[index]! +
            step.recurrentContribution[index]! +
            step.bias[index]!,
          12,
        );
        expect(step.hidden[index]).toBeCloseTo(
          Math.tanh(step.preActivation[index]!),
          12,
        );
      }
    }
    expect(steps[1]!.hidden).not.toEqual(steps[2]!.hidden);
    expect(steps.at(-1)!.top[0]!.token).toBe("乐");
  });

  it("keeps the same embedding while context changes recurrent state", () => {
    const left = runTinyRnn("机器正在学习").at(-1)!;
    const right = runTinyRnn("语言模型学习").at(-1)!;

    expect(left.token).toBe("习");
    expect(right.token).toBe("习");
    expect(left.embedding).toEqual(right.embedding);
    expect(left.previousHidden).not.toEqual(right.previousHidden);
    expect(left.hidden).not.toEqual(right.hidden);
  });
});
