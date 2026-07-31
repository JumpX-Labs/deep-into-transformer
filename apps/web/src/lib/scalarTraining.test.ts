import { describe, expect, it } from "vitest";
import {
  finiteDifferenceGradient,
  scalarBackward,
  scalarForward,
  sgdUpdate,
} from "./scalarTraining";

describe("C12 scalar training step", () => {
  it("runs the expected forward values", () => {
    const result = scalarForward(0.2);
    expect(result.score).toBeCloseTo(0.4, 12);
    expect(result.probability).toBeCloseTo(0.59868766, 7);
    expect(result.loss).toBeCloseTo(0.51301525, 7);
  });

  it("matches the chain-rule gradient with a finite-difference check", () => {
    const backward = scalarBackward(0.2);
    const numerical = finiteDifferenceGradient(0.2);
    expect(backward.gradient).toBeCloseTo(backward.simplifiedGradient, 12);
    expect(backward.gradient).toBeCloseTo(-0.80262468, 7);
    expect(numerical.gradient).toBeCloseTo(backward.gradient, 5);
  });

  it("writes a new weight whose next forward has lower loss", () => {
    const before = scalarBackward(0.2);
    const nextWeight = sgdUpdate(before.weight, before.gradient);
    const after = scalarForward(nextWeight);
    expect(nextWeight).toBeCloseTo(0.28026247, 7);
    expect(after.loss).toBeLessThan(before.loss);
  });
});
