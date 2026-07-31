import { describe, expect, it } from "vitest";
import {
  C09_POINTS,
  C09_START,
  C09_WORKING,
  perceptronAccuracy,
  perceptronPrediction,
  perceptronScore,
} from "./perceptron";

describe("C09 perceptron", () => {
  it("starts with four of eight points wrong, then a shared parameter set fixes all eight", () => {
    expect(perceptronAccuracy(C09_POINTS, C09_START)).toBe(0.5);
    expect(perceptronAccuracy(C09_POINTS, C09_WORKING)).toBe(1);
  });

  it("uses the same three parameters to score every input", () => {
    const first = C09_POINTS[0]!;
    const last = C09_POINTS.at(-1)!;
    expect(perceptronScore(first, C09_START)).toBeCloseTo(-0.125, 12);
    expect(perceptronScore(first, C09_WORKING)).toBeCloseTo(0.5, 12);
    expect(perceptronPrediction(perceptronScore(last, C09_WORKING))).toBe(-1);
  });
});
