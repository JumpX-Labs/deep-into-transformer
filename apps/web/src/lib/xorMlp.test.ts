import { describe, expect, it } from "vitest";
import {
  XOR_POINTS,
  accuracy,
  binaryPrediction,
  singleLineScore,
  xorMlpForward,
} from "./xorMlp";

describe("C10 XOR MLP", () => {
  it("shows the single straight-line unit missing one XOR corner", () => {
    expect(accuracy(XOR_POINTS, (point) => binaryPrediction(singleLineScore(point)))).toBe(3);
    expect(singleLineScore(XOR_POINTS[3]!)).toBeCloseTo(1.5, 12);
  });

  it("runs a real two-ReLU forward pass that solves all four corners", () => {
    expect(accuracy(XOR_POINTS, (point) => xorMlpForward(point).prediction)).toBe(4);
    const upperRight = xorMlpForward(XOR_POINTS[3]!);
    expect(upperRight.h1).toBeCloseTo(1.5, 12);
    expect(upperRight.h2).toBeCloseTo(0.5, 12);
    expect(upperRight.score).toBeCloseTo(-0.25, 12);
  });
});
