import { describe, expect, it } from "vitest";
import { scaledDotProductAttention, softmax } from "./index";

describe("softmax", () => {
  it("sums to 1", () => {
    const p = softmax([1, 2, 3]);
    const sum = p.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 10);
    expect(p[2]!).toBeGreaterThan(p[1]!);
  });

  it("maps -Infinity to 0", () => {
    const p = softmax([1, -Infinity, 1]);
    expect(p[1]!).toBe(0);
    expect(p[0]! + p[2]!).toBeCloseTo(1, 10);
  });
});

describe("scaledDotProductAttention", () => {
  const Q = [
    [1, 0],
    [0, 1],
  ];
  const K = [
    [1, 0],
    [0, 1],
  ];
  const V = [
    [10, 0],
    [0, 20],
  ];

  it("self-attention without mask is row-stochastic and mixes V", () => {
    const r = scaledDotProductAttention({ Q, K, V });
    for (const row of r.weights) {
      expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 8);
    }
    // q0 aligns with k0 → mostly first value vector
    expect(r.output[0]![0]!).toBeGreaterThan(r.output[0]![1]!);
  });

  it("causal mask zeros future keys", () => {
    const r = scaledDotProductAttention({ Q, K, V, mask: "causal" });
    // row 0 may only see col 0
    expect(r.weights[0]![1]!).toBeCloseTo(0, 10);
    expect(r.weights[0]![0]!).toBeCloseTo(1, 10);
    // row 1 may see both
    expect(r.weights[1]![0]! + r.weights[1]![1]!).toBeCloseTo(1, 8);
  });

  it("exposes scale = 1/sqrt(d_k)", () => {
    const r = scaledDotProductAttention({ Q, K, V });
    expect(r.scale).toBeCloseTo(1 / Math.sqrt(2), 10);
  });
});
