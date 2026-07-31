import type { Matrix, Vector } from "./types";

export function zeros(rows: number, cols: number): Matrix {
  return Array.from({ length: rows }, () => Array(cols).fill(0));
}

export function dot(a: Vector, b: Vector): number {
  if (a.length !== b.length) {
    throw new Error(`dot: length mismatch ${a.length} vs ${b.length}`);
  }
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!;
  return s;
}

/** Matrix multiply A(m,k) @ B(k,n) → (m,n) */
export function matmul(A: Matrix, B: Matrix): Matrix {
  const m = A.length;
  const k = A[0]?.length ?? 0;
  const n = B[0]?.length ?? 0;
  if (B.length !== k) {
    throw new Error(`matmul: inner dim mismatch ${k} vs ${B.length}`);
  }
  const out = zeros(m, n);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let t = 0; t < k; t++) s += A[i]![t]! * B[t]![j]!;
      out[i]![j] = s;
    }
  }
  return out;
}

/** Transpose (rows, cols) → (cols, rows) */
export function transpose(A: Matrix): Matrix {
  const rows = A.length;
  const cols = A[0]?.length ?? 0;
  const out = zeros(cols, rows);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) out[j]![i] = A[i]![j]!;
  }
  return out;
}

/**
 * Softmax over a single vector.
 * Uses max-subtraction for stability. -Infinity → 0 weight.
 */
export function softmax(logits: Vector): Vector {
  let max = -Infinity;
  for (const v of logits) {
    if (v > max) max = v;
  }
  if (max === -Infinity) {
    // all masked — uniform zero (caller should avoid); return zeros
    return logits.map(() => 0);
  }
  const exps = logits.map((v) => (v === -Infinity ? 0 : Math.exp(v - max)));
  const sum = exps.reduce((a, b) => a + b, 0);
  if (sum === 0) return exps.map(() => 0);
  return exps.map((e) => e / sum);
}

/** Row-wise softmax for a matrix */
export function softmaxRows(M: Matrix): Matrix {
  return M.map((row) => softmax(row));
}

/** Multiply each row of weights (n, n_k) with V (n_k, d) → (n, d) */
export function weightedSum(weights: Matrix, V: Matrix): Matrix {
  const n = weights.length;
  const nk = V.length;
  const d = V[0]?.length ?? 0;
  const out = zeros(n, d);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < nk; j++) {
      const w = weights[i]![j]!;
      if (w === 0) continue;
      for (let t = 0; t < d; t++) out[i]![t]! += w * V[j]![t]!;
    }
  }
  return out;
}

export function shape(M: Matrix): [number, number] {
  return [M.length, M[0]?.length ?? 0];
}
