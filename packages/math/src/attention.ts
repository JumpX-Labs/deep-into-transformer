import { dot, matmul, softmaxRows, transpose, weightedSum, zeros } from "./ops";
import type {
  AttentionForwardInput,
  AttentionForwardResult,
  MaskKind,
  Matrix,
} from "./types";

/** Causal (lower-triangular) mask: position i may attend to j only if j <= i */
export function applyCausalMask(
  scores: Matrix,
  visibleLen?: number,
): Matrix {
  const n = scores.length;
  const nk = scores[0]?.length ?? 0;
  const limit = visibleLen ?? n;
  const out = zeros(n, nk);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < nk; j++) {
      const queryAllowed = i < limit;
      const keyAllowed = j <= i && j < limit;
      out[i]![j] = queryAllowed && keyAllowed ? scores[i]![j]! : -Infinity;
    }
  }
  return out;
}

export function applyMask(
  scores: Matrix,
  kind: MaskKind = "none",
  visibleLen?: number,
): Matrix {
  if (kind === "causal") return applyCausalMask(scores, visibleLen);
  if (visibleLen === undefined) {
    return scores.map((row) => row.slice());
  }
  // optional length crop without causal (rarely used)
  const n = scores.length;
  const nk = scores[0]?.length ?? 0;
  const out = zeros(n, nk);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < nk; j++) {
      out[i]![j] =
        i < visibleLen && j < visibleLen ? scores[i]![j]! : -Infinity;
    }
  }
  return out;
}

/**
 * Scaled dot-product attention:
 *   Attention(Q,K,V) = softmax(mask(Q K^T / √d_k)) V
 *
 * Exposes intermediate tensors for teaching UIs.
 */
export function scaledDotProductAttention(
  input: AttentionForwardInput,
): AttentionForwardResult {
  const { Q, K, V, mask = "none", visibleLen } = input;
  const d_k = Q[0]?.length ?? 0;
  if (d_k === 0) {
    throw new Error("scaledDotProductAttention: empty Q");
  }
  const scale = input.scale ?? 1 / Math.sqrt(d_k);

  // scores = Q @ K^T  → (n, n_k)
  const scores = matmul(Q, transpose(K));

  const scaled: Matrix = scores.map((row) => row.map((v) => v * scale));
  const scaledMasked = applyMask(scaled, mask, visibleLen);
  const weights = softmaxRows(scaledMasked);
  const output = weightedSum(weights, V);

  return { scores, scaledMasked, weights, output, scale };
}

/** Convenience: single query vector against full K, V (vector lens in UI) */
export function attendOne(
  q: number[],
  K: Matrix,
  V: Matrix,
  opts?: { scale?: number; maskToIndex?: number },
): { scores: number[]; weights: number[]; output: number[] } {
  const d = q.length;
  const scale = opts?.scale ?? 1 / Math.sqrt(d);
  const scores = K.map((k) => dot(q, k) * scale);
  const masked =
    opts?.maskToIndex === undefined
      ? scores
      : scores.map((s, j) => (j <= opts.maskToIndex! ? s : -Infinity));
  const weights = softmaxRows([masked])[0]!;
  const output = weightedSum([weights], V)[0]!;
  return { scores: masked, weights, output };
}
