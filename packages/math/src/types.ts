/** Row-major matrices as nested number arrays for teaching clarity. */

export type Vector = number[];
export type Matrix = number[][];

export type MaskKind = "none" | "causal";

export interface AttentionForwardInput {
  /** (n, d_k) */
  Q: Matrix;
  /** (n_k, d_k) — for self-attn n_k === n; for cross-attn may differ */
  K: Matrix;
  /** (n_k, d_v) */
  V: Matrix;
  /** scale factor; default 1/sqrt(d_k) */
  scale?: number;
  mask?: MaskKind;
  /**
   * For causal mask in inference-style demos: only first `visibleLen` keys
   * are considered for each query row i (and j <= i still applies).
   * If omitted, full sequence length of Q is used.
   */
  visibleLen?: number;
}

export interface AttentionForwardResult {
  /** (n, n_k) raw scores q·k before scale/mask */
  scores: Matrix;
  /** (n, n_k) after scale + mask (-Infinity on illegal) */
  scaledMasked: Matrix;
  /** (n, n_k) softmax probabilities; masked positions ~ 0 */
  weights: Matrix;
  /** (n, d_v) */
  output: Matrix;
  scale: number;
}
