export function fmt(n: number, digits = 3): string {
  if (!Number.isFinite(n)) return n === -Infinity ? "−∞" : "NaN";
  const abs = Math.abs(n);
  if (abs !== 0 && abs < 0.001) return n.toExponential(2);
  return n.toFixed(digits);
}

export function heatColor(t: number, muted = false): string {
  // t in [0,1] → soft green intensity on paper bg
  const x = Math.max(0, Math.min(1, t));
  const alpha = muted ? 0.15 + x * 0.35 : 0.12 + x * 0.75;
  return `rgba(26, 107, 74, ${alpha})`;
}
