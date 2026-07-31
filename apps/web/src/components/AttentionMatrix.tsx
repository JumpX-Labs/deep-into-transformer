import { fmt, heatColor } from "@/lib/format";
import type { Matrix } from "@dit/math";

export function AttentionMatrix({
  tokensRow,
  tokensCol,
  matrix,
  highlightRow,
  selected,
  onSelect,
  title,
  showValues = true,
  /** Optional second-line labels under tokens (e.g. Chinese gloss) */
  glossRow,
  glossCol,
}: {
  tokensRow: readonly string[];
  tokensCol: readonly string[];
  matrix: Matrix;
  highlightRow?: number;
  selected?: { i: number; j: number } | null;
  onSelect?: (i: number, j: number) => void;
  title?: string;
  showValues?: boolean;
  glossRow?: readonly string[];
  glossCol?: readonly string[];
}) {
  const n = matrix.length;
  const m = matrix[0]?.length ?? 0;

  let maxFinite = 0;
  for (const row of matrix) {
    for (const v of row) {
      if (Number.isFinite(v)) maxFinite = Math.max(maxFinite, Math.abs(v));
    }
  }
  if (maxFinite === 0) maxFinite = 1;

  // Shrink cells when sentence is longer so 7×7 still fits
  const cell = n >= 6 ? 44 : 52;
  const labelW = 56;
  const labelH = glossCol ? 40 : 32;
  const width = labelW + m * cell + 8;
  const height = labelH + n * cell + 8;

  return (
    <div className="overflow-x-auto">
      {title ? (
        <div className="mb-2 text-xs font-medium text-ink-muted">{title}</div>
      ) : null}
      <svg
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        className="select-none"
        role="img"
        aria-label="attention matrix"
      >
        {tokensCol.map((t, j) => (
          <text
            key={`c-${j}`}
            x={labelW + j * cell + cell / 2}
            y={glossCol ? 14 : labelH - 10}
            textAnchor="middle"
            className="fill-ink-muted"
            style={{ fontSize: 10, fontFamily: "var(--font-mono)" }}
          >
            {t.length > 7 ? `${t.slice(0, 6)}…` : t}
          </text>
        ))}
        {glossCol?.map((g, j) => (
          <text
            key={`cg-${j}`}
            x={labelW + j * cell + cell / 2}
            y={28}
            textAnchor="middle"
            className="fill-ink-muted"
            style={{ fontSize: 9 }}
          >
            {g}
          </text>
        ))}
        {tokensRow.map((t, i) => (
          <text
            key={`r-${i}`}
            x={labelW - 6}
            y={labelH + i * cell + cell / 2 + (glossRow ? -2 : 4)}
            textAnchor="end"
            className={
              highlightRow === i ? "fill-query font-semibold" : "fill-ink-muted"
            }
            style={{ fontSize: 10, fontFamily: "var(--font-mono)" }}
          >
            {t.length > 7 ? `${t.slice(0, 6)}…` : t}
          </text>
        ))}
        {glossRow?.map((g, i) => (
          <text
            key={`rg-${i}`}
            x={labelW - 6}
            y={labelH + i * cell + cell / 2 + 10}
            textAnchor="end"
            className="fill-ink-muted"
            style={{ fontSize: 9 }}
          >
            {g}
          </text>
        ))}

        {matrix.map((row, i) =>
          row.map((v, j) => {
            const x = labelW + j * cell;
            const y = labelH + i * cell;
            const masked = !Number.isFinite(v);
            const t = masked ? 0 : Math.abs(v) / maxFinite;
            const isSel = selected?.i === i && selected?.j === j;
            const isHiRow = highlightRow === i;
            return (
              <g
                key={`${i}-${j}`}
                transform={`translate(${x},${y})`}
                className={onSelect ? "cursor-pointer" : undefined}
                onClick={() => onSelect?.(i, j)}
              >
                <rect
                  width={cell - 4}
                  height={cell - 4}
                  x={2}
                  y={2}
                  rx={5}
                  fill={
                    masked
                      ? "#e2e8f0"
                      : heatColor(t, !isHiRow && highlightRow !== undefined)
                  }
                  stroke={
                    isSel ? "#2563eb" : isHiRow ? "#93c5fd" : "transparent"
                  }
                  strokeWidth={isSel ? 2 : 1}
                />
                {masked ? (
                  <>
                    <line
                      x1={8}
                      y1={8}
                      x2={cell - 10}
                      y2={cell - 10}
                      stroke="#94a3b8"
                      strokeWidth={1.25}
                    />
                    <line
                      x1={cell - 10}
                      y1={8}
                      x2={8}
                      y2={cell - 10}
                      stroke="#94a3b8"
                      strokeWidth={1.25}
                    />
                  </>
                ) : showValues ? (
                  <text
                    x={cell / 2}
                    y={cell / 2 + 3}
                    textAnchor="middle"
                    style={{
                      fontSize: n >= 6 ? 9 : 11,
                      fontFamily: "var(--font-mono)",
                      fill: t > 0.55 ? "#0f1419" : "#5c6b7a",
                    }}
                  >
                    {fmt(v, n >= 6 ? 2 : 2)}
                  </text>
                ) : null}
              </g>
            );
          }),
        )}
      </svg>
      <p className="mt-1 text-[11px] text-ink-muted">
        行 = 谁在提问 · 列 = 看向谁 · 斜线格 = 被禁止看（比例为 0）
      </p>
    </div>
  );
}
