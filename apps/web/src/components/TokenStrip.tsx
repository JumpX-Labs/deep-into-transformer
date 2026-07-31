export function TokenStrip({
  tokens,
  activeIndex,
  onSelect,
  dimAfter,
}: {
  tokens: readonly string[];
  activeIndex?: number;
  onSelect?: (i: number) => void;
  /** tokens with index >= dimAfter appear muted (future / masked region cue) */
  dimAfter?: number;
}) {
  return (
    <div className="flex flex-wrap gap-2">
      {tokens.map((t, i) => {
        const active = activeIndex === i;
        const dim = dimAfter !== undefined && i >= dimAfter;
        return (
          <button
            key={`${t}-${i}`}
            type="button"
            onClick={() => onSelect?.(i)}
            disabled={!onSelect}
            className={[
              "rounded-lg border px-3 py-1.5 text-sm font-medium transition-all",
              active
                ? "border-query bg-query/10 text-query shadow-sm"
                : dim
                  ? "border-dashed border-line text-ink-muted/50"
                  : "border-line bg-paper-elevated text-ink hover:border-ink/30",
              onSelect ? "cursor-pointer" : "cursor-default",
            ].join(" ")}
          >
            <span className="mr-1.5 font-mono text-[10px] text-ink-muted">
              {i}
            </span>
            {t}
          </button>
        );
      })}
    </div>
  );
}
