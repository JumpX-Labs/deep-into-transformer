import { STORY } from "@/lib/demoData";

/** The working sentence — shown as content, not as a product feature. */
export function StoryBanner({
  activeIndex,
  dimAfter,
  onSelect,
  caption,
}: {
  activeIndex?: number;
  dimAfter?: number;
  onSelect?: (i: number) => void;
  caption?: string;
}) {
  return (
    <div className="rounded-2xl border border-line bg-paper-elevated p-4 shadow-sm">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="text-sm text-ink">{STORY.zh}</p>
        {caption ? (
          <p className="max-w-sm text-right text-[11px] text-ink-muted">
            {caption}
          </p>
        ) : null}
      </div>

      <div className="mt-3 flex flex-wrap gap-1.5">
        {STORY.tokens.map((t, i) => {
          const active = activeIndex === i;
          const dim = dimAfter !== undefined && i >= dimAfter;
          const isFocus = i === STORY.focusIndex;
          const isTarget = i === STORY.focusTargetIndex;
          return (
            <button
              key={`${t}-${i}`}
              type="button"
              disabled={!onSelect || dim}
              onClick={() => onSelect?.(i)}
              className={[
                "min-w-[3.25rem] rounded-xl border px-2.5 py-1.5 text-center transition",
                active
                  ? "border-query bg-query/15 text-query shadow-sm"
                  : dim
                    ? "cursor-not-allowed border-dashed border-line text-ink-muted/35"
                    : "border-line bg-paper hover:border-ink/25",
                onSelect && !dim ? "cursor-pointer" : "",
              ].join(" ")}
            >
              <div className="text-sm font-semibold leading-tight">{t}</div>
              <div className="text-[10px] text-ink-muted">{STORY.gloss[i]}</div>
              {isFocus && !dim ? (
                <div className="mt-0.5 text-[9px] font-medium text-query">
                  代词 · 它
                </div>
              ) : null}
              {isTarget && !dim ? (
                <div className="mt-0.5 text-[9px] font-medium text-accent">
                  可能指谁
                </div>
              ) : null}
            </button>
          );
        })}
      </div>
      <p className="mt-2 font-mono text-[11px] text-ink-muted">{STORY.en}</p>
    </div>
  );
}
