import {
  READING_LEVELS,
  type ReadingLevel,
} from "@/course/readingLevel";

export function ReadingLevelControl({
  value,
  onChange,
}: {
  value: ReadingLevel;
  onChange: (level: ReadingLevel) => void;
}) {
  const selected = READING_LEVELS.find((level) => level.id === value)!;

  return (
    <section
      aria-label="选择阅读深度"
      className="mb-4 rounded-2xl border border-sky-200 bg-gradient-to-r from-sky-50 to-white px-3 py-3 sm:px-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-sky-700">
            阅读深度
          </p>
          <p className="mt-0.5 text-sm font-semibold text-ink">
            同一节课，选择这一遍要下潜到哪里
          </p>
        </div>
        <span className="rounded-full bg-white px-2.5 py-1 text-[10px] font-semibold text-sky-800 shadow-sm">
          当前：{selected.title}
        </span>
      </div>

      <div className="mt-3 grid gap-2 sm:grid-cols-3">
        {READING_LEVELS.map((level) => {
          const active = level.id === value;
          return (
            <button
              key={level.id}
              type="button"
              aria-pressed={active}
              onClick={() => onChange(level.id)}
              className={[
                "rounded-xl border px-3 py-2.5 text-left transition",
                active
                  ? "border-sky-700 bg-sky-700 text-white shadow-sm"
                  : "border-sky-200 bg-white text-ink hover:border-sky-400",
              ].join(" ")}
            >
              <span className="block text-xs font-semibold">{level.title}</span>
              <span
                className={`mt-0.5 block text-[10px] ${active ? "text-sky-100" : "text-ink-muted"}`}
              >
                {level.short}
              </span>
            </button>
          );
        })}
      </div>

      <p className="mt-2 text-[11px] leading-relaxed text-sky-950">
        {selected.description}
      </p>
    </section>
  );
}
