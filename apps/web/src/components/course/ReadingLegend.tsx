import { HIGHLIGHT_CLASSES } from "@/components/course/MarkdownBody";

const LEGEND_ITEMS = [
  { tone: "coral", label: "本章范围" },
  { tone: "blue", label: "新概念" },
  { tone: "green", label: "具体例子" },
  { tone: "yellow", label: "基础常识" },
  { tone: "orange", label: "带走的重点" },
  { tone: "gray", label: "补充说明" },
] as const;

export function ReadingLegend() {
  return (
    <aside
      aria-label="全课阅读标记"
      className="mb-4 rounded-xl border border-line bg-stone-50 px-3 py-2.5 text-[11px] leading-relaxed"
    >
      <p className="font-semibold text-ink">全课阅读标记</p>
      <div className="mt-1.5 flex flex-wrap gap-x-2 gap-y-1.5">
        {LEGEND_ITEMS.map((item) => (
          <mark key={item.tone} className={HIGHLIGHT_CLASSES[item.tone]}>
            {item.label}
          </mark>
        ))}
      </div>
    </aside>
  );
}
