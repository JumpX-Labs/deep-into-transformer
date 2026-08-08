import type { ChapterId } from "@/course/catalog";

const STAGES: Array<{
  chapter: ChapterId;
  title: string;
  question: string;
}> = [
  { chapter: "C20", title: "点亮整机", question: "从哪里进，往哪里出？" },
  { chapter: "C21", title: "读取前文", question: "当前位置怎样向前找信息？" },
  { chapter: "C22", title: "封住未来", question: "训练时怎样不偷答案？" },
  { chapter: "C23", title: "写回 Block", question: "新消息怎样变成新笔记？" },
  { chapter: "C24", title: "选出 Token", question: "153 个分数怎样吐出一个？" },
  { chapter: "C25", title: "装回全链", question: "每条轴与两种时间线是什么？" },
];

export function TransformerJourneyMap({ chapterId }: { chapterId: ChapterId }) {
  const activeIndex = STAGES.findIndex((stage) => stage.chapter === chapterId);
  if (activeIndex === -1) return null;

  return (
    <aside
      aria-label="Transformer 内部位置"
      className="mb-4 rounded-2xl border border-orange-200 bg-orange-50/70 px-3 py-3 sm:px-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-orange-800">
            还在同一次“祝你生日快 → 乐”里
          </p>
          <p className="mt-0.5 text-xs font-semibold text-orange-950">
            当前拆到：{STAGES[activeIndex]!.question}
          </p>
        </div>
        <span className="rounded-full bg-white px-2.5 py-1 font-mono text-[10px] text-orange-900 shadow-sm">
          {activeIndex + 1} / {STAGES.length}
        </span>
      </div>

      <div className="mt-3 grid grid-cols-3 gap-1.5 sm:grid-cols-6">
        {STAGES.map((stage, index) => {
          const active = index === activeIndex;
          const passed = index < activeIndex;
          return (
            <div
              key={stage.chapter}
              aria-current={active ? "step" : undefined}
              className={[
                "rounded-lg border px-2 py-2 text-center",
                active
                  ? "border-orange-600 bg-orange-600 text-white"
                  : passed
                    ? "border-orange-200 bg-white text-orange-900"
                    : "border-stone-200 bg-white/70 text-ink-muted",
              ].join(" ")}
            >
              <span className="block font-mono text-[9px]">{stage.chapter}</span>
              <span className="mt-0.5 block text-[10px] font-semibold leading-tight">
                {stage.title}
              </span>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
