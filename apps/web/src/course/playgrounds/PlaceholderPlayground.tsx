import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import type { ChapterDef } from "@/course/catalog";

/** 未实现的 Playground 槽位：只声明要做什么，不写课 */
export function PlaceholderPlayground({ chapter }: { chapter: ChapterDef }) {
  return (
    <PlaygroundPanel
      purpose={`【槽位】${chapter.playgroundBrief}`}
      steps={[
        "本关交互尚未实现，仅占位。",
        `类型：${chapter.playground}`,
        "实现时：在 playgrounds/ 下新增组件并挂到 registry。",
      ]}
    >
      <div className="rounded-xl border border-dashed border-line bg-paper px-4 py-8 text-center text-sm text-ink-muted">
        <p className="font-mono text-xs text-violet-800">{chapter.id}</p>
        <p className="mt-2 font-medium text-ink">{chapter.title}</p>
        <p className="mt-3 text-xs">playground kind: {chapter.playground}</p>
      </div>
    </PlaygroundPanel>
  );
}
