import { curriculumGraph } from "@dit/curriculum";
import { Link } from "react-router-dom";

const statusStyle = {
  live: "bg-accent-soft text-accent border-accent/20",
  stub: "bg-warn-soft text-warn border-warn/20",
  planned: "bg-line text-ink-muted border-line",
} as const;

/** Full curriculum graph — secondary navigation, not the default home. */
export function MapPage() {
  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <Link to="/start" className="text-xs text-accent underline">
          ← 回到「从这里开始」
        </Link>
        <h1 className="text-2xl font-semibold">章节地图</h1>
        <p className="max-w-xl text-sm text-ink-muted">
          整门课的节点与依赖。黄色 stub = 交互还没做，只有「先记住这些」。
          学习者请优先走首页三条路线。
        </p>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        {curriculumGraph.nodes.map((node) => (
          <Link
            key={node.id}
            to={node.path}
            className="group rounded-xl border border-line bg-paper-elevated p-4 transition-shadow hover:shadow-md"
          >
            <div className="mb-2 flex items-start justify-between gap-2">
              <div>
                <div className="font-mono text-[10px] text-ink-muted">
                  {node.id}
                </div>
                <h3 className="text-sm font-semibold text-ink group-hover:text-accent">
                  {node.title}
                </h3>
              </div>
              <span
                className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-medium ${statusStyle[node.status]}`}
              >
                {node.status}
              </span>
            </div>
            <p className="text-xs leading-relaxed text-ink-muted">
              {node.summary}
            </p>
          </Link>
        ))}
      </div>
    </div>
  );
}
