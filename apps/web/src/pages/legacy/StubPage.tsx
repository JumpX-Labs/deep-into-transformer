import { getNode, resolveRequires } from "@dit/curriculum";
import { Link, useParams } from "react-router-dom";
import { PortChipFromNode } from "@/components/PortChip";

export function StubPage() {
  const { nodeId } = useParams();
  const node = nodeId ? getNode(nodeId) : undefined;

  if (!node) {
    return (
      <div className="space-y-3">
        <h1 className="text-xl font-semibold">未找到节点</h1>
        <p className="text-sm text-ink-muted">id: {nodeId}</p>
        <Link to="/" className="text-sm text-accent underline">
          返回课程图
        </Link>
      </div>
    );
  }

  const deps = resolveRequires(node.id);

  return (
    <div className="mx-auto max-w-2xl space-y-6">
      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-full border border-warn/30 bg-warn-soft px-2.5 py-0.5 text-[11px] font-medium text-warn">
            stub · 交互未建
          </span>
          <span className="font-mono text-[11px] text-ink-muted">{node.id}</span>
        </div>
        <h1 className="text-2xl font-semibold tracking-tight">{node.title}</h1>
        <p className="text-sm leading-relaxed text-ink-muted">{node.summary}</p>
        {node.tutorialRef ? (
          <p className="text-xs text-ink-muted">原文教程：{node.tutorialRef}</p>
        ) : null}
      </div>

      {node.rememberIfStub && node.rememberIfStub.length > 0 ? (
        <section className="rounded-xl border border-line bg-paper-elevated p-5">
          <h2 className="text-sm font-semibold">
            你现在只需要记住的（给后续章用）
          </h2>
          <ol className="mt-3 list-decimal space-y-2 pl-5 text-sm leading-relaxed text-ink">
            {node.rememberIfStub.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ol>
        </section>
      ) : null}

      {deps.length > 0 ? (
        <section className="space-y-2">
          <h2 className="text-sm font-semibold">依赖</h2>
          <div className="flex flex-wrap gap-2">
            {deps.map((d) => (
              <PortChipFromNode key={d.id} node={d} />
            ))}
          </div>
        </section>
      ) : null}

      <section className="rounded-xl border border-dashed border-line p-5 text-xs text-ink-muted">
        <p className="font-medium text-ink">以后这里会有</p>
        <p className="mt-1">
          与正式课程同构的可交互 Playground。节点 ID、requires/provides
          已固定；替换 Stub 时不影响课程主路径。
        </p>
        <div className="mt-3 flex flex-wrap gap-3">
          <Link to="/course/c21" className="text-accent underline">
            进入 Self-Attention 课程
          </Link>
          <Link to="/" className="underline">
            课程图
          </Link>
        </div>
      </section>
    </div>
  );
}
