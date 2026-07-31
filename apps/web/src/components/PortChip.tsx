import { getNode, type CurriculumNode } from "@dit/curriculum";
import { Link } from "react-router-dom";

export function PortChip({
  nodeId,
  reason,
}: {
  nodeId: string;
  reason?: string;
}) {
  const node = getNode(nodeId);
  if (!node) {
    return (
      <span className="inline-flex items-center rounded-full border border-line bg-paper px-2.5 py-0.5 text-xs text-ink-muted">
        {nodeId}
      </span>
    );
  }
  return <PortChipFromNode node={node} reason={reason} />;
}

export function PortChipFromNode({
  node,
  reason,
}: {
  node: CurriculumNode;
  reason?: string;
}) {
  const isStub = node.status !== "live";
  return (
    <Link
      to={node.path}
      className={[
        "inline-flex max-w-full items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs transition-colors",
        isStub
          ? "border-warn/30 bg-warn-soft text-warn hover:border-warn"
          : "border-accent/30 bg-accent-soft text-accent hover:border-accent",
      ].join(" ")}
      title={reason ?? node.summary}
    >
      <span className="font-medium">{node.shortTitle}</span>
      <span className="text-[10px] opacity-70">
        {isStub ? "stub" : "live"}
      </span>
      {reason ? (
        <span className="hidden truncate text-ink-muted sm:inline max-w-[14rem]">
          · {reason}
        </span>
      ) : null}
    </Link>
  );
}
