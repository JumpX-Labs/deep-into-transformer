export function ShapeBadge({
  label,
  shape,
}: {
  label: string;
  shape: string;
}) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-md border border-line bg-paper-elevated px-2 py-0.5 font-mono text-[11px] text-ink-muted">
      <span className="text-ink">{label}</span>
      <span className="opacity-50">·</span>
      <span>{shape}</span>
    </span>
  );
}
