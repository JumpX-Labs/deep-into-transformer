import type { ReactNode } from "react";

/**
 * Playground 顶部：目的 + 你可以怎么做（短，非作者废话）
 */
export function PlaygroundPanel({
  purpose,
  steps,
  children,
}: {
  purpose: string;
  steps?: string[];
  children: ReactNode;
}) {
  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-violet-200 bg-violet-50/90 px-3 py-2.5 text-xs leading-relaxed">
        <p>
          <span className="font-semibold text-violet-950">这个面板在干什么：</span>
          <span className="text-ink-muted"> {purpose}</span>
        </p>
        {steps && steps.length > 0 && (
          <ol className="mt-2 list-decimal space-y-0.5 pl-4 text-ink-muted">
            {steps.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ol>
        )}
      </div>
      {children}
    </div>
  );
}
