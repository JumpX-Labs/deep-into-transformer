import { GLOSSARY, type GlossaryEntry } from "@/lib/glossary";
import { useState } from "react";

/** Inline term: shows 白话, optional jargon, tap for detail. */
export function Term({
  id,
  showJargon = true,
}: {
  id: keyof typeof GLOSSARY;
  showJargon?: boolean;
}) {
  const entry = GLOSSARY[id];
  const [open, setOpen] = useState(false);
  if (!entry) return null;

  return (
    <span className="relative inline-block">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="rounded border-b border-dashed border-accent/50 bg-accent-soft/40 px-0.5 text-left text-accent transition hover:bg-accent-soft"
        aria-expanded={open}
      >
        <span className="font-medium">{entry.plain}</span>
        {showJargon ? (
          <span className="ml-1 text-[11px] text-ink-muted">({entry.term})</span>
        ) : null}
      </button>
      {open ? (
        <span className="absolute left-0 top-full z-30 mt-1 w-64 rounded-lg border border-line bg-paper-elevated p-3 text-left text-xs leading-relaxed text-ink shadow-lg">
          <span className="mb-1 block font-mono text-[10px] text-ink-muted">
            {entry.term}
          </span>
          {entry.detail ?? entry.plain}
          <button
            type="button"
            className="mt-2 block text-[11px] text-accent"
            onClick={() => setOpen(false)}
          >
            收起
          </button>
        </span>
      ) : null}
    </span>
  );
}

export function TermCard({ entry }: { entry: GlossaryEntry }) {
  return (
    <div className="rounded-lg border border-line bg-paper p-3">
      <div className="text-sm font-medium text-ink">{entry.plain}</div>
      <div className="mt-0.5 font-mono text-[11px] text-ink-muted">{entry.term}</div>
      {entry.detail ? (
        <p className="mt-2 text-xs leading-relaxed text-ink-muted">{entry.detail}</p>
      ) : null}
    </div>
  );
}
