import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { getChapter, type ChapterId } from "@/course/catalog";
import {
  conceptHref,
  conceptsForChapter,
  type ConceptDef,
} from "@/course/concepts";

export function ConceptTrail({ chapterId }: { chapterId: ChapterId }) {
  const [searchParams] = useSearchParams();
  const selected = searchParams.get("concept");
  const [open, setOpen] = useState(Boolean(selected));
  const concepts = conceptsForChapter(chapterId);
  const chapterReady = hasWrittenContent(chapterId);

  useEffect(() => {
    if (selected) setOpen(true);
  }, [selected]);

  if (concepts.length === 0) return null;

  const formal = concepts.filter(
    (concept) => concept.formalChapter === chapterId,
  );
  const borrowed = concepts.filter(
    (concept) => concept.formalChapter !== chapterId,
  );

  return (
    <details
      id="concept-map"
      open={open}
      onToggle={(event) => setOpen(event.currentTarget.open)}
      className="mb-4 rounded-xl border border-violet-200 bg-violet-50/60 text-xs"
    >
      <summary className="cursor-pointer px-3 py-2 font-medium text-violet-900">
        概念路标 · 本章遇到 {concepts.length} 个重要概念
      </summary>
      <div className="space-y-3 border-t border-violet-200 px-3 py-3">
        {formal.length > 0 && (
          <ConceptGroup
            title={chapterReady ? "本章正式解释" : "本章负责正式解释 · 正文待写"}
            concepts={formal}
            chapterId={chapterId}
            selected={selected}
          />
        )}
        {borrowed.length > 0 && (
          <ConceptGroup
            title="本章先遇见，后面正式解释"
            concepts={borrowed}
            chapterId={chapterId}
            selected={selected}
          />
        )}
      </div>
    </details>
  );
}

function ConceptGroup({
  title,
  concepts,
  chapterId,
  selected,
}: {
  title: string;
  concepts: ConceptDef[];
  chapterId: ChapterId;
  selected: string | null;
}) {
  return (
    <section>
      <p className="mb-1.5 font-medium text-ink-muted">{title}</p>
      <div className="space-y-2">
        {concepts.map((concept) => {
          const earlier = concept.appearsIn.filter(
            (id) => id !== chapterId && id < chapterId,
          );
          const isFormal = concept.formalChapter === chapterId;
          const targetReady = hasWrittenContent(concept.formalChapter);
          return (
            <div
              key={concept.id}
              className={`rounded-lg border px-2.5 py-2 ${
                selected === concept.id
                  ? "border-violet-500 bg-white shadow-sm"
                  : "border-line/70 bg-white/70"
              }`}
            >
              <div className="flex flex-wrap items-baseline justify-between gap-1">
                <span className="font-semibold text-ink">{concept.term}</span>
                {!isFormal && (
                  <Link
                    to={conceptHref(concept.id)}
                    className="font-medium text-violet-700 underline underline-offset-2"
                  >
                    {targetReady
                      ? `去 ${concept.formalChapter} 正式学习 →`
                      : `已安排在 ${concept.formalChapter} 解释 →`}
                  </Link>
                )}
              </div>
              <p className="mt-0.5 text-ink-muted">{concept.plain}</p>
              {isFormal && earlier.length > 0 && (
                <p className="mt-1 text-ink-muted">
                  此前见过：{" "}
                  {earlier.map((id, index) => (
                    <span key={id}>
                      {index > 0 && "、"}
                      <Link
                        to={`/course/${id.toLowerCase()}?concept=${concept.id}#concept-map`}
                        className="text-violet-700 underline underline-offset-2"
                      >
                        {id} {getChapter(id)?.title ?? "课程章节"}
                      </Link>
                    </span>
                  ))}
                </p>
              )}
            </div>
          );
        })}
      </div>
    </section>
  );
}

function hasWrittenContent(chapterId: ChapterId): boolean {
  const status = getChapter(chapterId)?.status;
  return status === "content-wip" || status === "ready-for-review";
}
