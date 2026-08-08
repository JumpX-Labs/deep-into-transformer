import { Link } from "react-router-dom";
import { useState, type ReactNode } from "react";
import { MarkdownBody } from "@/components/course/MarkdownBody";
import { CoursePosition } from "@/components/course/CoursePosition";
import { ConceptTrail } from "@/components/course/ConceptTrail";
import { ReadingLegend } from "@/components/course/ReadingLegend";
import { ReadingLevelControl } from "@/components/course/ReadingLevelControl";
import { TransformerJourneyMap } from "@/components/course/TransformerJourneyMap";
import type { ChapterId } from "@/course/catalog";
import {
  readRememberedReadingLevel,
  rememberReadingLevel,
} from "@/course/readingLevel";
import type { CourseRoute } from "@/course/routes";

type Props = {
  chapterId: ChapterId;
  title: string;
  /** 该章可阅读，但尚未通过完整课程审核。 */
  incomplete?: boolean;
  route?: CourseRoute;
  /** 仓库 docs/chapters 原文（?raw） */
  markdown: string;
  playground: ReactNode;
  prev?: { to: string; label: string };
  next?: { to: string; label: string };
};

/**
 * 左：图文章正文 · 右：交互 Playground
 */
export function ChapterShell({
  chapterId,
  title,
  incomplete = false,
  route,
  markdown,
  playground,
  prev,
  next,
}: Props) {
  const [readingLevel, setReadingLevel] = useState(readRememberedReadingLevel);
  const inTransformerCore = ["C20", "C21", "C22", "C23", "C24", "C25"].includes(
    chapterId,
  );

  const changeReadingLevel = (level: Parameters<typeof rememberReadingLevel>[0]) => {
    setReadingLevel(level);
    rememberReadingLevel(level);
  };

  return (
    <div className="flex min-h-[calc(100vh-5rem)] flex-col">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-line pb-3">
        <div>
          <p className="text-[11px] text-ink-muted">
            <Link to="/course" className="underline">
              课程
            </Link>
            <span className="mx-1.5">·</span>
            <span className="font-medium text-violet-800">{chapterId}</span>
          </p>
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-semibold leading-tight tracking-tight sm:text-[1.7rem]">
              {title}
            </h1>
            {incomplete && (
              <span className="rounded-full border border-amber-300 bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-900">
                未完成
              </span>
            )}
          </div>
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          {prev && (
            <Link
              to={prev.to}
              className="rounded-lg border border-line px-2.5 py-1 text-ink-muted hover:bg-line/40"
            >
              ← {prev.label}
            </Link>
          )}
          {next && (
            <Link
              to={next.to}
              className="rounded-lg bg-violet-700 px-2.5 py-1 font-medium text-white hover:bg-violet-800"
            >
              {next.label} →
            </Link>
          )}
        </div>
      </div>

      <CoursePosition chapterId={chapterId} route={route} />
      {inTransformerCore ? (
        <div className="mb-4 grid gap-3 md:grid-cols-[1.15fr_0.85fr] [&>*]:mb-0">
          <TransformerJourneyMap chapterId={chapterId} />
          <ReadingLevelControl value={readingLevel} onChange={changeReadingLevel} />
        </div>
      ) : (
        <ReadingLevelControl value={readingLevel} onChange={changeReadingLevel} />
      )}

      {incomplete && (
        <p className="mb-3 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-950">
          本章保留当前草稿与实验入口，尚未完成面向零基础学习者的逐章审核；不要把它当作已验收课程。
        </p>
      )}

      <div className="grid flex-1 gap-4 lg:grid-cols-2 lg:gap-6">
        <section className="flex min-h-0 flex-col rounded-2xl border border-line bg-paper-elevated lg:max-h-[calc(100vh-8rem)]">
          <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4 sm:px-5">
            <ReadingLegend />
            <ConceptTrail chapterId={chapterId} />
            <MarkdownBody source={markdown} readingLevel={readingLevel} />
          </div>
        </section>

        <section className="flex min-h-0 flex-col rounded-2xl border-2 border-violet-200 bg-white shadow-sm lg:max-h-[calc(100vh-8rem)]">
          <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4 sm:px-5">
            {playground}
          </div>
        </section>
      </div>
    </div>
  );
}
