import { Link } from "react-router-dom";
import { useState } from "react";
import { CoursePreface } from "@/components/course/CoursePreface";
import { CHAPTERS, PARTS, chapterPath, type PartId } from "@/course/catalog";
import {
  readRememberedChapter,
  readRememberedChapterInRoute,
  readRememberedRoute,
} from "@/course/coursePosition";
import {
  COURSE_ROUTES,
  chapterPathInRoute,
  getCourseRoute,
} from "@/course/routes";

/** 学员入口：先选目标，再看完整地图；未完成章节在地图上如实标记。 */
export function CourseHubPage() {
  const [expandedGuides, setExpandedGuides] = useState<PartId[]>([]);
  const rememberedRoute = getCourseRoute(readRememberedRoute());
  const rememberedInRoute = rememberedRoute
    ? readRememberedChapterInRoute(rememberedRoute.id)
    : null;
  const rememberedId = rememberedInRoute ?? readRememberedChapter();
  const rememberedChapter = rememberedId
    ? CHAPTERS.find((chapter) => chapter.id === rememberedId)
    : undefined;

  return (
    <div className="mx-auto max-w-5xl space-y-10">
      <header className="max-w-3xl space-y-3">
        <p className="text-xs font-semibold tracking-[0.16em] text-violet-800">
          吐字之路 · 交互式 LLM 原理课
        </p>
        <h1 className="text-3xl font-semibold tracking-tight">
          你想先弄明白哪件事？
        </h1>
        <p className="text-sm leading-relaxed text-ink-muted">
          这不是轻松的 AI 通识课。它不预设你已经学过 Token、向量、概率或神经网络，却会要求你反复操作、回看数字，并逐步进入真实数学、代码、训练与工程取舍。
        </p>
        <a
          href="https://github.com/JumpX-Labs/deep-into-transformer"
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center rounded-lg border border-violet-300 bg-white px-3 py-2 text-xs font-semibold text-violet-800 transition hover:border-violet-500 hover:bg-violet-50"
        >
          在 GitHub 查看课程源码与进度 ↗
        </a>
      </header>

      <CoursePreface />

      {rememberedChapter && (
        <Link
          to={
            rememberedRoute
              ? chapterPathInRoute(rememberedChapter.id, rememberedRoute.id)
              : chapterPath(rememberedChapter.id)
          }
          className="flex items-center justify-between gap-4 rounded-2xl border-2 border-violet-300 bg-violet-50 px-4 py-3 shadow-sm transition hover:border-violet-500"
        >
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-violet-700">
              上次读到
              {rememberedRoute ? ` · ${rememberedRoute.title}` : ""}
            </p>
            <p className="mt-0.5 text-sm font-semibold text-ink">
              {rememberedChapter.id} · {rememberedChapter.title}
            </p>
            <p className="mt-0.5 text-[11px] text-ink-muted">
              这里只记录阅读位置，不代表已经学会。
            </p>
          </div>
          <span className="shrink-0 rounded-full bg-violet-700 px-3 py-1.5 text-xs font-medium text-white">
            继续 →
          </span>
        </Link>
      )}

      <section className="grid gap-4 lg:grid-cols-3" aria-label="学习路线">
        {COURSE_ROUTES.map((route, index) => {
          const first = route.chapters[0]!;
          return (
            <article
              key={route.id}
              className="flex flex-col rounded-2xl border border-line bg-white p-5 shadow-sm"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="rounded-full bg-violet-100 px-2 py-1 text-[10px] font-semibold text-violet-800">
                  路线 {index + 1}
                </span>
                <span className="font-mono text-[10px] text-ink-muted">
                  {route.chapters.length} 站
                </span>
              </div>
              <h2 className="mt-3 text-lg font-semibold text-ink">{route.title}</h2>
              <p className="mt-2 text-xs leading-relaxed text-ink-muted">
                {route.audience}
              </p>
              <p className="mt-3 flex-1 text-sm leading-relaxed text-ink">
                {route.promise}
              </p>
              <Link
                to={chapterPathInRoute(first, route.id)}
                className="mt-5 rounded-xl bg-violet-700 px-3 py-2.5 text-center text-sm font-semibold text-white transition hover:bg-violet-800"
              >
                从 {first} 出发 →
              </Link>
            </article>
          );
        })}
      </section>

      <details open className="rounded-2xl border border-line bg-white">
        <summary className="cursor-pointer px-5 py-4 text-sm font-semibold text-ink">
          完整课程地图 · {PARTS.length} 部，{CHAPTERS.length} 关
        </summary>
        <div className="space-y-7 border-t border-line px-5 py-5">
          {PARTS.map((part) => {
            const chapters = CHAPTERS.filter((chapter) => chapter.part === part.id);
            const guideExpanded = expandedGuides.includes(part.id);
            const toggleGuide = () => setExpandedGuides((current) =>
              current.includes(part.id)
                ? current.filter((id) => id !== part.id)
                : [...current, part.id],
            );
            return (
              <section key={part.id} className="space-y-2">
                <div>
                  <h2 className="text-base font-semibold text-ink sm:text-lg">
                    <span className="font-mono text-violet-800">{part.id}</span>{" "}
                    {part.title}
                  </h2>
                  <p className="text-xs text-ink-muted">{part.blurb}</p>
                  {part.learnerInfo && (
                    <section className="mt-3 rounded-xl border border-violet-200 bg-violet-50/70 text-xs leading-relaxed">
                      <button
                        type="button"
                        aria-expanded={guideExpanded}
                        onClick={toggleGuide}
                        className="flex w-full items-center justify-between gap-3 px-3 py-2 text-left font-semibold text-violet-950"
                      >
                        <span>{guideExpanded ? "收起本部导学" : "展开本部导学"}</span>
                        <span className="text-[10px] font-normal text-ink-muted">
                          {guideExpanded ? "为什么学 · 学完会什么 · 前后衔接" : "点开查看学习地图"}
                        </span>
                      </button>
                      {guideExpanded && <div className="border-t border-violet-200 px-3 py-3">
                        <p>
                          <strong className="text-violet-950">为什么学：</strong>
                          <span className="text-ink-muted"> {part.learnerInfo.purpose}</span>
                        </p>
                        <p className="mt-2 font-semibold text-violet-950">
                          学完这一部，你应当能：
                        </p>
                        <ul className="mt-1 grid gap-1 pl-4 text-ink-muted sm:grid-cols-2">
                          {part.learnerInfo.takeaways.map((takeaway) => (
                            <li key={takeaway} className="list-disc">
                              {takeaway}
                            </li>
                          ))}
                        </ul>
                        <p className="mt-2 border-t border-violet-200 pt-2">
                          <strong className="text-violet-950">它在全课中的作用：</strong>
                          <span className="text-ink-muted"> {part.learnerInfo.bridge}</span>
                        </p>
                      </div>}
                    </section>
                  )}
                </div>
                <ol className="grid gap-1 sm:grid-cols-2">
                  {chapters.map((chapter) => (
                    <li key={chapter.id}>
                      <Link
                        to={chapterPath(chapter.id)}
                        className="flex gap-2 rounded-lg px-2 py-2 text-base leading-snug hover:bg-violet-50"
                      >
                        <span className="font-mono text-xs text-violet-800">
                          {chapter.id}
                        </span>
                        <span className="flex flex-wrap items-center gap-1.5 font-medium text-ink">
                          {chapter.title}
                          {chapter.status !== "ready-for-review" && (
                            <span className="rounded-full border border-amber-300 bg-amber-50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900">
                              未完成
                            </span>
                          )}
                        </span>
                      </Link>
                    </li>
                  ))}
                </ol>
              </section>
            );
          })}
        </div>
      </details>
    </div>
  );
}
