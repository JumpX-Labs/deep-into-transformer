import { Link } from "react-router-dom";
import { useState } from "react";
import { PARTS, chapterPath, type ChapterId } from "@/course/catalog";
import { chapterLocation } from "@/course/coursePosition";
import {
  chapterPathInRoute,
  routeLocation,
  type CourseRoute,
} from "@/course/routes";

export function CoursePosition({
  chapterId,
  route,
}: {
  chapterId: ChapterId;
  route?: CourseRoute;
}) {
  const location = chapterLocation(chapterId);
  if (!location) return null;
  const selectedRouteLocation = route ? routeLocation(route, chapterId) : null;

  const part = PARTS.find((item) => item.id === location.chapter.part)!;
  const partNumber = PARTS.findIndex((item) => item.id === part.id) + 1;

  return (
    <nav
      aria-label="你在课程中的位置"
      className="mb-4 rounded-2xl border border-violet-200 bg-gradient-to-r from-violet-50 to-white px-3 py-3 sm:px-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-violet-700">你在这里</p>
          <p className="mt-0.5 text-sm font-semibold text-ink">
            第 {partNumber} 部 · {part.title}
          </p>
          <p className="mt-0.5 text-[11px] text-ink-muted">{part.blurb}</p>
        </div>
        <div className="space-y-1 text-right">
          {selectedRouteLocation && (
            <div className="rounded-full bg-violet-700 px-2.5 py-1 text-[10px] font-semibold text-white shadow-sm">
              {route!.title} · 第 {selectedRouteLocation.number} / {selectedRouteLocation.total} 站
            </div>
          )}
          <div className="rounded-full bg-white px-2.5 py-1 font-mono text-[10px] text-violet-800 shadow-sm">
            完整课第 {location.globalNumber} / {location.globalTotal} 关
          </div>
        </div>
      </div>

      <div className="mt-3 grid grid-cols-8 gap-1" aria-label={`当前位于第 ${partNumber} 部，共 ${PARTS.length} 部`}>
        {PARTS.map((item, index) => {
          const current = item.id === part.id;
          return (
            <span
              key={item.id}
              aria-current={current ? "step" : undefined}
              title={`第 ${index + 1} 部：${item.title}`}
              className={[
                "h-1.5 rounded-full",
                current ? "bg-violet-600 ring-2 ring-violet-200" : "bg-stone-200",
              ].join(" ")}
            />
          );
        })}
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-1.5">
        <span className="mr-1 text-[10px] text-ink-muted">
          本部第 {location.partChapterNumber} / {location.partChapterTotal} 关
        </span>
        {location.partChapters.map((chapter) => {
          const current = chapter.id === chapterId;
          return (
            <Link
              key={chapter.id}
              to={
                route
                  ? chapterPathInRoute(chapter.id, route.id)
                  : chapterPath(chapter.id)
              }
              aria-current={current ? "page" : undefined}
              title={chapter.title}
              className={[
                "rounded-full border px-2 py-1 font-mono text-[10px] transition",
                current
                  ? "border-violet-600 bg-violet-600 font-semibold text-white"
                  : "border-line bg-white text-ink-muted hover:border-violet-300 hover:text-violet-800",
              ].join(" ")}
            >
              {chapter.id}{current ? " · 当前" : ""}
            </Link>
          );
        })}
      </div>

      {part.learnerInfo && <PartGuide key={part.id} info={part.learnerInfo} />}
    </nav>
  );
}

function PartGuide({
  info,
}: {
  info: NonNullable<(typeof PARTS)[number]["learnerInfo"]>;
}) {
  const [expanded, setExpanded] = useState(false);

  return <section className="mt-3 rounded-xl border border-violet-200 bg-white/80 text-[11px] leading-relaxed">
    <button
      type="button"
      aria-expanded={expanded}
      onClick={() => setExpanded((value) => !value)}
      className="flex w-full items-center justify-between gap-3 px-3 py-2 text-left font-semibold text-violet-900"
    >
      <span>{expanded ? "收起本部导学" : "展开本部导学"}</span>
      <span className="text-[10px] font-normal text-ink-muted">
        {expanded ? "为什么学 · 学完会什么 · 前后衔接" : "点开查看学习地图"}
      </span>
    </button>
    {expanded && <div className="border-t border-violet-100 px-3 py-3">
      <p>
        <strong className="text-violet-900">本部为什么学：</strong>
        <span className="text-ink-muted"> {info.purpose}</span>
      </p>
      <div className="mt-2">
        <strong className="text-violet-900">学完应当能：</strong>
        <ul className="mt-1 list-disc space-y-0.5 pl-4 text-ink-muted">
          {info.takeaways.map((takeaway) => <li key={takeaway}>{takeaway}</li>)}
        </ul>
      </div>
      <p className="mt-2 rounded-lg bg-violet-50 px-2 py-2 text-ink-muted">
        <strong className="text-violet-900">它怎样连接前后：</strong> {info.bridge}
      </p>
    </div>}
  </section>;
}
