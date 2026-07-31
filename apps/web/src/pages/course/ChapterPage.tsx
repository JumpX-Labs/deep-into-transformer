import { useEffect } from "react";
import { Navigate, useParams, useSearchParams } from "react-router-dom";
import { ChapterShell } from "@/components/course/ChapterShell";
import {
  adjacentChapter,
  chapterPath,
  getChapter,
  type ChapterId,
} from "@/course/catalog";
import { rememberChapter } from "@/course/coursePosition";
import { loadChapterMarkdown } from "@/course/loadChapterMarkdown";
import { renderPlayground } from "@/course/playgrounds/registry";
import {
  chapterPathInRoute,
  getCourseRoute,
  routeLocation,
} from "@/course/routes";

/**
 * 通用章页：左 md + 右 playground（由 catalog + registry 决定）
 */
export function ChapterPage() {
  const { chapterId } = useParams();
  const [searchParams] = useSearchParams();
  const id = (chapterId?.toUpperCase() ?? "") as ChapterId;
  const chapter = getChapter(id);
  const route = getCourseRoute(searchParams.get("route"));
  const currentRouteLocation = route && chapter ? routeLocation(route, chapter.id) : null;

  useEffect(() => {
    if (chapter) rememberChapter(chapter.id, route?.id);
  }, [chapter, route?.id]);

  if (!chapter) {
    return <Navigate to="/course" replace />;
  }

  const linear = adjacentChapter(chapter.id);
  const prev = currentRouteLocation?.prev ?? linear.prev;
  const next = currentRouteLocation?.next ?? linear.next;
  const md = loadChapterMarkdown(chapter.id);
  const pathFor = (target: ChapterId) =>
    route ? chapterPathInRoute(target, route.id) : chapterPath(target);

  return (
    <ChapterShell
      chapterId={chapter.id}
      title={chapter.title}
      incomplete={chapter.status !== "ready-for-review"}
      route={route}
      markdown={md}
      playground={renderPlayground(chapter)}
      prev={
        prev
          ? { to: pathFor(prev.id), label: prev.id }
          : { to: "/course", label: "目录" }
      }
      next={
        next
          ? { to: pathFor(next.id), label: next.id }
          : { to: "/course", label: "目录" }
      }
    />
  );
}
