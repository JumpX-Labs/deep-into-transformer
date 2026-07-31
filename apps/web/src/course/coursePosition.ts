import { CHAPTERS, getChapter, type ChapterId } from "@/course/catalog";
import type { CourseRouteId } from "@/course/routes";

const LAST_CHAPTER_KEY = "deep-into-transformer:last-chapter";
const LAST_ROUTE_KEY = "deep-into-transformer:last-route";

export function rememberChapter(id: ChapterId, routeId?: CourseRouteId) {
  try {
    window.localStorage.setItem(LAST_CHAPTER_KEY, id);
    if (routeId) {
      window.localStorage.setItem(LAST_ROUTE_KEY, routeId);
      window.localStorage.setItem(`${LAST_CHAPTER_KEY}:${routeId}`, id);
    }
  } catch {
    // 位置记录是增强功能；浏览器禁用存储时不影响阅读。
  }
}

export function readRememberedRoute(): CourseRouteId | null {
  try {
    const stored = window.localStorage.getItem(LAST_ROUTE_KEY);
    return stored === "fast" || stored === "deep" || stored === "build"
      ? stored
      : null;
  } catch {
    return null;
  }
}

export function readRememberedChapterInRoute(routeId: CourseRouteId): ChapterId | null {
  try {
    const stored = window.localStorage.getItem(`${LAST_CHAPTER_KEY}:${routeId}`);
    return stored && getChapter(stored) ? (stored as ChapterId) : null;
  } catch {
    return null;
  }
}

export function readRememberedChapter(): ChapterId | null {
  try {
    const stored = window.localStorage.getItem(LAST_CHAPTER_KEY);
    return stored && getChapter(stored) ? (stored as ChapterId) : null;
  } catch {
    return null;
  }
}

export function chapterLocation(id: ChapterId) {
  const chapter = getChapter(id);
  if (!chapter) return null;

  const globalIndex = CHAPTERS.findIndex((item) => item.id === id);
  const partChapters = CHAPTERS.filter((item) => item.part === chapter.part);
  const partChapterIndex = partChapters.findIndex((item) => item.id === id);

  return {
    chapter,
    globalNumber: globalIndex + 1,
    globalTotal: CHAPTERS.length,
    partChapters,
    partChapterNumber: partChapterIndex + 1,
    partChapterTotal: partChapters.length,
  };
}
