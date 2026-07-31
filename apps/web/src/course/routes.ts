import {
  CHAPTERS,
  chapterPath,
  getChapter,
  type ChapterDef,
  type ChapterId,
} from "@/course/catalog";

export type CourseRouteId = "fast" | "deep" | "build";

export type CourseRoute = {
  id: CourseRouteId;
  title: string;
  promise: string;
  audience: string;
  chapters: ChapterId[];
};

const FIRST_PRINCIPLES = CHAPTERS.filter(
  (chapter) => Number(chapter.id.slice(1)) <= 25,
).map((chapter) => chapter.id);

export const COURSE_ROUTES: CourseRoute[] = [
  {
    id: "fast",
    title: "先看懂 ChatGPT",
    promise: "抓住从 Token、概率、Attention 到预训练助手的主干，不先补完所有神经网络历史。",
    audience: "我先想回答：一个猜下一个 Token 的模型，为什么最后能聊天、写作和编程？",
    chapters: [
      "C01",
      "C02",
      "C03",
      "C06",
      "C08",
      "C14",
      "C17",
      "C18",
      "C20",
      "C21",
      "C22",
      "C24",
      "C34",
      "C35",
      "C37",
    ],
  },
  {
    id: "deep",
    title: "顺序深潜原理",
    promise: "从透明的概率表走到神经网络、序列模型和 Transformer，把每次升级的理由算清楚。",
    audience: "我不满足于知道结论，想真正理解参数怎样学习、信息怎样在网络里流动。",
    chapters: [...FIRST_PRINCIPLES, "C34", "C35", "C37"],
  },
  {
    id: "build",
    title: "亲手训练与微调",
    promise: "沿完整主线搭建、训练、保存、检查并适配一台小而真实的中文 GPT。",
    audience: "我想把机制变成代码和工程能力，并知道小模型经验怎样迁移到当代大模型。",
    chapters: CHAPTERS.map((chapter) => chapter.id),
  },
];

export function getCourseRoute(id: string | null | undefined): CourseRoute | undefined {
  return COURSE_ROUTES.find((route) => route.id === id);
}

export function chapterPathInRoute(id: ChapterId, routeId: CourseRouteId): string {
  return `${chapterPath(id)}?route=${routeId}`;
}

export function chaptersInRoute(route: CourseRoute): ChapterDef[] {
  return route.chapters.map((id) => getChapter(id)).filter(Boolean) as ChapterDef[];
}

export function routeLocation(route: CourseRoute, chapterId: ChapterId) {
  const index = route.chapters.indexOf(chapterId);
  if (index < 0) return null;
  return {
    number: index + 1,
    total: route.chapters.length,
    prev: index > 0 ? getChapter(route.chapters[index - 1]!) : undefined,
    next:
      index < route.chapters.length - 1
        ? getChapter(route.chapters[index + 1]!)
        : undefined,
  };
}
