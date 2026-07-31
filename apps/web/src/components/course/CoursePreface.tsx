import { Link } from "react-router-dom";
import {
  CHAPTERS,
  COURSE_STORY,
  chapterPath,
} from "@/course/catalog";

/** 课程入口的正式前言：先交代总问题与因果路线，再让学员选阅读路径。 */
export function CoursePreface() {
  return (
    <article className="overflow-hidden rounded-3xl border border-violet-200 bg-white shadow-sm">
      <header className="border-b border-violet-100 bg-gradient-to-br from-violet-50 via-white to-emerald-50 px-5 py-6 sm:px-7 sm:py-8">
        <p className="text-xs font-semibold tracking-[0.16em] text-violet-800">
          前言 · 先拿到地图，再开始拆机器
        </p>
        <h2 className="mt-3 max-w-3xl text-2xl font-semibold leading-tight tracking-tight text-ink sm:text-3xl">
          一个 Token 怎样被算出来；一台只会猜下一块的机器，又怎样一路长成 GPT？
        </h2>
        <p className="mt-4 max-w-3xl text-sm leading-7 text-ink-muted sm:text-base">
          假设你现在只知道：输入一句话，GPT 会继续往下写。没有关系。我们就从屏幕上跳出的那一小块文字出发，先造一台最简单的猜字机器，再让它学会调整参数、记住前文、直接查看远处信息，最后长成一台真正的 Transformer。
        </p>
        <p className="mt-3 max-w-3xl text-sm leading-7 text-ink-muted sm:text-base">
          从陌生术语起步，不等于这是一门低强度的“小白课”。你不必预先认识 Token、向量、概率、导数或神经网络，但需要愿意追着一个问题操作、复算、回读。终点也不会停在比喻：每条主线最终都会抵达 NLP 研究生需要面对的真实术语、数字、数学、代码、工程取舍与研究问题。
        </p>
      </header>

      <section className="grid gap-3 border-b border-line bg-stone-50/70 px-5 py-5 sm:grid-cols-2 sm:px-7" aria-label="全课追踪的两条计算链">
        <div className="rounded-2xl border border-blue-200 bg-blue-50 px-4 py-3">
          <p className="text-xs font-semibold text-blue-900">向前追踪一次输出</p>
          <p className="mt-1 font-mono text-xs leading-6 text-blue-950 sm:text-sm">
            文本 → Token → 向量 → 上下文 → logits → 概率 → 新 Token
          </p>
        </div>
        <div className="rounded-2xl border border-orange-200 bg-orange-50 px-4 py-3">
          <p className="text-xs font-semibold text-orange-900">向后追踪一次学习</p>
          <p className="mt-1 font-mono text-xs leading-6 text-orange-950 sm:text-sm">
            训练目标 → Loss → 梯度 → 参数更新 → 新的预测
          </p>
        </div>
      </section>

      <section className="px-5 py-6 sm:px-7 sm:py-7">
        <div className="max-w-3xl">
          <p className="text-xs font-semibold tracking-[0.14em] text-violet-800">
            同一台机器，连续升级八次
          </p>
          <p className="mt-2 text-sm leading-6 text-ink-muted">
            每一部都不是因为“这个术语很重要”才出现，而是因为上一种方法留下了一个解决不了的问题。点击任意一幕，可以直接从那一部开始。
          </p>
        </div>

        <ol className="mt-5 grid gap-3 md:grid-cols-2">
          {COURSE_STORY.map((stage, index) => {
            const firstChapter = CHAPTERS.find(
              (chapter) => chapter.part === stage.part,
            );
            if (!firstChapter) return null;

            return (
              <li key={stage.part} className="relative">
                <Link
                  to={chapterPath(firstChapter.id)}
                  className="group flex h-full gap-3 rounded-2xl border border-line bg-white p-4 transition hover:-translate-y-0.5 hover:border-violet-300 hover:shadow-md focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-violet-600"
                >
                  <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-violet-100 font-mono text-xs font-semibold text-violet-800">
                    {index + 1}
                  </span>
                  <span className="min-w-0">
                    <span className="flex flex-wrap items-baseline gap-x-2">
                      <span className="font-mono text-[11px] font-semibold text-violet-700">
                        {stage.part}
                      </span>
                      <span className="font-semibold text-ink group-hover:text-violet-900">
                        {stage.action}
                      </span>
                    </span>
                    <span className="mt-1.5 block text-sm font-medium leading-6 text-ink">
                      {stage.question}
                    </span>
                    <span className="mt-1 block text-xs leading-5 text-ink-muted">
                      {stage.gain}
                    </span>
                    <span className="mt-2 block text-xs font-semibold text-violet-700">
                      从 {firstChapter.id} 进入 →
                    </span>
                  </span>
                </Link>
              </li>
            );
          })}
        </ol>

        <p className="mt-5 rounded-xl bg-amber-50 px-4 py-3 text-sm leading-6 text-amber-950">
          任何时候觉得迷路，都回到一个问题：<strong>我正在补上面哪一段因果链？</strong> 第一次阅读不必在每个公式前停住；先看见整条机器怎样运转，再回来把感兴趣的部分一路挖深。
        </p>
      </section>
    </article>
  );
}
