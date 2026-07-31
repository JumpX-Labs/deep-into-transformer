import { Link } from "react-router-dom";

export function HomePage() {
  return (
    <div className="mx-auto max-w-2xl space-y-8">
      <section className="space-y-3">
        <p className="text-xs font-medium text-violet-800">
          吐字之路 · 结构已搭
        </p>
        <h1 className="text-3xl font-semibold tracking-tight">
          从猜下一个字，到当代 GPT
        </h1>
        <p className="text-sm text-ink-muted">
          大纲与左右栏骨架已就绪。正文由课程撰写；开发补 Playground。
        </p>
      </section>

      <Link
        to="/course"
        className="flex items-center justify-between rounded-2xl border-2 border-violet-400 bg-violet-50 px-5 py-4 hover:bg-violet-100"
      >
        <div>
          <div className="text-xs font-medium text-violet-800">课程大纲</div>
          <div className="text-lg font-semibold">七部 · C01–C37</div>
        </div>
        <span>→</span>
      </Link>

      <p className="text-xs text-ink-muted">交互实验已经并入正式章节；项目交接见 <code>docs/STATUS.md</code>。</p>
    </div>
  );
}
