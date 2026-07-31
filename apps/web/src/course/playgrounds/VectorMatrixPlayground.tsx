import { useMemo, useState } from "react";
import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import {
  explainLmHeadLogit,
  runTinyCausalLm,
  tinyModelPack,
  topTokens,
} from "@/lib/tinyCausalLm";

const PREFIX = "祝你生日快";

function fmt(value: number, digits = 4) {
  return value.toFixed(digits);
}

export function VectorMatrixPlayground() {
  const result = useMemo(() => runTinyCausalLm(PREFIX), []);
  const candidates = useMemo(() => topTokens(result, result.tokens.length - 1, 5), [result]);
  const [candidateId, setCandidateId] = useState(candidates[0]!.id);
  const [revealed, setRevealed] = useState(4);
  const breakdown = explainLmHeadLogit(result, candidateId);
  const visibleTerms = breakdown.terms.slice(0, revealed);
  const partialSum = visibleTerms.reduce((sum, term) => sum + term.product, 0);
  const complete = revealed === breakdown.terms.length;

  const chooseCandidate = (id: number) => {
    setCandidateId(id);
    setRevealed(4);
  };

  return (
    <PlaygroundPanel
      purpose="从 C02 的同一次真实 forward 中取出数字，亲手算出一个 logit。"
      steps={[
        "先认清：hidden 是同一份前文表示；每个候选有不同的评分参数。",
        "用默认的“乐”，看前 4 格怎样对应相乘。",
        "点击“算完全部 24 格”，核对最终 logit。",
        "再换成“算”“使”等候选，观察权重行和分数一起改变。",
      ]}
    >
      <div className="space-y-4">
        <div className="rounded-2xl border-2 border-emerald-300 bg-emerald-50 p-3 text-xs leading-relaxed text-emerald-950">
          <strong className="text-sm">不是另造一道数学题。</strong>
          <p className="mt-1">
            下方的 hidden、权重、bias 和 logit 全部来自 C02 使用的同一份
            <code className="mx-1 rounded bg-white/70 px-1">tiny-zh-char-13k</code>
            模型文件。
          </p>
        </div>

        <section>
          <p className="text-[10px] font-semibold text-ink-muted">
            模型实际会同时算 153 个候选；我们先拆开查看哪一个？
          </p>
          <div className="mt-2 grid grid-cols-5 gap-1.5">
            {candidates.map((candidate) => (
              <button
                key={candidate.id}
                type="button"
                onClick={() => chooseCandidate(candidate.id)}
                className={[
                  "rounded-xl border-2 px-2 py-2 text-center transition",
                  candidate.id === candidateId
                    ? "border-violet-600 bg-violet-600 text-white"
                    : "border-violet-200 bg-violet-50 text-violet-950 hover:border-violet-500",
                ].join(" ")}
              >
                <strong className="block text-sm">{candidate.token}</strong>
                <span className="mt-0.5 block font-mono text-[8px] opacity-75">logit {candidate.logit.toFixed(2)}</span>
              </button>
            ))}
          </div>
        </section>

        <section className="rounded-2xl border border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
          <p className="font-semibold">“{breakdown.candidate}”的 weight 到底是什么？</p>
          <div className="mt-2 grid gap-1.5 sm:grid-cols-[1fr_auto_1fr_auto_1fr] sm:items-center">
            <div className="rounded-lg bg-white/80 px-2 py-2">
              <strong className="block">同一份 hidden</strong>
              <span className="text-[10px]">模型读完“{PREFIX}”后的内部表示</span>
            </div>
            <span className="hidden text-center sm:block">×</span>
            <div className="rounded-lg bg-white/80 px-2 py-2">
              <strong className="block">输出位置 #{breakdown.candidateId} 的 24 个 weight</strong>
              <span className="text-[10px]">训练学到的乘数；词表 #{breakdown.candidateId} 是“{breakdown.candidate}”</span>
            </div>
            <span className="hidden text-center sm:block">→</span>
            <div className="rounded-lg bg-white/80 px-2 py-2">
              <strong className="block">“{breakdown.candidate}”的 logit</strong>
              <span className="text-[10px]">这个候选最后得到的原始分数</span>
            </div>
          </div>
          <p className="mt-2 text-[10px]">
            “{breakdown.candidate}”的 weight 是一句简写：它不是这个字天生带着的属性，而是 LM head 中负责给“{breakdown.candidate}”打分的那套参数。
          </p>
        </section>

        <section className="rounded-2xl border border-line bg-stone-50 p-3">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <p className="font-mono text-[9px] uppercase tracking-wider text-violet-700">同一份 hidden × 候选 #{breakdown.candidateId} 的评分参数</p>
              <h3 className="mt-0.5 text-sm font-semibold">给“{breakdown.candidate}”算一个分数</h3>
              <p className="mt-1 text-[10px] leading-relaxed text-ink-muted">
                第 j 格：hidden 的第 j 个数 × 输出位置 #{breakdown.candidateId} 的第 j 个 weight。24 个乘积全部加起来，再加 bias。
              </p>
            </div>
            <span className="rounded-full bg-white px-2 py-1 font-mono text-[9px] text-ink-muted">候选 ID #{breakdown.candidateId}</span>
          </div>

          <div className="mt-3 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => setRevealed(4)}
              className={[
                "rounded-lg border px-3 py-1.5 text-xs font-medium",
                !complete ? "border-violet-600 bg-violet-600 text-white" : "border-line bg-white text-ink-muted",
              ].join(" ")}
            >
              先看前 4 格
            </button>
            <button
              type="button"
              onClick={() => setRevealed(breakdown.terms.length)}
              className={[
                "rounded-lg border px-3 py-1.5 text-xs font-medium",
                complete ? "border-violet-600 bg-violet-600 text-white" : "border-violet-300 bg-violet-50 text-violet-950",
              ].join(" ")}
            >
              算完全部 24 格
            </button>
          </div>

          <div className={[
            "mt-3 grid grid-cols-2 gap-1.5 sm:grid-cols-4",
            complete ? "max-h-64 overflow-y-auto pr-1" : "",
          ].join(" ")}>
            {visibleTerms.map((term) => (
              <div key={term.index} className="rounded-lg border border-line bg-white p-2 font-mono text-[9px] leading-relaxed">
                <p className="text-ink-muted">第 {term.index + 1} 格</p>
                <p className="mt-0.5">h[{term.index + 1}] = {fmt(term.hidden, 3)}</p>
                <p>w{breakdown.candidate}[{term.index + 1}] = {fmt(term.weight, 3)}</p>
                <p className={term.product >= 0 ? "font-semibold text-blue-700" : "font-semibold text-orange-700"}>
                  乘积 = {fmt(term.product, 4)}
                </p>
              </div>
            ))}
          </div>

          <div className="mt-3 rounded-xl bg-ink px-3 py-3 text-paper">
            <p className="font-mono text-[10px] text-stone-400">
              {complete ? "24 个乘积之和" : `目前只加了前 ${revealed} 个乘积`}
            </p>
            {complete ? (
              <p className="mt-1 font-mono text-xs sm:text-sm">
                {fmt(breakdown.productSum)} + bias {fmt(breakdown.bias)} =
                <strong className="ml-1 text-emerald-300">logit {fmt(breakdown.logit)}</strong>
              </p>
            ) : (
              <div className="mt-1 space-y-1">
                <p className="font-mono text-xs">部分和 = {fmt(partialSum)}</p>
                <p className="text-[10px] text-stone-300">这还不是最终 logit；另外 20 格尚未加入。</p>
              </div>
            )}
          </div>
        </section>

        <section className="rounded-xl border border-blue-200 bg-blue-50 p-3 text-xs leading-relaxed text-blue-950">
          <p className="font-semibold">为什么这叫矩阵 × 向量？</p>
          <p className="mt-1">
            你刚算的是输出矩阵中的一行。整张 LM head 权重表有 {tinyModelPack.config.vocab_size} 行，每行
            {tinyModelPack.config.d_model} 个数；对每一行都重复同样的 24 次乘加，就同时得到 {tinyModelPack.config.vocab_size} 个 logits。
          </p>
          <p className="mt-2 rounded-lg bg-white/70 px-2 py-2 font-mono text-[10px]">
            [153, 24] × [24] + [153] → [153]
          </p>
        </section>
      </div>
    </PlaygroundPanel>
  );
}
