import { useMemo, useState } from "react";
import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import {
  buildBigram,
  lastChar,
  nextProbs,
  scoreBigramSequence,
} from "@/lib/bigramBirthday";
import { fmt } from "@/lib/format";
import { tinyModelPack } from "@/lib/tinyCausalLm";

type GenerationStep = {
  before: string;
  previous: string;
  next: string;
  count: number;
  rowTotal: number;
  probability: number;
};

/** C06 · 计数归一化 → Bigram 条件分布 → 贪心自回归 */
export function BigramPlayground() {
  const model = useMemo(() => buildBigram(tinyModelPack.training.corpus, tinyModelPack.tokenizer.tokens, tinyModelPack.tokenizer.specialTokens.bos), []);
  const options = useMemo(() => Object.keys(model.rowSum).sort((left, right) => model.rowSum[right]! - model.rowSum[left]!), [model]);
  const [lab, setLab] = useState<"divide" | "context" | "generate">("divide");
  const [rowToken, setRowToken] = useState("一");
  const [divided, setDivided] = useState(false);
  const [prefixA, setPrefixA] = useState("祝你生日快");
  const [prefixB, setPrefixB] = useState("完全不同的故事快");
  const [trajectory, setTrajectory] = useState("祝你生日快");
  const [history, setHistory] = useState<GenerationStep[]>([]);

  const rawRow = Object.entries(model.counts[rowToken] ?? {}).sort((left, right) => right[1] - left[1]);
  const rowTotal = model.rowSum[rowToken] ?? 0;
  const distA = nextProbs(model, lastChar(prefixA));
  const distB = nextProbs(model, lastChar(prefixB));
  const sameDistribution = distributionKey(distA) === distributionKey(distB);
  const currentPrevious = lastChar(trajectory);
  const currentDist = nextProbs(model, currentPrevious);
  const currentTop = currentDist[0];
  const sequenceScore = scoreBigramSequence(model, trajectory);

  const generateOne = () => {
    if (!currentTop) return;
    const step: GenerationStep = {
      before: trajectory,
      previous: currentPrevious,
      next: currentTop.token,
      count: currentTop.count,
      rowTotal: model.rowSum[currentPrevious]!,
      probability: currentTop.p,
    };
    setHistory((steps) => [...steps, step]);
    setTrajectory((text) => text + currentTop.token);
  };

  const resetTrajectory = (value = "祝你生日快") => {
    setTrajectory(value);
    setHistory([]);
  };

  return <PlaygroundPanel
    purpose="把 C05 的真实整数计数逐格除以行和，得到条件概率；再验证 Bigram 只用最后一个 Token 选行，并用贪心规则逐步生成。"
    steps={[
      "先亲手把“一”这一行的 11 张票除成总和 100% 的概率。",
      "再并排比较两段同尾前文，确认 Bigram 丢掉了更早内容。",
      "最后一次只选一个最高概率 Token，拼回前缀并继续生成。",
    ]}
  >
    <div className="rounded-2xl border-2 border-emerald-300 bg-emerald-50 p-3 text-xs leading-relaxed text-emerald-950">
      <strong className="text-sm">这是统计语言模型，不是神经网络。</strong>
      <p className="mt-1">概率全部由 34 行语料的真实相邻计数计算：<code className="rounded bg-white/70 px-1">count ÷ row total</code>。没有权重、logits、softmax、loss 或反向传播。</p>
    </div>

    <div className="grid grid-cols-3 gap-1.5">
      {([[
        "divide", "1 把票数除成概率",
      ], [
        "context", "2 同尾字挑战",
      ], [
        "generate", "3 让它逐步吐字",
      ]] as const).map(([id, label]) => <button key={id} type="button" onClick={() => setLab(id)} className={`rounded-xl border-2 px-2 py-2 text-[10px] font-semibold transition sm:text-xs ${lab === id ? "border-violet-700 bg-violet-700 text-white" : "border-violet-200 bg-white text-violet-950 hover:border-violet-500"}`}>{label}</button>)}
    </div>

    {lab === "divide" && <div className="space-y-4">
      <label className="block text-xs font-semibold">选择 C05 的一行计数<select value={rowToken} onChange={(event) => { setRowToken(event.target.value); setDivided(false); }} className="mt-1 block w-full rounded-lg border border-line bg-white px-3 py-2">{options.map((token) => <option key={token}>{token}</option>)}</select></label>
      <div className="grid grid-cols-3 gap-2"><MiniMetric title="上一 Token" value={`“${rowToken}”`} /><MiniMetric title="这一行共几票" value={`${rowTotal}`} /><MiniMetric title={divided ? "概率总和" : "计数总和"} value={divided ? "100%" : `${rowTotal}`} /></div>
      <section className="rounded-2xl border border-line bg-white p-3">
        <p className="text-xs font-semibold">C(“{rowToken}”, 下一 Token)</p>
        <p className="mt-1 text-[9px] text-ink-muted">同一行的分母固定是 {rowTotal}；每个候选只更换自己的分子。</p>
        <div className="mt-3 space-y-2.5">{rawRow.map(([token, count]) => {
          const probability = count / rowTotal;
          const maximum = Math.max(...rawRow.map(([, value]) => value), 1);
          return <div key={token} className="grid grid-cols-[3rem_1fr_6.5rem] items-center gap-2 text-xs"><strong>{token}</strong><div className="h-3 rounded-sm bg-line/40"><div className={`h-full rounded-sm transition-all ${divided ? "bg-emerald-600" : "bg-violet-600"}`} style={{width: divided ? `${probability * 100}%` : `${count / maximum * 100}%`}} /></div><span className="text-right font-mono text-[10px]">{divided ? `${count} ÷ ${rowTotal} = ${fmt(probability * 100, 1)}%` : `${count} 票`}</span></div>;
        })}</div>
      </section>
      <button type="button" onClick={() => setDivided((value) => !value)} className={`w-full rounded-xl border-2 px-4 py-3 text-sm font-semibold ${divided ? "border-emerald-700 bg-emerald-700 text-white" : "border-violet-700 bg-violet-700 text-white"}`}>{divided ? "退回整数计数" : `把每个格子都除以行和 ${rowTotal}`}</button>
      {divided ? <div className="rounded-2xl border border-emerald-300 bg-emerald-50 p-3 text-xs leading-relaxed text-emerald-950"><p className="font-semibold">这一行现在是一张概率分布</p><p className="mt-1">每格都在 0 到 100% 之间，全部候选加起来恰好是 100%。例如“{rawRow[0]?.[0]}”得到 {rawRow[0]?.[1]} ÷ {rowTotal} = {fmt((rawRow[0]?.[1] ?? 0) / rowTotal * 100, 1)}%。</p></div> : <p className="rounded-xl bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-950">现在仍是 C05 的整数票数。柱长只为方便比较计数大小，不代表百分比。</p>}
      <button type="button" onClick={() => setLab("context")} className="w-full rounded-xl border-2 border-violet-300 bg-violet-50 px-3 py-2 text-sm font-semibold text-violet-950">下一步：看看 Bigram 用哪部分前文选行</button>
    </div>}

    {lab === "context" && <div className="space-y-4">
      <div className="grid grid-cols-2 gap-1.5"><button type="button" onClick={() => { setPrefixA("祝你生日快"); setPrefixB("完全不同的故事快"); }} className="rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white">设为相同末字</button><button type="button" onClick={() => { setPrefixA("祝你生日快"); setPrefixB("机器正在学"); }} className="rounded-xl border border-violet-300 bg-violet-50 px-3 py-2 text-xs font-semibold text-violet-950">改成不同末字</button></div>
      <PrefixDistribution label="前文 A" prefix={prefixA} setPrefix={setPrefixA} distribution={distA} />
      <PrefixDistribution label="前文 B" prefix={prefixB} setPrefix={setPrefixB} distribution={distB} />
      <div className={`rounded-2xl border-2 p-3 text-xs leading-relaxed ${sameDistribution ? "border-emerald-300 bg-emerald-50 text-emerald-950" : "border-amber-300 bg-amber-50 text-amber-950"}`}>
        <p className="font-semibold">{sameDistribution ? "两张分布完全相同" : "末 Token 不同，所以查询了不同行"}</p>
        <p className="mt-1">Bigram 在查表前只保留最后一个 Token：A 使用“{lastChar(prefixA) || "—"}”行，B 使用“{lastChar(prefixB) || "—"}”行。{sameDistribution ? "更早文字不同也不会影响结果。" : "这次行地址不同，分布当然可能不同。"}</p>
      </div>
      <div className="rounded-xl border border-blue-200 bg-blue-50 px-3 py-2 font-mono text-[10px] leading-relaxed text-blue-950">P(wₜ | w₁,…,wₜ₋₁) ≈ P(wₜ | wₜ₋₁)</div>
      <p className="text-xs leading-relaxed text-ink-muted">左边想使用全部前文；右边只保留最后一个 Token。这叫一阶 Markov 假设，也是 Bigram 计算简单、同时看不远的根源。</p>
      <button type="button" onClick={() => setLab("generate")} className="w-full rounded-xl border-2 border-violet-300 bg-violet-50 px-3 py-2 text-sm font-semibold text-violet-950">下一步：把一次预测接成生成循环</button>
    </div>}

    {lab === "generate" && <div className="space-y-4">
      <div className="flex flex-wrap gap-1.5">{["祝你生日快", "完全不同的故事快", "一"].map((value) => <button key={value} type="button" onClick={() => resetTrajectory(value)} className="rounded-full border border-line bg-white px-3 py-1 text-xs">从“{value}”开始</button>)}</div>
      <label className="block text-xs font-semibold">当前文本<input value={trajectory} onChange={(event) => resetTrajectory(event.target.value)} className="mt-1 block w-full rounded-lg border border-line bg-white px-3 py-2 text-sm" /></label>
      <section className="rounded-2xl border border-line bg-stone-50 p-3">
        <p className="text-[10px] font-semibold text-ink-muted">这一步真实执行的 5 个动作</p>
        <div className="mt-3 grid gap-1.5 text-xs">
          <FlowRow index="1" label="保留末 Token" value={currentPrevious || "没有可用 Token"} />
          <FlowRow index="2" label="读取计数行" value={currentDist.length ? currentDist.map((row) => `${row.token}:${row.count}`).join(" · ") : "空行"} />
          <FlowRow index="3" label="除以行和" value={currentDist.length ? currentDist.map((row) => `${row.token}:${fmt(row.p * 100, 1)}%`).join(" · ") : "无法归一化"} />
          <FlowRow index="4" label="本章固定用 greedy" value={currentTop ? `选择最高项“${currentTop.token}”` : "没有候选"} />
          <FlowRow index="5" label="拼回文本" value={currentTop ? `${trajectory} + ${currentTop.token}` : "停止"} />
        </div>
      </section>
      <button type="button" disabled={!currentTop} onClick={generateOne} className="w-full rounded-xl bg-violet-700 px-4 py-3 text-sm font-semibold text-white disabled:opacity-40">{currentTop ? `按最高概率走下一步：“${currentTop.token}”` : "当前计数行为空，生成停止"}</button>
      {history.length > 0 && <div className="space-y-1.5">{history.map((step, index) => <div key={`${step.before}-${index}`} className="grid grid-cols-[2rem_1fr_auto] items-center gap-2 rounded-xl border border-line bg-white px-3 py-2 text-xs"><span className="font-mono text-[9px] text-ink-muted">步 {index + 1}</span><strong>{step.previous} → {step.next}</strong><span className="font-mono text-[9px]">{step.count}/{step.rowTotal} = {fmt(step.probability * 100, 1)}%</span></div>)}</div>}
      {!currentTop && <p className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs leading-relaxed text-rose-900">语料里没有观察到“{currentPrevious} → ?”。这台未经平滑的 Bigram 没有可除的行，也不会偷偷补一张人工分布。</p>}
      <section className="rounded-2xl border border-blue-200 bg-blue-50 p-3 text-xs leading-relaxed text-blue-950">
        <p className="font-semibold">整段文本的 Bigram 概率：把沿途每一步相乘</p>
        <p className="mt-2 font-mono text-[9px]">{sequenceScore.terms.length ? sequenceScore.terms.map((term) => `${term.count}/${term.rowTotal}`).join(" × ") : "还没有相邻对"}</p>
        <p className="mt-2">当前路径概率 = <strong className="font-mono">{sequenceScore.probability.toExponential(3)}</strong></p>
        <p className="mt-1 text-[9px] text-ink-muted">任何一步是未见组合、概率为 0，整条路径的乘积也会变成 0。</p>
      </section>
      <button type="button" onClick={() => resetTrajectory()} className="w-full rounded-xl border border-line bg-white px-3 py-2 text-xs font-semibold">重置生成</button>
    </div>}
  </PlaygroundPanel>;
}

function distributionKey(distribution: Array<{ token: string; count: number; p: number }>) {
  return distribution.map((row) => `${row.token}:${row.count}:${row.p}`).join("|");
}

function PrefixDistribution({ label, prefix, setPrefix, distribution }: { label: string; prefix: string; setPrefix: (value: string) => void; distribution: Array<{ token: string; count: number; p: number }> }) {
  const earlier = [...prefix].slice(0, -1).join("");
  const tail = lastChar(prefix);
  return <section className="rounded-2xl border border-line bg-white p-3">
    <label className="text-[10px] font-semibold text-ink-muted">{label}<input value={prefix} onChange={(event) => setPrefix(event.target.value)} className="mt-1 block w-full rounded-lg border border-line bg-stone-50 px-3 py-2 text-xs text-ink" /></label>
    <p className="mt-3 text-sm"><span className="text-stone-300 line-through decoration-stone-300">{earlier || "更早前文"}</span><strong className="ml-1 rounded-lg bg-violet-100 px-2 py-1 text-violet-950">{tail || "—"}</strong></p>
    <p className="mt-2 text-[9px] text-ink-muted">灰色内容在选计数行时被丢弃；只用末 Token“{tail || "—"}”。</p>
    <div className="mt-3 flex flex-wrap gap-1.5">{distribution.length ? distribution.map((row) => <span key={row.token} className="rounded-full bg-violet-50 px-2 py-1 text-[9px] text-violet-950">{row.token} · {fmt(row.p * 100, 1)}%</span>) : <span className="text-[9px] text-rose-700">空行</span>}</div>
  </section>;
}

function FlowRow({ index, label, value }: { index: string; label: string; value: string }) {
  return <div className="grid grid-cols-[1.5rem_5rem_1fr] items-start gap-2 rounded-xl border border-line bg-white px-2 py-2"><span className="flex h-5 w-5 items-center justify-center rounded-full bg-violet-700 font-mono text-[9px] text-white">{index}</span><strong>{label}</strong><span className="text-[10px] leading-relaxed text-ink-muted">{value}</span></div>;
}

function MiniMetric({ title, value }: { title: string; value: string }) {
  return <div className="rounded-xl border border-line bg-white p-3"><p className="text-[9px] text-ink-muted">{title}</p><p className="mt-1 font-mono text-base font-semibold text-violet-800">{value}</p></div>;
}
