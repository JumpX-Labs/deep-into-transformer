import { useMemo, useState } from "react";
import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import { fmt } from "@/lib/format";
import { runTinyCausalLm, tinyModelPack } from "@/lib/tinyCausalLm";
import { runTinyRnn, tinyRnnPack } from "@/lib/tinyRnnLm";
import { runTinySeq2Seq, tinySeq2SeqPack } from "@/lib/tinySeq2Seq";
import { runTinyAttentionSeq2Seq, tinyAttentionSeq2SeqPack } from "@/lib/tinyAttentionSeq2Seq";

const cosine = (left: number[], right: number[]) => {
  const dot = left.reduce((sum, value, index) => sum + value * right[index]!, 0);
  const leftNorm = Math.sqrt(left.reduce((sum, value) => sum + value ** 2, 0));
  const rightNorm = Math.sqrt(right.reduce((sum, value) => sum + value ** 2, 0));
  return dot / (leftNorm * rightNorm || 1);
};

const l2Distance = (left: number[], right: number[]) =>
  Math.sqrt(left.reduce((sum, value, index) => sum + (value - right[index]!) ** 2, 0));

const signedTerm = (value: number) =>
  `${value < 0 ? "−" : "+"} ${fmt(Math.abs(value), 4)}`;

export function EmbeddingSpacePlayground() {
  const candidates = ["祝", "你", "生", "日", "快", "乐", "语", "言", "机", "器"];
  const [selected, setSelected] = useState("乐");
  const [view, setView] = useState<"training" | "context">("training");
  const selectedId = tinyModelPack.tokenizer.tokens.indexOf(selected);
  const initialVector = tinyModelPack.training.initialTokenEmbedding[selectedId]!;
  const trainedVector = tinyModelPack.weights.tokenEmbedding[selectedId]!;
  const embeddingChange = l2Distance(initialVector, trainedVector);
  const changedDimensions = initialVector.filter((value, index) => Math.abs(value - trainedVector[index]!) > 1e-6).length;
  const nearest = tinyModelPack.weights.tokenEmbedding
    .map((other, id) => ({
      token: tinyModelPack.tokenizer.tokens[id]!,
      id,
      similarity: cosine(trainedVector, other),
    }))
    .filter((row) => row.id !== selectedId && !row.token.startsWith("<"))
    .sort((left, right) => right.similarity - left.similarity)
    .slice(0, 5);
  const leftContext = useMemo(() => runTinyCausalLm("机器正在学习"), []);
  const rightContext = useMemo(() => runTinyCausalLm("语言模型学习"), []);
  const leftPosition = leftContext.tokens.length - 1;
  const rightPosition = rightContext.tokens.length - 1;
  const leftInput = leftContext.embeddings[leftPosition]!;
  const rightInput = rightContext.embeddings[rightPosition]!;
  const leftHidden = leftContext.hidden[leftPosition]!;
  const rightHidden = rightContext.hidden[rightPosition]!;
  const inputDistance = l2Distance(leftInput, rightInput);
  const hiddenDistance = l2Distance(leftHidden, rightHidden);

  return (
    <PlaygroundPanel
      purpose={`读取课程 tiny Transformer 真实保存的训练前与训练后 Token Embedding，并用两次真实 forward 区分静态 Embedding 和上下文化 hidden。当前页只看冻结快照，不会训练。`}
      steps={["固定同一个 Token ID，对比随机初始化与 2200 步后的 24 维参数行。", "换到上下文实验：同一个“习”、同一个位置、同一个输入向量，经过不同前文后得到不同 hidden。"]}
    >
      <div className="grid grid-cols-2 gap-2">
        <button type="button" onClick={() => setView("training")} className={`rounded-lg border px-3 py-2 text-xs font-semibold ${view === "training" ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>1 · Embedding 从哪里来</button>
        <button type="button" onClick={() => setView("context")} className={`rounded-lg border px-3 py-2 text-xs font-semibold ${view === "context" ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>2 · 同一 Token，不同 hidden</button>
      </div>

      {view === "training" ? <>
        <div className="rounded-2xl border-2 border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
          <strong className="text-sm">出生证明 · 不是下载来的预训练词向量</strong>
          <p className="mt-1">Tokenizer 从 34 行语料收集 150 个不同字符，再加入 3 个特殊 Token，得到 153 个固定 ID。Token Embedding 随机初始化，随后与整台模型一起执行 {tinyModelPack.manifest.trainingSteps} 步 next-token training。</p>
          <p className="mt-1 font-mono text-[10px]">tokenizerFrozen={String(tinyModelPack.training.tokenizerFrozen)} · embeddingPretrained={String(tinyModelPack.training.embeddingPretrained)} · seed={tinyModelPack.manifest.trainingSeed}</p>
        </div>

        <div className="flex flex-wrap gap-2">
          {candidates.map((token) => (
            <button key={token} type="button" onClick={() => setSelected(token)} className={`rounded-lg border px-3 py-2 text-sm font-semibold ${selected === token ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>{token}</button>
          ))}
        </div>

        <div className="grid gap-2 sm:grid-cols-3">
          <div className="rounded-xl border border-line bg-white p-3"><p className="text-[10px] text-ink-muted">固定词表地址</p><p className="mt-1 text-lg font-semibold text-violet-800">“{selected}” → ID #{selectedId}</p><p className="mt-1 text-[10px] text-ink-muted">2200 步训练前后都不换地址</p></div>
          <div className="rounded-xl border border-line bg-white p-3"><p className="text-[10px] text-ink-muted">24 格中发生变化</p><p className="mt-1 text-lg font-semibold text-violet-800">{changedDimensions} / 24</p><p className="mt-1 text-[10px] text-ink-muted">比较模型包真实快照，非动画</p></div>
          <div className="rounded-xl border border-line bg-white p-3"><p className="text-[10px] text-ink-muted">整行移动距离</p><p className="mt-1 font-mono text-lg font-semibold text-violet-800">{fmt(embeddingChange, 4)}</p><p className="mt-1 text-[10px] text-ink-muted">24 维 L2 distance</p></div>
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          <EmbeddingVector title="训练前 · 随机初始化" subtitle="尚未执行第 1 次 optimizer update" values={initialVector} tone="stone" />
          <EmbeddingVector title={`训练后 · ${tinyModelPack.manifest.trainingSteps} 步`} subtitle="网页当前 forward 使用这一行" values={trainedVector} tone="violet" />
        </div>

        <details className="rounded-xl border border-line bg-white p-3">
          <summary className="cursor-pointer text-xs font-semibold text-violet-900">再看训练后的 24 维邻居</summary>
          <h3 className="mb-2 mt-3 text-xs font-semibold text-ink">完整 24 维下最接近的五行</h3>
          <div className="space-y-1.5">{nearest.map((row) => <div key={row.id} className="flex items-center gap-2 text-xs"><span className="w-7 font-semibold">{row.token}</span><div className="h-2.5 flex-1 rounded-full bg-line/50"><div className="h-full rounded-full bg-emerald-500" style={{width:`${Math.max(0, row.similarity) * 100}%`}} /></div><span className="w-12 text-right font-mono">{fmt(row.similarity, 3)}</span></div>)}</div>
          <p className="mt-3 text-[10px] leading-relaxed text-amber-900">只有 30 行参数更新文本，而且验证 Loss 后期上升。这些邻居主要反映课程数据和下一 Token 任务，不足以证明稳定词义。</p>
        </details>
      </> : <>
        <div className="rounded-2xl border-2 border-emerald-300 bg-emerald-50 p-3 text-xs leading-relaxed text-emerald-950">
          <strong className="text-sm">严格对照 · 只换更早的前文</strong>
          <p className="mt-1">两段前文长度相同，最后一个 Token 都是“习”，所以 Token ID、Token Embedding 和 Position Embedding 全部相同。随后真实运行同一台冻结 Transformer。</p>
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          <ContextEmbeddingCard label="前文 A" text="机器正在学习" input={leftInput} hidden={leftHidden} />
          <ContextEmbeddingCard label="前文 B" text="语言模型学习" input={rightInput} hidden={rightHidden} />
        </div>

        <div className="grid gap-2 sm:grid-cols-2">
          <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3"><p className="text-[10px] font-semibold text-emerald-800">进入第一层前</p><p className="mt-1 font-mono text-lg font-semibold">距离 {fmt(inputDistance, 6)}</p><p className="mt-1 text-[10px] leading-relaxed text-ink-muted">同一个“习”位于同一位置，完整输入向量完全相同。</p></div>
          <div className="rounded-xl border border-violet-200 bg-violet-50 p-3"><p className="text-[10px] font-semibold text-violet-800">读过不同前文后</p><p className="mt-1 font-mono text-lg font-semibold">距离 {fmt(hiddenDistance, 6)}</p><p className="mt-1 text-[10px] leading-relaxed text-ink-muted">Attention 与 MLP 把可见前文混入最后位置，hidden 不再相同。</p></div>
        </div>

        <p className="rounded-xl bg-stone-100 px-3 py-3 text-xs leading-relaxed text-ink-muted"><strong className="text-ink">结论：</strong>静态 Token Embedding 只是每个 Token 的固定数字起点；模型真正用于下一步预测的是读过上下文后的 hidden。</p>
      </>}
    </PlaygroundPanel>
  );
}

function EmbeddingVector({ title, subtitle, values, tone }: { title: string; subtitle: string; values: number[]; tone: "stone" | "violet" }) {
  return <section className={`rounded-xl border p-3 ${tone === "violet" ? "border-violet-300 bg-violet-50" : "border-stone-300 bg-stone-50"}`}><h3 className="text-xs font-semibold">{title}</h3><p className="mt-1 text-[10px] text-ink-muted">{subtitle}</p><div className="mt-3 grid grid-cols-4 gap-1">{values.slice(0, 8).map((value, index) => <div key={index} className="rounded bg-white px-1 py-2 text-center font-mono text-[10px]"><span className="block text-ink-muted">d{index}</span>{fmt(value, 3)}</div>)}</div><p className="mt-2 text-[10px] text-ink-muted">展开前 8 / 24 格</p></section>;
}

function ContextEmbeddingCard({ label, text, input, hidden }: { label: string; text: string; input: number[]; hidden: number[] }) {
  return <section className="rounded-xl border border-line bg-white p-3"><p className="text-[10px] font-semibold text-violet-700">{label}</p><p className="mt-1 text-sm font-semibold">{text}</p><p className="mt-3 text-[10px] text-ink-muted">最后的“习”进入第一层前</p><p className="mt-1 break-all font-mono text-[10px]">[{input.slice(0, 6).map((value) => fmt(value, 3)).join(", ")}, …]</p><p className="mt-3 text-[10px] text-ink-muted">读过前文后的 hidden</p><p className="mt-1 break-all font-mono text-[10px] text-violet-800">[{hidden.slice(0, 6).map((value) => fmt(value, 3)).join(", ")}, …]</p></section>;
}

export function RnnUnrollPlayground() {
  const examples = ["祝你生日快", "机器正在学习", "语言模型学习"];
  const [text, setText] = useState(examples[0]!);
  const [view, setView] = useState<"unroll" | "contrast">("unroll");
  const [activeIndex, setActiveIndex] = useState(0);
  const [dimension, setDimension] = useState(0);
  const [showAll, setShowAll] = useState(false);
  const steps = useMemo(() => runTinyRnn(text), [text]);
  const current = steps[activeIndex]!;
  const nextObservedToken = steps[activeIndex + 1]?.token;
  const selectedRecurrentRow =
    tinyRnnPack.weights.recurrentWeight[dimension]!;

  const leftContext = useMemo(() => runTinyRnn("机器正在学习"), []);
  const rightContext = useMemo(() => runTinyRnn("语言模型学习"), []);
  const leftFinal = leftContext.at(-1)!;
  const rightFinal = rightContext.at(-1)!;

  const chooseText = (nextText: string) => {
    setText(nextText);
    setActiveIndex(0);
    setDimension(0);
  };

  return (
    <PlaygroundPanel
      purpose={`逐步运行一台真实训练过的字符级 vanilla RNN。先看当前 Token 和上一页 hidden 怎样合成新 hidden，再用同一 Token 的严格对照确认：上下文来自随时间流动的状态。`}
      steps={["点击时间轴或“读下一个 Token”，让冻结模型真实执行一步 forward。", "选择 12 格 hidden 中任意一格，用页面数字复算“相加 → tanh”。", "切到上下文对照，检查同一个“习”为何得到不同 hidden。"]}
    >
      <section className="rounded-2xl border-2 border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <strong className="text-sm">模型出生证明 · 真实 RNN，不是模拟动画</strong>
          <span className="rounded-full bg-white px-2 py-1 font-mono text-[10px]">
            {tinyRnnPack.manifest.parameterCount.toLocaleString()} parameters
          </span>
        </div>
        <p className="mt-1">
          34 行中文语料建立 153 项字符词表；12 维 Embedding → 12 维 hidden → 153 项 LM Head。Python 用 next-token prediction、AdamW 真实训练 {tinyRnnPack.manifest.trainingSteps} 步。
        </p>
        <p className="mt-1 font-semibold">
          当前页面只加载训练后的冻结参数做 forward：输入和 hidden 会变，权重不会变，也没有执行 backward 或 optimizer step。
        </p>
      </section>

      <div className="grid grid-cols-2 gap-2">
        <button type="button" aria-pressed={view === "unroll"} onClick={() => setView("unroll")} className={`rounded-lg border px-3 py-2 text-xs font-semibold ${view === "unroll" ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>1 · 逐步改写笔记</button>
        <button type="button" aria-pressed={view === "contrast"} onClick={() => setView("contrast")} className={`rounded-lg border px-3 py-2 text-xs font-semibold ${view === "contrast" ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>2 · 同一 Token 对照</button>
      </div>

      {view === "unroll" ? <>
        <section>
          <p className="mb-2 text-[10px] font-semibold text-ink-muted">选择一段真实输入</p>
          <div className="grid gap-2 sm:grid-cols-3">
            {examples.map((example) => (
              <button key={example} type="button" onClick={() => chooseText(example)} className={`rounded-lg border px-3 py-2 text-left text-xs font-semibold ${text === example ? "border-violet-600 bg-violet-50 text-violet-950" : "border-line bg-white text-ink"}`}>{example}</button>
            ))}
          </div>
        </section>

        <section className="rounded-2xl border border-line bg-white p-3">
          <div className="flex items-end justify-between gap-3">
            <div>
              <p className="text-[10px] font-semibold text-violet-700">时间轴 · 点击任意一步查看</p>
              <h3 className="mt-1 text-sm font-semibold">第 {activeIndex + 1} / {steps.length} 步：读入“{current.token}”</h3>
            </div>
            <button type="button" onClick={() => setShowAll((value) => !value)} className="shrink-0 rounded-lg border border-line px-2 py-1.5 text-[10px] font-semibold text-violet-800">{showAll ? "只看前 4 格" : "展开全部 12 格"}</button>
          </div>
          <div className="mt-3 flex flex-wrap gap-1.5">
            {steps.map((step, index) => (
              <button key={`${step.token}-${index}`} type="button" aria-pressed={index === activeIndex} onClick={() => setActiveIndex(index)} aria-label={`查看第 ${index + 1} 步，读入 ${step.token}`} className={`rounded-lg border px-2.5 py-2 font-mono text-xs font-semibold ${index === activeIndex ? "border-violet-800 bg-violet-700 text-white shadow-sm" : index < activeIndex ? "border-emerald-300 bg-emerald-50 text-emerald-900" : "border-line bg-stone-50 text-ink-muted"}`}>{step.token}<span className="ml-1 text-[9px] opacity-70">h{index}</span></button>
            ))}
          </div>
          <p className="mt-2 text-[10px] leading-relaxed text-ink-muted">
            每个按钮代表一次完整的状态更新。绿色是已经读过的页，紫色是当前正在拆解的一页；每一步都复用同一组 Wₓ、Wₕ 和 b。
          </p>
        </section>

        <section className="grid gap-3 sm:grid-cols-2">
          <RnnVectorPanel title={`当前输入 xₜ · “${current.token}”的 Embedding`} note={`Token ID #${current.id}；由 [153,12] Embedding 表查出`} values={current.embedding} showAll={showAll} tone="blue" />
          <RnnVectorPanel title={activeIndex === 0 ? "上一页 h₋₁ · 初始全 0" : `上一页 h${activeIndex - 1} · 读完“${steps[activeIndex - 1]!.token}”后`} note="不是重新读取原句，而是上一步留下的 12 格状态" values={current.previousHidden} showAll={showAll} tone="green" />
        </section>

        <section className="rounded-2xl border border-violet-200 bg-violet-50/50 p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <p className="text-[10px] font-semibold text-violet-700">同一组参数在这一页做什么</p>
              <h3 className="mt-1 text-sm font-semibold text-violet-950">当前输入写多少 + 旧笔记保留多少 + 固定偏置</h3>
            </div>
            <span className="rounded-full bg-white px-2 py-1 font-mono text-[10px] text-ink-muted">Wₓ [12,12] · Wₕ [12,12] · b [12]</span>
          </div>
          <div className="mt-3 grid gap-2 sm:grid-cols-3">
            <RnnVectorPanel title="当前输入贡献 Wₓxₜ" note="Wₓ 决定当前 Token 怎样写入" values={current.inputContribution} showAll={showAll} tone="blue" compact />
            <RnnVectorPanel title="旧笔记贡献 Wₕhₜ₋₁" note="Wₕ 决定上一状态怎样带过来" values={current.recurrentContribution} showAll={showAll} tone="green" compact />
            <RnnVectorPanel title="偏置 b" note="每一步重复使用的 12 个基准量" values={current.bias} showAll={showAll} tone="stone" compact />
          </div>
        </section>

        <section className="rounded-2xl border-2 border-orange-300 bg-orange-50 p-3">
          <p className="text-[10px] font-semibold text-orange-800">亲手复算新 hidden 的一格</p>
          <h3 className="mt-1 text-sm font-semibold text-orange-950">选择第几格：d{dimension}</h3>
          <div className="mt-2 flex flex-wrap gap-1">
            {Array.from({ length: tinyRnnPack.config.d_model }, (_, index) => (
              <button key={index} type="button" onClick={() => setDimension(index)} className={`h-7 w-8 rounded border font-mono text-[10px] font-semibold ${dimension === index ? "border-orange-700 bg-orange-600 text-white" : "border-orange-200 bg-white text-orange-900"}`}>d{index}</button>
            ))}
          </div>
          <section className="mt-3 rounded-xl border border-orange-200 bg-white p-3 text-xs leading-relaxed text-ink">
            <p className="font-semibold text-orange-950">旧笔记贡献 Wₕhₜ₋₁ 从哪里来？</p>
            <p className="mt-1 text-ink-muted">Wₕ 是一张 [12,12] 的训练参数表，不是由当前旧笔记临时生成的。它的 144 个数从随机初始化开始，在 1,800 步训练中由 BPTT 和 optimizer 更新；当前页面只读取这张冻结表。</p>
            <p className="mt-2 text-ink-muted">现在要算新 hidden 的 d{dimension} 格，所以取出 <strong className="text-ink">Wₕ 的第 d{dimension} 行</strong>。这一行有 12 个数，正好与上一页 hidden 的 12 格一一相乘再相加：</p>
            <div className="mt-3 grid grid-cols-2 gap-1.5 sm:grid-cols-3">
              {selectedRecurrentRow.map((weight, index) => {
                const previous = current.previousHidden[index]!;
                const product = weight * previous;
                return <div key={index} className="min-w-0 rounded-lg bg-orange-50 px-2 py-1.5 font-mono text-[10px] tabular-nums"><p className="text-[9px] text-ink-muted">Wₕ[d{dimension}, d{index}] × hₜ₋₁[d{index}]</p><p className="mt-0.5 whitespace-nowrap">{fmt(weight, 3)} × {fmt(previous, 3)}</p><p className="font-semibold text-orange-900">= {fmt(product, 3)}</p></div>;
              })}
            </div>
            <p className="mt-3 rounded-lg bg-orange-100 px-2 py-2 font-mono text-[11px] font-semibold text-orange-950">12 项乘积相加 = {fmt(current.recurrentContribution[dimension]!, 4)} = Wₕhₜ₋₁[d{dimension}]</p>
          </section>
          <div className="mt-3 rounded-xl bg-white px-3 py-3 font-mono text-xs leading-7 text-ink">
            <p>{fmt(current.inputContribution[dimension]!, 4)} <span className="text-ink-muted">（当前输入贡献）</span></p>
            <p>{signedTerm(current.recurrentContribution[dimension]!)} <span className="text-ink-muted">（旧笔记贡献）</span></p>
            <p>{signedTerm(current.bias[dimension]!)} <span className="text-ink-muted">（偏置）</span></p>
            <p className="border-t border-line pt-1">= {fmt(current.preActivation[dimension]!, 4)} <span className="text-ink-muted">（进入 tanh 前）</span></p>
            <p className="font-semibold text-orange-800">tanh({fmt(current.preActivation[dimension]!, 4)}) = {fmt(current.hidden[dimension]!, 4)} <span className="font-sans text-ink-muted">（新 hₜ[d{dimension}]）</span></p>
          </div>
        </section>

        <RnnVectorPanel title={`新隐状态 h${activeIndex} · 读完“${current.token}”后的新一页笔记`} note="这 12 格会被传给下一时间步，也会送进 LM Head 预测下一 Token" values={current.hidden} showAll={showAll} tone="violet" />

        <section className="rounded-2xl border border-line bg-white p-3">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h3 className="text-xs font-semibold">读完“{current.token}”后，LM Head 产生的真实 top-5</h3>
            <span className="text-[10px] text-ink-muted">完整输出 Shape [153]</span>
          </div>
          <div className="mt-3 space-y-2">
            {current.top.map((row) => (
              <div key={row.id} className="grid grid-cols-[2.5rem_1fr_4rem] items-center gap-2 text-xs">
                <span className="font-semibold">{row.token}</span>
                <div className="h-3 rounded-full bg-line/50"><div className="h-full rounded-full bg-violet-500" style={{ width: `${Math.max(2, row.probability * 100)}%` }} /></div>
                <span className="text-right font-mono">{fmt(row.probability * 100, 2)}%</span>
              </div>
            ))}
          </div>
          <p className="mt-3 text-[10px] leading-relaxed text-ink-muted">
            {nextObservedToken ? <>在当前输入文本中，紧接着实际出现的是“{nextObservedToken}”。这里只把它作为核对标记；页面没有计算 Loss，也没有更新参数。</> : <>输入在这里结束。此刻页面处于推理：只展示模型根据当前 hidden 算出的下一 Token 分布。</>}
          </p>
          {text === "祝你生日快" && activeIndex === steps.length - 1 && <p className="mt-2 rounded-lg bg-amber-50 px-2 py-2 text-[10px] leading-relaxed text-amber-900">这段前缀在 34 行训练语料中重复出现，所以“乐”的高概率很大程度上反映小模型记住了训练规律。它适合拆机制，不足以证明面对陌生文本也能可靠泛化。</p>}
        </section>

        <div className="flex flex-wrap gap-2">
          <button type="button" disabled={activeIndex >= steps.length - 1} onClick={() => setActiveIndex((value) => Math.min(steps.length - 1, value + 1))} className="rounded-lg bg-violet-700 px-4 py-2 text-sm font-semibold text-white disabled:cursor-not-allowed disabled:opacity-40">读下一个 Token →</button>
          <button type="button" onClick={() => setActiveIndex(0)} className="rounded-lg border border-line bg-white px-4 py-2 text-sm font-semibold text-ink">回到 &lt;BOS&gt;</button>
        </div>
      </> : <>
        <section className="rounded-2xl border-2 border-emerald-300 bg-emerald-50 p-3 text-xs leading-relaxed text-emerald-950">
          <strong className="text-sm">严格对照 · 当前 Token 相同，只换更早的前文</strong>
          <p className="mt-1">“机器正在学习”和“语言模型学习”长度相同，最后一个 Token 都是“习”。两次运行同一台冻结 RNN，因此 Token ID、Embedding 与全部参数相同。</p>
        </section>

        <RnnComparisonRow title="① 当前输入完全相同" detail={`两边都读“习” · Token ID #${leftFinal.id} · Embedding 距离 ${fmt(l2Distance(leftFinal.embedding, rightFinal.embedding), 6)}`} leftLabel="机器正在学习 · xₜ" rightLabel="语言模型学习 · xₜ" left={leftFinal.embedding} right={rightFinal.embedding} tone="blue" />
        <RnnComparisonRow title="② 但上一页笔记已经不同" detail={`previous hidden 距离 ${fmt(l2Distance(leftFinal.previousHidden, rightFinal.previousHidden), 4)}`} leftLabel="读过“机器正在学”" rightLabel="读过“语言模型学”" left={leftFinal.previousHidden} right={rightFinal.previousHidden} tone="green" />
        <RnnComparisonRow title="③ 所以新 hidden 也不同" detail={`new hidden 距离 ${fmt(l2Distance(leftFinal.hidden, rightFinal.hidden), 4)}`} leftLabel="机器正在学习 · hₜ" rightLabel="语言模型学习 · hₜ" left={leftFinal.hidden} right={rightFinal.hidden} tone="violet" />

        <p className="rounded-xl bg-stone-100 px-3 py-3 text-xs leading-relaxed text-ink-muted">
          <strong className="text-ink">结论：</strong>在这两次冻结 forward 中，RNN 没有临时修改“习”的静态 Embedding。不同前文先改变了上一页 hidden，再通过同一个 Wₕ 进入当前计算，于是“习”得到不同的上下文化表示。
        </p>
      </>}
    </PlaygroundPanel>
  );
}

function RnnVectorPanel({ title, note, values, showAll, tone, compact = false }: { title: string; note: string; values: number[]; showAll: boolean; tone: "blue" | "green" | "violet" | "stone"; compact?: boolean }) {
  const tones = {
    blue: "border-blue-200 bg-blue-50/70",
    green: "border-emerald-200 bg-emerald-50/70",
    violet: "border-violet-300 bg-violet-50",
    stone: "border-stone-200 bg-stone-50",
  } as const;
  const visibleValues = showAll ? values : values.slice(0, 4);
  const gridColumns = compact
    ? showAll
      ? "grid-cols-3"
      : "grid-cols-4"
    : showAll
      ? "grid-cols-4 sm:grid-cols-6"
      : "grid-cols-4";
  return (
    <section className={`rounded-xl border p-3 ${tones[tone]}`}>
      <h3 className={`${compact ? "text-[11px]" : "text-xs"} font-semibold text-ink`}>{title}</h3>
      <p className="mt-1 text-[10px] leading-relaxed text-ink-muted">{note}</p>
      <div className={`mt-2 grid gap-1 ${gridColumns}`}>
        {visibleValues.map((value, index) => (
          <div key={index} className="min-w-0 rounded-lg bg-white px-1 py-1.5 text-center font-mono text-[9px] shadow-sm">
            <span className="block text-[8px] text-ink-muted">d{index}</span>
            <span className="block whitespace-nowrap">{fmt(value, 3)}</span>
          </div>
        ))}
      </div>
      {!showAll && <p className="mt-1.5 text-[9px] text-ink-muted">前 4 / {values.length} 格</p>}
    </section>
  );
}

function RnnComparisonRow({ title, detail, leftLabel, rightLabel, left, right, tone }: { title: string; detail: string; leftLabel: string; rightLabel: string; left: number[]; right: number[]; tone: "blue" | "green" | "violet" }) {
  return (
    <section className="rounded-2xl border border-line bg-white p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold text-ink">{title}</h3>
        <span className="font-mono text-[10px] text-violet-700">{detail}</span>
      </div>
      <div className="mt-3 grid gap-2 sm:grid-cols-2">
        <RnnVectorPanel title={leftLabel} note="展示前 4 / 12 格" values={left} showAll={false} tone={tone} compact />
        <RnnVectorPanel title={rightLabel} note="展示前 4 / 12 格" values={right} showAll={false} tone={tone} compact />
      </div>
    </section>
  );
}

export function EncoderDecoderBottleneckPlayground() {
  const [pairIndex, setPairIndex] = useState(3);
  const [view, setView] = useState<"train" | "infer" | "bottleneck">("train");
  const [sourceIndex, setSourceIndex] = useState(0);
  const pair = tinySeq2SeqPack.training.pairs[pairIndex]!;
  const teacherRun = useMemo(() => runTinySeq2Seq(pair.source, pair.target), [pair.source, pair.target]);
  const inferenceRun = useMemo(() => runTinySeq2Seq(pair.source), [pair.source]);
  const selectedState = teacherRun.encoder[sourceIndex] ?? teacherRun.encoder[0]!;
  const choosePair = (index: number) => {
    setPairIndex(index);
    setSourceIndex(0);
  };

  return (
    <PlaygroundPanel
      purpose="运行一台真实训练过的微型中英 Seq2seq：先看一组中文↔英文配对文本怎样变成训练题，再区分 teacher forcing 与真正生成，最后追踪句子变长时固定 context 的瓶颈。它只有 9 组句对，适合拆机制，不代表翻译能力。"
      steps={["选择一组真实平行训练数据；先看中文与英文不是由规则替换，而是如何构成多个 next-word 训练题。", "切到推理，模型只收到中文和英文 <BOS>，逐步把自己刚生成的英文词接回去。", "最后选一个中文位置，核对源句、目标句变长时的计算账本，以及 basic Seq2seq 的 Decoder 是否能直接读取它。"]}
    >
      <section className="rounded-2xl border-2 border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
        <strong className="text-sm">模型出生证明 · 真正训练过的小型中英 Seq2seq</strong>
        <p className="mt-1">{tinySeq2SeqPack.training.pairs.length} 组中文↔英文平行句对；中文按字符切分，英文按词切分；{tinySeq2SeqPack.config.d_model} 维 Encoder / Decoder hidden；AdamW 训练 {tinySeq2SeqPack.manifest.trainingSteps.toLocaleString()} 步。</p>
        <p className="mt-1"><strong>为什么它只吐英文？</strong>Decoder 每一步只在目标端 {tinySeq2SeqPack.config.target_vocab_size} 个 Token 中选；这张表是英文词、标点和特殊标记，没有中文字符。训练决定英文候选中谁的概率高，不是临时把汉字换成英文。</p>
        <p className="mt-1 font-semibold">它的数字、概率和生成都来自冻结权重的真实 forward；但训练集极小，主要会记住这些句对，不能当作可泛化翻译器。</p>
      </section>

      <section>
        <p className="mb-2 text-[10px] font-semibold text-ink-muted">选择一组真实平行训练数据</p>
        <div className="grid gap-2 sm:grid-cols-3">
          {tinySeq2SeqPack.training.pairs.slice(0, 6).map((item, index) => <button key={item.source} type="button" onClick={() => choosePair(index)} className={`rounded-lg border px-3 py-2 text-left text-xs ${pairIndex === index ? "border-violet-600 bg-violet-50 font-semibold text-violet-950" : "border-line bg-white text-ink"}`}><span className="block">中：{item.source}</span><span className="mt-0.5 block font-mono text-[10px] font-normal">英：{item.target.join(" ")}</span></button>)}
        </div>
      </section>

      <div className="grid grid-cols-3 gap-2">
        <button type="button" aria-pressed={view === "train"} onClick={() => setView("train")} className={`rounded-lg border px-2 py-2 text-xs font-semibold ${view === "train" ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>1 · 训练时</button>
        <button type="button" aria-pressed={view === "infer"} onClick={() => setView("infer")} className={`rounded-lg border px-2 py-2 text-xs font-semibold ${view === "infer" ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>2 · 推理时</button>
        <button type="button" aria-pressed={view === "bottleneck"} onClick={() => setView("bottleneck")} className={`rounded-lg border px-2 py-2 text-xs font-semibold ${view === "bottleneck" ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>3 · 卡住的门</button>
      </div>

      {view === "train" && <section className="rounded-2xl border border-violet-200 bg-violet-50 p-3">
        <p className="text-[10px] font-semibold text-violet-700">训练时间线 · 英文不会凭规则从中文“变出来”</p>
        <h3 className="mt-1 text-sm font-semibold text-violet-950">一组配对文本，会自动变成 {teacherRun.decoder.length} 道“猜下一个英文词”的题</h3>
        <p className="mt-2 text-xs leading-relaxed text-ink-muted">Encoder 先读完中文，最后 hidden 作为 Decoder 的初始状态。训练时，Decoder 的输入使用英文文本中实际出现的上一个词；每一步的目标则是下一个英文词。</p>
        <p className="mt-2 rounded-lg border border-violet-200 bg-white px-3 py-2 text-xs leading-relaxed text-violet-950"><strong>教师没有替模型选词。</strong>每一题仍由模型算完整英文词表的概率和 Loss。只是进入下一题时，程序给的是原文里的上一个英文词：即使 #1 的 top-1 猜错，#2 仍会输入原文的 <span className="font-mono">{teacherRun.decoder[0]!.targetToken}</span>，而不接回那个猜错的 top-1。</p>
        <div className="mt-3 space-y-1.5">{teacherRun.decoder.map((step, index) => <div key={index} className="grid grid-cols-[2rem_1fr_1fr] gap-2 rounded-lg bg-white px-2 py-2 text-[10px]"><span className="font-mono text-violet-700">#{index + 1}</span><span>输入 <strong className="font-mono">{step.inputToken}</strong><span className="block text-[9px] text-violet-700">{index === 0 ? "固定句首标记" : "来自英文原文，不是上一格 top-1"}</span></span><span>文本目标 <strong className="font-mono">{step.targetToken}</strong> · 模型 top-1 <strong className="font-mono text-emerald-700">{step.top[0]!.token}</strong></span></div>)}</div>
        <p className="mt-3 rounded-lg bg-white px-3 py-2 text-xs leading-relaxed text-ink">本轮 forward 后，Loss 比较每一格的英文词表概率与文本目标；Backward 和 AdamW 才让中文输入逐渐影响正确英文词的概率。当前页面只查看训练好的参数，并不更新它们。</p>
      </section>}

      {view === "infer" && <section className="rounded-2xl border border-emerald-200 bg-emerald-50 p-3">
        <p className="text-[10px] font-semibold text-emerald-700">推理时间线 · 这次旁边没有标准英文可抄</p>
        <h3 className="mt-1 text-sm font-semibold text-emerald-950">中文输入 + 英文 &lt;BOS&gt; → 逐步生成英文</h3>
        <p className="mt-2 text-xs leading-relaxed text-ink-muted">先读中文“{pair.source}”，得到固定 context；Decoder 先输入英文句首标记 &lt;BOS&gt;，从英文词表选出一个词，再把自己刚选出的词接回下一步。</p>
        <div className="mt-3 flex flex-wrap items-center gap-1.5 rounded-xl bg-white p-3 text-sm font-mono"><span className="text-ink-muted">&lt;BOS&gt;</span>{inferenceRun.generated.map((token, index) => <span key={`${token}-${index}`} className="rounded bg-emerald-100 px-2 py-1 text-emerald-950">{token}</span>)}</div>
        <p className="mt-2 text-[10px] text-amber-900">它在这组训练内句子上生成 {inferenceRun.generated.join(" ")}；这是小数据记忆的可检查结果，不是“已经学会中英翻译”的证据。</p>
      </section>}

      {view === "bottleneck" && <section className="rounded-2xl border border-rose-200 bg-rose-50 p-3">
        <p className="text-[10px] font-semibold text-rose-700">固定 context 的结构事实</p>
        <h3 className="mt-1 text-sm font-semibold text-rose-950">Encoder 产生 {teacherRun.encoder.length} 页 [{tinySeq2SeqPack.config.d_model}] 状态；basic Seq2seq 只把最后一页 c = h{teacherRun.encoder.length} 交给 Decoder 的第一步</h3>
        <div className="mt-3 grid gap-2 sm:grid-cols-3 text-[10px] leading-relaxed">
          <div className="rounded-lg bg-white px-3 py-2"><strong>中文源句</strong><br />{teacherRun.encoder.length} 个字符 Token → {teacherRun.encoder.length} 次 Encoder 更新</div>
          <div className="rounded-lg bg-white px-3 py-2"><strong>英文目标</strong><br />{pair.target.length} 个英文 Token + &lt;EOS&gt; → {teacherRun.decoder.length} 道 Decoder 训练题</div>
          <div className="rounded-lg bg-white px-3 py-2"><strong>交接的门</strong><br />不论句子长短，c 的 Shape 都是 [{tinySeq2SeqPack.config.d_model}]</div>
        </div>
        <div className="mt-3 flex flex-wrap gap-1.5">{teacherRun.encoder.map((step, index) => <button key={`${step.token}-${index}`} type="button" aria-pressed={index === sourceIndex} onClick={() => setSourceIndex(index)} className={`rounded-lg border px-2 py-1 font-mono text-xs ${index === sourceIndex ? "border-rose-700 bg-rose-600 text-white" : "border-rose-200 bg-white text-rose-950"}`}>{step.token} · h{index + 1}</button>)}</div>
        <RnnVectorPanel title={`选中的 h${sourceIndex + 1} · 读完“${selectedState.token}”后的真实 [${tinySeq2SeqPack.config.d_model}] hidden`} note={sourceIndex === teacherRun.encoder.length - 1 ? "这就是 c：它会初始化 Decoder。" : "它被 Encoder 算出，但 basic Seq2seq 不把它直接交给 Decoder。"} values={selectedState.hidden} showAll={false} tone="green" />
        <p className="mt-3 rounded-lg bg-white px-3 py-2 text-xs leading-relaxed text-ink"><strong>关键不是“前页没有算”。</strong> 它们都算了；但旧式规则只把最后一页作为 Decoder 初始状态。之后 Decoder 靠自己的 recurrent state 往下写，不能在写某个英文词时提出“把 h{sourceIndex + 1} 再给我一次”。C18 会保留全部 Encoder states，才让这种按需读取成为可能。</p>
      </section>}
    </PlaygroundPanel>
  );
}

export function AttentionIdeaPlayground() {
  const [pairIndex, setPairIndex] = useState(2);
  const [targetStep, setTargetStep] = useState(2);
  const [view, setView] = useState<"door" | "heatmap" | "mix">("door");
  const pair = tinyAttentionSeq2SeqPack.training.pairs[pairIndex]!;
  const teacherRun = useMemo(() => runTinyAttentionSeq2Seq(pair.source, pair.target), [pair.source, pair.target]);
  const inferenceRun = useMemo(() => runTinyAttentionSeq2Seq(pair.source), [pair.source]);
  const step = teacherRun.decoder[Math.min(targetStep, teacherRun.decoder.length - 1)]!;
  const maxWeight = Math.max(...step.attentionWeights);
  const d0Terms = teacherRun.encoder.map((encoderStep, index) => step.attentionWeights[index]! * encoderStep.hidden[0]!);
  const d0Total = d0Terms.reduce((sum, value) => sum + value, 0);
  const choosePair = (index: number) => {
    setPairIndex(index);
    setTargetStep(Math.min(2, tinyAttentionSeq2SeqPack.training.pairs[index]!.target.length));
    setView("door");
  };

  return (
    <PlaygroundPanel
      purpose="沿用 C17 的中英句对，先看固定摘要和动态回看的结构差别，再读取真实 Attention 热力图，最后复算一格 context。"
      steps={["先看 C17 与 C18 的交接规则对照。", "打开整张热力图：横轴是中文位置，纵轴是 Decoder 的英文步骤。", "最后才进入数字账，复算权重怎样混合 Encoder hidden。"]}
    >
      <section className="rounded-2xl border-2 border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
        <strong className="text-sm">模型出生证明 · 真实 Cross-Attention，不是手画热力图</strong>
        <p className="mt-1">{tinyAttentionSeq2SeqPack.manifest.parameterCount.toLocaleString()} 参数；与 C17 相同的 {tinyAttentionSeq2SeqPack.training.pairs.length} 组中英句对；{tinyAttentionSeq2SeqPack.config.d_model} 维 RNN Encoder / Decoder；AdamW 训练 {tinyAttentionSeq2SeqPack.manifest.trainingSteps.toLocaleString()} 步。</p>
        <p className="mt-1 font-semibold">当前只加载冻结参数做 forward；小数据模型适合拆机制，不代表通用翻译能力。</p>
      </section>

      <section>
        <p className="mb-2 text-[10px] font-semibold text-ink-muted">选择 C17 的同一组翻译材料</p>
        <div className="grid gap-2 sm:grid-cols-3">{tinyAttentionSeq2SeqPack.training.pairs.slice(0, 6).map((item, index) => <button key={item.source} type="button" onClick={() => choosePair(index)} className={`rounded-lg border px-3 py-2 text-left text-xs ${pairIndex === index ? "border-violet-700 bg-violet-50 font-semibold text-violet-950" : "border-line bg-white"}`}><span className="block">中：{item.source}</span><span className="mt-0.5 block font-mono text-[10px] font-normal">英：{item.target.join(" ")}</span></button>)}</div>
      </section>

      <div className="grid grid-cols-3 gap-2"><button type="button" onClick={() => setView("door")} className={`rounded-lg border px-2 py-2 text-xs font-semibold ${view === "door" ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>1 · 两种交接</button><button type="button" onClick={() => setView("heatmap")} className={`rounded-lg border px-2 py-2 text-xs font-semibold ${view === "heatmap" ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>2 · 整张热力图</button><button type="button" onClick={() => setView("mix")} className={`rounded-lg border px-2 py-2 text-xs font-semibold ${view === "mix" ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>3 · 混合一格</button></div>

      {view === "door" && <section className="space-y-3">
        <div className="rounded-2xl border border-stone-300 bg-stone-50 p-3"><p className="text-[10px] font-semibold text-stone-600">C17 · 固定摘要：不管准备写哪个英文词，入口都一样</p><div className="mt-3 flex flex-wrap items-end gap-1">{teacherRun.encoder.map((encoderStep, index) => <div key={`${encoderStep.token}-old`} className={`rounded-lg border px-2 py-2 text-center font-mono text-xs ${index === teacherRun.encoder.length - 1 ? "border-stone-800 bg-stone-800 text-white" : "border-stone-200 bg-white text-stone-400"}`}><span>{encoderStep.token}</span><span className="block text-[9px]">h{index + 1}</span></div>)}</div><div className="mt-3 rounded-lg bg-white px-3 py-2 text-center text-xs"><span className="font-mono">只交最后 h{teacherRun.encoder.length}</span> → 固定 c [32] → Decoder</div></div>
        <div className="rounded-2xl border border-emerald-300 bg-emerald-50 p-3"><p className="text-[10px] font-semibold text-emerald-700">C18 · 动态回看：当前准备生成 <span className="font-mono">{step.targetToken}</span>，全部页重新分配比例</p><div className="mt-3 flex flex-wrap items-end gap-1">{teacherRun.encoder.map((encoderStep, index) => { const weight = step.attentionWeights[index]!; return <div key={`${encoderStep.token}-new`} className="rounded-lg border border-emerald-300 px-2 py-2 text-center font-mono text-xs text-emerald-950" style={{ backgroundColor: `rgba(16, 185, 129, ${0.08 + weight * 0.9})` }}><span>{encoderStep.token}</span><span className="block text-[9px]">{fmt(weight * 100, 1)}%</span></div>; })}</div><div className="mt-3 rounded-lg bg-white px-3 py-2 text-center text-xs"><span className="font-mono">全部 h 按比例混合</span> → 本步 c<sub>s</sub> [32] → Decoder</div></div>
        <div className="rounded-xl border border-violet-200 bg-violet-50 p-3"><p className="text-xs font-semibold text-violet-950">换一个英文目标，再看绿色深浅是否改变</p><div className="mt-2 flex flex-wrap gap-1.5">{teacherRun.decoder.map((decoderStep, index) => <button key={`${decoderStep.targetToken}-${index}`} type="button" aria-pressed={index === targetStep} onClick={() => setTargetStep(index)} className={`rounded-lg border px-2 py-1.5 font-mono text-xs ${index === targetStep ? "border-violet-700 bg-violet-700 text-white" : "border-violet-200 bg-white text-violet-950"}`}>{decoderStep.targetToken}</button>)}</div></div>
        <p className="rounded-xl bg-paper px-3 py-2 text-xs leading-relaxed text-ink-muted"><strong className="text-ink">只带走这一句：</strong>C17 每一步只能继承同一份源句摘要；C18 每一步都重新计算“这次从每个中文位置读多少”。</p>
      </section>}

      {view === "heatmap" && <section className="rounded-2xl border border-emerald-200 bg-emerald-50 p-3"><p className="text-[10px] font-semibold text-emerald-700">一张图看完整句 · 横轴中文位置，纵轴英文预测步骤</p><h3 className="mt-1 text-sm font-semibold text-emerald-950">每一行都是一次独立的“回头读”；点击英文行查看真实 score</h3><div className="mt-3 overflow-x-auto"><div className="min-w-[34rem] space-y-1"><div className="grid gap-1" style={{ gridTemplateColumns: `5rem repeat(${teacherRun.encoder.length}, minmax(2.5rem, 1fr))` }}><span /><span className="col-span-full hidden" />{teacherRun.encoder.map((encoderStep, index) => <span key={`${encoderStep.token}-header`} className="text-center font-mono text-[9px] text-ink-muted">{encoderStep.token}<br />h{index + 1}</span>)}</div>{teacherRun.decoder.map((decoderStep, rowIndex) => { const rowMax = Math.max(...decoderStep.attentionWeights); return <button key={`${decoderStep.targetToken}-row`} type="button" onClick={() => setTargetStep(rowIndex)} className={`grid w-full gap-1 rounded-lg p-1 ${rowIndex === targetStep ? "outline outline-2 outline-violet-600" : ""}`} style={{ gridTemplateColumns: `5rem repeat(${teacherRun.encoder.length}, minmax(2.5rem, 1fr))` }}><span className="self-center text-left font-mono text-[10px] font-semibold">写 {decoderStep.targetToken}</span>{decoderStep.attentionWeights.map((weight, columnIndex) => <span key={columnIndex} className="rounded px-1 py-2 text-center font-mono text-[9px] text-emerald-950" style={{ backgroundColor: `rgba(16, 185, 129, ${0.08 + (weight / rowMax) * 0.82})` }}>{fmt(weight * 100, 1)}%</span>)}</button>; })}</div></div><div className="mt-3 rounded-xl bg-white p-3"><p className="text-xs font-semibold">当前行：输入 <span className="font-mono">{step.inputToken}</span>，准备预测 <span className="font-mono">{step.targetToken}</span></p><div className="mt-2 space-y-1.5">{teacherRun.encoder.map((encoderStep, index) => { const weight = step.attentionWeights[index]!; const strongest = Math.abs(weight - maxWeight) < 1e-12; return <div key={`${encoderStep.token}-score`} className="grid grid-cols-[3rem_4.5rem_minmax(0,1fr)_3.5rem] items-center gap-2 text-[10px]"><span className={strongest ? "font-bold text-emerald-800" : "font-mono"}>{encoderStep.token} · h{index + 1}</span><span className="font-mono text-ink-muted">{fmt(step.attentionScores[index]!, 3)}</span><div className="h-2.5 rounded-full bg-line/50"><div className="h-full rounded-full bg-emerald-600" style={{ width: `${weight * 100}%` }} /></div><span className="text-right font-mono">{fmt(weight * 100, 2)}%</span></div>; })}</div></div><p className="mt-2 text-[10px] leading-relaxed text-ink-muted">颜色表示本次 context 的混合比例，不等于人工词典的唯一对齐答案。</p></section>}

      {view === "mix" && <section className="rounded-2xl border border-violet-200 bg-violet-50 p-3"><p className="text-[10px] font-semibold text-violet-700">只算 context 的第 0 格 · 其余 31 格完全同理</p><div className="mt-2 flex flex-wrap gap-1.5">{teacherRun.decoder.map((decoderStep, index) => <button key={`${decoderStep.targetToken}-mix`} type="button" aria-pressed={index === targetStep} onClick={() => setTargetStep(index)} className={`rounded-lg border px-2 py-1 font-mono text-xs ${index === targetStep ? "border-violet-700 bg-violet-700 text-white" : "border-violet-200 bg-white"}`}>{decoderStep.targetToken}</button>)}</div><p className="mt-3 text-xs leading-relaxed text-ink-muted">准备预测 <strong className="font-mono text-ink">{step.targetToken}</strong> 时，每页的 h[d0] 乘本次读取比例，再全部相加。</p><div className="mt-3 space-y-1">{teacherRun.encoder.map((encoderStep, index) => <div key={`${encoderStep.token}-d0`} className="grid grid-cols-[2rem_1fr_5rem] gap-2 rounded bg-white px-2 py-1.5 font-mono text-[10px]"><span>{encoderStep.token}</span><span>{fmt(step.attentionWeights[index]!, 4)} × {fmt(encoderStep.hidden[0]!, 4)}</span><span className="text-right">= {fmt(d0Terms[index]!, 4)}</span></div>)}</div><p className="mt-3 rounded-lg bg-white px-3 py-2 font-mono text-xs text-violet-950">全部相加 = {fmt(d0Total, 5)}；forward 中 context[d0] = {fmt(step.context[0]!, 5)}</p><p className="mt-2 text-[10px] leading-relaxed text-ink-muted">这就是 Attention 的最后一步：不是只留下最大权重的位置，而是把全部 Encoder hidden 按比例混合。</p></section>}

      <p className="rounded-xl bg-paper px-3 py-2 text-[10px] leading-relaxed text-ink-muted">冻结模型 greedy 推理：{pair.source} → <span className="font-mono text-ink">{inferenceRun.generated.join(" ")}</span>。C17 只有最终状态这扇门；本模型每个英文步骤都重新计算一排读取比例。</p>
    </PlaygroundPanel>
  );
}

export function WhyTransformerPlayground() {
  const [length, setLength] = useState(8);
  const [round, setRound] = useState(0);
  const tokens = ["祝", "你", "生", "日", "快", "乐", "，", "今", "天", "真", "开", "心"].slice(0, length);
  const completedRnn = Math.min(round, length);
  const completedAttention = round > 0 ? length : 0;
  const changeLength = (next: number) => {
    setLength(next);
    setRound(0);
  };
  return (
    <PlaygroundPanel purpose="把一段已知训练文本交给 RNN 与一层 Self-Attention，亲手推进计算轮次。观察 Attention 虽已能回看源句，但只要骨架仍是 RNN，各位置仍必须排队。这里比较依赖结构，不伪装成硬件测速。" steps={["把轮次归零，先预测两边第一轮各能完成多少位置。", "连续点击推进，直到 RNN 追上同一轮已经处理整段的 Self-Attention。", "拖长序列，比较串行轮数与位置对数量分别怎样增长。"]}>
      <section className="rounded-2xl border border-violet-200 bg-violet-50 p-3"><p className="text-[10px] font-semibold text-violet-700">先把定义和结果拆开</p><div className="mt-2 grid gap-2 sm:grid-cols-2"><div className="rounded-xl bg-white p-3 text-xs leading-relaxed"><strong>Cross-Attention</strong><p className="mt-1 text-ink-muted">Query 来自 Decoder；Key / Value 来自 Encoder。两组序列之间读取。</p></div><div className="rounded-xl bg-white p-3 text-xs leading-relaxed"><strong>Self-Attention</strong><p className="mt-1 text-ink-muted">Query、Key、Value 来自同一条序列。序列内部彼此读取。</p></div></div><p className="mt-2 text-xs font-semibold text-violet-950">这才是两者的定义差别。“可以并行”不是 Self-Attention 的定义，而是它不依赖上一位置的本层输出、并被用来替换 RNN 循环后带来的结构结果。</p></section>
      <section className="rounded-2xl border-2 border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950"><strong className="text-sm">比较边界 · 完整序列已知时的一层训练计算</strong><p className="mt-1">这里不是比较一句话生成完要多久。自回归推理仍要等前一个新 Token 出现；我们只观察训练时，同一层内部各位置能否同时开始计算。</p></section>

      <label className="block text-xs font-semibold">序列长度 T = {length}<input type="range" min={4} max={12} step={1} value={length} onChange={(event) => changeLength(Number(event.target.value))} className="mt-2 w-full accent-violet-600" /></label>

      <div className="flex flex-wrap items-center gap-2"><button type="button" onClick={() => setRound((value) => Math.min(length, value + 1))} disabled={round >= length} className="rounded-lg bg-violet-700 px-4 py-2 text-xs font-semibold text-white disabled:opacity-40">推进 1 轮计算</button><button type="button" onClick={() => setRound(0)} className="rounded-lg border border-line bg-white px-4 py-2 text-xs font-semibold">归零重看</button><span className="text-xs text-ink-muted">当前：第 {round} 轮结束</span></div>

      <div className="grid gap-3 sm:grid-cols-2">
        <section className="rounded-2xl border border-rose-200 bg-rose-50 p-3"><p className="text-[10px] font-semibold text-rose-700">RNN · 下一页必须等上一页写完</p><h3 className="mt-1 text-sm font-semibold text-rose-950">{completedRnn} / {length} 个位置已完成</h3><div className="mt-3 flex flex-wrap gap-1.5">{tokens.map((token, index) => <span key={`${token}-${index}`} className={`rounded-lg border px-2 py-2 font-mono text-xs ${index < completedRnn ? "border-rose-500 bg-rose-500 text-white" : index === completedRnn ? "border-dashed border-rose-500 bg-white text-rose-900" : "border-line bg-white text-ink-muted"}`}>{token}<span className="block text-[9px]">h{index + 1}</span></span>)}</div><p className="mt-3 text-[10px] leading-relaxed text-ink-muted">{completedRnn === 0 ? "h1 只需要固定的初始状态 h0，所以第一轮能先算它。" : completedRnn < length ? `接下来 h${completedRnn + 1} 需要刚算出的 h${completedRnn}；更后面的位置还不能越过它。` : `走完 ${length} 轮，最后位置 h${length} 才完成。`}</p></section>
        <section className="rounded-2xl border border-emerald-200 bg-emerald-50 p-3"><p className="text-[10px] font-semibold text-emerald-700">一层 Self-Attention · 输入位置一开始都已存在</p><h3 className="mt-1 text-sm font-semibold text-emerald-950">{completedAttention} / {length} 个位置已完成</h3><div className="mt-3 flex flex-wrap gap-1.5">{tokens.map((token, index) => <span key={`${token}-${index}`} className={`rounded-lg border px-2 py-2 font-mono text-xs ${index < completedAttention ? "border-emerald-500 bg-emerald-500 text-white" : "border-line bg-white text-ink-muted"}`}>{token}<span className="block text-[9px]">z{index + 1}</span></span>)}</div><p className="mt-3 text-[10px] leading-relaxed text-ink-muted">每个位置都从本层输入直接准备自己的查询与被读取信息；它们不必先等相邻位置产出 z。</p></section>
      </div>

      <div className="grid gap-2 sm:grid-cols-3"><MetricBox title="RNN 关键排队轮数" main={`${length} 轮`} detail="从第一个位置依次传到最后一个位置。" /><MetricBox title="Self-Attention 位置间等待" main="1 轮" detail="表示各位置可并行，不表示整层只做一次乘法。" /><MetricBox title="全注意力要算的位置对" main={`${(length * length).toLocaleString()} 对`} detail={`${length} 个位置各自查看 ${length} 个位置，代价约随 T² 增长。`} /></div>

      <details className="rounded-xl border border-line bg-white p-3"><summary className="cursor-pointer text-xs font-semibold text-violet-900">下潜：信息路径和真实速度不是一回事</summary><div className="mt-3 space-y-2 text-xs leading-relaxed text-ink-muted"><p>在 RNN 中，第一个位置的信息要经过 h₁→h₂→…→h_T 才到最后位置，路径随距离增长；在一层全 Self-Attention 中，最后位置可以直接给第一个位置非零权重，信息路径是一跳。</p><p>但“一轮可并行”不等于墙钟时间必然固定。矩阵大小、GPU、batch、内存带宽和实现都会影响真实速度；全注意力的 T² 位置对在长序列上也很昂贵。</p><p>推理生成仍逐 Token 进行，因为尚未生成的 Token 根本不存在。现代实现会缓存已生成位置的 K/V，减少重复计算；这部分到后续工程章节再展开。</p></div></details>
    </PlaygroundPanel>
  );
}

function MetricBox({ title, main, detail }: { title: string; main: string; detail: string }) {
  return <div className="rounded-xl border border-line bg-white p-4"><p className="text-xs font-semibold text-violet-800">{title}</p><p className="mt-2 text-lg font-semibold text-ink">{main}</p><p className="mt-1 text-xs leading-relaxed text-ink-muted">{detail}</p></div>;
}
