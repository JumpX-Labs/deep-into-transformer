import { useMemo, useState, type ReactNode } from "react";
import { dot } from "@dit/math";
import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import { buildBigram, lastChar, nextProbs } from "@/lib/bigramBirthday";
import { fmt } from "@/lib/format";
import {
  meanNegativeLogLikelihood,
  negativeLogLikelihood,
} from "@/lib/nextTokenLoss";
import {
  C12_CONFIG,
  finiteDifferenceGradient,
  scalarBackward,
  scalarForward,
  sgdUpdate,
} from "@/lib/scalarTraining";
import {
  explainLmHeadLogit,
  runTinyCausalLm,
  tinyModelPack,
  topTokens,
} from "@/lib/tinyCausalLm";
import {
  XOR_POINTS,
  accuracy,
  binaryPrediction,
  singleLineScore,
  xorMlpForward,
} from "@/lib/xorMlp";

export function MlpBoundaryPlayground() {
  const [mode, setMode] = useState<"single" | "mlp">("single");
  const [selectedIndex, setSelectedIndex] = useState(3);
  const selected = XOR_POINTS[selectedIndex]!;
  const singleScore = singleLineScore(selected);
  const mlp = xorMlpForward(selected);
  const correct = mode === "single"
    ? accuracy(XOR_POINTS, (point) => binaryPrediction(singleLineScore(point)))
    : accuracy(XOR_POINTS, (point) => xorMlpForward(point).prediction);
  const currentPrediction = mode === "single" ? binaryPrediction(singleScore) : mlp.prediction;

  return (
    <PlaygroundPanel
      purpose="这是一台真实执行的小网络：四个输入点先经过两颗会开关的隐藏单元，再由一颗输出单元作决定。参数为教学而手工固定，页面只做 forward，不在训练。它暂时不是 NLP 数据，因为要把“多个小判断怎样合作”看清楚。"
      steps={["先看一条直线只能分对 3/4。", "点选一个角，查看它的完整乘加。", "切到两颗隐藏单元，观察两条边界怎样组合成中间的绿区。"]}
    >
      <div className="rounded-2xl border-2 border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
        <strong className="text-sm">C09 留下的不是“参数还没调对”，而是一个形状问题。</strong>
        <p className="mt-1">现在绿点在左上、右下；红点在左下、右上。无论直线怎么摆，它都不能把两颗绿点放到一侧、两颗红点放到另一侧。这里的四点题叫 <strong>XOR</strong>：两个开关<strong>恰好有一个为 1</strong>时，答案为绿。</p>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <ModeButton active={mode === "single"} onClick={() => setMode("single")}>
          1 · 看一条线失败
        </ModeButton>
        <ModeButton active={mode === "mlp"} onClick={() => setMode("mlp")}>
          2 · 看两层合作
        </ModeButton>
      </div>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.05fr)_minmax(16rem,0.95fr)]">
        <section className="rounded-2xl border border-line bg-white p-3">
          <div className="flex items-start justify-between gap-2">
            <div><p className="text-xs font-semibold">{mode === "single" ? "一颗单元只画一条边界" : "两颗隐藏单元画出两条边界"}</p><p className="mt-1 text-[10px] text-ink-muted">点击四个角查看此输入在右侧的完整计算。</p></div>
            <span className="rounded-full bg-violet-50 px-2 py-1 font-mono text-[9px] text-violet-800">分对 {correct}/4</span>
          </div>
          <XorMap mode={mode} selectedIndex={selectedIndex} onSelect={setSelectedIndex} />
          <p className="mt-2 text-[10px] leading-relaxed text-ink-muted">{mode === "single" ? "紫线的一侧会判为绿。它能正确处理三个角，却把右上红点判成绿。不是还差一点微调：两种颜色的对角线在正方形中心相交，无法分别落在直线的两侧。" : "浅绿色中间带就是输出判为绿的区域：先跨过第一条线，但还没跨过第二条线。这样左上、右下可以同时为绿，两个红角留在带外。"}</p>
        </section>

        <section className="rounded-2xl border border-blue-200 bg-blue-50 p-3 text-xs leading-relaxed text-blue-950">
          <p className="font-semibold">你选中的输入：[{selected.x1}, {selected.x2}]</p>
          <p className="mt-1">训练目标：{selected.target ? "绿 / 1" : "红 / 0"}；当前输出：{currentPrediction ? "绿 / 1" : "红 / 0"} {currentPrediction === selected.target ? "✓" : "✗"}</p>
          {mode === "single" ? (
            <div className="mt-3 rounded-xl bg-white/80 p-3 font-mono text-[11px] leading-relaxed">
              <p className="font-sans text-xs font-semibold">单个线性单元</p>
              <p className="mt-2">s = x₁ + x₂ − 0.5</p>
              <p>= {selected.x1} + {selected.x2} − 0.5 = <strong>{fmt(singleScore, 2)}</strong></p>
              <p className="mt-2 font-sans">s ≥ 0 就输出绿。这里只有一条分界线，所以无法处理 XOR 的交叉形状。</p>
            </div>
          ) : (
            <div className="mt-3 space-y-2">
              <div className="rounded-xl bg-white/80 p-3 font-mono text-[11px] leading-relaxed"><p className="font-sans text-xs font-semibold">隐藏单元 1：总和超过 0.5 才打开</p><p className="mt-1">u₁ = {selected.x1}+{selected.x2}−0.5 = {fmt(mlp.firstPreActivation, 2)}</p><p>h₁ = ReLU(u₁) = <strong>{fmt(mlp.h1, 2)}</strong></p></div>
              <div className="rounded-xl bg-white/80 p-3 font-mono text-[11px] leading-relaxed"><p className="font-sans text-xs font-semibold">隐藏单元 2：总和超过 1.5 才打开</p><p className="mt-1">u₂ = {selected.x1}+{selected.x2}−1.5 = {fmt(mlp.secondPreActivation, 2)}</p><p>h₂ = ReLU(u₂) = <strong>{fmt(mlp.h2, 2)}</strong></p></div>
              <div className="rounded-xl border border-violet-300 bg-violet-100 p-3 font-mono text-[11px] leading-relaxed"><p className="font-sans text-xs font-semibold text-violet-950">输出单元：只要 h₁ 开、h₂ 没开，就判绿</p><p className="mt-1">s = h₁ − 3h₂ − 0.25</p><p>= {fmt(mlp.h1, 2)} − 3×{fmt(mlp.h2, 2)} − 0.25 = <strong>{fmt(mlp.score, 2)}</strong></p></div>
            </div>
          )}
        </section>
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        <ExplainCard title="输入层" body="把两个开关 x₁、x₂ 交给下一层；它本身不做选择。" />
        <ExplainCard title="隐藏层" body="两颗单元各做一次乘加和 ReLU，产生 h₁、h₂；这些中间数不直接给用户。" />
        <ExplainCard title="输出层" body="再读取 h₁、h₂ 算一个分数，决定红还是绿。" />
      </div>
      <p className="rounded-xl bg-stone-100 px-3 py-3 text-xs leading-relaxed text-ink-muted"><strong className="text-ink">还没有训练发生。</strong> 这组参数是手工挑出、用来公开每一步计算的。C11 才定义“哪一组参数更好”的 Loss；C12 才让模型根据 Loss 自动更新这些参数。</p>
    </PlaygroundPanel>
  );
}

function XorMap({ mode, selectedIndex, onSelect }: { mode: "single" | "mlp"; selectedIndex: number; onSelect: (index: number) => void }) {
  const size = 260;
  const pad = 28;
  const plot = 204;
  const coordinate = (x1: number, x2: number) => ({ x: pad + x1 * plot, y: pad + (1 - x2) * plot });
  const lower = [coordinate(0, 0.5), coordinate(0.5, 0)];
  const upper = [coordinate(0.5, 1), coordinate(1, 0.5)];
  const band = [coordinate(0, 0.5), coordinate(0.5, 0), coordinate(1, 0.5), coordinate(0.5, 1)];
  const redDiagonal = [coordinate(0, 0), coordinate(1, 1)];
  const greenDiagonal = [coordinate(0, 1), coordinate(1, 0)];
  return <svg viewBox={`0 0 ${size} ${size}`} className="mt-3 aspect-square w-full rounded-xl border border-line bg-stone-50" role="img" aria-label="XOR 四个输入点，以及单个线性单元或小 MLP 的决策边界">
    {[0, 0.5, 1].map((value) => <g key={value}><line x1={pad + value * plot} x2={pad + value * plot} y1={pad} y2={pad + plot} stroke="#e7e5e4" /><line x1={pad} x2={pad + plot} y1={pad + value * plot} y2={pad + value * plot} stroke="#e7e5e4" /></g>)}
    {mode === "single" && <><line x1={redDiagonal[0]!.x} y1={redDiagonal[0]!.y} x2={redDiagonal[1]!.x} y2={redDiagonal[1]!.y} stroke="#fb7185" strokeWidth="5" strokeDasharray="6 5" opacity="0.45" /><line x1={greenDiagonal[0]!.x} y1={greenDiagonal[0]!.y} x2={greenDiagonal[1]!.x} y2={greenDiagonal[1]!.y} stroke="#10b981" strokeWidth="5" strokeDasharray="6 5" opacity="0.45" /></>}
    {mode === "mlp" && <polygon points={band.map((point) => `${point.x},${point.y}`).join(" ")} fill="#d1fae5" opacity="0.75" />}
    {mode === "single" && <line x1={lower[0]!.x} y1={lower[0]!.y} x2={lower[1]!.x} y2={lower[1]!.y} stroke="#7c3aed" strokeWidth="3" />}
    {mode === "mlp" && <><line x1={lower[0]!.x} y1={lower[0]!.y} x2={lower[1]!.x} y2={lower[1]!.y} stroke="#7c3aed" strokeWidth="3" /><line x1={upper[0]!.x} y1={upper[0]!.y} x2={upper[1]!.x} y2={upper[1]!.y} stroke="#7c3aed" strokeWidth="3" /></>}
    {XOR_POINTS.map((point, index) => {
      const position = coordinate(point.x1, point.x2);
      const score = mode === "single" ? singleLineScore(point) : xorMlpForward(point).score;
      const correct = binaryPrediction(score) === point.target;
      const selected = index === selectedIndex;
      return <g key={`${point.x1}${point.x2}`} role="button" tabIndex={0} className="cursor-pointer" aria-label={`输入 [${point.x1}, ${point.x2}]，目标${point.target ? "绿" : "红"}，当前${correct ? "分对" : "分错"}`} onClick={() => onSelect(index)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") onSelect(index); }}>
        <circle cx={position.x} cy={position.y} r={selected ? 16 : 13} fill={selected ? "#dbeafe" : "transparent"} />
        <circle cx={position.x} cy={position.y} r="8" fill={point.target ? "#34d399" : "#fb7185"} stroke={selected ? "#2563eb" : correct ? "#1c1917" : "#f59e0b"} strokeWidth={selected || !correct ? "3" : "1.5"} />
        <text x={position.x} y={position.y + 3} textAnchor="middle" fontSize="8" fontWeight="700" fill="#1c1917">{point.x1}{point.x2}</text>
      </g>;
    })}
    <text x={pad - 10} y={pad - 8} fontSize="10" fill="#64748b">x₂</text><text x={pad + plot + 8} y={pad + plot + 8} fontSize="10" fill="#64748b">x₁</text>
  </svg>;
}

function ExplainCard({ title, body }: { title: string; body: string }) {
  return <section className="rounded-xl border border-line bg-white p-3 text-xs leading-relaxed"><p className="font-semibold text-violet-900">{title}</p><p className="mt-1 text-ink-muted">{body}</p></section>;
}

export function LossGradientPlayground() {
  const [probability, setProbability] = useState(0.1);
  const [source, setSource] = useState<"hypothetical" | "real">("hypothetical");
  const loss = negativeLogLikelihood(probability);
  const realExample = useMemo(() => {
    const result = runTinyCausalLm("祝你生日快");
    const targetId = tinyModelPack.tokenizer.tokens.indexOf("乐");
    return {
      probability: result.probabilities.at(-1)![targetId]!,
      loss: negativeLogLikelihood(result.probabilities.at(-1)![targetId]!),
    };
  }, []);
  const sentencePositions = useMemo(() => [
    ["祝", "你"],
    ["祝你", "生"],
    ["祝你生", "日"],
    ["祝你生日", "快"],
    ["祝你生日快", "乐"],
  ].map(([prefix, target]) => {
    const result = runTinyCausalLm(prefix!);
    const targetId = tinyModelPack.tokenizer.tokens.indexOf(target!);
    const targetProbability = result.probabilities.at(-1)![targetId]!;
    return { prefix: prefix!, target: target!, probability: targetProbability, loss: negativeLogLikelihood(targetProbability) };
  }), []);
  const averageSentenceLoss = meanNegativeLogLikelihood(sentencePositions.map((position) => position.probability));
  const samples = Array.from({ length: 80 }, (_, index) => {
    const p = 0.01 + (index / 79) * 0.9899;
    return { p, loss: negativeLogLikelihood(p) };
  });
  const maxLoss = negativeLogLikelihood(0.01);
  const pointX = 38 + probability * 288;
  const pointY = 138 - (loss / maxLoss) * 108;

  const chooseProbability = (next: number, nextSource: "hypothetical" | "real" = "hypothetical") => {
    setProbability(next);
    setSource(nextSource);
  };

  return (
    <PlaygroundPanel
      purpose="先把“猜得好不好”变成一把连续刻度尺，再读取课程真实 tiny Transformer 对“祝你生日快 → 乐”的 softmax 概率并现场计算 Loss。滑条是反事实观察，不会修改模型；本页没有训练。"
      steps={["先比较 51% 与 99%：两次都可能选中目标，但把握程度不同。", "用三个预设或滑条观察目标概率升高时 Loss 怎样下降。", "点击读取真实小模型，再展开查看一句话的五个训练位置。"]}
    >
      <div className="rounded-2xl border-2 border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
        <strong className="text-sm">C10 的“4/4”还不够细。</strong>
        <p className="mt-1">在只有红、绿两类时，给正确答案 51% 和 99% 都可能被记作“分对”。但训练需要知道哪一次更好，才能比较参数有没有进步。</p>
        <div className="mt-3 grid grid-cols-2 gap-2"><CompareLoss probability={0.51} /><CompareLoss probability={0.99} /></div>
      </div>

      <section className="rounded-2xl border border-line bg-white p-3">
        <p className="text-xs font-semibold">现在只检查一个训练位置</p>
        <div className="mt-2 grid gap-2 sm:grid-cols-[1fr_auto_1fr] sm:items-center">
          <LossValue label="模型看到的前文 x" value="祝你生日快" />
          <span className="text-center text-lg text-violet-500">→</span>
          <LossValue label="原文下一位置 y" value="乐" />
        </div>
        <p className="mt-2 text-[10px] leading-relaxed text-ink-muted">“乐”是这条训练文本在此处实际出现的 Token，不是所有合理续写中的唯一正确答案。Loss 只问：当前模型给这次实际出现项分了多少概率？</p>
      </section>

      <div className="grid grid-cols-4 gap-2">
        {([0.1, 0.5, 0.9] as const).map((value) => <button key={value} type="button" onClick={() => chooseProbability(value)} className={`rounded-xl border px-2 py-2 text-[10px] font-semibold ${source === "hypothetical" && Math.abs(probability - value) < 1e-8 ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white text-ink"}`}>{Math.round(value * 100)}% 假设</button>)}
        <button type="button" onClick={() => chooseProbability(realExample.probability, "real")} className={`rounded-xl border px-2 py-2 text-[10px] font-semibold ${source === "real" ? "border-emerald-700 bg-emerald-700 text-white" : "border-emerald-300 bg-emerald-50 text-emerald-950"}`}>读取真实小模型</button>
      </div>

      <label className="block rounded-2xl border border-line bg-white p-3 text-xs font-medium text-ink">
        {source === "real" ? "真实小模型分给“乐”的概率" : "假如模型分给“乐”的概率"} p = {fmt(probability * 100, probability > 0.999 ? 4 : 1)}%
        <input className="mt-3 w-full accent-violet-600" type="range" min={0.01} max={0.9999} step={0.0001} value={probability} onChange={(event) => chooseProbability(Number(event.target.value))} />
        <span className="mt-1 flex justify-between text-[9px] font-normal text-ink-muted"><span>1% · 很不相信</span><span>99.99% · 很相信</span></span>
      </label>

      <div className="grid grid-cols-2 gap-3">
        <Metric label="实际出现 Token 的概率 p" value={fmt(probability, probability > 0.999 ? 6 : 3)} />
        <Metric label="Loss = −ln(p)" value={formatLoss(loss)} />
      </div>

      <svg viewBox="0 0 360 175" className="w-full rounded-xl border border-line bg-white" aria-label="目标 Token 概率越高，负对数损失越低">
        <line x1="38" y1="20" x2="38" y2="140" stroke="#d6d3d1" /><line x1="38" y1="140" x2="330" y2="140" stroke="#d6d3d1" />
        <polyline
          fill="none" stroke="#7c3aed" strokeWidth="3"
          points={samples.map((sample) => `${38 + sample.p * 288},${138 - (sample.loss / maxLoss) * 108}`).join(" ")}
        />
        <circle cx={pointX} cy={pointY} r="6" fill="#ea580c" stroke="white" strokeWidth="2" />
        <text x="5" y="29" fontSize="9" fill="#64748b">Loss 大</text><text x="4" y="140" fontSize="9" fill="#64748b">接近 0</text>
        <text x="34" y="158" fontSize="9" fill="#64748b">p≈0</text><text x="306" y="158" fontSize="9" fill="#64748b">p=1</text>
        <text x="135" y="171" fontSize="10" fill="#57534e">实际 Token 概率 p</text>
      </svg>

      <p className={`rounded-xl px-3 py-3 text-xs leading-relaxed ${source === "real" ? "bg-emerald-50 text-emerald-950" : "bg-blue-50 text-blue-950"}`}>{source === "real" ? <>当前数值来自<strong>冻结的课程 tiny Transformer 真实 forward</strong>：p={fmt(realExample.probability * 100, 4)}%，Loss={formatLoss(realExample.loss)}。它在 30 行小训练语料里反复见过生日句式，所以这里几乎背熟了；这不代表它拥有线上 GPT 的泛化能力。</> : <>当前概率是你设定的<strong>“假如模型给了这么多”</strong>。页面据此真实计算 −ln(p)，但没有伪造一组 logits，也没有改动课程模型参数。</>}</p>

      <details className="rounded-2xl border border-line bg-white p-3">
        <summary className="cursor-pointer text-xs font-semibold text-violet-900">展开：一句“祝你生日快乐”会产生哪 5 个 Loss？</summary>
        <div className="mt-3 space-y-2">{sentencePositions.map((position) => <div key={position.prefix} className="grid grid-cols-[1fr_auto] gap-3 rounded-xl bg-stone-50 p-2 text-[10px]"><div><p><span className="font-mono">{position.prefix}</span> → <strong>{position.target}</strong></p><p className="mt-0.5 text-ink-muted">真实 p={fmt(position.probability * 100, 3)}%</p></div><div className="text-right"><p className="text-ink-muted">该位置 Loss</p><p className="font-mono font-semibold text-violet-800">{formatLoss(position.loss)}</p></div></div>)}</div>
        <p className="mt-3 rounded-xl bg-violet-50 p-3 text-xs leading-relaxed text-violet-950">训练程序会对有效位置求平均：这 5 个真实位置的平均 Loss = <strong className="font-mono">{fmt(averageSentenceLoss, 6)}</strong>。这里仍是冻结模型的计算回放，没有参数更新。</p>
      </details>
    </PlaygroundPanel>
  );
}

function CompareLoss({ probability }: { probability: number }) {
  return <div className="rounded-xl bg-white/80 p-2"><p className="text-[10px]">给实际目标 <strong>{Math.round(probability * 100)}%</strong></p><p className="mt-1 font-mono text-sm font-semibold text-violet-800">Loss {fmt(negativeLogLikelihood(probability), 3)}</p><p className="mt-0.5 text-[9px] text-ink-muted">在二分类里都已越过 50%</p></div>;
}

function LossValue({ label, value }: { label: string; value: string }) {
  return <div className="rounded-xl bg-stone-50 p-3"><p className="text-[9px] text-ink-muted">{label}</p><p className="mt-1 font-mono text-sm font-semibold text-ink">{value}</p></div>;
}

function formatLoss(value: number) {
  return value < 0.001 ? value.toFixed(6) : fmt(value, 3);
}

export function TrainStepPlayground() {
  const [depth, setDepth] = useState<"main" | "math">("main");
  const [weight, setWeight] = useState(0.2);
  const [revealed, setRevealed] = useState<0 | 1 | 2 | 3>(0);
  const [steps, setSteps] = useState(0);
  const [lastUpdate, setLastUpdate] = useState<null | { from: number; to: number; lossBefore: number; lossAfter: number }>(null);
  const [history, setHistory] = useState(() => [{ step: 0, ...scalarForward(0.2) }]);
  const current = scalarBackward(weight);
  const probe = finiteDifferenceGradient(weight, 0.05);
  const nextWeight = sgdUpdate(weight, current.gradient, C12_CONFIG.learningRate);
  const afterUpdate = scalarForward(nextWeight);
  const actionLabels = [
    "执行 1 · Forward",
    "计算 2 · Loss",
    "执行 3 · Backward",
    "执行 4 · Optimizer 写入新参数",
  ] as const;

  const advance = () => {
    if (revealed < 3) {
      setRevealed((revealed + 1) as 1 | 2 | 3);
      return;
    }
    const nextStep = steps + 1;
    setLastUpdate({ from: weight, to: nextWeight, lossBefore: current.loss, lossAfter: afterUpdate.loss });
    setWeight(nextWeight);
    setSteps(nextStep);
    setHistory((rows) => [...rows, { step: nextStep, ...afterUpdate }]);
    setRevealed(0);
  };

  const reset = () => {
    setWeight(0.2);
    setRevealed(0);
    setSteps(0);
    setLastUpdate(null);
    setHistory([{ step: 0, ...scalarForward(0.2) }]);
  };

  return (
    <PlaygroundPanel
      purpose="这是真实执行的一参数二分类器，不是预录动画。默认主线只负责跑通一次训练；数学下潜再展开有限差分、导数与链式法则。无论在哪一层，只有 Optimizer 写入时参数才会改变。"
      steps={["默认先跑通 Forward → Loss → Backward → Update，不要求先会微积分。", "确认第四步前 w 始终不变，再比较更新后的 Loss。", "主线看懂后，再切到数学下潜追问梯度 −0.8026 从哪里来。"]}
    >
      <div className="rounded-2xl border-2 border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
        <strong className="text-sm">C11 给了记分牌；现在缺的是方向。</strong>
        <p className="mt-1">当前只有一颗旋钮 w。训练样本固定为 x=2、目标 y=1。先看懂四个部门怎样交接，再决定要不要追查 Backward 内部的数学。</p>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <ModeButton active={depth === "main"} onClick={() => setDepth("main")}>先跑通一次训练</ModeButton>
        <ModeButton active={depth === "math"} onClick={() => setDepth("math")}>可选 · 梯度怎样算</ModeButton>
      </div>

      {depth === "main" ? <>
        <div className="grid grid-cols-3 gap-2"><Metric label="当前参数 w" value={fmt(weight, 4)} /><Metric label="当前 Loss" value={fmt(current.loss, 4)} /><Metric label="已写入更新" value={`${steps} 次`} /></div>
        {lastUpdate && <p className="rounded-xl border border-emerald-300 bg-emerald-50 px-3 py-3 text-xs leading-relaxed text-emerald-950"><strong>刚刚真的写入了参数：</strong>w 从 {fmt(lastUpdate.from, 4)} 变为 {fmt(lastUpdate.to, 4)}；用新参数重新 forward，Loss 从 {fmt(lastUpdate.lossBefore, 4)} 降到 {fmt(lastUpdate.lossAfter, 4)}。</p>}
        <section className="rounded-2xl border border-line bg-white p-3"><p className="text-xs font-semibold">先凭肉眼找方向：向左右各试一点</p><p className="mt-1 text-[10px] leading-relaxed text-ink-muted">这里只是在旁边试算，没有写入 w。右边 Loss 更低，因此当前位置更值得把 w 调大。</p><div className="mt-3 grid grid-cols-3 gap-2 text-center"><ProbeCard label="向左试" weight={probe.left.weight} loss={probe.left.loss} active={probe.left.loss < current.loss} /><ProbeCard label="当前位置" weight={weight} loss={current.loss} /><ProbeCard label="向右试" weight={probe.right.weight} loss={probe.right.loss} active={probe.right.loss < current.loss} /></div></section>
        <section className="space-y-2">
          <TrainingStageCard n="1 · Forward" open={revealed >= 1} summary="让当前参数先做一道题" body={<><p>输入 x=2，当前 w={fmt(weight, 4)}</p><p>模型输出目标为 1 的概率：<strong>{fmt(current.probability * 100, 2)}%</strong></p><p className="font-sans text-[10px] text-ink-muted">只读取参数，没有改参数。</p></>} />
          <TrainingStageCard n="2 · Loss" open={revealed >= 2} summary="用 C11 的尺子评价这次输出" body={<><p>实际目标 y=1</p><p>Loss = <strong>{fmt(current.loss, 4)}</strong></p><p className="font-sans text-[10px] text-ink-muted">Loss 是成绩，仍然没有改参数。</p></>} />
          <TrainingStageCard n="3 · Backward" open={revealed >= 3} summary="生成这颗旋钮的调节报告" body={<><p>w 的 gradient = <strong>{fmt(current.gradient, 4)}</strong></p><p className="font-sans text-[10px] text-ink-muted">负号表示：在当前附近，把 w 调大能让 Loss 下降；绝对值表示影响有多明显。怎样算出它，可在上方切到“梯度怎样算”。</p></>} />
          <TrainingStageCard n="4 · Update" open={revealed >= 3} openLabel="等待写入" summary="按报告算出候选新参数" body={<><p>旧 w：{fmt(weight, 4)}</p><p>候选新 w：<strong>{fmt(nextWeight, 4)}</strong></p><p className="font-sans text-[10px] text-ink-muted">点击下面第四步，optimizer 才把候选值写入参数。</p></>} />
        </section>
        <div className="grid grid-cols-[1fr_auto] gap-2"><button type="button" onClick={advance} className={`rounded-xl px-3 py-3 text-sm font-semibold text-white ${revealed === 3 ? "bg-emerald-700" : "bg-violet-700"}`}>{actionLabels[revealed]}</button><button type="button" onClick={reset} className="rounded-xl border border-line bg-white px-3 py-3 text-xs font-semibold">全部重置</button></div>
        <section className="rounded-2xl border border-line bg-white p-3"><p className="text-xs font-semibold">每次真正写入后的记录</p><div className="mt-2 space-y-1.5">{history.slice(-6).map((row) => <div key={row.step} className="grid grid-cols-[3rem_1fr_1fr] items-center gap-2 rounded-lg bg-stone-50 px-2 py-2 text-[10px]"><strong>step {row.step}</strong><span className="font-mono">w {fmt(row.weight, 4)}</span><span className="text-right font-mono">Loss {fmt(row.loss, 4)}</span></div>)}</div></section>
        <p className="rounded-xl bg-stone-100 px-3 py-3 text-xs leading-relaxed text-ink-muted"><strong className="text-ink">这里第一次真的发生了训练。</strong> 第四步会改写浏览器状态中的参数 w；下一轮 forward 使用新 w。它不是课程 Transformer。C26 会展示 tiny Transformer 的真实 2,200-step 训练产物与日志。</p>
      </> : <>
        <div className="rounded-2xl border-2 border-violet-300 bg-violet-50 p-3 text-xs leading-relaxed text-violet-950"><strong className="text-sm">这一层不是跑通训练循环的前置条件。</strong><p className="mt-1">它只追问：Backward 为什么能不逐颗试旋钮，就得到 gradient = {fmt(current.gradient, 4)}？</p></div>
        <section className="rounded-2xl border border-line bg-white p-3"><p className="text-xs font-semibold">方法一 · 左右试算，近似量坡度</p><div className="mt-3 grid grid-cols-3 gap-2 text-center"><ProbeCard label="w−0.05" weight={probe.left.weight} loss={probe.left.loss} /><ProbeCard label="当前 w" weight={weight} loss={current.loss} /><ProbeCard label="w+0.05" weight={probe.right.weight} loss={probe.right.loss} /></div><div className="mt-3 rounded-lg bg-violet-50 px-2 py-2 font-mono text-[10px] leading-relaxed text-violet-950"><p>附近坡度 ≈ (L右 − L左) ÷ 0.10</p><p>≈ ({fmt(probe.right.loss, 4)} − {fmt(probe.left.loss, 4)}) ÷ 0.10</p><p>= <strong>{fmt(probe.gradient, 4)}</strong></p></div><p className="mt-2 text-[10px] leading-relaxed text-ink-muted">这叫有限差分：能用来核对方向，但大模型不能为每颗参数各跑左右两次。</p></section>
        <section className="rounded-2xl border border-line bg-white p-3"><p className="text-xs font-semibold">方法二 · 沿同一次 Forward 的计算链倒查</p><p className="mt-2 rounded-lg bg-stone-100 px-2 py-2 text-center font-mono text-xs">w → z → p → L</p><div className="mt-3 space-y-2 font-mono text-[11px]"><p>dL/dp = {fmt(current.dLossDProbability, 4)}</p><p>dp/dz = {fmt(current.dProbabilityDScore, 4)}</p><p>dz/dw = {fmt(current.dScoreDWeight, 4)}</p><p className="rounded-lg bg-violet-100 p-2">dL/dw = 三段相乘 = <strong>{fmt(current.gradient, 4)}</strong></p></div><p className="mt-2 text-[10px] leading-relaxed text-ink-muted">链式法则负责把沿途影响相乘；Backward 从 Loss 出发复用这些局部关系。一个参数得到一个导数，许多参数的导数组在一起就是梯度。</p></section>
        <p className="rounded-xl bg-amber-50 px-3 py-3 text-xs leading-relaxed text-amber-950">这里使用浏览器中的解析公式，不是 PyTorch autograd。左右试算与链式法则都得到接近 {fmt(current.gradient, 4)} 的结果，互相构成数值检查。看懂主线后再理解到这里，就已经接近大学微积分与神经网络训练的正式接口。</p>
      </>}
    </PlaygroundPanel>
  );
}

function ProbeCard({ label, weight, loss, active = false }: { label: string; weight: number; loss: number; active?: boolean }) {
  return <div className={`rounded-xl border p-2 ${active ? "border-emerald-400 bg-emerald-50" : "border-line bg-stone-50"}`}><p className="text-[9px] text-ink-muted">{label}</p><p className="mt-1 font-mono text-[10px]">w={fmt(weight, 3)}</p><p className={`font-mono text-xs font-semibold ${active ? "text-emerald-800" : "text-ink"}`}>L={fmt(loss, 4)}</p></div>;
}

function TrainingStageCard({ n, open, summary, body, openLabel = "已计算" }: { n: string; open: boolean; summary: string; body: ReactNode; openLabel?: string }) {
  return <div className={`rounded-xl border p-3 transition-colors ${open ? "border-violet-300 bg-violet-50" : "border-line bg-stone-50"}`}><div className="flex items-center justify-between gap-2"><div><p className={`text-xs font-semibold ${open ? "text-violet-900" : "text-ink-muted"}`}>{n}</p><p className="mt-0.5 text-[10px] text-ink-muted">{summary}</p></div><span className={`rounded-full px-2 py-1 text-[9px] font-semibold ${open ? "bg-violet-700 text-white" : "bg-stone-200 text-stone-600"}`}>{open ? openLabel : "等待执行"}</span></div>{open && <div className="mt-2 rounded-lg bg-white/80 p-2 font-mono text-[11px] leading-relaxed">{body}</div>}</div>;
}

export function LmComparePlayground() {
  const contextPairs = [
    { label: "同一个“习”，后面可以完全不同", left: "机器正在学习", leftTarget: "文", right: "我喜欢学习", rightTarget: "人" },
    { label: "同一个“快”，语境仍会留下痕迹", left: "祝你生日快", leftTarget: "乐", right: "大家一起唱生日快", rightTarget: "乐" },
  ] as const;
  const [pairIndex, setPairIndex] = useState(0);
  const pair = contextPairs[pairIndex]!;
  const bigram = useMemo(() => buildBigram(tinyModelPack.training.trainCorpus), []);
  const sharedLastToken = lastChar(pair.left);
  const bigramRows = nextProbs(bigram, sharedLastToken).slice(0, 6);
  const leftForward = runTinyCausalLm(pair.left);
  const rightForward = runTinyCausalLm(pair.right);
  const leftRows = topTokens(leftForward, undefined, 6);
  const rightRows = topTokens(rightForward, undefined, 6);
  const leftProbabilities = leftForward.probabilities[leftForward.probabilities.length - 1]!;
  const rightProbabilities = rightForward.probabilities[rightForward.probabilities.length - 1]!;
  const transformerDifference = distributionDistance(leftProbabilities, rightProbabilities);
  const leftTargetId = tinyModelPack.tokenizer.tokens.indexOf(pair.leftTarget);
  const rightTargetId = tinyModelPack.tokenizer.tokens.indexOf(pair.rightTarget);

  return (
    <PlaygroundPanel
      purpose={`让 Bigram 和课程 tiny Transformer 做同一场真实的下一 Token 测试。两者都来自同样的 ${tinyModelPack.manifest.trainingLines} 行参数更新文本；当前只做冻结推理，不训练。`}
      steps={["选一组最后 Token 相同、前文不同的输入。", "先确认 Bigram 两次读取同一行，再比较 Transformer 的两张概率表。", "区分“模型有能力读取更长前文”与“这次一定猜对”。"]}
    >
      <div className="rounded-2xl border-2 border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
        <strong className="text-sm">同一场考试，两种看题方式。</strong>
        <p className="mt-1">两台机器都要给下一 Token 分配概率。不同的不是任务，而是它们把哪部分前文带进计算。</p>
      </div>

      <div className="grid gap-2 sm:grid-cols-2">
        {contextPairs.map((item, index) => (
          <ModeButton key={item.label} active={pairIndex === index} onClick={() => setPairIndex(index)}>{item.label}</ModeButton>
        ))}
      </div>

      <div className="grid gap-4 sm:grid-cols-2">
        <ContextVisibility label="输入 A" text={pair.left} target={pair.leftTarget} />
        <ContextVisibility label="输入 B" text={pair.right} target={pair.rightTarget} />
      </div>

      <section className="rounded-2xl border border-stone-300 bg-stone-50 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2"><div><p className="text-xs font-semibold">Bigram · 只保留最后的“{sharedLastToken}”</p><p className="mt-0.5 text-[10px] text-ink-muted">两次都查询同一个地址 P(下一个 Token | “{sharedLastToken}”)</p></div><span className="rounded-full bg-stone-800 px-2 py-1 text-[9px] font-semibold text-white">分布差异 0.000%</span></div>
        <div className="mt-3 grid gap-3 sm:grid-cols-2">
          <Distribution title={`输入 A · 读“${sharedLastToken}”`} rows={bigramRows.map((row) => ({ token: row.token, probability: row.p }))} />
          <Distribution title={`输入 B · 仍读“${sharedLastToken}”`} rows={bigramRows.map((row) => ({ token: row.token, probability: row.p }))} />
        </div>
        <p className="mt-3 rounded-lg bg-white px-3 py-2 text-[10px] leading-relaxed text-ink-muted">不是两次碰巧算得一样：Bigram 的函数只接收最后一个 Token。更早的字在查询发生前已经被丢掉。</p>
      </section>

      <section className="rounded-2xl border border-violet-300 bg-violet-50 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2"><div><p className="text-xs font-semibold text-violet-950">tiny Transformer · 读取窗口中的全部可见 Token</p><p className="mt-0.5 text-[10px] text-violet-800">两次真实 forward，参数完全相同，只有输入前文不同</p></div><span className="rounded-full bg-violet-700 px-2 py-1 text-[9px] font-semibold text-white">整张分布变化 {fmt(transformerDifference * 100, 3)}%</span></div>
        <div className="mt-3 grid gap-3 sm:grid-cols-2">
          <div><Distribution title={`A · “${pair.left}”`} rows={leftRows} /><p className="mt-2 rounded-lg bg-white/80 px-2 py-2 text-[10px]">训练文本实际下一 Token“{pair.leftTarget}”：模型给 {fmt(leftProbabilities[leftTargetId]! * 100, 3)}%</p></div>
          <div><Distribution title={`B · “${pair.right}”`} rows={rightRows} /><p className="mt-2 rounded-lg bg-white/80 px-2 py-2 text-[10px]">训练文本实际下一 Token“{pair.rightTarget}”：模型给 {fmt(rightProbabilities[rightTargetId]! * 100, 3)}%</p></div>
        </div>
        <p className="mt-3 rounded-lg bg-white/80 px-3 py-2 text-[10px] leading-relaxed text-violet-950">“分布变化”使用整整 153 项概率计算：0% 表示两张表完全相同，100% 表示概率质量完全移到了互不重叠的位置。这里不是只比较第一名。</p>
      </section>

      <p className="rounded-lg bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-900"><strong>能力不等于成绩。</strong> Transformer 的结构允许更早的 Token 影响结果，不保证这台只有 30 行训练文本的小模型每次都更合理。当前页面是推理，两台模型的计数或参数都不更新。</p>
    </PlaygroundPanel>
  );
}

export function DotProductPlayground() {
  const [view, setView] = useState<"arrows" | "lm-head">("arrows");
  const [a, setA] = useState([2, 1]);
  const [b, setB] = useState([1, 2]);
  const [candidateId, setCandidateId] = useState(() => tinyModelPack.tokenizer.tokens.indexOf("乐"));
  const products = a.map((value, index) => value * b[index]!);
  const total = dot(a, b);
  const aLength = Math.sqrt(dot(a, a));
  const bLength = Math.sqrt(dot(b, b));
  const cosine = aLength && bLength ? total / (aLength * bLength) : null;
  const lmForward = useMemo(() => runTinyCausalLm("祝你生日快"), []);
  const lmPosition = lmForward.tokens.length - 1;
  const candidateIds = useMemo(() => Array.from(new Set([
    tinyModelPack.tokenizer.tokens.indexOf("乐"),
    ...topTokens(lmForward, lmPosition, 6).map((row) => row.id),
  ])).slice(0, 6), [lmForward, lmPosition]);
  const breakdown = explainLmHeadLogit(lmForward, candidateId, lmPosition);
  const candidateProbability = lmForward.probabilities[lmPosition]![candidateId]!;

  const change = (side: "a" | "b", index: number, value: number) => {
    const target = side === "a" ? [...a] : [...b];
    target[index] = value;
    side === "a" ? setA(target) : setB(target);
  };

  return (
    <PlaygroundPanel
      purpose="先用两支可拖动的数字箭头真实计算点积，再把同一个动作放回课程 tiny Transformer 的 LM Head，用全部 24 维复算一个真实 logit。"
      steps={["用三个预设观察同向、垂直、反向怎样改变分数。", "拖动四个分量，逐格核对乘积与总和。", "切到真实 LM Head，换候选 Token，观察同一个 hidden 怎样与不同权重行算分。"]}
    >
      <div className="grid grid-cols-2 gap-2">
        <ModeButton active={view === "arrows"} onClick={() => setView("arrows")}>1 · 点积到底怎么算</ModeButton>
        <ModeButton active={view === "lm-head"} onClick={() => setView("lm-head")}>2 · 放回真实 LM Head</ModeButton>
      </div>

      {view === "arrows" ? <>
        <div className="rounded-2xl border-2 border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950"><strong className="text-sm">两支箭头怎样压成一个分数？</strong><p className="mt-1">先让相同位置的数字见面：第 1 格乘第 1 格，第 2 格乘第 2 格，最后把两份乘积相加。</p></div>
        <div className="grid grid-cols-3 gap-2">
          <button type="button" onClick={() => { setA([2, 1]); setB([2, 1]); }} className="rounded-xl border border-emerald-300 bg-emerald-50 px-2 py-2 text-[10px] font-semibold text-emerald-900">同向 · 正分</button>
          <button type="button" onClick={() => { setA([2, 0]); setB([0, 2]); }} className="rounded-xl border border-blue-300 bg-blue-50 px-2 py-2 text-[10px] font-semibold text-blue-900">垂直 · 0 分</button>
          <button type="button" onClick={() => { setA([2, 0]); setB([-2, 0]); }} className="rounded-xl border border-rose-300 bg-rose-50 px-2 py-2 text-[10px] font-semibold text-rose-900">反向 · 负分</button>
        </div>

        <VectorArrowPlot a={a} b={b} />

        {(["a", "b"] as const).map((side) => (
          <div key={side} className="space-y-2">
            <p className="font-mono text-xs font-semibold">{side} = [{(side === "a" ? a : b).map((v) => fmt(v, 1)).join(", ")}]</p>
            <div className="grid grid-cols-2 gap-2">
              {(side === "a" ? a : b).map((value, index) => (
                <label key={index} className="rounded-lg border border-line p-2 text-center text-[10px] text-ink-muted">第 {index + 1} 格 · {fmt(value, 1)}<input className="mt-1 w-full accent-violet-600" type="range" min={-3} max={3} step={0.5} value={value} onChange={(event) => change(side, index, Number(event.target.value))} /></label>
              ))}
            </div>
          </div>
        ))}
        <div className="grid grid-cols-2 gap-2 text-center text-xs">
        {products.map((value, index) => (
          <div key={index} className="rounded-lg bg-paper px-2 py-2 font-mono">
            {fmt(a[index]!, 1)}×{fmt(b[index]!, 1)}<br /><strong>{fmt(value, 2)}</strong>
          </div>
        ))}
        </div>
        <p className="rounded-xl bg-violet-700 px-3 py-3 text-center font-mono text-sm font-semibold text-white">a · b = {products.map((value) => fmt(value, 2)).join(" + ")} = {fmt(total, 2)}</p>
        <div className="grid grid-cols-3 gap-2"><Metric label="|a| · 长度" value={fmt(aLength, 3)} /><Metric label="|b| · 长度" value={fmt(bLength, 3)} /><Metric label="cos θ · 只看方向" value={cosine === null ? "无定义" : fmt(cosine, 3)} /></div>
        <p className="rounded-xl bg-stone-100 px-3 py-3 text-xs leading-relaxed text-ink-muted"><strong className="text-ink">点积不只看方向。</strong> 它同时受两支箭头的方向与长度影响；把点积除以两边长度后得到 cosine，才把长度影响拿掉。模型可以利用原始点积的这两种信息。</p>
      </> : <>
        <div className="rounded-2xl border-2 border-emerald-300 bg-emerald-50 p-3 text-xs leading-relaxed text-emerald-950"><strong className="text-sm">现在不是玩具向量：下面读取真实模型权重。</strong><p className="mt-1">冻结的课程 tiny Transformer 已经为“祝你生日快”算出最后位置的 24 维 hidden。你选择一个候选 Token，页面取出 LM Head 中与它 ID 对齐的真实 24 维权重行。</p></div>
        <div className="grid gap-2 text-xs sm:grid-cols-4">
          <div className="rounded-xl border border-violet-200 bg-violet-50 p-3"><p className="text-[10px] font-semibold text-violet-700">① 同一份当前情况</p><p className="mt-1 font-mono font-semibold">hidden [24]</p><p className="mt-1 text-[10px] leading-relaxed text-ink-muted">“祝你生日快”在最后位置形成的 24 个数。</p></div>
          <div className="rounded-xl border border-amber-200 bg-amber-50 p-3"><p className="text-[10px] font-semibold text-amber-800">② 153 个候选</p><p className="mt-1 font-mono font-semibold">词表 [153]</p><p className="mt-1 text-[10px] leading-relaxed text-ink-muted">每个候选都需要得到一个可比较的分数。</p></div>
          <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3"><p className="text-[10px] font-semibold text-emerald-800">③ 153 把评分尺</p><p className="mt-1 font-mono font-semibold">weight [153,24]</p><p className="mt-1 text-[10px] leading-relaxed text-ink-muted">每行 24 个 weight，专门给同 ID 的候选打分。</p></div>
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-3"><p className="text-[10px] font-semibold text-rose-800">④ 同时打完分</p><p className="mt-1 font-mono font-semibold">logits [153]</p><p className="mt-1 text-[10px] leading-relaxed text-ink-muted">153 行分别点积同一个 hidden，得到 153 个分数位置。</p></div>
        </div>
        <p className="rounded-xl bg-stone-100 px-3 py-3 text-xs leading-relaxed text-ink-muted"><strong className="text-ink">先读懂“为什么有一行”。</strong> 同一个 hidden 如果交给完全相同的评分方法，候选之间就无法拉开分数。这台模型让每个词表位置拥有自己训练出来的 24 格评分尺；Token ID 只是把候选与评分尺的行号对上。</p>
        <div className="flex flex-wrap gap-2">{candidateIds.map((id) => <button key={id} type="button" onClick={() => setCandidateId(id)} className={`rounded-lg border px-3 py-2 text-sm font-semibold ${candidateId === id ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>候选“{tinyModelPack.tokenizer.tokens[id]}”</button>)}</div>
        <div className="grid grid-cols-3 gap-2"><Metric label="hidden Shape" value="[24]" /><Metric label={`“${breakdown.candidate}”权重行`} value="[24]" /><Metric label="输出" value="1 个 logit" /></div>
        <div className="grid grid-cols-3 gap-1.5">{breakdown.terms.slice(0, 6).map((term) => <DotTerm key={term.index} {...term} />)}</div>
        <details className="rounded-xl border border-line bg-white p-3"><summary className="cursor-pointer text-xs font-semibold text-violet-900">展开全部 24 格真实乘积</summary><div className="mt-3 grid grid-cols-3 gap-1.5 sm:grid-cols-4">{breakdown.terms.map((term) => <DotTerm key={term.index} {...term} />)}</div></details>
        <div className="rounded-xl bg-violet-700 px-3 py-3 text-white"><p className="font-mono text-xs">24 格乘积之和 {fmt(breakdown.productSum, 5)}</p><p className="mt-1 font-mono text-xs">+ 输出偏置 {fmt(breakdown.bias, 5)}</p><p className="mt-2 border-t border-violet-400 pt-2 font-mono text-sm font-semibold">= “{breakdown.candidate}”的 logit {fmt(breakdown.logit, 5)}</p><p className="mt-1 text-[10px] text-violet-100">与另外 152 个候选的 logits 一起经过 softmax 后，当前概率为 {fmt(candidateProbability * 100, 4)}%。</p></div>
        <p className="rounded-xl bg-stone-100 px-3 py-3 text-xs leading-relaxed text-ink-muted">页面为了教学只展开你选中的一行。真实 LM Head 会在一次矩阵乘法中同时让 153 行分别与同一个 hidden 做点积，得到 153 个 logits；模型不是先选中“{breakdown.candidate}”才计算它。</p>
      </>}
    </PlaygroundPanel>
  );
}

function distributionDistance(left: number[], right: number[]) {
  return 0.5 * left.reduce((sum, probability, index) => sum + Math.abs(probability - right[index]!), 0);
}

function ContextVisibility({ label, text, target }: { label: string; text: string; target: string }) {
  const tokens = [...text];
  return <section className="rounded-xl border border-line bg-white p-3"><p className="text-xs font-semibold">{label}：{text} → <span className="text-emerald-700">{target}</span></p><p className="mt-3 text-[9px] font-semibold text-ink-muted">Bigram 真正带进计算的内容</p><div className="mt-1 flex flex-wrap gap-1">{tokens.map((token, index) => <span key={index} className={`rounded px-1.5 py-1 font-mono text-xs ${index === tokens.length - 1 ? "bg-stone-800 text-white" : "bg-stone-100 text-stone-400"}`}>{token}</span>)}</div><p className="mt-3 text-[9px] font-semibold text-violet-800">Transformer 当前窗口中可见的内容</p><div className="mt-1 flex flex-wrap gap-1">{tokens.map((token, index) => <span key={index} className="rounded bg-violet-100 px-1.5 py-1 font-mono text-xs text-violet-950">{token}</span>)}</div></section>;
}

function VectorArrowPlot({ a, b }: { a: number[]; b: number[] }) {
  const center = 90;
  const scale = 24;
  const endpoint = (vector: number[]) => ({ x: center + vector[0]! * scale, y: center - vector[1]! * scale });
  const aEnd = endpoint(a);
  const bEnd = endpoint(b);
  return <svg viewBox="0 0 180 180" className="mx-auto aspect-square w-full max-w-[18rem] rounded-xl border border-line bg-white" role="img" aria-label={`二维向量 a 从原点指向 ${a.join(",")}，b 指向 ${b.join(",")}`}><defs><marker id="arrow-a" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><polygon points="0 0, 7 3.5, 0 7" fill="#7c3aed" /></marker><marker id="arrow-b" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><polygon points="0 0, 7 3.5, 0 7" fill="#10b981" /></marker></defs><line x1="12" y1={center} x2="168" y2={center} stroke="#d6d3d1" /><line x1={center} y1="12" x2={center} y2="168" stroke="#d6d3d1" /><line x1={center} y1={center} x2={aEnd.x} y2={aEnd.y} stroke="#7c3aed" strokeWidth="4" markerEnd="url(#arrow-a)" /><line x1={center} y1={center} x2={bEnd.x} y2={bEnd.y} stroke="#10b981" strokeWidth="4" markerEnd="url(#arrow-b)" /><text x={aEnd.x + 5} y={aEnd.y - 5} fontSize="12" fontWeight="700" fill="#7c3aed">a</text><text x={bEnd.x + 5} y={bEnd.y + 14} fontSize="12" fontWeight="700" fill="#047857">b</text></svg>;
}

function DotTerm({ index, hidden, weight, product }: { index: number; hidden: number; weight: number; product: number }) {
  return <div className="rounded-lg bg-white p-2 text-center font-mono text-[9px]"><p className="text-ink-muted">d{index}</p><p>{fmt(hidden, 3)} × {fmt(weight, 3)}</p><p className={`mt-1 font-semibold ${product >= 0 ? "text-emerald-700" : "text-rose-700"}`}>{fmt(product, 4)}</p></div>;
}

function ModeButton({ active, onClick, children }: { active: boolean; onClick: () => void; children: ReactNode }) {
  return <button type="button" onClick={onClick} className={`rounded-lg border px-3 py-2 text-xs font-medium ${active ? "border-violet-600 bg-violet-600 text-white" : "border-line bg-white text-ink"}`}>{children}</button>;
}

function Metric({ label, value }: { label: string; value: string }) {
  return <div className="rounded-xl border border-line bg-white px-3 py-3"><p className="text-[10px] text-ink-muted">{label}</p><p className="mt-1 font-mono text-lg font-semibold text-violet-800">{value}</p></div>;
}

function Distribution({ title, rows }: { title: string; rows: Array<{ token: string; probability: number }> }) {
  return <section><h3 className="mb-2 text-xs font-semibold text-ink">{title}</h3><div className="space-y-1.5">{rows.map((row) => <div key={row.token} className="flex items-center gap-2 text-xs"><span className="w-6 font-semibold">{row.token}</span><div className="h-2.5 flex-1 rounded-full bg-line/50"><div className="h-full rounded-full bg-violet-500" style={{ width: `${Math.max(1, row.probability * 100)}%` }} /></div><span className="w-14 text-right font-mono">{fmt(row.probability * 100, 2)}%</span></div>)}</div></section>;
}
