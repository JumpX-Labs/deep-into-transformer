import { useMemo, useState } from "react";
import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import { fmt } from "@/lib/format";
import {
  C09_POINTS,
  C09_START,
  C09_WORKING,
  perceptronAccuracy,
  perceptronPrediction,
  perceptronScore,
} from "@/lib/perceptron";

const W = 280;
const H = 260;

function toSvg(x1: number, x2: number) {
  return { cx: x1 * W, cy: (1 - x2) * H };
}

/** C09 · 共享参数的二维感知机。 */
export function PerceptronPlayground() {
  const [w1, setW1] = useState(C09_START.w1);
  const [w2, setW2] = useState(C09_START.w2);
  const [b, setB] = useState(C09_START.b);
  const [selectedIndex, setSelectedIndex] = useState(0);
  const parameters = { w1, w2, b };
  const selected = C09_POINTS[selectedIndex]!;
  const selectedScore = perceptronScore(selected, parameters);
  const selectedPrediction = perceptronPrediction(selectedScore);
  const accuracy = perceptronAccuracy(C09_POINTS, parameters);
  const wrong = C09_POINTS
    .map((point, index) => ({ point, index }))
    .filter(({ point }) => perceptronPrediction(perceptronScore(point, parameters)) !== point.label);
  const boundary = useMemo(() => lineInUnitSquare(w1, w2, b), [w1, w2, b]);

  const setParameters = (next: typeof parameters) => {
    setW1(next.w1);
    setW2(next.w2);
    setB(next.b);
  };

  return <PlaygroundPanel
    purpose="这是真实执行的二维感知机：8 个输入共用同一组 w₁、w₂、b，每次滑动都会重新计算全部 8 个分数。它故意不是 NLP 数据，因为本章只把“共享参数怎样现场算分”放到显微镜下；没有训练在发生。"
    steps={[
      "先从故意只有 50% 分对的起点，点击一个黄边点查看完整乘加。",
      "拖动三个共享旋钮，观察同一条紫线和全部点的结果同时变化。",
      "到 8/8 后，再区分：这是你手动调参，不是模型自己学会。",
    ]}
  >
    <div className="rounded-2xl border-2 border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
      <strong className="text-sm">先暂时离开语言，但没有离开机制。</strong>
      <p className="mt-1">语言模型里的输入会是许多 Token 表示、输出会是许多 Token 分数；那会遮住今天唯一要看清的事：<strong>同一组参数被每个输入重复使用</strong>。这里每个点只有两个输入数，计算完全相同。</p>
    </div>

    <div className="grid grid-cols-3 gap-2">
      <Metric title="共享参数" value="w₁ · w₂ · b" />
      <Metric title="当前分对" value={`${Math.round(accuracy * C09_POINTS.length)}/${C09_POINTS.length}`} />
      <Metric title="正在发生" value="手动调参" />
    </div>

    <div className="grid grid-cols-2 gap-2">
      <button type="button" onClick={() => setParameters(C09_START)} className="rounded-xl border-2 border-amber-500 bg-amber-50 px-3 py-2 text-xs font-semibold text-amber-950">回到故意错误的 50%</button>
      <button type="button" onClick={() => setParameters(C09_WORKING)} className="rounded-xl border-2 border-violet-700 bg-violet-700 px-3 py-2 text-xs font-semibold text-white">查看一组 8/8 参数</button>
    </div>

    <div className="grid gap-4 lg:grid-cols-[minmax(0,1.1fr)_minmax(15rem,0.9fr)]">
      <section className="rounded-2xl border border-line bg-white p-3">
        <div className="flex items-start justify-between gap-2"><div><p className="text-xs font-semibold">8 个输入，反复经过同一条计算规则</p><p className="mt-1 text-[10px] text-ink-muted">点击任意点：绿点目标是正类，红点目标是负类；黄边表示当前分错。</p></div><span className="rounded-full bg-violet-50 px-2 py-1 font-mono text-[9px] text-violet-800">s = w₁x₁ + w₂x₂ + b</span></div>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="二维输入点与感知机分界线；可点击点查看计算" className="mt-3 aspect-square w-full rounded-xl border border-line bg-stone-50">
          {[0.25, 0.5, 0.75].map((value) => <g key={value}><line x1={value * W} y1="0" x2={value * W} y2={H} stroke="#e7e5e4" strokeWidth="1" /><line x1="0" y1={(1 - value) * H} x2={W} y2={(1 - value) * H} stroke="#e7e5e4" strokeWidth="1" /></g>)}
          <text x="8" y="14" fontSize="10" fill="#64748b">x₂</text><text x={W - 18} y={H - 8} fontSize="10" fill="#64748b">x₁</text>
          {boundary && <line x1={toSvg(boundary[0].x1, boundary[0].x2).cx} y1={toSvg(boundary[0].x1, boundary[0].x2).cy} x2={toSvg(boundary[1].x1, boundary[1].x2).cx} y2={toSvg(boundary[1].x1, boundary[1].x2).cy} stroke="#7c3aed" strokeWidth="3" />}
          {C09_POINTS.map((point, index) => {
            const { cx, cy } = toSvg(point.x1, point.x2);
            const predicted = perceptronPrediction(perceptronScore(point, parameters));
            const correct = predicted === point.label;
            const selectedPoint = selectedIndex === index;
            return <g key={index} role="button" tabIndex={0} aria-label={`点 ${index + 1}，输入 [${point.x1}, ${point.x2}]，目标${point.label === 1 ? "绿" : "红"}，当前${correct ? "分对" : "分错"}`} onClick={() => setSelectedIndex(index)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") setSelectedIndex(index); }} className="cursor-pointer">
              <circle cx={cx} cy={cy} r={selectedPoint ? 11 : 9} fill={selectedPoint ? "#dbeafe" : "transparent"} />
              <circle cx={cx} cy={cy} r="6.5" fill={point.label === 1 ? "#34d399" : "#fb7185"} stroke={selectedPoint ? "#2563eb" : correct ? "#1c1917" : "#f59e0b"} strokeWidth={selectedPoint || !correct ? "3" : "1.5"} />
              <text x={cx + 9} y={cy - 8} fontSize="9" fill="#57534e">{index + 1}</text>
            </g>;
          })}
        </svg>
        <p className="mt-2 text-[10px] text-ink-muted">紫线是分数恰好等于 0 的边界；线上方/右侧的具体正负方向取决于当前参数。移动 b 主要平移线，改变 w₁、w₂ 会改变线的方向。</p>
      </section>

      <div className="space-y-3">
        <section className="rounded-2xl border border-blue-200 bg-blue-50 p-3 text-xs leading-relaxed text-blue-950">
          <p className="font-semibold">你选中的第 {selectedIndex + 1} 个输入</p>
          <div className="mt-2 grid grid-cols-2 gap-2"><MiniValue label="输入" value={`[${fmt(selected.x1, 2)}, ${fmt(selected.x2, 2)}]`} /><MiniValue label="目标" value={selected.label === 1 ? "绿点 / 正类" : "红点 / 负类"} /></div>
          <p className="mt-3 font-mono text-[11px]">s = {fmt(w1, 2)}×{fmt(selected.x1, 2)} + {fmt(w2, 2)}×{fmt(selected.x2, 2)} + ({fmt(b, 2)})</p>
          <p className="mt-1 font-mono text-[11px]">= {fmt(w1 * selected.x1, 3)} + {fmt(w2 * selected.x2, 3)} + {fmt(b, 3)} = <strong>{fmt(selectedScore, 3)}</strong></p>
          <p className="mt-2">分数 {selectedScore >= 0 ? "≥ 0，所以当前判成绿点 / 正类" : "< 0，所以当前判成红点 / 负类"}。{selectedPrediction === selected.label ? "这次分对。" : "这次分错。"}</p>
        </section>

        <section className="rounded-2xl border border-line bg-white p-3">
          <p className="text-xs font-semibold">三颗共享旋钮</p>
          <p className="mt-1 text-[10px] text-ink-muted">改任意一颗，8 个输入都会用新参数重新算一次；不存在“只给第 3 个点单独改答案”的格子。</p>
          <div className="mt-3 space-y-3">{([
            ["w₁", w1, setW1],
            ["w₂", w2, setW2],
            ["b", b, setB],
          ] as const).map(([name, value, setValue]) => <label key={name} className="block"><span className="flex justify-between font-mono text-xs font-semibold"><span>{name}</span><span>{fmt(value, 2)}</span></span><input type="range" min={-2} max={2} step={0.05} value={value} onChange={(event) => setValue(Number(event.target.value))} className="mt-1 w-full accent-violet-600" /></label>)}</div>
        </section>
      </div>
    </div>

    <section className={`rounded-2xl border p-3 text-xs leading-relaxed ${wrong.length ? "border-amber-300 bg-amber-50 text-amber-950" : "border-emerald-300 bg-emerald-50 text-emerald-950"}`}>
      <p className="font-semibold">{wrong.length ? `现在还有 ${wrong.length} 个点分错` : "8 个点全部分对"}</p>
      {wrong.length ? <p className="mt-1">黄边点：{wrong.map(({ index, point }) => `#${index + 1}（目标${point.label === 1 ? "绿" : "红"}）`).join("、")}。继续调参时，注意一个旋钮会连带影响所有点。</p> : <p className="mt-1">你找到了一组能处理这批数据的共享参数。它不是为每个点存一条答案，而是一条可重复使用的计算规则。</p>}
    </section>

    <p className="rounded-xl bg-stone-100 px-3 py-3 text-xs leading-relaxed text-ink-muted"><strong className="text-ink">现在还不是训练。</strong> 你在看结果、手动移动 w₁、w₂、b；页面没有读取“错误”后自动更新它们。C10 先问一条直线永远做不到时怎么办，C11–C12 才让 Loss 和梯度接手“该往哪里调”。</p>
  </PlaygroundPanel>;
}

function lineInUnitSquare(w1: number, w2: number, b: number) {
  const epsilon = 1e-8;
  const candidates: Array<{ x1: number; x2: number }> = [];
  const add = (x1: number, x2: number) => {
    if (x1 >= -epsilon && x1 <= 1 + epsilon && x2 >= -epsilon && x2 <= 1 + epsilon && !candidates.some((point) => Math.abs(point.x1 - x1) < epsilon && Math.abs(point.x2 - x2) < epsilon)) candidates.push({ x1, x2 });
  };
  if (Math.abs(w2) > epsilon) { add(0, -b / w2); add(1, -(w1 + b) / w2); }
  if (Math.abs(w1) > epsilon) { add(-b / w1, 0); add(-(w2 + b) / w1, 1); }
  return candidates.length >= 2 ? [candidates[0]!, candidates[1]!] as const : null;
}

function Metric({ title, value }: { title: string; value: string }) {
  return <div className="rounded-xl border border-line bg-white p-3"><p className="text-[9px] text-ink-muted">{title}</p><p className="mt-1 font-mono text-sm font-semibold text-violet-800">{value}</p></div>;
}

function MiniValue({ label, value }: { label: string; value: string }) {
  return <div className="rounded-lg bg-white/80 p-2"><p className="text-[9px] text-ink-muted">{label}</p><p className="mt-1 font-mono text-[10px] font-semibold">{value}</p></div>;
}
