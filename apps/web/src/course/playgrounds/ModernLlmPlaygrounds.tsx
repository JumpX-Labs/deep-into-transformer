import { useMemo, useState } from "react";
import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import { tinyModelPack } from "@/lib/tinyCausalLm";

export function ScaleMapPlayground() {
  const [focus, setFocus] = useState<"parameters" | "tokens" | "compute">("tokens");
  const facts = {
    parameters: {
      question: "只把参数变多，够不够？",
      answer: "不够。参数提供容量，但每个参数也需要足够数据来学习；同一计算预算下，过大的模型可能训练得不充分。",
    },
    tokens: {
      question: "为什么 Chinchilla 参数更少，结果反而更好？",
      answer: "研究者把更多预算给了训练 Token，让较小模型获得了更充分的参数更新。这里观察到的是一组真实实验结果，不是一条永远成立的固定比例。",
    },
    compute: {
      question: "计算量在中间做什么？",
      answer: "一次训练的计算预算同时受模型大小、训练 Token 数和具体实现影响。固定预算意味着三者不能无限同时增大。",
    },
  } as const;

  return (
    <PlaygroundPanel
      purpose="比较 Scaling Laws 研究中的真实模型记录。页面没有训练 700 亿参数模型，也没有用公式伪造能力分数。"
      steps={["点击参数、数据或计算量。", "比较 Gopher 与 Chinchilla 的预算分配。"]}
    >
      <div className="grid grid-cols-3 gap-2">
        {(["parameters", "tokens", "compute"] as const).map((key) => (
          <button key={key} type="button" onClick={() => setFocus(key)} className={`rounded-xl border px-3 py-3 text-xs font-semibold ${focus === key ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>
            {key === "parameters" ? "参数" : key === "tokens" ? "训练 Token" : "计算预算"}
          </button>
        ))}
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        <ResearchModel title="Gopher" parameters="280B" tokens="300B" note="参数更多，训练 Token 较少" />
        <ResearchModel title="Chinchilla" parameters="70B" tokens="1.4T" note="约相同训练计算量；论文报告其表现更好" accent />
      </div>

      <div className="rounded-xl border border-violet-200 bg-violet-50 p-4">
        <p className="text-sm font-semibold text-violet-950">{facts[focus].question}</p>
        <p className="mt-2 text-xs leading-relaxed text-ink-muted">{facts[focus].answer}</p>
      </div>

      <div className="rounded-xl border border-line bg-white p-3 text-xs text-ink-muted">
        <strong className="text-ink">尺度锚点：</strong>本课 tiny Transformer 只有 {tinyModelPack.manifest.parameterCount.toLocaleString()} 个参数、30 行更新文本；Gopher 与 Chinchilla 的 B 表示 billion（十亿）。它们不是同一规模实验，不能横向拿 Loss 数字硬比。
      </div>
    </PlaygroundPanel>
  );
}

export function AssistantStagesPlayground() {
  const stages = [
    {
      title: "预训练",
      input: "海量普通文本中的前文与下一 Token",
      learning: "继续文本时哪些 Token 更可能出现",
      changes: "基础模型参数会更新",
      notYet: "没有天然学到产品要求的对话格式和偏好",
    },
    {
      title: "SFT",
      input: "指令 → 理想回答的示范",
      learning: "在指令和对话格式后，怎样生成示范风格的回答",
      changes: "模型参数会更新",
      notYet: "示范覆盖有限，也不保证每个事实都正确",
    },
    {
      title: "偏好优化",
      input: "同一提示下，人更偏好的回答与较差回答",
      learning: "哪些输出更符合预先定义的偏好",
      changes: "训练阶段会更新模型或相关模型的参数",
      notYet: "人类偏好不等于客观真理",
    },
    {
      title: "推理时上下文",
      input: "system / user 消息、示例、检索片段与工具结果",
      learning: "这一次 forward 根据当前上下文改变输出分布",
      changes: "通常不更新参数",
      notYet: "关掉对话后，这些示例不会自动写进权重",
    },
  ];
  const [selected, setSelected] = useState(0);
  const stage = stages[selected]!;

  return (
    <PlaygroundPanel purpose="沿时间线区分基础模型、SFT、偏好优化和推理时上下文。这里展示训练信号与参数状态，不伪造某个真实助手的回答。">
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {stages.map((item, index) => (
          <button key={item.title} type="button" onClick={() => setSelected(index)} className={`rounded-xl border px-3 py-3 text-xs font-semibold ${selected === index ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>
            {index + 1}. {item.title}
          </button>
        ))}
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <Info title="这一阶段看见什么" body={stage.input} />
        <Info title="它要改变什么行为" body={stage.learning} />
        <Info title="参数状态" body={stage.changes} />
        <Info title="不能据此推出" body={stage.notYet} warning />
      </div>
      <p className="rounded-lg bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-950">同一套 Transformer 架构可以先后经历多个训练阶段。说“这是 GPT”主要在说架构与语言建模家族；说“这是助手”还包含后训练数据、对话模板、运行时规则和工具系统。</p>
    </PlaygroundPanel>
  );
}

export function LoraPlayground() {
  const [inputSize, setInputSize] = useState(4096);
  const [outputSize, setOutputSize] = useState(4096);
  const [rank, setRank] = useState(8);
  const [x0, setX0] = useState(2);
  const [x1, setX1] = useState(-1);

  const counts = useMemo(() => {
    const full = inputSize * outputSize;
    const lora = rank * inputSize + outputSize * rank;
    return { full, lora, percent: (lora / full) * 100 };
  }, [inputSize, outputSize, rank]);

  // W=[[1,.5],[-.5,1]], A=[[.2,-.1]], B=[[.5],[-.25]], scale=1.
  const base = [x0 + 0.5 * x1, -0.5 * x0 + x1];
  const compressed = 0.2 * x0 - 0.1 * x1;
  const delta = [0.5 * compressed, -0.25 * compressed];
  const adapted = [base[0] + delta[0], base[1] + delta[1]];

  return (
    <PlaygroundPanel
      purpose="先用真实参数个数比较全量微调与 LoRA，再让一个 2×2 线性层现场计算低秩增量。矩阵很小，但运算与大模型 LoRA 是同一种。"
      steps={["调整大层的输入维、输出维和 rank。", "改变小矩阵示例的输入，观察 ΔW·x 怎样加到原输出。"]}
    >
      <div className="grid gap-3 sm:grid-cols-3">
        <NumberSelect label="输入维 dᵢₙ" value={inputSize} values={[1024, 4096, 8192]} onChange={setInputSize} />
        <NumberSelect label="输出维 dₒᵤₜ" value={outputSize} values={[1024, 4096, 11008]} onChange={setOutputSize} />
        <NumberSelect label="低秩 r" value={rank} values={[4, 8, 16, 64]} onChange={setRank} />
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <Metric title="全量更新 W" value={`${counts.full.toLocaleString()} 个参数`} />
        <Metric title="LoRA 更新 A 与 B" value={`${counts.lora.toLocaleString()} 个 · ${counts.percent.toFixed(2)}%`} />
      </div>

      <div className="rounded-xl border border-line bg-white p-4">
        <p className="text-xs font-semibold">小矩阵现场算 · y = Wx + BAx</p>
        <div className="mt-3 grid grid-cols-2 gap-3">
          <Range label={`x₀ = ${x0.toFixed(1)}`} value={x0} onChange={setX0} />
          <Range label={`x₁ = ${x1.toFixed(1)}`} value={x1} onChange={setX1} />
        </div>
        <div className="mt-4 space-y-1 rounded-lg bg-slate-950 p-3 font-mono text-[11px] text-slate-100">
          <p>W x = [{base.map(n).join(", ")}]</p>
          <p>A x = [{n(compressed)}]　← 先压到 rank 1</p>
          <p>B(Ax) = [{delta.map(n).join(", ")}]　← 再展开</p>
          <p className="text-emerald-300">y = [{adapted.map(n).join(", ")}]</p>
        </div>
      </div>
      <p className="text-xs leading-relaxed text-ink-muted">LoRA 不是“只改几个原权重”。原矩阵 W 冻结，训练的是两个新矩阵 A、B；推理时它们产生的增量与 Wx 相加，或预先合并回 W。</p>
    </PlaygroundPanel>
  );
}

export function RecapPlayground() {
  const stages = [
    ["Token 与词表", "文字先被切成 Token 并映射到 ID；输出仍回到同一词表。", "C01–C04"],
    ["概率表", "相邻计数能做最小语言模型，但它只记得有限前文。", "C05–C08"],
    ["参数会学习", "Loss 衡量猜测，梯度与 optimizer 更新权重。", "C09–C14"],
    ["表示与远距离关系", "Embedding、RNN 和 Attention 解决不同层次的上下文问题。", "C15–C19"],
    ["Transformer", "自注意力、因果遮罩、MLP、残差与归一化共同反复加工上下文。", "C20–C25"],
    ["训练工程", "数据、tokenizer、训练、checkpoint、导出与对拍形成可复现链路。", "C26–C33"],
    ["当代助手", "规模化预训练给基础能力；后训练与运行时上下文塑造助手行为。", "C34–C36"],
  ] as const;
  const [selected, setSelected] = useState(0);
  const stage = stages[selected]!;
  return (
    <PlaygroundPanel purpose="选择任一站，检查你能否用“输入 → 计算/学习 → 输出”讲回去。选择只控制复盘视角，不会把点击冒充学习完成度。">
      <div className="space-y-2">
        {stages.map((item, index) => (
          <button key={item[0]} type="button" onClick={() => setSelected(index)} className={`flex w-full items-center gap-3 rounded-xl border px-3 py-3 text-left ${selected === index ? "border-violet-600 bg-violet-50" : "border-line bg-white"}`}>
            <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-violet-700 text-xs font-semibold text-white">{index + 1}</span>
            <span><strong className="block text-xs">{item[0]}</strong><span className="text-[10px] text-ink-muted">{item[2]}</span></span>
          </button>
        ))}
      </div>
      <div className="rounded-xl bg-ink p-4 text-paper">
        <p className="text-[10px] text-slate-300">当前这站最短但准确的说法</p>
        <p className="mt-2 text-sm leading-relaxed">{stage[1]}</p>
      </div>
      <p className="rounded-lg bg-orange-50 px-3 py-2 text-xs leading-relaxed text-orange-950">主问题的答案不是“模型突然懂了”：下一 Token 目标始终提供训练信号；参数、数据和计算扩大可学习的规律；Transformer 让上下文交互可扩展；后训练和推理时上下文再把能力组织成可用行为。</p>
    </PlaygroundPanel>
  );
}

function ResearchModel({ title, parameters, tokens, note, accent = false }: { title: string; parameters: string; tokens: string; note: string; accent?: boolean }) {
  return <div className={`rounded-xl border p-4 ${accent ? "border-emerald-300 bg-emerald-50" : "border-line bg-white"}`}><p className="text-sm font-semibold">{title}</p><dl className="mt-3 grid grid-cols-2 gap-2 text-xs"><div><dt className="text-ink-muted">参数</dt><dd className="font-mono font-semibold">{parameters}</dd></div><div><dt className="text-ink-muted">训练 Token</dt><dd className="font-mono font-semibold">{tokens}</dd></div></dl><p className="mt-3 text-[10px] leading-relaxed text-ink-muted">{note}</p></div>;
}
function Info({ title, body, warning = false }: { title: string; body: string; warning?: boolean }) { return <div className={`rounded-xl border p-3 ${warning ? "border-rose-200 bg-rose-50" : "border-line bg-white"}`}><p className="text-[10px] font-semibold text-ink-muted">{title}</p><p className="mt-1 text-xs leading-relaxed">{body}</p></div>; }
function Metric({ title, value }: { title: string; value: string }) { return <div className="rounded-xl border border-line bg-white p-3"><p className="text-[10px] text-ink-muted">{title}</p><p className="mt-1 font-mono text-sm font-semibold text-violet-800">{value}</p></div>; }
function NumberSelect({ label, value, values, onChange }: { label: string; value: number; values: number[]; onChange: (value: number) => void }) { return <label className="text-xs font-semibold">{label}<select value={value} onChange={(event) => onChange(Number(event.target.value))} className="mt-1 block w-full rounded-lg border border-line bg-white px-2 py-2 font-mono">{values.map((item) => <option key={item} value={item}>{item.toLocaleString()}</option>)}</select></label>; }
function Range({ label, value, onChange }: { label: string; value: number; onChange: (value: number) => void }) { return <label className="text-xs font-semibold">{label}<input type="range" min={-3} max={3} step={0.5} value={value} onChange={(event) => onChange(Number(event.target.value))} className="mt-2 block w-full accent-violet-600" /></label>; }
function n(value: number) { return value.toFixed(3); }
