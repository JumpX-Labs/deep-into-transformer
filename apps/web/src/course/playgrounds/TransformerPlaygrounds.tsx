import { useState, type ReactNode } from "react";
import { AttentionMatrix } from "@/components/AttentionMatrix";
import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import { fmt } from "@/lib/format";
import {
  runTinyCausalLm,
  tinyModelPack,
  topTokens,
  type TinyForwardResult,
} from "@/lib/tinyCausalLm";

const dot = (left: number[], right: number[]) =>
  left.reduce((sum, value, index) => sum + value * right[index]!, 0);

const softmax = (values: number[]) => {
  const maximum = Math.max(...values);
  const exponents = values.map((value) => Math.exp(value - maximum));
  const total = exponents.reduce((sum, value) => sum + value, 0);
  return exponents.map((value) => value / total);
};

type ArchitectureId = "encoder-only" | "decoder-only" | "encoder-decoder";

const ARCHITECTURES: Array<{
  id: ArchitectureId;
  title: string;
  example: string;
  question: string;
  blocks: string[];
  note: string;
}> = [
  {
    id: "encoder-only",
    title: "Encoder-only",
    example: "BERT 式",
    question: "整段文本怎样彼此理解？",
    blocks: ["完整输入", "双向 Self-Attention", "FFN", "每个位置的表示"],
    note: "所有位置可以互相读取，适合表示与理解任务；它不是按因果顺序生成下一 Token 的 GPT。",
  },
  {
    id: "decoder-only",
    title: "Decoder-only",
    example: "GPT 式 · 本课程主线",
    question: "已有前文怎样继续生成？",
    blocks: ["已有前缀", "因果 Self-Attention", "FFN", "LM Head → 下一 Token"],
    note: "只允许读取自己和左侧前文。GPT 没有翻译 Encoder，也没有每层 Cross-Attention。",
  },
  {
    id: "encoder-decoder",
    title: "Encoder–Decoder",
    example: "2017 原版 Transformer",
    question: "怎样把一条序列变成另一条？",
    blocks: ["源序列 Encoder", "Cross-Attention", "目标序列 Decoder", "下一目标 Token"],
    note: "Decoder 用 Cross-Attention 读取 Encoder。C17–C18 的翻译故事属于这条架构线。",
  },
];

type MachineStage = {
  title: string;
  short: string;
  job: string;
  source: string;
  destination: string;
  matrix: number[][];
  insideBlock: boolean;
};

function machineStages(result: TinyForwardResult): MachineStage[] {
  return [
    {
      title: "Token + Position Embedding",
      short: "准备每个位置的起点",
      job: "把离散 Token ID 查成内部向量，并加入位置身份。",
      source: "Tokenizer 产生的 ID 与当前位置编号",
      destination: "第一块 Transformer",
      matrix: result.embeddings,
      insideBlock: false,
    },
    {
      title: "LayerNorm ①",
      short: "先整理数值尺度",
      job: "在每个位置内部整理 24 个特征的尺度，再交给 Attention。",
      source: "块输入 X",
      destination: "Q / K / V 投影",
      matrix: result.normalized1,
      insideBlock: true,
    },
    {
      title: "Causal Self-Attention",
      short: "位置之间交换信息",
      job: "每个位置在因果范围内决定读谁，再混合被读取位置的 Value。",
      source: "同一序列的 Q、K、V",
      destination: "第一条残差支路",
      matrix: result.attentionOutput,
      insideBlock: true,
    },
    {
      title: "残差相加 ①",
      short: "新消息加回原笔记",
      job: "把 Attention 带来的新信息加回原块输入，不让原信号只能穿过加工支路。",
      source: "X 与 Attention 输出",
      destination: "第二条加工支路",
      matrix: result.afterAttention,
      insideBlock: true,
    },
    {
      title: "LayerNorm ②",
      short: "再次整理尺度",
      job: "为每个位置接下来的 FFN 加工准备稳定输入。",
      source: "第一次残差后的表示",
      destination: "FFN",
      matrix: result.normalized2,
      insideBlock: true,
    },
    {
      title: "FFN：24 → 48 → 24",
      short: "每个位置各自加工",
      job: "同一组 MLP 独立处理每个位置；它不在位置之间传递信息。",
      source: "归一化后的每个位置向量",
      destination: "第二条残差支路",
      matrix: result.contracted,
      insideBlock: true,
    },
    {
      title: "残差相加 ② / Block 输出",
      short: "完成一轮交流与加工",
      job: "把 FFN 结果加回支路输入，得到这一块的最终输出。",
      source: "Attention 后的表示与 FFN 输出",
      destination: "下一块；课程模型只有一块",
      matrix: result.blockOutput,
      insideBlock: true,
    },
    {
      title: "Final LayerNorm",
      short: "离开主干前整理",
      job: "把顶层表示整理后送往词表输出层。",
      source: "最后一块的输出",
      destination: "LM Head",
      matrix: result.hidden,
      insideBlock: false,
    },
    {
      title: "LM Head → 153 个 logits",
      short: "回到词表候选",
      job: "为词表中的每个 Token 同时计算一个原始分数。",
      source: "每个位置的 24 维 hidden",
      destination: "Softmax 与解码程序",
      matrix: result.logits,
      insideBlock: false,
    },
  ];
}

export function TransformerBlockPlayground() {
  const result = runTinyCausalLm("祝你生日快");
  const [view, setView] = useState<"family" | "machine" | "stack">("family");
  const [architecture, setArchitecture] = useState<ArchitectureId>("decoder-only");
  const [stageIndex, setStageIndex] = useState(0);
  const [position, setPosition] = useState(result.tokens.length - 1);
  const [layers, setLayers] = useState(2);
  const stages = machineStages(result);
  const stage = stages[stageIndex]!;
  const architectureInfo = ARCHITECTURES.find((item) => item.id === architecture)!;

  return (
    <PlaygroundPanel
      purpose="先分清 Transformer 的三种装法，再让同一个真实 tiny GPT forward 穿过完整主干；公式细节由 C21–C24 分站偿还。"
      steps={[
        "先切换三种架构，确认 GPT 走的是 decoder-only 路线。",
        "进入真实整机，点击部件追踪同一个位置的向量和 Shape。",
        "最后改变层数，只观察为什么同形状 Block 可以连续堆叠。",
      ]}
    >
      <ModelBirthCertificate />

      <div className="grid grid-cols-3 gap-2">
        <ViewButton active={view === "family"} onClick={() => setView("family")}>1 · 三种装法</ViewButton>
        <ViewButton active={view === "machine"} onClick={() => setView("machine")}>2 · 真实整机</ViewButton>
        <ViewButton active={view === "stack"} onClick={() => setView("stack")}>3 · 为什么能堆</ViewButton>
      </div>

      {view === "family" ? (
        <div className="space-y-4">
          <p className="rounded-xl bg-violet-50 px-3 py-3 text-xs leading-relaxed text-violet-950">
            “Transformer”不是唯一一张固定线路图。三种架构共享 Attention、FFN、残差与归一化等积木，差别首先在于序列怎样读取、最终要完成什么任务。
          </p>
          <div className="grid gap-2 sm:grid-cols-3">
            {ARCHITECTURES.map((item) => (
              <button
                key={item.id}
                type="button"
                aria-pressed={architecture === item.id}
                onClick={() => setArchitecture(item.id)}
                className={`rounded-xl border px-3 py-3 text-left transition ${architecture === item.id ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white hover:border-violet-300"}`}
              >
                <strong className="block text-sm">{item.title}</strong>
                <span className={`mt-1 block text-[10px] ${architecture === item.id ? "text-violet-100" : "text-ink-muted"}`}>{item.example}</span>
              </button>
            ))}
          </div>
          <div className="rounded-2xl border border-violet-200 bg-white p-4">
            <p className="text-xs font-semibold text-violet-800">{architectureInfo.question}</p>
            <div className="mt-4 flex flex-col items-stretch gap-2">
              {architectureInfo.blocks.map((block, index) => (
                <div key={block} className="contents">
                  <div className={`rounded-xl border px-3 py-3 text-center text-xs font-semibold ${index === architectureInfo.blocks.length - 1 ? "border-orange-300 bg-orange-50 text-orange-950" : "border-violet-200 bg-violet-50 text-violet-950"}`}>{block}</div>
                  {index < architectureInfo.blocks.length - 1 ? <div className="text-center text-sm text-ink-muted">↓</div> : null}
                </div>
              ))}
            </div>
            <p className="mt-4 text-xs leading-relaxed text-ink-muted">{architectureInfo.note}</p>
          </div>
          <p className="rounded-xl bg-orange-50 px-3 py-3 text-xs font-semibold leading-relaxed text-orange-950">
            本课程接下来拆的是 GPT 式 decoder-only。2017 原版翻译 Transformer 的双塔不是被说错了，而是另一种装法。
          </p>
        </div>
      ) : null}

      {view === "machine" ? (
        <div className="space-y-4">
          <div>
            <p className="mb-2 text-[10px] font-semibold text-ink-muted">选择要跟踪的位置</p>
            <div className="flex flex-wrap gap-1">
              {result.tokens.map((token, index) => (
                <SmallButton key={`${token.id}-${index}`} active={position === index} onClick={() => setPosition(index)}>{token.token}</SmallButton>
              ))}
            </div>
          </div>

          <div className="grid gap-4 lg:grid-cols-[0.92fr_1.08fr]">
            <div className="space-y-1">
              {stages.map((item, index) => (
                <div key={item.title}>
                  {index === 1 ? <p className="mb-1 mt-3 rounded-t-xl bg-violet-100 px-3 py-1.5 text-[10px] font-semibold text-violet-900">一块 Transformer · 两次加工</p> : null}
                  <button
                    type="button"
                    onClick={() => setStageIndex(index)}
                    className={`w-full rounded-xl border px-3 py-2.5 text-left ${stageIndex === index ? "border-violet-700 bg-violet-700 text-white" : item.insideBlock ? "border-violet-200 bg-violet-50/70" : "border-line bg-white"}`}
                  >
                    <span className="flex items-start justify-between gap-3">
                      <span><strong className="block text-xs">{index + 1}. {item.title}</strong><span className={`mt-0.5 block text-[10px] ${stageIndex === index ? "text-violet-100" : "text-ink-muted"}`}>{item.short}</span></span>
                      <span className="whitespace-nowrap font-mono text-[10px]">[{item.matrix.length},{item.matrix[0]!.length}]</span>
                    </span>
                  </button>
                  {index < stages.length - 1 ? <div className="py-0.5 text-center text-[10px] text-ink-muted">↓</div> : null}
                  {index === 6 ? <p className="mb-3 rounded-b-xl bg-violet-100 px-3 py-1.5 text-[10px] text-violet-900">Block 对外仍是 [T,24]，所以可交给下一块</p> : null}
                </div>
              ))}
            </div>

            <div className="self-start rounded-2xl border border-violet-200 bg-white p-4 lg:sticky lg:top-20">
              <p className="text-[10px] font-semibold text-violet-700">当前站 · 跟踪“{result.tokens[position]!.token}”</p>
              <h3 className="mt-1 text-base font-semibold">{stage.title}</h3>
              <p className="mt-2 text-xs leading-relaxed text-ink-muted">{stage.job}</p>
              <div className="mt-3 grid gap-2 sm:grid-cols-2">
                <MetricBox title="从哪里来" value={stage.source} compact />
                <MetricBox title="接下来去哪" value={stage.destination} compact />
              </div>
              <TensorPreview title={`位置 ${position} · ${result.tokens[position]!.token}`} matrix={stage.matrix} position={position} />
              {stageIndex === 5 ? <p className="mt-2 text-[10px] text-ink-muted">这一站内部曾扩到 [{result.expanded.length}, {result.expanded[0]!.length}]，经过 GELU 后再压回 24。</p> : null}
              {stageIndex === stages.length - 1 ? <TopCandidates result={result} position={position} /> : null}
              <button
                type="button"
                disabled={stageIndex === stages.length - 1}
                onClick={() => setStageIndex((value) => Math.min(value + 1, stages.length - 1))}
                className="mt-4 w-full rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white disabled:cursor-not-allowed disabled:opacity-40"
              >
                {stageIndex === stages.length - 1 ? "已走到 153 个 logits" : "向前走一站 →"}
              </button>
            </div>
          </div>
        </div>
      ) : null}

      {view === "stack" ? (
        <div className="space-y-4">
          <p className="text-xs leading-relaxed text-ink-muted">课程模型真实拥有 1 个 Block。这里的 2 层和 6 层只展示结构怎样装配，不伪造不存在的中间张量。</p>
          <ControlGroup label="改变示意层数">
            {[1, 2, 6].map((value) => <SmallButton key={value} active={layers === value} onClick={() => setLayers(value)}>{value} 层</SmallButton>)}
          </ControlGroup>
          <div className="rounded-2xl border border-line bg-white p-4">
            <div className="rounded-xl bg-slate-100 px-3 py-2 text-center text-xs font-semibold">Embedding 输出 · [T,24]</div>
            <div className="py-1 text-center text-ink-muted">↓</div>
            <div className="space-y-2">
              {Array.from({ length: layers }, (_, index) => (
                <div key={index} className="rounded-xl border border-violet-200 bg-violet-50 px-3 py-3">
                  <p className="text-xs font-semibold text-violet-950">Block {index + 1} · 自己的一组参数</p>
                  <div className="mt-2 grid grid-cols-[1fr_auto_1fr] items-center gap-2 text-center text-[10px] text-violet-900">
                    <span className="rounded-lg bg-white px-2 py-2">跨位置通信<br />Self-Attention</span><span>→</span><span className="rounded-lg bg-white px-2 py-2">位置内加工<br />FFN</span>
                  </div>
                  <p className="mt-2 text-center font-mono text-[10px] text-violet-700">[T,24] → [T,24]</p>
                </div>
              ))}
            </div>
            <div className="py-1 text-center text-ink-muted">↓</div>
            <div className="rounded-xl bg-orange-50 px-3 py-2 text-center text-xs font-semibold text-orange-950">Final Norm → LM Head → [T,153]</div>
          </div>
          <p className="rounded-xl bg-orange-50 px-3 py-3 text-xs font-semibold leading-relaxed text-orange-950">配方可以重复，是因为每块对外都保持 [T,d]；能力增加来自新的可学习变换，不是把同一结果复制多份。</p>
        </div>
      ) : null}
    </PlaygroundPanel>
  );
}

export function SelfAttentionMathPlayground() {
  const result = runTinyCausalLm("祝你生日快");
  const [head, setHead] = useState(0);
  const [position, setPosition] = useState(result.tokens.length - 1);
  const [view, setView] = useState<"roles" | "matrix" | "row">("roles");
  const [role, setRole] = useState<"q" | "k" | "v">("q");
  const [selected, setSelected] = useState({ i: position, j: position });
  const headWidth = tinyModelPack.config.d_model / tinyModelPack.config.n_heads;
  const start = head * headWidth;
  const source = result.normalized1[position]!;
  const query = result.q[position]!.slice(start, start + headWidth);
  const scores = result.k.slice(0, position + 1).map((key) => dot(query, key.slice(start, start + headWidth)) / Math.sqrt(headWidth));
  const matrix = result.attentionWeights[head]!;
  const weights = matrix[position]!.slice(0, position + 1);
  const roleInfo = {
    q: {
      short: "Q",
      title: "Query · 我现在想找什么？",
      explanation: "当前位置用这张数字卡向所有 Key 发出匹配请求。",
      color: "border-blue-300 bg-blue-50 text-blue-950",
      weight: tinyModelPack.weights.qWeight,
      bias: tinyModelPack.weights.qBias,
      output: result.q[position]!,
    },
    k: {
      short: "K",
      title: "Key · 我怎样接受匹配？",
      explanation: "每个来源位置用这张数字卡和 Query 计算匹配分。",
      color: "border-emerald-300 bg-emerald-50 text-emerald-950",
      weight: tinyModelPack.weights.kWeight,
      bias: tinyModelPack.weights.kBias,
      output: result.k[position]!,
    },
    v: {
      short: "V",
      title: "Value · 被读时交出什么？",
      explanation: "读取比例确定以后，真正被乘上权重并相加的是它。",
      color: "border-orange-300 bg-orange-50 text-orange-950",
      weight: tinyModelPack.weights.vWeight,
      bias: tinyModelPack.weights.vBias,
      output: result.v[position]!,
    },
  } as const;
  const activeRole = roleInfo[role];
  const projectionDimension = start;
  const projectionTerms = source.map((value, index) => value * activeRole.weight[projectionDimension]![index]!);
  const visibleProjectionSum = projectionTerms.slice(0, 6).reduce((sum, value) => sum + value, 0);
  const hiddenProjectionSum = projectionTerms.slice(6).reduce((sum, value) => sum + value, 0);
  const projectionResult = projectionTerms.reduce((sum, value) => sum + value, 0) + activeRole.bias[projectionDimension]!;
  const contributions = weights.map((weight, index) => {
    const value = result.v[index]![start]!;
    return { weight, value, product: weight * value };
  });
  const contributionSum = contributions.reduce((sum, item) => sum + item.product, 0);
  const forwardMixedValue = result.attentionMixed[position]![start]!;

  return (
    <PlaygroundPanel
      purpose="跟着同一个真实位置完成三步：先查清 Q/K/V 从哪里来，再看完整读取矩阵，最后验算 Q·K 产生的比例怎样真正混合 Value。"
      steps={[
        "先选“快”和 Head 1，依次点击 Q、K、V，验算同一输入怎样变成三种角色。",
        "进入整张矩阵，确认纵轴是正在读取的 Query，横轴是被读取的来源位置。",
        "拆开“快”这一行，核对 score、权重与每一项 weight × V[0]。",
      ]}
    >
      <ModelBirthCertificate compact />
      <div className="grid grid-cols-3 gap-2">
        <ViewButton active={view === "roles"} onClick={() => setView("roles")}>1 · Q/K/V 从哪来</ViewButton>
        <ViewButton active={view === "matrix"} onClick={() => setView("matrix")}>2 · 整张谁读谁</ViewButton>
        <ViewButton active={view === "row"} onClick={() => setView("row")}>3 · 拆一行数字账</ViewButton>
      </div>
      <div className="flex flex-wrap gap-3">
        <ControlGroup label="选择正在跟踪的位置">{result.tokens.map((token, index) => <SmallButton key={index} active={position === index} onClick={() => { setPosition(index); setSelected({ i: index, j: Math.min(selected.j, index) }); }}>{token.token}</SmallButton>)}</ControlGroup>
        <ControlGroup label="选择注意力头">{Array.from({ length: tinyModelPack.config.n_heads }, (_, value) => <SmallButton key={value} active={head === value} onClick={() => setHead(value)}>Head {value + 1}</SmallButton>)}</ControlGroup>
      </div>

      {view === "roles" ? (
        <div className="space-y-4">
          <div className="rounded-2xl border border-violet-200 bg-white p-4">
            <p className="text-[10px] font-semibold text-violet-700">共同起点 · 位置“{result.tokens[position]!.token}”</p>
            <h3 className="mt-1 text-base font-semibold">LayerNorm 后的同一行 x<sub>{position}</sub> · [24]</h3>
            <p className="mt-2 text-xs leading-relaxed text-ink-muted">下面三张卡不是三个 Token，也不是三份人工标签。它们都读取这同一行 24 个数，只是各自使用一套训练参数。</p>
            <p className="mt-3 rounded-xl bg-orange-50 px-3 py-3 text-xs leading-relaxed text-orange-950"><strong>为什么不只用 x？</strong> 不是为了少算。Q/K 让“凭什么找到一个位置”可以单独学习，V 让“找到后搬走什么”可以单独学习；三套投影把匹配条件和返回内容解开。</p>
            <div className="mt-3"><VectorLine label="共同输入 x · 前 6 / 24 格" values={source} /></div>
            <div className="py-2 text-center text-sm text-violet-500">↓ 同时送入三套不同的 W 与 b</div>
            <div className="grid gap-2 md:grid-cols-3">
              {(Object.keys(roleInfo) as Array<keyof typeof roleInfo>).map((key) => {
                const item = roleInfo[key];
                return (
                  <button key={key} type="button" aria-pressed={role === key} onClick={() => setRole(key)} className={`rounded-xl border p-3 text-left transition ${item.color} ${role === key ? "ring-2 ring-violet-600 ring-offset-2" : "opacity-80 hover:opacity-100"}`}>
                    <span className="text-[10px] font-semibold">点击验算 Head {head + 1} 的 {item.short}[0]</span>
                    <strong className="mt-1 block text-xs">{item.title}</strong>
                    <span className="mt-2 block text-[10px] leading-relaxed">{item.explanation}</span>
                    <span className="mt-2 block font-mono text-[10px]">W<sub>{item.short}</sub> [24,24] + b<sub>{item.short}</sub> [24]</span>
                    <span className="mt-2 block break-all font-mono text-[10px]">Head {head + 1}: [{item.output.slice(start, start + 4).map((value) => fmt(value, 2)).join(", ")}, …]</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="rounded-2xl border border-violet-200 bg-violet-50/60 p-4">
            <p className="text-[10px] font-semibold text-violet-700">真实投影验算 · 当前选择 {activeRole.short}</p>
            <h3 className="mt-1 text-sm font-semibold">x 的 24 格 × W<sub>{activeRole.short}</sub> 第 {projectionDimension} 行 + b<sub>{activeRole.short}</sub>[{projectionDimension}] = Head {head + 1} 的 {activeRole.short}[0]</h3>
            <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
              {projectionTerms.slice(0, 6).map((value, index) => (
                <div key={index} className="rounded-lg bg-white px-2 py-2 text-center">
                  <p className="font-mono text-[9px] text-ink-muted">x[{index}] × W[{projectionDimension},{index}]</p>
                  <p className="mt-1 font-mono text-xs">{fmt(value, 4)}</p>
                </div>
              ))}
            </div>
            <p className="mt-3 break-words rounded-xl bg-white px-3 py-3 font-mono text-[10px] leading-relaxed">
              前 6 项 {fmt(visibleProjectionSum, 4)} + 其余 18 项 {fmt(hiddenProjectionSum, 4)} + 偏置 {fmt(activeRole.bias[projectionDimension]!, 4)} = <strong>{fmt(projectionResult, 4)}</strong>
            </p>
            <p className="mt-2 text-xs text-violet-950">真实 forward 保存的 {activeRole.short}[{projectionDimension}] = <span className="font-mono font-semibold">{fmt(activeRole.output[projectionDimension]!, 4)}</span>。两者一致，说明 Q/K/V 确实由这三套参数算出。</p>
          </div>

          <p className="rounded-xl bg-orange-50 px-3 py-3 text-xs font-semibold leading-relaxed text-orange-950">本幕要带走的不是 24 个具体小数，而是来源关系：同一个位置表示 x，经三套训练参数，得到三种不同职责。</p>
        </div>
      ) : null}

      {view === "matrix" ? (
        <div className="space-y-3">
          <p className="rounded-xl bg-violet-50 px-3 py-3 text-xs leading-relaxed text-violet-950">纵轴选择“谁正在读”（Query 行），横轴选择“它在读谁”（Key/Value 来源列）。每个格子是一个读取比例，不是相似度的最终结论。</p>
          <AttentionMatrix
            tokensRow={result.tokens.map((token) => token.token)}
            tokensCol={result.tokens.map((token) => token.token)}
            matrix={matrix}
            highlightRow={position}
            selected={selected}
            onSelect={(i, j) => { setPosition(i); setSelected({ i, j }); }}
          />
          <p className="rounded-xl bg-violet-50 px-3 py-2 text-xs text-violet-950">当前格：“{result.tokens[selected.i]!.token}”读取“{result.tokens[selected.j]!.token}” · Head {head + 1} · 权重 {fmt(matrix[selected.i]![selected.j]! * 100, 2)}%</p>
          <button type="button" onClick={() => setView("row")} className="w-full rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white">把“{result.tokens[position]!.token}”这一行拆成数字账 →</button>
        </div>
      ) : null}

      {view === "row" ? (
        <div className="space-y-3">
          <div className="rounded-xl border border-blue-200 bg-blue-50 px-3 py-3">
            <p className="text-xs font-semibold text-blue-950">① 用“{result.tokens[position]!.token}”的 Query，逐个匹配可见位置的 Key</p>
            <p className="mt-2 break-all font-mono text-[10px] text-blue-900">Q · Head {head + 1} [{headWidth}] = [{query.slice(0, 6).map((value) => fmt(value, 2)).join(", ")}, …]</p>
          </div>
          <div className="overflow-x-auto rounded-xl border border-line bg-white p-3">
            <table className="w-full min-w-[620px] text-left text-xs">
              <thead><tr className="text-ink-muted"><th className="py-1">来源位置</th><th>Q·K/√dₖ</th><th>softmax 权重</th><th>V[0]</th><th>权重 × V[0]</th><th>读取比例</th></tr></thead>
              <tbody>{scores.map((score, index) => <tr key={index} className="border-t border-line"><td className="py-2 font-mono">{result.tokens[index]!.token}</td><td className="font-mono">{fmt(score, 3)}</td><td className="font-mono">{fmt(weights[index]!, 4)}</td><td className="font-mono">{fmt(contributions[index]!.value, 4)}</td><td className="font-mono font-semibold text-orange-800">{fmt(contributions[index]!.product, 4)}</td><td><div className="h-2.5 w-24 rounded-full bg-line/50"><div className="h-full rounded-full bg-violet-500" style={{width:`${weights[index]! * 100}%`}} /></div></td></tr>)}</tbody>
            </table>
          </div>
          <div className="rounded-xl border border-orange-200 bg-orange-50 px-3 py-3">
            <p className="text-xs font-semibold text-orange-950">② 把最后一列的所有 `权重 × V[0]` 相加</p>
            <p className="mt-2 font-mono text-xs text-orange-900">逐项合计 = {fmt(contributionSum, 6)}</p>
            <p className="mt-1 font-mono text-xs text-orange-900">forward 保存的 mixed[{start}] = {fmt(forwardMixedValue, 6)}</p>
            <p className="mt-2 text-xs leading-relaxed text-orange-950">两者一致。Key 到匹配结束就完成任务；真正进入混合结果的是各来源位置的 Value。</p>
          </div>
          <VectorLine label={`Head ${head + 1} 混合后的完整 ${headWidth} 格`} values={result.attentionMixed[position]!.slice(start, start + headWidth)} />
        </div>
      ) : null}
    </PlaygroundPanel>
  );
}

export function CausalMaskPlayground() {
  const trainingSentence = "祝你生日快乐！";
  const trainingCharacters = Array.from(trainingSentence);
  const trainingResult = runTinyCausalLm(trainingCharacters.slice(0, -1).join(""));
  const trainingTokens = trainingResult.tokens;
  const trainingTargets = trainingCharacters;
  const [view, setView] = useState<"tasks" | "mask" | "infer">("tasks");
  const [maskEnabled, setMaskEnabled] = useState(true);
  const [visibleCharacters, setVisibleCharacters] = useState(5);
  const [queryIndex, setQueryIndex] = useState(5);
  const [selected, setSelected] = useState({ i: 5, j: 6 });
  const headWidth = tinyModelPack.config.d_model / tinyModelPack.config.n_heads;
  const safeQuery = Math.min(queryIndex, trainingTokens.length - 1);
  const safeSelected = {
    i: safeQuery,
    j: Math.min(selected.j, trainingTokens.length - 1),
  };

  const rawScores = trainingTokens.map((_, i) => trainingTokens.map((__, j) => {
    const q = trainingResult.q[i]!.slice(0, headWidth);
    const k = trainingResult.k[j]!.slice(0, headWidth);
    return dot(q, k) / Math.sqrt(headWidth);
  }));
  const maskedWeights = trainingResult.attentionWeights[0]!;
  const unmaskedWeights = rawScores.map((row) => softmax(row));
  const activeWeights = maskEnabled ? maskedWeights : unmaskedWeights;
  const displayMatrix = activeWeights.map((row, i) => row.map((value, j) => maskEnabled && j > i ? Number.NEGATIVE_INFINITY : value));
  const selectedIsFuture = safeSelected.j > safeQuery;
  const selectedRawScore = rawScores[safeQuery]![safeSelected.j]!;
  const selectedWeight = activeWeights[safeQuery]![safeSelected.j]!;
  const zeroInsteadScores = rawScores[safeQuery]!.map((value, j) => j > safeQuery ? 0 : value);
  const zeroInsteadWeights = softmax(zeroInsteadScores);
  const nextFutureIndex = safeQuery < trainingTokens.length - 1 ? safeQuery + 1 : null;

  const referenceText = "祝你生日快乐";
  const inferenceText = Array.from(referenceText).slice(0, visibleCharacters).join("");
  const inferenceResult = runTinyCausalLm(inferenceText);
  const inferenceMatrix = inferenceResult.attentionWeights[0]!.map((row, i) => row.map((value, j) => j > i ? Number.NEGATIVE_INFINITY : value));

  return (
    <PlaygroundPanel
      purpose="用同一个“祝你生日快乐！”完成三幕：先看一句话怎样错位成七道训练题，再追踪 −∞ 如何在 softmax 后成为 0%，最后切到未来 Token 尚不存在的真实推理前缀。"
      steps={[
        "第一幕点击“快”，确认输入是“快”、训练目标是下一格“乐”。",
        "第二幕聚焦“快→乐”，打开和关闭 Mask，对比真实 Head 1 的权重泄漏。",
        "第三幕拖动推理前缀，检查尚未生成的位置没有 Token ID、Embedding 或 K/V。",
      ]}
    >
      <ModelBirthCertificate compact />
      <div className="grid grid-cols-3 gap-2">
        <ViewButton active={view === "tasks"} onClick={() => setView("tasks")}>1 · 一句话七道题</ViewButton>
        <ViewButton active={view === "mask"} onClick={() => setView("mask")}>2 · −∞ 怎样变 0%</ViewButton>
        <ViewButton active={view === "infer"} onClick={() => setView("infer")}>3 · 未来还没出生</ViewButton>
      </div>

      {view === "tasks" ? (
        <div className="space-y-4">
          <div className="rounded-xl border border-blue-200 bg-blue-50 px-3 py-3 text-xs leading-relaxed text-blue-950">
            训练语料原句是“祝你生日快乐！”。程序把它错开一格：上排送进模型，下排只在 forward 之后作为 Loss 的监督目标。
          </div>
          <div className="overflow-x-auto rounded-2xl border border-line bg-white p-3">
            <table className="w-full min-w-[650px] text-center text-xs">
              <thead><tr className="text-ink-muted"><th className="px-2 py-2 text-left">训练位置</th>{trainingTokens.map((_, index) => <th key={index} className="px-2 py-2 font-mono">{index}</th>)}</tr></thead>
              <tbody>
                <tr className="border-t border-line"><th className="px-2 py-3 text-left">输入 X</th>{trainingTokens.map((token, index) => <td key={index}><button type="button" aria-pressed={safeQuery === index} onClick={() => { setQueryIndex(index); setSelected({ i: index, j: Math.min(index + 1, trainingTokens.length - 1) }); }} className={`rounded-lg border px-3 py-2 font-mono ${safeQuery === index ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-paper"}`}>{token.token}</button></td>)}</tr>
                <tr className="border-t border-line"><th className="px-2 py-3 text-left">目标 Y</th>{trainingTargets.map((target, index) => <td key={index}><span className={`inline-block rounded-lg px-3 py-2 font-mono font-semibold ${safeQuery === index ? "bg-orange-100 text-orange-950 ring-2 ring-orange-400" : "bg-orange-50 text-orange-900"}`}>{target}</span></td>)}</tr>
              </tbody>
            </table>
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <MetricBox title={`第 ${safeQuery} 行输入`} value={trainingTokens[safeQuery]!.token} />
            <MetricBox title="forward 后交给 Loss 的目标" value={trainingTargets[safeQuery]!} />
          </div>
          <p className="rounded-xl bg-orange-50 px-3 py-3 text-xs leading-relaxed text-orange-950">当前这道题是“读到 <strong>{trainingTokens[safeQuery]!.token}</strong>，预测 <strong>{trainingTargets[safeQuery]}</strong>”。目标用于检查答案，不等于允许这一行提前读取目标所在的未来列。</p>
          <button type="button" onClick={() => setView("mask")} className="w-full rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white">去看这一行怎样封住未来 →</button>
        </div>
      ) : null}

      {view === "mask" ? (
        <div className="space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <ControlGroup label="选择 Query 行">{trainingTokens.map((token, index) => <SmallButton key={index} active={safeQuery === index} onClick={() => { setQueryIndex(index); setSelected({ i: index, j: Math.min(index + 1, trainingTokens.length - 1) }); }}>{token.token}</SmallButton>)}</ControlGroup>
            <button type="button" onClick={() => { setQueryIndex(5); setSelected({ i: 5, j: 6 }); }} className="rounded-lg border border-orange-300 bg-orange-50 px-3 py-2 text-[10px] font-semibold text-orange-950">聚焦“快”→“乐”</button>
          </div>
          <button type="button" onClick={() => setMaskEnabled((value) => !value)} className={`w-full rounded-xl px-3 py-2 text-xs font-semibold text-white ${maskEnabled ? "bg-emerald-700" : "bg-rose-700"}`}>{maskEnabled ? "因果 Mask：已开启（正常 forward）" : "因果 Mask：已关闭（作弊反事实）"}</button>
          <AttentionMatrix
            title={`Head 1 · ${maskEnabled ? "应用 Mask 后的真实权重" : "用真实 raw scores 重新计算的无 Mask 权重"}`}
            tokensRow={trainingTokens.map((token) => token.token)}
            tokensCol={trainingTokens.map((token) => token.token)}
            matrix={displayMatrix}
            highlightRow={safeQuery}
            selected={safeSelected}
            onSelect={(i, j) => { setQueryIndex(i); setSelected({ i, j }); }}
          />
          <p className={`rounded-xl px-3 py-3 text-xs leading-relaxed ${maskEnabled ? "bg-emerald-50 text-emerald-950" : "bg-rose-50 text-rose-950"}`}>
            当前格：“{trainingTokens[safeQuery]!.token}”行读取“{trainingTokens[safeSelected.j]!.token}”列。原始分数 <span className="font-mono font-semibold">{fmt(selectedRawScore, 4)}</span>；{maskEnabled && selectedIsFuture ? "因为列号大于行号，加上 −∞，softmax 权重严格为 0。" : `当前 softmax 权重为 ${fmt(selectedWeight * 100, 3)}%。`}
          </p>
          <div className="overflow-x-auto rounded-2xl border border-line bg-white p-3">
            <table className="w-full min-w-[610px] text-left text-xs">
              <thead><tr className="text-ink-muted"><th className="py-2">来源列 j</th><th>原始 S[i,j]</th><th>Mask M[i,j]</th><th>S + M</th><th>softmax 权重</th></tr></thead>
              <tbody>{trainingTokens.map((token, j) => {
                const future = j > safeQuery;
                const blocked = maskEnabled && future;
                return <tr key={j} className={`border-t border-line ${safeSelected.j === j ? "bg-violet-50" : ""}`}><td className="py-2 font-mono">{j} · {token.token}</td><td className="font-mono">{fmt(rawScores[safeQuery]![j]!, 4)}</td><td className={`font-mono ${future ? "text-rose-700" : "text-emerald-700"}`}>{blocked ? "−∞" : "0"}</td><td className="font-mono">{blocked ? "−∞" : fmt(rawScores[safeQuery]![j]!, 4)}</td><td className="font-mono font-semibold">{blocked ? "0.0000" : fmt(activeWeights[safeQuery]![j]!, 4)}</td></tr>;
              })}</tbody>
            </table>
          </div>
          {nextFutureIndex !== null ? (
            <p className="rounded-xl border border-yellow-200 bg-yellow-50 px-3 py-3 text-xs leading-relaxed text-yellow-950"><strong>为什么不是把未来 score 写成 0？</strong> 如果把这一行所有未来分数改成普通的 0，再做 softmax，紧邻未来“{trainingTokens[nextFutureIndex]!.token}”仍会得到 <span className="font-mono font-semibold">{fmt(zeroInsteadWeights[nextFutureIndex]! * 100, 3)}%</span>。因为 `e⁰=1`；0 是正常分数，不是 0%。</p>
          ) : <p className="rounded-xl bg-paper px-3 py-3 text-xs text-ink-muted">最后一行右侧已经没有未来列。选择更早的 Query，才能观察因果 Mask 的作用。</p>}
        </div>
      ) : null}

      {view === "infer" ? (
        <div className="space-y-4">
          <div className="rounded-xl border border-violet-200 bg-violet-50 px-3 py-3 text-xs leading-relaxed text-violet-950">演示时间线固定为“祝你生日快乐”，只是为了让你推进前缀。每次长度变化，页面只把当前前缀送进冻结模型，并重新执行真实 forward。</div>
          <label className="block text-xs font-semibold">当前已有 {visibleCharacters} 个正文字符
            <input type="range" min={0} max={Array.from(referenceText).length} value={visibleCharacters} onChange={(event) => setVisibleCharacters(Number(event.target.value))} className="mt-2 w-full accent-violet-600" />
          </label>
          <div className="flex flex-wrap items-center gap-1">
            {inferenceResult.tokens.map((token, index) => <span key={index} className="rounded-lg border border-line bg-white px-2 py-1.5 font-mono text-xs">{token.token}</span>)}
            <span className="rounded-lg border-2 border-dashed border-orange-300 bg-orange-50 px-2 py-1.5 text-xs font-semibold text-orange-950">下一 Token？· 尚不存在</span>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <button type="button" disabled={visibleCharacters >= Array.from(referenceText).length} onClick={() => setVisibleCharacters((value) => Math.min(value + 1, Array.from(referenceText).length))} className="rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white disabled:opacity-40">推进一个演示字符 →</button>
            <button type="button" onClick={() => setVisibleCharacters(5)} className="rounded-xl border border-line bg-white px-3 py-2 text-xs font-semibold">回到“祝你生日快”</button>
          </div>
          <AttentionMatrix
            title={`当前真实矩阵 · [${inferenceResult.tokens.length},${inferenceResult.tokens.length}]`}
            tokensRow={inferenceResult.tokens.map((token) => token.token)}
            tokensCol={inferenceResult.tokens.map((token) => token.token)}
            matrix={inferenceMatrix}
            highlightRow={inferenceResult.tokens.length - 1}
            selected={{ i: inferenceResult.tokens.length - 1, j: inferenceResult.tokens.length - 1 }}
          />
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3"><p className="text-[10px] font-semibold text-emerald-800">训练阶段</p><p className="mt-1 text-xs leading-relaxed text-emerald-950">未来列已经在批量输入表里，用 Mask 阻断当前行。</p></div>
            <div className="rounded-xl border border-violet-200 bg-violet-50 p-3"><p className="text-[10px] font-semibold text-violet-800">当前推理阶段</p><p className="mt-1 text-xs leading-relaxed text-violet-950">矩阵只包含现有前缀；未来没有 Token ID、Embedding、K 或 V。</p></div>
          </div>
          <p className="rounded-xl bg-orange-50 px-3 py-3 text-xs font-semibold leading-relaxed text-orange-950">相同的是因果边界，不同的是未来的物理状态：训练时“存在但禁读”，推理时“尚不存在”。</p>
        </div>
      ) : null}
    </PlaygroundPanel>
  );
}

export function MultiHeadStackPlayground() {
  const result = runTinyCausalLm("祝你生日快");
  const [view, setView] = useState<"heads" | "block">("heads");
  const [position, setPosition] = useState(result.tokens.length - 1);
  const stages = [
    { title: "输入 X", value: result.embeddings },
    { title: "2 头各自混合后", value: result.attentionMixed },
    { title: "Wₒ 汇回 24 维", value: result.attentionOutput },
    { title: "残差 ①", value: result.afterAttention },
    { title: "FFN 扩到 48", value: result.expanded },
    { title: "FFN 压回 24", value: result.contracted },
    { title: "残差 ② / Block 输出", value: result.blockOutput },
  ];
  const [selected, setSelected] = useState(0);

  return (
    <PlaygroundPanel purpose="先并排读取同一位置在两个真实注意力头中的权重，再把两个头放回完整 Pre-LN Block，检查 Wₒ、两次残差与 FFN 的 Shape。">
      <ModelBirthCertificate compact />
      <div className="grid grid-cols-2 gap-2"><ViewButton active={view === "heads"} onClick={() => setView("heads")}>1 · 两个头看哪里</ViewButton><ViewButton active={view === "block"} onClick={() => setView("block")}>2 · 放回完整 Block</ViewButton></div>
      <ControlGroup label="选择 Query 位置">{result.tokens.map((token, index) => <SmallButton key={index} active={position === index} onClick={() => setPosition(index)}>{token.token}</SmallButton>)}</ControlGroup>
      {view === "heads" ? (
        <div className="grid gap-3 sm:grid-cols-2">
          {result.attentionWeights.map((matrix, head) => (
            <div key={head} className="rounded-xl border border-violet-200 bg-white p-3">
              <p className="text-xs font-semibold">Head {head + 1} · 12 维子空间</p>
              <div className="mt-3 space-y-2">{result.tokens.map((token, index) => { const weight = matrix[position]![index]!; return <div key={index} className="grid grid-cols-[2rem_1fr_3.5rem] items-center gap-2 text-[10px]"><span className="font-mono">{token.token}</span><div className="h-2.5 rounded-full bg-line/50"><div className="h-full rounded-full bg-violet-500" style={{width:`${weight * 100}%`}} /></div><span className="text-right font-mono">{fmt(weight * 100, 1)}%</span></div>; })}</div>
            </div>
          ))}
          <p className="sm:col-span-2 rounded-xl bg-orange-50 px-3 py-3 text-xs leading-relaxed text-orange-950">两个头使用不同的参数子空间，所以读取比例可以不同；但不能仅凭一张图把某个头永久命名为“语法头”或“指代头”。</p>
        </div>
      ) : (
        <div className="space-y-3">
          <div className="flex flex-wrap gap-2">{stages.map((stage, index) => <SmallButton key={stage.title} active={selected === index} onClick={() => setSelected(index)}>{stage.title}</SmallButton>)}</div>
          <TensorPreview title={stages[selected]!.title} matrix={stages[selected]!.value} position={position} />
          <div className="grid gap-2 sm:grid-cols-2"><MetricBox title="当前 Shape" value={`[${stages[selected]!.value.length}, ${stages[selected]!.value[0]!.length}]`} /><MetricBox title="块对外宽度" value={`d = ${tinyModelPack.config.d_model}`} /></div>
          <p className="text-xs text-ink-muted">Attention 完成位置间通信；FFN 对每个位置独立使用同一组参数；残差把两条加工支路的结果加回主干。课程模型是 Pre-LN，其他 Transformer 可能使用不同归一化位置。</p>
        </div>
      )}
    </PlaygroundPanel>
  );
}

export function LogitsTopKPlayground() {
  const [prefix, setPrefix] = useState("祝你生日快");
  const [temperature, setTemperature] = useState(1);
  const [topK, setTopK] = useState(8);
  const [view, setView] = useState<"distribution" | "loop">("distribution");
  const result = runTinyCausalLm(prefix);
  const logits = result.logits.at(-1)!;
  const probabilities = softmax(logits.map((value) => value / temperature));
  const rows = probabilities.map((probability, id) => ({token: tinyModelPack.tokenizer.tokens[id]!, id, logit: logits[id]!, probability})).sort((a,b) => b.probability - a.probability);
  const kept = rows.slice(0, topK);
  const keptMass = kept.reduce((sum, row) => sum + row.probability, 0);
  const next = rows[0]!;
  const canAppend = !next.token.startsWith("<");

  return (
    <PlaygroundPanel purpose="把模型产生分布与解码程序选择 Token 分开：先检查真实 153 项 logits，再亲手把一次 greedy 结果接回前缀，触发下一次真实 forward。">
      <ModelBirthCertificate compact />
      <div className="grid grid-cols-2 gap-2"><ViewButton active={view === "distribution"} onClick={() => setView("distribution")}>1 · 看完整候选</ViewButton><ViewButton active={view === "loop"} onClick={() => setView("loop")}>2 · 接回继续生成</ViewButton></div>
      <label className="block text-xs text-ink-muted">前缀<input value={prefix} onChange={(event) => setPrefix(event.target.value)} className="mt-1 w-full rounded-lg border border-line px-3 py-2 text-sm text-ink" /></label>
      {view === "distribution" ? (
        <>
          <div className="grid gap-3 sm:grid-cols-2"><label className="text-xs font-semibold">温度 T = {temperature.toFixed(1)}<input type="range" min={0.2} max={2} step={0.1} value={temperature} onChange={(event) => setTemperature(Number(event.target.value))} className="mt-2 w-full accent-violet-600" /></label><label className="text-xs font-semibold">Top-k = {topK}<input type="range" min={1} max={20} step={1} value={topK} onChange={(event) => setTopK(Number(event.target.value))} className="mt-2 w-full accent-violet-600" /></label></div>
          <div className="overflow-x-auto"><table className="w-full text-left text-xs"><thead><tr className="text-ink-muted"><th className="py-1">候选</th><th>原始 logit</th><th>温度后概率</th><th>Top-k</th></tr></thead><tbody>{rows.slice(0, 10).map((row, index) => <tr key={row.id} className="border-t border-line"><td className="py-2 font-semibold">{row.token}</td><td className="font-mono">{fmt(row.logit, 3)}</td><td className="font-mono">{fmt(row.probability * 100, 3)}%</td><td>{index < topK ? "保留" : "截掉"}</td></tr>)}</tbody></table></div>
          <p className="rounded-lg bg-paper px-3 py-2 text-xs text-ink-muted">Top-{topK} 当前保留原分布质量 {fmt(keptMass * 100, 2)}%；真正采样前会在保留集合内重新归一化。</p>
        </>
      ) : (
        <div className="space-y-4">
          <div className="flex flex-wrap gap-1">{result.tokens.map((token, index) => <span key={index} className="rounded-lg border border-line bg-white px-2 py-1 font-mono text-xs">{token.token}</span>)}<span className="rounded-lg border-2 border-orange-400 bg-orange-50 px-2 py-1 font-mono text-xs font-semibold text-orange-950">下一项？</span></div>
          <div className="rounded-2xl border border-violet-200 bg-violet-50 p-4 text-center"><p className="text-[10px] text-violet-800">greedy 读取当前最大概率</p><p className="mt-1 text-3xl font-semibold text-violet-950">{next.token}</p><p className="mt-1 font-mono text-xs text-violet-800">logit {fmt(next.logit, 3)} · {fmt(next.probability * 100, 2)}%</p></div>
          <button type="button" disabled={!canAppend} onClick={() => setPrefix((value) => value + next.token)} className="w-full rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white disabled:opacity-40">把“{next.token}”接回输入，再 forward 一次 →</button>
          <button type="button" onClick={() => setPrefix("祝你生日快")} className="w-full rounded-xl border border-line bg-white px-3 py-2 text-xs font-semibold">回到“祝你生日快”</button>
          <p className="text-xs leading-relaxed text-ink-muted">上面的按钮没有播放预写动画：它真的修改前缀，再让冻结模型重新计算新的 Token IDs、hidden、153 项 logits 与概率。</p>
        </div>
      )}
    </PlaygroundPanel>
  );
}

const TRACE_LABELS = [
  "Token IDs",
  "Embedding",
  "Q / K / V",
  "点积 + 因果 Mask",
  "Attention 权重",
  "加权混合 Value",
  "Block hidden",
  "153 个 logits",
  "选出下一 Token",
] as const;

export function ShapeTracePlayground() {
  const result = runTinyCausalLm("祝你生日快");
  const [selected, setSelected] = useState(0);
  const [position, setPosition] = useState(result.tokens.length - 1);
  const T = result.tokens.length;
  const d = tinyModelPack.config.d_model;
  const H = tinyModelPack.config.n_heads;
  const V = tinyModelPack.config.vocab_size;
  const dh = d / H;
  const top = topTokens(result, position, 5);
  const q = result.q[position]!.slice(0, dh);
  const scoreRow = result.k.map((key, index) => index <= position ? dot(q, key.slice(0, dh)) / Math.sqrt(dh) : Number.NEGATIVE_INFINITY);
  const shapeLabels = [`[1,${T}]`, `[1,${T},${d}]`, `[1,${H},${T},${dh}]`, `[1,${H},${T},${T}]`, `[1,${H},${T},${T}]`, `[1,${T},${d}]`, `[1,${T},${d}]`, `[1,${T},${V}]`, `[${V}] → 1`];

  return (
    <PlaygroundPanel purpose="用同一次真实 forward 完成 P4 总复盘：逐站指认 Shape、行列含义与当前真实数字，最后从最后位置的 [153] 分布选回一个 Token。">
      <ModelBirthCertificate compact />
      <ControlGroup label="跟踪哪个位置">{result.tokens.map((token, index) => <SmallButton key={index} active={position === index} onClick={() => setPosition(index)}>{token.token}</SmallButton>)}</ControlGroup>
      <div className="grid gap-4 lg:grid-cols-[0.85fr_1.15fr]">
        <div className="space-y-1">{TRACE_LABELS.map((label, index) => <button key={label} type="button" onClick={() => setSelected(index)} className={`grid w-full grid-cols-[1fr_auto] gap-3 rounded-xl border px-3 py-2.5 text-left ${selected === index ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}><span><strong className="block text-xs">{index + 1}. {label}</strong><span className={`mt-1 block text-[10px] ${selected === index ? "text-violet-100" : "text-ink-muted"}`}>{traceSubtitle(index)}</span></span><span className="font-mono text-[10px] font-semibold">{shapeLabels[index]}</span></button>)}</div>
        <div className="self-start rounded-2xl border border-violet-200 bg-white p-4">
          <p className="text-[10px] font-semibold text-violet-700">第 {selected + 1} / {TRACE_LABELS.length} 站</p>
          <h3 className="mt-1 text-base font-semibold">{TRACE_LABELS[selected]}</h3>
          <TraceDetail stage={selected} result={result} position={position} scores={scoreRow} top={top} />
          <button type="button" disabled={selected === TRACE_LABELS.length - 1} onClick={() => setSelected((value) => Math.min(value + 1, TRACE_LABELS.length - 1))} className="mt-4 w-full rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white disabled:opacity-40">{selected === TRACE_LABELS.length - 1 ? "整条链已经闭合" : "下一站 →"}</button>
        </div>
      </div>
    </PlaygroundPanel>
  );
}

function TraceDetail({ stage, result, position, scores, top }: { stage: number; result: TinyForwardResult; position: number; scores: number[]; top: ReturnType<typeof topTokens> }) {
  if (stage === 0) return <div className="mt-3 space-y-2"><p className="text-xs text-ink-muted">每格只是词表地址，还不是 24 维向量。</p><div className="flex flex-wrap gap-1">{result.tokens.map((token, index) => <span key={index} className="rounded-lg bg-slate-100 px-2 py-1 font-mono text-xs">{token.token} → {token.id}</span>)}</div></div>;
  if (stage === 1) return <TensorPreview title={`“${result.tokens[position]!.token}”的输入向量`} matrix={result.embeddings} position={position} />;
  if (stage === 2) return <div className="mt-3 grid gap-2"><VectorLine label="Q · Head 1" values={result.q[position]!.slice(0, tinyModelPack.config.d_model / tinyModelPack.config.n_heads)} /><VectorLine label="K · Head 1" values={result.k[position]!.slice(0, tinyModelPack.config.d_model / tinyModelPack.config.n_heads)} /><VectorLine label="V · Head 1" values={result.v[position]!.slice(0, tinyModelPack.config.d_model / tinyModelPack.config.n_heads)} /></div>;
  if (stage === 3) return <div className="mt-3 space-y-2">{scores.map((score, index) => <div key={index} className="flex items-center justify-between rounded-lg bg-paper px-2 py-1.5 text-xs"><span>{result.tokens[position]!.token} → {result.tokens[index]!.token}</span><span className="font-mono">{Number.isFinite(score) ? fmt(score, 3) : "−∞ · 未来"}</span></div>)}</div>;
  if (stage === 4) return <div className="mt-3 space-y-2">{result.tokens.map((token, index) => { const value = result.attentionWeights[0]![position]![index]!; return <div key={index} className="grid grid-cols-[2rem_1fr_3.5rem] items-center gap-2 text-xs"><span>{token.token}</span><div className="h-2.5 rounded-full bg-line/50"><div className="h-full rounded-full bg-violet-500" style={{width:`${value * 100}%`}} /></div><span className="text-right font-mono">{fmt(value * 100, 1)}%</span></div>; })}</div>;
  if (stage === 5) return <TensorPreview title="两个头拼接后的加权 Value" matrix={result.attentionMixed} position={position} />;
  if (stage === 6) return <TensorPreview title="完整 Block 与 Final Norm 后" matrix={result.hidden} position={position} />;
  if (stage === 7) return <div className="mt-3 space-y-2">{top.map((row) => <div key={row.id} className="flex items-center justify-between rounded-lg bg-paper px-3 py-2 text-xs"><strong>{row.token}</strong><span className="font-mono">logit {fmt(row.logit, 3)}</span></div>)}</div>;
  return <div className="mt-4 rounded-2xl border border-orange-300 bg-orange-50 p-5 text-center"><p className="text-[10px] text-orange-800">当前位置概率最大的候选</p><p className="mt-1 text-4xl font-semibold text-orange-950">{top[0]!.token}</p><p className="mt-2 font-mono text-xs text-orange-800">{fmt(top[0]!.probability * 100, 3)}%</p><p className="mt-3 text-xs text-orange-950">它会被解码程序接回输入，下一轮重新走完整条链。</p></div>;
}

function traceSubtitle(index: number) {
  return ["词表地址", "每位置 24 个数", "拆成 2 个头", "谁能看谁", "每行合计 100%", "按比例汇总内容", "交流与加工完成", "每个候选一个分数", "解码再接回输入"][index]!;
}

function ModelBirthCertificate({ compact = false }: { compact?: boolean }) {
  return <div className={`rounded-xl border border-emerald-200 bg-emerald-50 px-3 ${compact ? "py-2" : "py-3"}`}><p className="text-[10px] font-semibold text-emerald-800">真实课程模型 · 当前只做冻结 forward</p><p className="mt-1 text-xs leading-relaxed text-emerald-950">tiny-zh-char-13k · {tinyModelPack.manifest.parameterCount.toLocaleString()} 参数 · 1 Block · 2 Heads · d=24 · V=153 · 实际训练 {tinyModelPack.manifest.trainingSteps.toLocaleString()} 步。页面数字直接来自 Model Pack，不是旧实验室手写示意。</p></div>;
}

function TopCandidates({ result, position }: { result: TinyForwardResult; position: number }) {
  return <div className="mt-3 space-y-1"><p className="text-[10px] font-semibold text-ink-muted">这一位置的真实 top-5</p>{topTokens(result, position, 5).map((row) => <div key={row.id} className="flex items-center justify-between rounded-lg bg-paper px-2 py-1.5 text-xs"><strong>{row.token}</strong><span className="font-mono">{fmt(row.probability * 100, 2)}%</span></div>)}</div>;
}

function ViewButton({ active, onClick, children }: { active: boolean; onClick: () => void; children: ReactNode }) {
  return <button type="button" aria-pressed={active} onClick={onClick} className={`rounded-lg border px-2 py-2 text-xs font-semibold ${active ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>{children}</button>;
}

function TensorPreview({ title, matrix, position = matrix.length - 1 }: { title: string; matrix: number[][]; position?: number }) {
  const row = matrix[Math.min(position, matrix.length - 1)]!;
  return <div className="mt-3 rounded-xl border border-line bg-white p-3"><p className="text-xs font-semibold text-ink">{title}</p><p className="mt-1 text-[10px] text-ink-muted">当前行前 8 格 · Shape [{matrix.length}, {matrix[0]!.length}]</p><p className="mt-2 break-all font-mono text-xs text-violet-800">[{row.slice(0,8).map((value) => fmt(value,3)).join(", ")}{row.length > 8 ? ", …" : ""}]</p></div>;
}

function VectorLine({ label, values }: { label: string; values: number[] }) {
  return <div className="rounded-lg bg-paper px-3 py-2"><p className="text-[10px] text-ink-muted">{label}</p><p className="mt-1 break-all font-mono text-[10px]">[{values.slice(0,6).map((value) => fmt(value,2)).join(", ")}{values.length > 6 ? ", …" : ""}]</p></div>;
}

function SmallButton({ active, onClick, children }: { active: boolean; onClick: () => void; children: ReactNode }) {
  return <button type="button" aria-pressed={active} onClick={onClick} className={`rounded-lg border px-2 py-1.5 text-[10px] font-medium ${active ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>{children}</button>;
}

function ControlGroup({ label, children }: { label: string; children: ReactNode }) {
  return <div><p className="mb-1 text-[10px] font-semibold text-ink-muted">{label}</p><div className="flex flex-wrap gap-1">{children}</div></div>;
}

function MetricBox({ title, value, compact = false }: { title: string; value: string; compact?: boolean }) {
  return <div className="rounded-xl border border-line bg-white p-3"><p className="text-[10px] text-ink-muted">{title}</p><p className={`mt-1 font-semibold text-violet-800 ${compact ? "text-xs leading-relaxed" : "font-mono text-lg"}`}>{value}</p></div>;
}
