import { useState, type ReactNode } from "react";
import { AttentionMatrix } from "@/components/AttentionMatrix";
import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import { fmt } from "@/lib/format";
import {
  encodeForTinyModel,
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
  const [view, setView] = useState<"family" | "machine" | "stack">("machine");
  const [architecture, setArchitecture] = useState<ArchitectureId>("decoder-only");
  const [stageIndex, setStageIndex] = useState(0);
  const [position, setPosition] = useState(result.tokens.length - 1);
  const [layers, setLayers] = useState(2);
  const stages = machineStages(result);
  const stage = stages[stageIndex]!;
  const architectureInfo = ARCHITECTURES.find((item) => item.id === architecture)!;

  return (
    <PlaygroundPanel
      purpose="先让同一个真实 tiny GPT forward 穿过完整主干；知道机器怎样进出以后，再按需比较三种装法与 Block 堆叠。"
      steps={[
        "默认进入真实整机，点击“向前走一站”，把同一个位置从 Embedding 送到 153 个 logits。",
        "已经看清进出口后，再切换三种架构，确认本课程拆的是 decoder-only。",
        "最后改变层数，只观察为什么同 Shape Block 可以连续堆叠。",
      ]}
    >
      <ModelBirthCertificate />

      <div className="grid grid-cols-3 gap-2">
        <ViewButton active={view === "machine"} onClick={() => setView("machine")}>1 · 先走真实整机</ViewButton>
        <ViewButton active={view === "family"} onClick={() => setView("family")}>2 · 再看三种装法</ViewButton>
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
          <div className="rounded-2xl border border-emerald-200 bg-emerald-50 p-4">
            <p className="text-xs font-semibold text-emerald-950">这一个片段怎样进入一次真实训练更新？</p>
            <div className="mt-3 grid gap-2 sm:grid-cols-4">
              <MetricBox title="一次随机抽取" value="24 个片段" compact />
              <MetricBox title="每片段上限" value="24 个输入位置" compact />
              <MetricBox title="汇总结果" value="1 个 batch Loss" compact />
              <MetricBox title="随后发生" value="1 次参数更新" compact />
            </div>
            <div className="mt-3 flex flex-wrap items-center gap-2 text-[10px] font-semibold text-emerald-950">
              <span className="rounded-lg bg-white px-2 py-1.5">forward · Q/K/V 参与计算</span><span>→</span>
              <span className="rounded-lg bg-white px-2 py-1.5">Loss · 汇总所有有效位置</span><span>→</span>
              <span className="rounded-lg bg-white px-2 py-1.5">backward · 求每个参数梯度</span><span>→</span>
              <span className="rounded-lg bg-white px-2 py-1.5">AdamW · 写入新 Q/K/V</span>
            </div>
            <p className="mt-3 text-xs leading-relaxed text-emerald-950">同一次 forward 途中不会边读边改参数。课程模型每个 step 抽 24 个片段，算完一个 batch 的 Loss 后才 backward，并在 optimizer step 一次更新 Q、K、V、FFN、Embedding 与 LM Head。</p>
          </div>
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
  const [view, setView] = useState<"map" | "heads" | "write" | "ffn">("map");
  const [position, setPosition] = useState(result.tokens.length - 1);
  const [feature, setFeature] = useState(0);
  const [showAllTerms, setShowAllTerms] = useState(false);
  const [showProjectionMath, setShowProjectionMath] = useState(false);
  const headWidth = tinyModelPack.config.d_model / tinyModelPack.config.n_heads;
  const joined = result.attentionMixed[position]!;
  const outputWeight = tinyModelPack.weights.attnProjWeight[feature]!;
  const outputBias = tinyModelPack.weights.attnProjBias[feature]!;
  const projectionTerms = joined.map((value, index) => ({
    index,
    input: value,
    weight: outputWeight[index]!,
    product: value * outputWeight[index]!,
  }));
  const visibleTerms = showAllTerms ? projectionTerms : projectionTerms.slice(0, 6);
  const hiddenTermSum = projectionTerms
    .slice(showAllTerms ? projectionTerms.length : 6)
    .reduce((sum, term) => sum + term.product, 0);
  const projected = result.attentionOutput[position]![feature]!;
  const beforeResidual = result.embeddings[position]![feature]!;
  const afterResidual = result.afterAttention[position]![feature]!;
  const ffnInput = result.normalized2[position]!;
  const ffnPreGelu = tinyModelPack.weights.fc1Weight.map(
    (row, index) => dot(ffnInput, row) + tinyModelPack.weights.fc1Bias[index]!,
  );
  const ffnUnit = 0;
  const ffnUnitAfterGelu = geluForDisplay(ffnPreGelu[ffnUnit]!);
  const ffnOutput = result.contracted[position]![feature]!;
  const blockOutput = result.blockOutput[position]![feature]!;

  return (
    <PlaygroundPanel
      purpose="先把一块 Block 看成两次“主干 + 支路”更新，再逐层打开多头、Wₒ、残差与 FFN；公式只在你已经知道每个数字是谁之后出现。"
      steps={[
        "先看整块地图，只区分“跨位置收消息”和“当前位置再加工”。",
        "再观察两个 Head 怎样同时读取，以及 Wₒ 怎样把消息写回旧笔记。",
        "最后切换位置，确认 FFN 共享参数但不跨位置读取。",
      ]}
    >
      <ModelBirthCertificate compact />
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <ViewButton active={view === "map"} onClick={() => setView("map")}>1 · 先看整块</ViewButton>
        <ViewButton active={view === "heads"} onClick={() => setView("heads")}>2 · 多头收消息</ViewButton>
        <ViewButton active={view === "write"} onClick={() => setView("write")}>3 · 写回主干</ViewButton>
        <ViewButton active={view === "ffn"} onClick={() => setView("ffn")}>4 · 自己再加工</ViewButton>
      </div>
      <ControlGroup label="选择正在更新的位置">{result.tokens.map((token, index) => <SmallButton key={index} active={position === index} onClick={() => setPosition(index)}>{token.token}</SmallButton>)}</ControlGroup>

      {view === "map" ? (
        <div className="space-y-4">
          <div className="rounded-2xl border border-violet-200 bg-white p-4">
            <p className="text-[10px] font-semibold text-violet-700">当前追踪 · “{result.tokens[position]!.token}”位置的一张 24 格主笔记</p>
            <h3 className="mt-1 text-base font-semibold">一块 Block 只做两次更新</h3>
            <div className="mt-4 grid gap-3 lg:grid-cols-2">
              <button type="button" onClick={() => setView("heads")} className="rounded-2xl border border-blue-200 bg-blue-50 p-4 text-left">
                <span className="text-[10px] font-semibold text-blue-800">第一次更新 · 会跨位置</span>
                <strong className="mt-1 block text-sm text-blue-950">去前文收消息</strong>
                <span className="mt-3 block rounded-lg bg-white px-3 py-2 font-mono text-[10px] text-blue-950">x [24] → LN → 两个 Head → Wₒ → a [24]</span>
                <span className="mt-2 block text-xs leading-relaxed text-blue-950">Attention 让“{result.tokens[position]!.token}”读取自己和左侧位置，带回一份新消息。</span>
              </button>
              <button type="button" onClick={() => setView("ffn")} className="rounded-2xl border border-orange-200 bg-orange-50 p-4 text-left">
                <span className="text-[10px] font-semibold text-orange-800">第二次更新 · 不跨位置</span>
                <strong className="mt-1 block text-sm text-orange-950">在当前位置内部加工</strong>
                <span className="mt-3 block rounded-lg bg-white px-3 py-2 font-mono text-[10px] text-orange-950">x₁ [24] → LN → FFN 24→48→24 → f [24]</span>
                <span className="mt-2 block text-xs leading-relaxed text-orange-950">FFN 不再读取别人，只处理“{result.tokens[position]!.token}”已经收集好的笔记。</span>
              </button>
            </div>
          </div>
          <div className="grid gap-2 sm:grid-cols-[1fr_auto_1fr_auto_1fr] sm:items-center">
            <MetricBox title="进入 Block" value="旧笔记 x [24]" compact />
            <span className="text-center text-violet-500">+ Attention 消息</span>
            <MetricBox title="第一次残差后" value="x₁ [24]" compact />
            <span className="text-center text-violet-500">+ FFN 加工</span>
            <MetricBox title="离开 Block" value="x₂ [24]" compact />
          </div>
          <p className="rounded-xl bg-orange-50 px-3 py-3 text-xs font-semibold leading-relaxed text-orange-950">先带走这张地图：Attention 负责位置之间通信，FFN 负责位置内部加工；两条支路都用残差把结果写回同一条主干。</p>
        </div>
      ) : null}

      {view === "heads" ? (
        <div className="space-y-3">
          <p className="rounded-xl bg-violet-50 px-3 py-3 text-xs leading-relaxed text-violet-950">同一个“{result.tokens[position]!.token}”位置同时使用两套 Q/K/V 参数。下面不是先后两步，而是同一次真实 forward 中并行发生的两种读取。</p>
          <div className="grid gap-3 sm:grid-cols-2">
            {result.attentionWeights.map((matrix, head) => {
              const start = head * headWidth;
              const mixed = joined.slice(start, start + headWidth);
              return <div key={head} className="rounded-xl border border-violet-200 bg-white p-3">
                <p className="text-xs font-semibold">Head {head + 1} · 自己的 12 格 Q/K/V</p>
                <div className="mt-3 space-y-2">{result.tokens.map((token, index) => { const weight = matrix[position]![index]!; return <div key={index} className="grid grid-cols-[2rem_1fr_3.5rem] items-center gap-2 text-[10px]"><span className="font-mono">{token.token}</span><div className="h-2.5 rounded-full bg-line/50"><div className="h-full rounded-full bg-violet-500" style={{width:`${weight * 100}%`}} /></div><span className="text-right font-mono">{fmt(weight * 100, 1)}%</span></div>; })}</div>
                <p className="mt-3 text-[10px] font-semibold text-violet-800">它写出的 12 格 mixed 结果</p>
                <p className="mt-1 break-all rounded-lg bg-violet-50 px-2 py-2 font-mono text-[10px] text-violet-950">[{mixed.slice(0, 6).map((value) => fmt(value, 3)).join(", ")}, …]</p>
              </div>;
            })}
          </div>
          <div className="grid gap-2 sm:grid-cols-[1fr_auto_1fr_auto_1fr] sm:items-center">
            <MetricBox title="Head 1 交来" value="12 格" compact /><span className="text-center">+</span><MetricBox title="Head 2 交来" value="12 格" compact /><span className="text-center">→</span><MetricBox title="首尾拼接" value="mixed [24]" compact />
          </div>
          <p className="rounded-xl bg-orange-50 px-3 py-3 text-xs leading-relaxed text-orange-950">读法不同，不等于我们已经知道哪一头“负责语法”或“负责生日”。下一步的 Wₒ 才会让两头交来的 24 格共同写入主笔记。</p>
          <button type="button" onClick={() => setView("write")} className="w-full rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white">把两头消息写回主干 →</button>
        </div>
      ) : null}

      {view === "write" ? (
        <div className="space-y-3">
          <p className="rounded-xl bg-violet-50 px-3 py-3 text-xs leading-relaxed text-violet-950">Head 1 的 12 格和 Head 2 的 12 格先拼成 `mixed[24]`。拼接只是并排；`Wₒ` 才让输出的每一格综合两头交来的全部数字，写成支路消息 `a[24]`。</p>
          <div className="grid gap-2 sm:grid-cols-3">
            <MetricBox title="Head 1" value="[12]" />
            <MetricBox title="Head 2" value="[12]" />
            <MetricBox title="拼接 mixed" value="[24]" />
          </div>
          <ControlGroup label="观察 Wₒ 写回哪一格">{[0, 1, 2, 3, 4, 5].map((value) => <SmallButton key={value} active={feature === value} onClick={() => { setFeature(value); setShowAllTerms(false); }}>d{value}</SmallButton>)}</ControlGroup>
          <div className="rounded-2xl border border-orange-200 bg-orange-50 p-3">
            <p className="text-xs font-semibold text-orange-950">先认人：第 d{feature} 格里，谁加给谁？</p>
            <p className="mt-2 font-mono text-xs text-orange-950">x[d{feature}] {fmt(beforeResidual, 4)} + a[d{feature}] {fmt(projected, 4)} = x₁[d{feature}] {fmt(afterResidual, 4)}</p>
            <div className="mt-3 grid gap-2 sm:grid-cols-3"><MetricBox title="x · 支路开始前" value="旧主笔记" compact /><MetricBox title="a · Wₒ 写出的" value="新消息" compact /><MetricBox title="x₁ · 两者相加" value="更新后主笔记" compact /></div>
            <p className="mt-3 text-[10px] leading-relaxed text-orange-950">残差不是把旧笔记原封不动锁住；它让旧笔记作为直接加数继续向前，新消息仍会改变最后结果。</p>
          </div>
          <button type="button" aria-expanded={showProjectionMath} onClick={() => setShowProjectionMath((value) => !value)} className="w-full rounded-xl border border-violet-300 bg-white px-3 py-2 text-xs font-semibold text-violet-950">{showProjectionMath ? "收起 Wₒ 的 24 项数字账" : "下潜：Wₒ 怎样算出新消息 a[d" + feature + "]"}</button>
          {showProjectionMath ? <div className="rounded-2xl border border-violet-200 bg-white p-3">
            <p className="text-xs font-semibold text-violet-950">`Wₒ` 写出 a[d{feature}] 的真实乘加</p>
            <p className="mt-1 text-[10px] leading-relaxed text-ink-muted">页面只拆这一格；真实模型同时用 24 行参数写出 a[0]…a[23]。</p>
            <div className="mt-3 space-y-1">{visibleTerms.map((term) => <div key={term.index} className="grid grid-cols-[2.1rem_1fr_1fr_1fr] gap-1 rounded-lg bg-paper px-2 py-1.5 font-mono text-[10px]"><span>c{term.index}</span><span>{fmt(term.input, 3)}</span><span>× {fmt(term.weight, 3)}</span><span>= {fmt(term.product, 3)}</span></div>)}</div>
            {!showAllTerms && <p className="mt-2 text-[10px] text-ink-muted">其余 18 项乘积合计：<span className="font-mono font-semibold">{fmt(hiddenTermSum, 4)}</span></p>}
            <button type="button" onClick={() => setShowAllTerms((value) => !value)} className="mt-3 rounded-lg border border-line bg-white px-2 py-1.5 text-[10px] font-semibold">{showAllTerms ? "只看前 6 项" : "展开全部 24 项"}</button>
            <p className="mt-3 rounded-lg bg-emerald-50 px-3 py-2 font-mono text-xs font-semibold text-emerald-950">Σ mixed[c] × Wₒ[d{feature},c] + b ({fmt(outputBias, 3)}) = a[d{feature}] {fmt(projected, 4)}</p>
          </div> : null}
        </div>
      ) : null}

      {view === "ffn" ? (
        <div className="space-y-3">
          <p className="rounded-xl bg-violet-50 px-3 py-3 text-xs leading-relaxed text-violet-950"><strong>为什么 Attention 后还需要 FFN？</strong> Attention 负责把别处的信息搬到“{result.tokens[position]!.token}”这里；FFN 负责把已经聚到同一位置的信息组合成新的内部特征。它不会再去读任何别的位置。</p>
          <div className="grid gap-2 sm:grid-cols-4">
            <MetricBox title="进入 FFN" value="x₁ [24]" />
            <MetricBox title="LayerNorm 后" value="[24]" />
            <MetricBox title="中间特征" value="[48]" />
            <MetricBox title="FFN 消息 f" value="[24]" />
          </div>
          <div className="rounded-2xl border border-violet-200 bg-white p-3">
            <p className="text-xs font-semibold text-violet-950">“{result.tokens[position]!.token}”位置的真实 `24 → 48 → 24` 工作台</p>
            <VectorLine label="LN(x₁) · 进入第一层的前 6 格" values={ffnInput} />
            <div className="mt-2 grid gap-2 sm:grid-cols-2"><VectorLine label="W₁ 后、GELU 前的 48 格中前 6 格" values={ffnPreGelu} /><VectorLine label={`第 ${ffnUnit} 格经过 GELU 后：${fmt(ffnUnitAfterGelu, 4)}`} values={result.expanded[position]!} /></div>
            <VectorLine label="W₂ 压回后的 FFN 消息 f[24] 前 6 格" values={result.contracted[position]!} />
            <p className="mt-2 text-[10px] leading-relaxed text-ink-muted">48 是暂时的内部工作区，不是 48 个 Token，也不是 48 个位置。换位置时 W₁/W₂ 不变，输入笔记变化，所以输出变化。</p>
          </div>
          <ControlGroup label="观察第二次残差的哪一格">{[0, 1, 2, 3, 4, 5].map((value) => <SmallButton key={value} active={feature === value} onClick={() => setFeature(value)}>d{value}</SmallButton>)}</ControlGroup>
          <div className="rounded-2xl border border-orange-200 bg-orange-50 p-3">
            <p className="text-xs font-semibold text-orange-950">第二次残差：位置内加工写回 x₁</p>
            <p className="mt-2 font-mono text-xs text-orange-950">x₁[d{feature}] {fmt(afterResidual, 4)} + f[d{feature}] {fmt(ffnOutput, 4)} = x₂[d{feature}] {fmt(blockOutput, 4)}</p>
            <p className="mt-2 text-[10px] leading-relaxed text-orange-950">这一行 `x₂[24]` 就是一块 Block 对外交出的更新笔记。更多 Block 可以接着处理它；本课程模型只有一块，下一步会把它送去词表输出层。</p>
          </div>
          <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-3 text-xs leading-relaxed text-emerald-950"><strong>参数什么时候会变？</strong> 当前页面只是冻结 forward。训练时整批文本先完成 forward 和 Loss，随后 backward 才计算 Q/K/V、Wₒ、W₁/W₂ 等参数的梯度，optimizer 再统一更新；不会在同一次 forward 途中边读边改。</div>
        </div>
      ) : null}
    </PlaygroundPanel>
  );
}

function geluForDisplay(value: number) {
  const coefficient = Math.sqrt(2 / Math.PI);
  return 0.5 * value * (1 + Math.tanh(coefficient * (value + 0.044715 * value ** 3)));
}

export function LogitsTopKPlayground() {
  const [prefix, setPrefix] = useState("祝你生日快");
  const [temperature, setTemperature] = useState(1);
  const [topK, setTopK] = useState(8);
  const [view, setView] = useState<"scores" | "filter" | "choose">("scores");
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const result = runTinyCausalLm(prefix);
  const logits = result.logits.at(-1)!;
  const probabilities = softmax(logits.map((value) => value / temperature));
  const rows = probabilities.map((probability, id) => ({token: tinyModelPack.tokenizer.tokens[id]!, id, logit: logits[id]!, probability})).sort((a,b) => b.probability - a.probability);
  const kept = rows.slice(0, topK);
  const keptMass = kept.reduce((sum, row) => sum + row.probability, 0);
  const displayRows = rows.map((row, index) => ({...row, kept: index < topK, samplingProbability: index < topK ? row.probability / keptMass : 0}));
  const selectedToken = selectedId === null ? null : displayRows.find((row) => row.id === selectedId) ?? null;
  const canAppend = selectedToken !== null && !selectedToken.token.startsWith("<");

  return (
    <PlaygroundPanel
      purpose="把“屏幕蹦出一个 Token”拆成三件事：模型产生 153 个原始分数，softmax 与截断形成可用分布，解码程序才选出一个并接回输入。"
      steps={[
        "先只看 frozen 模型为 153 个候选产生的 logits，不急着叫概率。",
        "再调温度和 Top-k，观察原始分数、模型概率与采样概率分别怎样变化。",
        "最后亲手选择并接回 Token，触发下一次真实 forward。",
      ]}
    >
      <ModelBirthCertificate compact />
      <div className="grid grid-cols-3 gap-2"><ViewButton active={view === "scores"} onClick={() => setView("scores")}>1 · 模型先打分</ViewButton><ViewButton active={view === "filter"} onClick={() => setView("filter")}>2 · 变成可选分布</ViewButton><ViewButton active={view === "choose"} onClick={() => setView("choose")}>3 · 选出并接回</ViewButton></div>
      <label className="block text-xs text-ink-muted">真实输入前缀<input value={prefix} onChange={(event) => { setPrefix(event.target.value); setSelectedId(null); }} className="mt-1 w-full rounded-lg border border-line px-3 py-2 text-sm text-ink" /></label>

      {view === "scores" ? <div className="space-y-4">
        <div className="grid gap-2 sm:grid-cols-[1fr_auto_1fr_auto_1fr] sm:items-center"><MetricBox title="最后位置 hidden" value="24 格" compact /><span className="text-center">×</span><MetricBox title="LM Head" value="153 把评分尺" compact /><span className="text-center">→</span><MetricBox title="原始结果" value="153 个 logits" compact /></div>
        <p className="rounded-xl bg-blue-50 px-3 py-3 text-xs leading-relaxed text-blue-950">模型没有先选中“乐”再计算。下面 153 项在同一次真实矩阵乘法中全部产生；页面只展示当前最高的 10 项。</p>
        <div className="space-y-2">{displayRows.slice(0, 10).map((row) => <div key={row.id} className="grid grid-cols-[2.5rem_1fr_4.5rem] items-center gap-2 rounded-xl border border-line bg-white px-3 py-2 text-xs"><strong>{row.token}</strong><div className="h-2.5 rounded-full bg-line/50"><div className="h-full rounded-full bg-violet-500" style={{width:`${Math.max(4, ((row.logit - displayRows[9]!.logit) / Math.max(0.001, displayRows[0]!.logit - displayRows[9]!.logit)) * 100)}%`}} /></div><span className="text-right font-mono">{fmt(row.logit, 3)}</span></div>)}</div>
        <p className="rounded-xl bg-orange-50 px-3 py-3 text-xs font-semibold text-orange-950">Logit 只是候选原始分数，可以为负，也不需要合计 100%。下一幕才把整排分数一起变成概率。</p>
        <button type="button" onClick={() => setView("filter")} className="w-full rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white">把 logits 变成可选择的分布 →</button>
      </div> : null}

      {view === "filter" ? <div className="space-y-4">
        <div className="grid gap-3 sm:grid-cols-2"><label className="text-xs font-semibold">温度 T = {temperature.toFixed(1)}<input type="range" min={0.2} max={2} step={0.1} value={temperature} onChange={(event) => { setTemperature(Number(event.target.value)); setSelectedId(null); }} className="mt-2 w-full accent-violet-600" /><span className="mt-1 block text-[10px] font-normal text-ink-muted">改变 softmax 前的缩放；原始 logits 不变。</span></label><label className="text-xs font-semibold">Top-k = {topK}<input type="range" min={1} max={20} step={1} value={topK} onChange={(event) => { setTopK(Number(event.target.value)); setSelectedId(null); }} className="mt-2 w-full accent-violet-600" /><span className="mt-1 block text-[10px] font-normal text-ink-muted">只保留最高 k 项，再重新归一化。</span></label></div>
        <div className="overflow-x-auto"><table className="w-full min-w-[680px] text-left text-xs"><thead><tr className="text-ink-muted"><th className="py-1">候选</th><th>原始 logit</th><th>温度调整后概率</th><th>Top-k</th><th>最终采样概率</th></tr></thead><tbody>{displayRows.slice(0, 10).map((row) => <tr key={row.id} className={`border-t border-line ${row.kept ? "bg-emerald-50/60" : "opacity-50"}`}><td className="py-2 font-semibold">{row.token}</td><td className="font-mono">{fmt(row.logit, 3)}</td><td className="font-mono">{fmt(row.probability * 100, 3)}%</td><td>{row.kept ? "保留" : "截掉"}</td><td className="font-mono font-semibold">{row.kept ? `${fmt(row.samplingProbability * 100, 3)}%` : "0%"}</td></tr>)}</tbody></table></div>
        <p className="rounded-lg bg-paper px-3 py-2 text-xs text-ink-muted">Top-{topK} 保留了原模型分布的 {fmt(keptMass * 100, 2)}%；最后一列已除以这部分质量，所以保留项重新合计为 100%。</p>
        <button type="button" onClick={() => setView("choose")} className="w-full rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white">让解码程序真正选一个 →</button>
      </div> : null}

      {view === "choose" ? (
        <div className="space-y-4">
          <div className="flex flex-wrap gap-1">{result.tokens.map((token, index) => <span key={index} className="rounded-lg border border-line bg-white px-2 py-1 font-mono text-xs">{token.token}</span>)}<span className="rounded-lg border-2 border-orange-400 bg-orange-50 px-2 py-1 font-mono text-xs font-semibold text-orange-950">下一项？</span></div>
          <div className="grid grid-cols-2 gap-2"><button type="button" onClick={() => setSelectedId(displayRows[0]!.id)} className="rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white">Greedy · 选最高项</button><button type="button" onClick={() => setSelectedId(sampleCandidate(kept, keptMass))} className="rounded-xl border border-violet-300 bg-white px-3 py-2 text-xs font-semibold text-violet-950">Sampling · 按 Top-{topK} 抽一次</button></div>
          {selectedToken ? <div className="rounded-2xl border border-violet-200 bg-violet-50 p-4 text-center"><p className="text-[10px] text-violet-800">解码程序这一次选中了</p><p className="mt-1 text-3xl font-semibold text-violet-950">{selectedToken.token}</p><p className="mt-1 font-mono text-xs text-violet-800">原 logit {fmt(selectedToken.logit, 3)} · 模型概率 {fmt(selectedToken.probability * 100, 2)}% · Top-k 内 {fmt(selectedToken.samplingProbability * 100, 2)}%</p></div> : <p className="rounded-xl border-2 border-dashed border-orange-300 bg-orange-50 px-3 py-5 text-center text-xs font-semibold text-orange-950">模型已经给出分布，但还没有实际 Token。请先选择一种解码方法。</p>}
          <button type="button" disabled={!canAppend} onClick={() => { if (selectedToken) { setPrefix((value) => value + selectedToken.token); setSelectedId(null); } }} className="w-full rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white disabled:opacity-40">{selectedToken ? `把“${selectedToken.token}”接回输入，再 forward 一次 →` : "先选出一个 Token"}</button>
          <button type="button" onClick={() => { setPrefix("祝你生日快"); setSelectedId(null); }} className="w-full rounded-xl border border-line bg-white px-3 py-2 text-xs font-semibold">回到“祝你生日快”</button>
          <p className="text-xs leading-relaxed text-ink-muted">选择发生在 frozen forward 之后，不会训练模型。接回按钮会真实修改前缀，并重新计算 Token IDs、hidden、153 项 logits 与概率。</p>
        </div>
      ) : null}
    </PlaygroundPanel>
  );
}

function sampleCandidate(rows: Array<{ id: number; probability: number }>, mass: number) {
  let threshold = Math.random();
  for (const row of rows) {
    threshold -= row.probability / mass;
    if (threshold <= 0) return row.id;
  }
  return rows.at(-1)!.id;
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

const BATCH_EXAMPLES = ["祝你生日快", "机器正在学", "语言模型输出一排"];

const TRAIN_TIMELINE = [
  { title: "装入 batch", shape: "输入 [24,T] · 目标 [24,T]", parameters: "不变", note: "随机抽 24 个片段；短片段补 PAD，PAD 目标不计入 Loss。" },
  { title: "forward", shape: "logits [24,T,153]", parameters: "不变", note: "同一套 Q/K/V、FFN 与 LM Head 同时处理所有有效位置。" },
  { title: "汇总 Loss", shape: "1 个 scalar", parameters: "不变", note: "各有效位置的下一 Token 误差平均成一个数。" },
  { title: "backward", shape: "每个参数得到同 Shape 梯度", parameters: "仍未写入", note: "误差信号沿 LM Head、FFN、Attention 倒流到 Q/K/V 等参数。" },
  { title: "AdamW step", shape: "参数 Shape 不变、数值改变", parameters: "更新一次", note: "下一 batch 会使用刚写入的新参数；课程模型共执行 2,200 次。" },
] as const;

const INFERENCE_TIMELINE = [
  { title: "装入当前前缀", shape: "IDs [1,T]", parameters: "冻结", note: "没有下一 Token 标签，也没有目标 Loss。" },
  { title: "forward", shape: "logits [1,T,153]", parameters: "冻结", note: "计算链与训练相同，但不会随后 backward。" },
  { title: "取最后位置", shape: "[153]", parameters: "冻结", note: "较早位置的分布不用于本轮续写。" },
  { title: "解码选一个", shape: "153 个候选 → 1 个 Token", parameters: "冻结", note: "greedy 或 sampling 只消费分布，不修改模型。" },
  { title: "接回输入", shape: "T → T+1", parameters: "冻结", note: "新 Token 成为下一轮已有前缀的一部分。" },
] as const;

export function ShapeTracePlayground() {
  const result = runTinyCausalLm("祝你生日快");
  const [view, setView] = useState<"box" | "trace" | "timeline">("box");
  const [selected, setSelected] = useState(0);
  const [position, setPosition] = useState(result.tokens.length - 1);
  const [batchCount, setBatchCount] = useState(3);
  const [timeline, setTimeline] = useState<"train" | "infer">("train");
  const [timelineStep, setTimelineStep] = useState(0);
  const T = result.tokens.length;
  const d = tinyModelPack.config.d_model;
  const H = tinyModelPack.config.n_heads;
  const V = tinyModelPack.config.vocab_size;
  const dh = d / H;
  const top = topTokens(result, position, 5);
  const q = result.q[position]!.slice(0, dh);
  const scoreRow = result.k.map((key, index) => index <= position ? dot(q, key.slice(0, dh)) / Math.sqrt(dh) : Number.NEGATIVE_INFINITY);
  const shapeLabels = [`[1,${T}]`, `[1,${T},${d}]`, `[1,${H},${T},${dh}]`, `[1,${H},${T},${T}]`, `[1,${H},${T},${T}]`, `[1,${T},${d}]`, `[1,${T},${d}]`, `[1,${T},${V}]`, `[${V}] → 1`];
  const batchRows = BATCH_EXAMPLES.slice(0, batchCount).map((text) => encodeForTinyModel(text));
  const batchWidth = Math.max(...batchRows.map((row) => row.length));
  const activeTimeline = timeline === "train" ? TRAIN_TIMELINE : INFERENCE_TIMELINE;
  const activeTimelineItem = activeTimeline[Math.min(timelineStep, activeTimeline.length - 1)]!;

  return (
    <PlaygroundPanel
      purpose="先把 Shape 当作带轴名的盒子尺寸，再沿同一次真实 forward 走九站，最后把训练一次更新与推理一次生成并排闭合。"
      steps={[
        "先增减 batch 中的文本，亲手数出 B 与 T；不要先背公式。",
        "再沿九站真实 forward 指认每条轴在数什么。",
        "最后点击训练/推理时间线，找到 Q/K/V 真正改变的时刻。",
      ]}
    >
      <ModelBirthCertificate compact />
      <div className="grid grid-cols-3 gap-2"><ViewButton active={view === "box"} onClick={() => setView("box")}>1 · Shape 是盒子</ViewButton><ViewButton active={view === "trace"} onClick={() => setView("trace")}>2 · 九站真实链</ViewButton><ViewButton active={view === "timeline"} onClick={() => setView("timeline")}>3 · 训练 / 推理</ViewButton></div>

      {view === "box" ? <div className="space-y-4">
        <div className="rounded-xl bg-blue-50 px-3 py-3 text-xs leading-relaxed text-blue-950">先只看 Token ID 盒子。B 是纵向有几条序列，T 是横向每条保留几个位置；短序列用 PAD 补成同宽矩形。</div>
        <ControlGroup label="batch 中放几条示例序列">{[1, 2, 3].map((count) => <SmallButton key={count} active={batchCount === count} onClick={() => setBatchCount(count)}>{count} 条</SmallButton>)}</ControlGroup>
        <div className="overflow-x-auto rounded-2xl border border-line bg-white p-4">
          <div className="min-w-[580px] space-y-2">{batchRows.map((row, rowIndex) => <div key={rowIndex} className="grid gap-1" style={{gridTemplateColumns:`4rem repeat(${batchWidth}, minmax(2.2rem, 1fr))`}}><span className="rounded-lg bg-violet-100 px-2 py-2 text-center text-[10px] font-semibold text-violet-950">B={rowIndex}</span>{Array.from({length: batchWidth}, (_, positionIndex) => { const token = row[positionIndex]; return <span key={positionIndex} className={`rounded-lg px-2 py-2 text-center font-mono text-[10px] ${token ? "bg-emerald-50 text-emerald-950" : "bg-slate-100 text-slate-400"}`}>{token?.token ?? "<PAD>"}</span>; })}</div>)}</div>
        </div>
        <div className="grid gap-2 sm:grid-cols-3"><MetricBox title="B · 同时几条序列" value={String(batchCount)} /><MetricBox title="T · 每条盒子多宽" value={String(batchWidth)} /><MetricBox title="Token ID 盒子" value={`[${batchCount},${batchWidth}]`} /></div>
        <div className="grid gap-2 sm:grid-cols-[1fr_auto_1fr_auto_1fr] sm:items-center"><MetricBox title="每格 1 个 ID" value={`[${batchCount},${batchWidth}]`} compact /><span className="text-center">Embedding →</span><MetricBox title="每格变 24 个数" value={`[${batchCount},${batchWidth},24]`} compact /><span className="text-center">LM Head →</span><MetricBox title="每格有 153 个候选分" value={`[${batchCount},${batchWidth},153]`} compact /></div>
        <p className="rounded-xl bg-orange-50 px-3 py-3 text-xs font-semibold text-orange-950">同一个格子先装 Token ID，后来装 24 个内部特征，最后装 153 个候选分数。T 没变；最后一条轴的身份变了。</p>
        <button type="button" onClick={() => setView("trace")} className="w-full rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white">把一条真实序列送进九站 →</button>
      </div> : null}

      {view === "trace" ? <div className="space-y-4">
      <ControlGroup label="跟踪哪个真实位置">{result.tokens.map((token, index) => <SmallButton key={index} active={position === index} onClick={() => setPosition(index)}>{token.token}</SmallButton>)}</ControlGroup>
      <div className="grid gap-4 lg:grid-cols-[0.85fr_1.15fr]">
        <div className="space-y-1">{TRACE_LABELS.map((label, index) => <button key={label} type="button" onClick={() => setSelected(index)} className={`grid w-full grid-cols-[1fr_auto] gap-3 rounded-xl border px-3 py-2.5 text-left ${selected === index ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}><span><strong className="block text-xs">{index + 1}. {label}</strong><span className={`mt-1 block text-[10px] ${selected === index ? "text-violet-100" : "text-ink-muted"}`}>{traceSubtitle(index)}</span></span><span className="font-mono text-[10px] font-semibold">{shapeLabels[index]}</span></button>)}</div>
        <div className="self-start rounded-2xl border border-violet-200 bg-white p-4">
          <p className="text-[10px] font-semibold text-violet-700">第 {selected + 1} / {TRACE_LABELS.length} 站</p>
          <h3 className="mt-1 text-base font-semibold">{TRACE_LABELS[selected]}</h3>
          <TraceDetail stage={selected} result={result} position={position} scores={scoreRow} top={top} />
          <button type="button" disabled={selected === TRACE_LABELS.length - 1} onClick={() => setSelected((value) => Math.min(value + 1, TRACE_LABELS.length - 1))} className="mt-4 w-full rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white disabled:opacity-40">{selected === TRACE_LABELS.length - 1 ? "整条链已经闭合" : "下一站 →"}</button>
        </div>
      </div>
      </div> : null}

      {view === "timeline" ? <div className="space-y-4">
        <div className="grid grid-cols-2 gap-2"><ViewButton active={timeline === "train"} onClick={() => { setTimeline("train"); setTimelineStep(0); }}>训练 · 一次更新</ViewButton><ViewButton active={timeline === "infer"} onClick={() => { setTimeline("infer"); setTimelineStep(0); }}>推理 · 一次生成</ViewButton></div>
        <div className="grid gap-2 sm:grid-cols-5">{activeTimeline.map((item, index) => <button key={item.title} type="button" onClick={() => setTimelineStep(index)} className={`rounded-xl border p-3 text-left ${timelineStep === index ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}><span className="text-[10px]">第 {index + 1} 步</span><strong className="mt-1 block text-xs">{item.title}</strong></button>)}</div>
        <div className={`rounded-2xl border p-5 ${timeline === "train" ? "border-emerald-200 bg-emerald-50" : "border-violet-200 bg-violet-50"}`}>
          <p className="text-[10px] font-semibold">{timeline === "train" ? "训练时间线" : "推理时间线"} · 第 {timelineStep + 1} 步</p>
          <h3 className="mt-1 text-base font-semibold">{activeTimelineItem.title}</h3>
          <div className="mt-3 grid gap-2 sm:grid-cols-2"><MetricBox title="这一站的数据 Shape" value={activeTimelineItem.shape} compact /><MetricBox title="模型参数状态" value={activeTimelineItem.parameters} compact /></div>
          <p className="mt-3 text-xs leading-relaxed">{activeTimelineItem.note}</p>
        </div>
        <p className="rounded-xl bg-orange-50 px-3 py-3 text-xs font-semibold leading-relaxed text-orange-950">训练与推理都做 forward。只有训练拥有标签、Loss、backward 和 optimizer；只有推理需要选 Token 并接回输入。</p>
      </div> : null}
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
