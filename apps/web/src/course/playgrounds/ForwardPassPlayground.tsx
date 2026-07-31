import { useMemo, useState } from "react";
import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import {
  runTinyCausalLm,
  tinyModelPack,
  topTokens,
  type TinyForwardResult,
} from "@/lib/tinyCausalLm";

type Lab = "forward" | "origin";
type ViewMode = "inference" | "training";
type Stage = "tokens" | "embeddings" | "hidden" | "logits";

const PRESETS = [
  { prefix: "祝你生日快", target: "乐" },
  { prefix: "机器正在学", target: "习" },
  { prefix: "语言模型输出一排", target: "分" },
];

const STAGES: Array<{
  id: Stage;
  number: string;
  action: string;
  technical: string;
  plain: string;
}> = [
  {
    id: "tokens",
    number: "①",
    action: "查看 Token IDs",
    technical: "Token IDs",
    plain: "一句话先变成几个编号",
  },
  {
    id: "embeddings",
    number: "②",
    action: "查看 Embedding 向量",
    technical: "Embedding",
    plain: "每个位置从参数表取出 24 个数",
  },
  {
    id: "hidden",
    number: "③",
    action: "查看读完前文的向量",
    technical: "Context vector",
    plain: "行列数没变，但数值已经带上前文",
  },
  {
    id: "logits",
    number: "④",
    action: "查看 logits 与概率",
    technical: "LM head",
    plain: "每个位置给词表中的 153 项打分",
  },
];

function formatNumber(value: number) {
  const absolute = Math.abs(value);
  if (absolute !== 0 && absolute < 0.001) return value.toExponential(1);
  return value.toFixed(3);
}

function VectorStrip({ values, token }: { values: number[]; token: string }) {
  return (
    <div>
      <p className="mb-2 text-[10px] leading-relaxed text-ink-muted">
        现在展开的是“{token}”这一行：共 {values.length} 个数。蓝色是正数，橙色是负数。
      </p>
      <div className="grid grid-cols-6 gap-1 font-mono text-[9px] sm:grid-cols-12">
        {values.map((value, index) => {
          const strength = Math.min(Math.abs(value) / 3, 1);
          const background =
            value >= 0
              ? `rgba(37, 99, 235, ${0.08 + strength * 0.52})`
              : `rgba(234, 88, 12, ${0.08 + strength * 0.52})`;
          return (
            <span
              key={index}
              className="rounded px-1 py-1 text-center text-ink"
              style={{ background }}
              title={`第 ${index + 1} 个数：${value}`}
            >
              {formatNumber(value)}
            </span>
          );
        })}
      </div>
    </div>
  );
}

function shapeFor(stage: Stage, result: TinyForwardResult) {
  const time = result.tokens.length;
  if (stage === "tokens") return `[${time}]`;
  if (stage === "logits") return `[${time}, ${tinyModelPack.config.vocab_size}]`;
  return `[${time}, ${tinyModelPack.config.d_model}]`;
}

function humanShape(stage: Stage, result: TinyForwardResult) {
  const rows = result.tokens.length;
  if (stage === "tokens") return `${rows} 个位置 → ${rows} 个编号`;
  if (stage === "logits") {
    return `${rows} 行 × ${tinyModelPack.config.vocab_size} 列候选分数`;
  }
  return `${rows} 行 × ${tinyModelPack.config.d_model} 列数字`;
}

function LossChart() {
  const history = tinyModelPack.training.history;
  const maximum = Math.max(
    ...history.flatMap((point) => [point.trainLoss, point.validationLoss]),
  );
  return (
    <div className="rounded-xl border border-line bg-white p-3">
      <div className="flex items-end justify-between gap-1" style={{ height: 92 }}>
        {history.map((point) => (
          <div key={point.step} className="flex h-full flex-1 flex-col items-center justify-end gap-1">
            <span className="font-mono text-[8px] text-ink-muted">{point.trainLoss.toFixed(2)}</span>
            <div className="flex w-full items-end justify-center gap-0.5">
              <span
                className="w-2 rounded-t bg-violet-500"
                style={{ height: `${Math.max(5, (point.trainLoss / maximum) * 68)}px` }}
                title={`第 ${point.step} 步，train loss=${point.trainLoss}`}
              />
              <span
                className="w-2 rounded-t bg-amber-400"
                style={{ height: `${Math.max(5, (point.validationLoss / maximum) * 68)}px` }}
                title={`第 ${point.step} 步，validation loss=${point.validationLoss}`}
              />
            </div>
          </div>
        ))}
      </div>
      <div className="mt-1 flex justify-between border-t border-line pt-1 font-mono text-[8px] text-ink-muted">
        <span>step 0</span>
        <span>step {tinyModelPack.manifest.trainingSteps.toLocaleString()}</span>
      </div>
      <p className="mt-2 text-[10px] leading-relaxed text-ink-muted">
        紫色是训练 batch loss，黄色是 4 行未参加参数更新的 validation loss。这是训练脚本实际记录的数据，不是动画；训练 batch 的小幅反弹来自每次抽到的句子不同。
      </p>
    </div>
  );
}

function TrainingOrigin() {
  return (
    <div className="space-y-4">
      <div className="rounded-2xl border border-blue-200 bg-blue-50 p-3 text-xs leading-relaxed text-blue-950">
        <p className="font-mono text-[9px] uppercase tracking-wider text-blue-700">模型门牌</p>
        <strong className="mt-1 block text-sm">神经网络 → Transformer → 仅解码器因果 Transformer</strong>
        <p className="mt-1">
          本章真正训练的是 <code className="rounded bg-white/70 px-1">tiny-zh-char-13k</code>：
          {tinyModelPack.config.n_layers} 个 Transformer block、{tinyModelPack.config.n_heads} 个 attention heads、
          每个位置 {tinyModelPack.config.d_model} 个内部数字。
        </p>
        <p className="mt-1 text-[10px] text-blue-800">现在先知道它属于哪一类机器；神经网络和 Transformer 的内部原理会在后续章节逐层拆开。</p>
      </div>

      <div className="rounded-2xl border-2 border-emerald-300 bg-emerald-50 p-3 text-xs leading-relaxed text-emerald-950">
        <strong className="text-sm">是真的训练过；但你此刻不是在训练它。</strong>
        <p className="mt-1">
          训练先在 Python 中真实运行，学到的 {tinyModelPack.manifest.parameterCount.toLocaleString()} 个参数被保存成模型文件。参数就是训练能够修改的数字。这个网页加载那份文件，只负责重新计算和展示。
        </p>
      </div>

      <section>
        <p className="font-mono text-[9px] uppercase tracking-wider text-violet-700">过去 · 模型出生时</p>
        <h3 className="mt-1 text-sm font-semibold">它确实经历了 2,200 次“猜、对照、修改”</h3>
        <ol className="mt-2 space-y-2 text-xs leading-relaxed">
          <li className="rounded-xl border border-line bg-white p-2.5">
            <strong>1 · 随机开始</strong>
            <p className="mt-0.5 text-ink-muted">12,993 个参数一开始是随机数，所以几乎不会接句子。</p>
          </li>
          <li className="rounded-xl border border-line bg-white p-2.5">
            <strong>2 · 读取真实训练句子</strong>
            <p className="mt-0.5 text-ink-muted">
              共 {tinyModelPack.manifest.corpusLines} 行课程自有小语料；其中 {tinyModelPack.manifest.trainingLines} 行用于更新参数，{tinyModelPack.manifest.validationLines} 行只用于验证。例如“祝你生日快乐。”“机器正在学习文字。”
            </p>
            <div className="mt-2 rounded-lg border border-blue-200 bg-blue-50 px-2.5 py-2 text-blue-950">
              <strong className="block">词表的 153 项是怎样来的？</strong>
              <p className="mt-0.5">
                34 行文本按字符拆开并去重，得到 {tinyModelPack.tokenizer.corpusUniqueCharacters} 个不同字符；再加入
                3 个特殊 Token：&lt;PAD&gt;、&lt;BOS&gt;、&lt;UNK&gt;。
              </p>
              <p className="mt-1 font-mono font-semibold">
                {tinyModelPack.tokenizer.corpusUniqueCharacters} + 3 = {tinyModelPack.config.vocab_size}
              </p>
              <p className="mt-1 text-[10px] text-blue-800">153 只属于这个教学模型；换训练文本或 tokenizer，数字就会变。</p>
            </div>
            <details className="mt-1.5">
              <summary className="cursor-pointer text-[10px] font-medium text-violet-700">展开 8 行语料样例</summary>
              <ul className="mt-1 space-y-0.5 text-[10px] text-ink-muted">
                {tinyModelPack.training.corpusPreview.map((line) => (
                  <li key={line}>“{line}”</li>
                ))}
              </ul>
            </details>
          </li>
          <li className="rounded-xl border border-line bg-white p-2.5">
            <strong>3 · 自动得到练习与答案</strong>
            <p className="mt-0.5 text-ink-muted">
              看见“祝你生日快”时预测下一块，再与文本里实际出现的“乐”比较。每个位置都能这样错开一格。
            </p>
          </li>
          <li className="rounded-xl border border-line bg-white p-2.5">
            <strong>4 · 真的修改参数</strong>
            <p className="mt-0.5 text-ink-muted">
              计算 loss → 反向传播 → AdamW 更新参数；重复 {tinyModelPack.manifest.trainingSteps.toLocaleString()} 步后保存权重。
            </p>
          </li>
        </ol>
      </section>

      <section>
        <p className="font-mono text-[9px] uppercase tracking-wider text-violet-700">训练留下的记录</p>
        <h3 className="mt-1 text-sm font-semibold">loss 从 5.18 降到约 0.36</h3>
        <div className="mt-2">
          <LossChart />
        </div>
      </section>

      <section className="rounded-xl border border-line bg-stone-50 p-3 text-xs leading-relaxed">
        <p className="font-semibold">现在 · 你打开网页之后</p>
        <p className="mt-1 text-ink-muted">
          网页读取已经保存的参数 → 把你的文字转成 ID → 在浏览器里逐层执行 forward → 展示真实 embedding、上下文向量与 logits。
        </p>
        <p className="mt-2 rounded-lg bg-amber-50 px-2.5 py-2 text-amber-950">
          当前页面不会做反向传播，也不会更新参数。后面的训练章节才会让你亲手改变参数。
        </p>
      </section>

      <details className="rounded-xl border border-line bg-white p-3 text-xs">
        <summary className="cursor-pointer font-semibold">查看可复现证据</summary>
        <div className="mt-2 space-y-1.5 leading-relaxed text-ink-muted">
          <p>训练脚本：<code className="rounded bg-stone-100 px-1">{tinyModelPack.training.sourceFile}</code></p>
          <p>随机种子：<code className="rounded bg-stone-100 px-1">{tinyModelPack.manifest.trainingSeed}</code></p>
          <p>训练器：{tinyModelPack.training.optimizer}，batch size {tinyModelPack.training.batchSize}</p>
          <p className="break-all">复现命令：<code className="rounded bg-stone-100 px-1">{tinyModelPack.training.reproduceCommand}</code></p>
          <p>模型限制：字符级 tokenizer、34 行语料、严重过拟合，只用于拆解计算，不代表通用中文能力。</p>
        </div>
      </details>
    </div>
  );
}

function ForwardInspector() {
  const [mode, setMode] = useState<ViewMode>("inference");
  const [prefix, setPrefix] = useState(PRESETS[0]!.prefix);
  const [target, setTarget] = useState(PRESETS[0]!.target);
  const [stage, setStage] = useState<Stage>("tokens");
  const modelInput = mode === "training" ? prefix + target : prefix;
  const result = useMemo(() => runTinyCausalLm(modelInput), [modelInput]);
  const [chosenPosition, setChosenPosition] = useState<number | null>(null);
  const suggestedPosition =
    mode === "training" ? Math.max(0, result.tokens.length - 2) : result.tokens.length - 1;
  const position = Math.min(chosenPosition ?? suggestedPosition, result.tokens.length - 1);
  const ranked = topTokens(result, position);
  const expectedToken =
    mode === "training" && position < result.tokens.length - 1
      ? result.tokens[position + 1]!.text
      : null;
  const selectedStage = STAGES.find((item) => item.id === stage)!;

  const choosePreset = (item: (typeof PRESETS)[number]) => {
    setPrefix(item.prefix);
    setTarget(item.target);
    setChosenPosition(null);
  };

  const switchMode = (next: ViewMode) => {
    setMode(next);
    setChosenPosition(null);
  };

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-blue-200 bg-blue-50 px-3 py-2.5 text-xs leading-relaxed text-blue-950">
        <p className="font-mono text-[9px] uppercase tracking-wider text-blue-700">你正在拆哪一种机器？</p>
        <p className="mt-0.5 font-semibold">神经网络 → Transformer → 仅解码器因果 Transformer</p>
        <p className="mt-1 text-[10px] text-blue-800">
          具体规格：{tinyModelPack.config.n_layers} 个 Transformer block · {tinyModelPack.config.n_heads} 个 attention heads · {tinyModelPack.manifest.parameterCount.toLocaleString()} 个参数。
        </p>
      </div>

      <div className="rounded-xl border-l-2 border-emerald-500 bg-emerald-50 px-3 py-2 text-xs leading-relaxed text-emerald-950">
        <strong>此刻正在发生：</strong>网页加载训练好的固定参数，执行一次真实 forward。改变文字会重新计算，但不会重新训练。
      </div>

      <div>
        <p className="mb-1 text-[10px] font-semibold text-ink-muted">同一张计算结果，你想看它怎样被使用？</p>
        <div className="grid grid-cols-2 gap-1 rounded-xl bg-stone-100 p-1 text-xs">
          <button
            type="button"
            onClick={() => switchMode("inference")}
            className={[
              "rounded-lg px-3 py-2 text-left",
              mode === "inference" ? "bg-white shadow-sm" : "text-ink-muted",
            ].join(" ")}
          >
            <strong className="block">推理时怎样用</strong>
            <span>取最后位置，继续写下一块</span>
          </button>
          <button
            type="button"
            onClick={() => switchMode("training")}
            className={[
              "rounded-lg px-3 py-2 text-left",
              mode === "training" ? "bg-white shadow-sm" : "text-ink-muted",
            ].join(" ")}
          >
            <strong className="block">训练时怎样用</strong>
            <span>对照右边实际出现的下一块</span>
          </button>
        </div>
        <p className="mt-1 text-[9px] text-ink-muted">这里只切换观察方式；两个按钮都不会更新模型参数。</p>
      </div>

      <div className="space-y-2">
        <div className="flex flex-wrap gap-1.5">
          {PRESETS.map((item) => (
            <button
              key={item.prefix}
              type="button"
              onClick={() => choosePreset(item)}
              className="rounded-full border border-line bg-white px-2.5 py-1 text-[10px] text-ink-muted hover:border-violet-300"
            >
              {item.prefix}<span className="text-violet-700">{item.target}</span>
            </button>
          ))}
        </div>
        <div className="grid grid-cols-[1fr_4rem] gap-2">
          <label className="text-[10px] text-ink-muted">
            已经给模型看的前文
            <input
              value={prefix}
              onChange={(event) => {
                setPrefix(event.target.value);
                setChosenPosition(null);
              }}
              className="mt-1 w-full rounded-lg border border-line bg-white px-2.5 py-2 text-sm text-ink outline-none focus:border-violet-400"
            />
          </label>
          <label className="text-[10px] text-ink-muted">
            {mode === "training" ? "文本下一块" : "暂时藏起"}
            <input
              value={target}
              disabled={mode === "inference"}
              maxLength={1}
              onChange={(event) => {
                setTarget(Array.from(event.target.value).at(-1) ?? "");
                setChosenPosition(null);
              }}
              className="mt-1 w-full rounded-lg border border-line bg-white px-2 py-2 text-center text-sm font-semibold text-violet-800 disabled:bg-stone-100 disabled:text-transparent"
            />
          </label>
        </div>
      </div>

      <div>
        <p className="mb-2 text-xs font-semibold">点击一个紫色按钮，打开这一站的真实数字：</p>
        <div className="grid grid-cols-2 gap-2">
          {STAGES.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setStage(item.id)}
              className={[
                "rounded-xl border-2 px-3 py-2.5 text-left transition",
                stage === item.id
                  ? "border-violet-600 bg-violet-600 text-white shadow-sm"
                  : "border-violet-300 bg-violet-50 text-violet-950 hover:border-violet-600 hover:bg-violet-100",
              ].join(" ")}
            >
              <span className="font-mono text-[9px] opacity-75">
                {stage === item.id ? "正在查看" : "点击查看"} · {item.number}
              </span>
              <strong className="mt-0.5 block text-xs">{item.action}</strong>
              <span className="mt-1 block text-[9px] opacity-75">{humanShape(item.id, result)}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="rounded-2xl border border-line bg-stone-50 p-3">
        <div className="flex items-start justify-between gap-2">
          <div>
            <p className="font-mono text-[9px] uppercase tracking-wider text-violet-700">
              {selectedStage.technical}
            </p>
            <p className="mt-0.5 text-sm font-semibold">{selectedStage.plain}</p>
            <p className="mt-0.5 text-[10px] text-ink-muted">
              先读成人话：{humanShape(stage, result)}。研究记法：{shapeFor(stage, result)}。
            </p>
          </div>
          <span className="shrink-0 rounded-full bg-white px-2 py-1 font-mono text-[9px] text-ink-muted">
            当前第 {position + 1} 行
          </span>
        </div>

        <div className="mt-3">
          <p className="mb-1 text-[10px] text-ink-muted">点一个位置，查看整张表中的那一行：</p>
          <div className="flex gap-1 overflow-x-auto pb-1">
            {result.tokens.map((token, index) => {
              const isUsed =
                mode === "inference"
                  ? index === result.tokens.length - 1
                  : index < result.tokens.length - 1;
              return (
                <button
                  key={`${token.token}-${index}`}
                  type="button"
                  onClick={() => setChosenPosition(index)}
                  className={[
                    "min-w-10 rounded-lg border px-1.5 py-1.5 text-center",
                    index === position
                      ? "border-violet-500 bg-violet-600 text-white"
                      : isUsed
                        ? "border-amber-300 bg-amber-50"
                        : "border-line bg-white text-ink-muted",
                  ].join(" ")}
                >
                  <span className="block text-xs font-semibold">{token.text}</span>
                  <span className="block font-mono text-[8px] opacity-70">#{token.id}</span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="mt-3">
          {stage === "tokens" && (
            <div className="rounded-xl bg-ink px-3 py-2.5 text-paper">
              <p className="font-mono text-[10px] text-stone-400">{result.tokens.length} 个位置，各有 1 个整数编号</p>
              <p className="mt-1 break-all font-mono text-xs">
                [{result.tokens.map((token) => token.id).join(", ")}]
              </p>
              <p className="mt-2 text-[10px] leading-relaxed text-stone-300">
                编号来自本模型的 {tinyModelPack.config.vocab_size} 项词表：
                {tinyModelPack.tokenizer.corpusUniqueCharacters} 个训练语料中的不同字符 + 3 个特殊 Token。
              </p>
              {!result.tokens[position]!.known && (
                <p className="mt-2 text-[10px] text-amber-300">该字符不在小词表中，已映射到 &lt;UNK&gt;。</p>
              )}
            </div>
          )}
          {stage === "embeddings" && (
            <VectorStrip values={result.embeddings[position]!} token={result.tokens[position]!.text} />
          )}
          {stage === "hidden" && (
            <div className="space-y-2">
              <VectorStrip values={result.hidden[position]!} token={result.tokens[position]!.text} />
              <p className="rounded-lg bg-blue-50 px-2.5 py-2 text-[10px] leading-relaxed text-blue-950">
                仍然是每行 24 个数。区别是这些数已经穿过 1 个 Transformer block；块内的因果注意力和前馈网络让当前行可以带上左边前文的信息。
              </p>
            </div>
          )}
          {stage === "logits" && (
            <div className="space-y-1.5">
              {ranked.map((item, index) => (
                <div key={item.id} className="grid grid-cols-[1.5rem_3.5rem_1fr_3.2rem] items-center gap-1 text-[10px]">
                  <span className="font-mono text-ink-muted">{index + 1}</span>
                  <span className="font-semibold">{item.token}</span>
                  <span className="h-2 overflow-hidden rounded-full bg-stone-200">
                    <span
                      className="block h-full rounded-full bg-violet-500"
                      style={{ width: `${Math.max(1, item.probability * 100)}%` }}
                    />
                  </span>
                  <span className="text-right font-mono">{(item.probability * 100).toFixed(1)}%</span>
                </div>
              ))}
              <p className="pt-1 text-[9px] leading-relaxed text-ink-muted">
                这一行实际有 {tinyModelPack.config.vocab_size} 个 logits。为了能看清，这里只展开概率最高的 5 项。
              </p>
            </div>
          )}
        </div>
      </div>

      <div className="rounded-xl border-l-2 border-orange-400 bg-orange-50 px-3 py-2.5 text-xs leading-relaxed text-orange-950">
        {mode === "inference" ? (
          <p>
            <strong>推理时：</strong>生成程序只取最后位置的 {tinyModelPack.config.vocab_size} 个 logits 来选下一块；已经学好的参数不改变。
          </p>
        ) : (
          <p>
            <strong>训练时会这样使用：</strong>位置“{result.tokens[position]!.text}”的预测与右边实际出现的
            {expectedToken ? `“${expectedToken}”` : "下一块"}比较。注意：你现在只是在查看这种对应关系，页面没有执行反向传播。
          </p>
        )}
      </div>
    </div>
  );
}

export function ForwardPassPlayground() {
  const [lab, setLab] = useState<Lab>("forward");

  return (
    <PlaygroundPanel
      purpose="先确认模型真的从哪里来，再拆开它此刻执行的一次真实计算。"
      steps={[
        "第一次来，先点“它真的训练过吗？”。",
        "回到“拆一次真实计算”，点击四个紫色按钮。",
        "最后切换训练/推理的使用方式，别把两段时间混在一起。",
      ]}
    >
      <div className="grid grid-cols-2 gap-2">
        <button
          type="button"
          onClick={() => setLab("forward")}
          className={[
            "rounded-xl border-2 px-3 py-2.5 text-left",
            lab === "forward"
              ? "border-violet-600 bg-violet-600 text-white"
              : "border-line bg-white text-ink-muted",
          ].join(" ")}
        >
          <span className="font-mono text-[9px] opacity-70">现在</span>
          <strong className="block text-xs">拆一次真实计算</strong>
        </button>
        <button
          type="button"
          onClick={() => setLab("origin")}
          className={[
            "rounded-xl border-2 px-3 py-2.5 text-left",
            lab === "origin"
              ? "border-emerald-600 bg-emerald-600 text-white"
              : "border-emerald-300 bg-emerald-50 text-emerald-950",
          ].join(" ")}
        >
          <span className="font-mono text-[9px] opacity-70">之前</span>
          <strong className="block text-xs">它真的训练过吗？</strong>
        </button>
      </div>

      {lab === "forward" ? <ForwardInspector /> : <TrainingOrigin />}
    </PlaygroundPanel>
  );
}
