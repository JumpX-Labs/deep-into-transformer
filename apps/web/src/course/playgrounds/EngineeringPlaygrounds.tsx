import { useMemo, useState } from "react";
import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import { fmt } from "@/lib/format";
import { runTinyCausalLm, tinyModelPack, topTokens } from "@/lib/tinyCausalLm";

export function TrainTinyPlayground() {
  const history = tinyModelPack.training.history;
  const [index, setIndex] = useState(0);
  const point = history[index]!;

  return (
    <PlaygroundPanel
      purpose="回放 Python 真实训练留下的日志与出生证明。此页面没有 backward，也不会声称正在训练；下方命令才会重新执行 2,200 步训练。"
      steps={["拖动记录点比较训练与验证 Loss。", "核对数据、目标、优化器和复现命令。"]}
    >
      <BirthCertificate />
      <label className="block text-xs font-semibold">日志记录点 · step {point.step}<input type="range" min={0} max={history.length - 1} step={1} value={index} onChange={(event) => setIndex(Number(event.target.value))} className="mt-2 w-full accent-violet-600" /></label>
      <div className="grid grid-cols-2 gap-3"><Metric title="Train loss" value={fmt(point.trainLoss, 4)} /><Metric title="Validation loss" value={fmt(point.validationLoss, 4)} /></div>
      <pre className="overflow-x-auto rounded-xl bg-ink px-3 py-3 font-mono text-[10px] text-paper">{tinyModelPack.training.reproduceCommand}</pre>
      <p className="rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-900">日志只在若干 step 采样保存，不是每一步；验证文本从不参与 optimizer update。</p>
    </PlaygroundPanel>
  );
}

export function TrainLogPlayground() {
  const history = tinyModelPack.training.history;
  const bestIndex = history.reduce((best, point, index) => point.validationLoss < history[best]!.validationLoss ? index : best, 0);
  const [selected, setSelected] = useState(bestIndex);
  const point = history[selected]!;
  const perplexity = Math.exp(point.validationLoss);

  return (
    <PlaygroundPanel purpose="在真实日志记录点中按验证 Loss 选择 checkpoint；这里是在做选择，不会伪造不存在的中间权重文件。">
      <div className="space-y-2">{history.map((row, index) => <button key={row.step} type="button" onClick={() => setSelected(index)} className={`grid w-full grid-cols-[4rem_1fr_1fr] gap-2 rounded-lg border px-3 py-2 text-left text-xs ${selected === index ? "border-violet-600 bg-violet-50" : "border-line bg-white"}`}><span className="font-mono">{row.step}</span><span>train {fmt(row.trainLoss, 3)}</span><span>val {fmt(row.validationLoss, 3)}{index === bestIndex ? " · 最低" : ""}</span></button>)}</div>
      <div className="grid grid-cols-2 gap-3"><Metric title="所选 validation loss" value={fmt(point.validationLoss, 4)} /><Metric title="Validation PPL = eᴸ" value={perplexity > 9999 ? "> 9,999" : fmt(perplexity, 1)} /></div>
      <p className="rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-900">最终导出的是 step 2,199 权重；日志显示验证最优记录更早。因为脚本没有保存每个记录点的权重，页面不会假装能切换到那些 checkpoint 做 forward。</p>
    </PlaygroundPanel>
  );
}

export function ModelPackPlayground() {
  const [section, setSection] = useState<"manifest" | "config" | "tokenizer" | "training" | "weights" | "validation">("manifest");
  const summaries = {
    manifest: tinyModelPack.manifest,
    config: tinyModelPack.config,
    tokenizer: {type: tinyModelPack.tokenizer.type, vocabSize: tinyModelPack.tokenizer.tokens.length, specialTokens: tinyModelPack.tokenizer.specialTokens},
    training: {task: tinyModelPack.training.task, optimizer: tinyModelPack.training.optimizer, learningRate: tinyModelPack.training.learningRate, sourceLines: tinyModelPack.training.corpus.length, trainLines: tinyModelPack.training.trainCorpus.length, validationLines: tinyModelPack.training.validationCorpus.length, reproduceCommand: tinyModelPack.training.reproduceCommand},
    weights: {tokenEmbedding: `[${tinyModelPack.weights.tokenEmbedding.length}, ${tinyModelPack.weights.tokenEmbedding[0]!.length}]`, qWeight: `[${tinyModelPack.weights.qWeight.length}, ${tinyModelPack.weights.qWeight[0]!.length}]`, fc1Weight: `[${tinyModelPack.weights.fc1Weight.length}, ${tinyModelPack.weights.fc1Weight[0]!.length}]`, lmHeadWeight: `[${tinyModelPack.weights.lmHeadWeight.length}, ${tinyModelPack.weights.lmHeadWeight[0]!.length}]`},
    validation: tinyModelPack.validation.map((probe) => ({prefix: probe.prefix, top: probe.top5[0]?.token})),
  };

  return (
    <PlaygroundPanel purpose="直接读取当前网页已经加载的真实 JSON Model Pack；目录、字段和 Shape 都来自文件，不是手画示意。">
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">{(Object.keys(summaries) as Array<keyof typeof summaries>).map((key) => <button key={key} type="button" onClick={() => setSection(key)} className={`rounded-lg border px-3 py-2 font-mono text-xs ${section === key ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>{key}/</button>)}</div>
      <pre className="max-h-96 overflow-auto rounded-xl bg-ink px-3 py-3 font-mono text-[10px] leading-relaxed text-paper">{JSON.stringify(summaries[section], null, 2)}</pre>
      <p className="text-xs text-ink-muted">完整权重数组没有在面板中全部打印，避免几万数字淹没结构；forward 读取的仍是完整数组。</p>
    </PlaygroundPanel>
  );
}

export function ExplainerPackPlayground() {
  const [probeIndex, setProbeIndex] = useState(0);
  const probe = tinyModelPack.validation[probeIndex]!;
  const result = runTinyCausalLm(probe.prefix);
  const jsTop = topTokens(result);
  const jsLogits = result.logits.at(-1)!;
  const maximumError = Math.max(...jsLogits.map((value, index) => Math.abs(value - probe.lastLogits[index]!)));
  const idsMatch = result.tokens.map((token) => token.id).join(",") === probe.inputIds.join(",");
  const topMatch = jsTop.map((row) => row.token).join("") === probe.top5.map((row) => row.token).join("");

  return (
    <PlaygroundPanel purpose="浏览器独立重算 forward，再与训练脚本导出时保存的 PyTorch IDs、logits 与 top-5 对拍。">
      <div className="flex flex-wrap gap-2">{tinyModelPack.validation.map((item, index) => <button key={item.prefix} type="button" onClick={() => setProbeIndex(index)} className={`rounded-lg border px-3 py-2 text-xs ${probeIndex === index ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>{item.prefix}</button>)}</div>
      <div className="grid gap-3 sm:grid-cols-3"><StatusCard title="Token IDs" ok={idsMatch} value={idsMatch ? "完全一致" : "不一致"} /><StatusCard title="Top-5 顺序" ok={topMatch} value={topMatch ? "完全一致" : "不一致"} /><StatusCard title="最大 logit 绝对误差" ok={maximumError < 1e-4} value={maximumError.toExponential(2)} /></div>
      <div className="grid gap-3 sm:grid-cols-2"><TokenList title="Python reference" rows={probe.top5} /><TokenList title="Browser forward" rows={jsTop} /></div>
    </PlaygroundPanel>
  );
}

export function DataCardPlayground() {
  const fields = [
    ["用途", "拆解 next-token training 与 forward；不用于声明中文能力"],
    ["来源", "课程作者自写的 34 行教学文本"],
    ["许可", "course-owned teaching artifact"],
    ["规模", `34 行；${tinyModelPack.tokenizer.corpusUniqueCharacters} 个不同字符`],
    ["划分", `${tinyModelPack.manifest.trainingLines} 行训练，${tinyModelPack.manifest.validationLines} 行验证，无独立测试集`],
    ["处理", "字符级编码；保留中文标点；模板重复未做近似去重"],
    ["已知局限", "数据极少、生日模板占比高、领域单一、验证集噪声大"],
    ["隐私", "不含真实个人资料；人名为教学占位"],
  ];
  const [selected, setSelected] = useState(0);
  return (
    <PlaygroundPanel purpose="查看课程真实语料的最小数据卡。选择字段只改变展开说明，不会把缺失信息自动补成合规结论。">
      <div className="space-y-2">{fields.map(([label, value], index) => <button key={label} type="button" onClick={() => setSelected(index)} className={`w-full rounded-xl border px-3 py-3 text-left ${selected === index ? "border-violet-600 bg-violet-50" : "border-line bg-white"}`}><strong className="text-xs text-ink">{label}</strong><span className="mt-1 block text-xs leading-relaxed text-ink-muted">{value}</span></button>)}</div>
      <p className="rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-900">当前最重要风险：{fields[selected]![0]} · {fields[selected]![1]}</p>
    </PlaygroundPanel>
  );
}

const BPE_CORPUS = ["生日快乐", "生日蛋糕", "祝你生日快乐"];
type Segmented = string[][];

function pairCounts(corpus: Segmented) {
  const counts = new Map<string, {left: string; right: string; count: number}>();
  for (const line of corpus) for (let index = 0; index < line.length - 1; index += 1) {
    const left = line[index]!; const right = line[index + 1]!; const key = `${left}\u0000${right}`;
    const existing = counts.get(key); counts.set(key, {left, right, count: (existing?.count ?? 0) + 1});
  }
  return [...counts.values()].sort((a,b) => b.count - a.count || `${a.left}${a.right}`.localeCompare(`${b.left}${b.right}`));
}

function mergePair(corpus: Segmented, left: string, right: string): Segmented {
  return corpus.map((line) => { const output: string[] = []; for (let index = 0; index < line.length;) { if (line[index] === left && line[index + 1] === right) { output.push(left + right); index += 2; } else { output.push(line[index]!); index += 1; } } return output; });
}

export function BpeLabPlayground() {
  const initial = useMemo(() => BPE_CORPUS.map((line) => Array.from(line)), []);
  const [corpus, setCorpus] = useState<Segmented>(initial);
  const [merges, setMerges] = useState<string[]>([]);
  const pairs = pairCounts(corpus);
  const best = pairs[0];
  const vocabulary = [...new Set(corpus.flat())].sort();
  const merge = () => { if (!best) return; setCorpus((value) => mergePair(value, best.left, best.right)); setMerges((value) => [...value, `${best.left} + ${best.right} → ${best.left}${best.right}`]); };

  return (
    <PlaygroundPanel purpose="现场运行一个从字符开始的 BPE merge 学习循环：重新计数当前相邻 pair、合并最高频项，再继续统计。">
      <div className="space-y-2">{corpus.map((line, index) => <div key={index} className="flex flex-wrap gap-1 rounded-lg border border-line bg-white p-2">{line.map((token, tokenIndex) => <span key={tokenIndex} className="rounded bg-violet-100 px-2 py-1 font-mono text-xs text-violet-900">{token}</span>)}</div>)}</div>
      {best && <p className="text-xs text-ink-muted">当前最高频 pair：<strong className="text-ink">{best.left} + {best.right}</strong> · {best.count} 次</p>}
      <div className="flex gap-2"><button type="button" disabled={!best} onClick={merge} className="rounded-lg bg-violet-700 px-3 py-2 text-sm font-semibold text-white disabled:opacity-40">合并当前最高频 pair</button><button type="button" onClick={() => {setCorpus(initial); setMerges([]);}} className="rounded-lg border border-line px-3 py-2 text-sm">重置 BPE</button></div>
      <div className="grid gap-3 sm:grid-cols-2"><InfoBox title={`当前词表 · ${vocabulary.length} 项`} body={vocabulary.join(" · ")} /><InfoBox title={`已学 merge · ${merges.length} 条`} body={merges.length ? merges.join("\n") : "还没有合并规则"} /></div>
      <p className="text-[10px] text-ink-muted">这是完整可运行的最小 BPE 机制，但基础单位采用字符以便观察；生产 tokenizer 常使用 byte 与更大语料。</p>
    </PlaygroundPanel>
  );
}

export function TrainMediumPlayground() {
  const scenarios = [
    {id:"overfit", title:"真实记录 · 过拟合", real:true, signal:"train loss 下降，validation loss 从 4.34 持续升到 7.42", inspect:"数据规模与重复、模型容量、early stopping、划分方式"},
    {id:"nan", title:"诊断情景 · Loss 变 NaN", real:false, signal:"loss/grad norm 突然非有限值", inspect:"学习率、混合精度溢出、除零、输入异常；先定位首次非有限 step"},
    {id:"oom", title:"诊断情景 · OOM", real:false, signal:"分配激活或 optimizer state 时显存不足", inspect:"序列长度、micro-batch、gradient checkpointing、精度与并行"},
    {id:"shift", title:"诊断情景 · 标签错位", real:false, signal:"loss 可能缓慢下降，但生成学习复制当前 Token 或固定偏移", inspect:"直接打印 input/target 对齐样本，不先盲调学习率"},
  ];
  const [selected, setSelected] = useState(0); const scenario = scenarios[selected]!;
  return <PlaygroundPanel purpose="把课程真实过拟合日志与明确标注的诊断情景分开；后者是故障推演，不冒充本次训练日志。"><div className="grid grid-cols-2 gap-2">{scenarios.map((item,index) => <button key={item.id} type="button" onClick={() => setSelected(index)} className={`rounded-lg border px-3 py-2 text-left text-xs ${selected === index ? "border-violet-700 bg-violet-700 text-white" : "border-line bg-white"}`}>{item.title}</button>)}</div><div className={`rounded-xl border p-4 ${scenario.real ? "border-emerald-300 bg-emerald-50" : "border-amber-300 bg-amber-50"}`}><p className="text-[10px] font-semibold uppercase">{scenario.real ? "来自本模型训练日志" : "教学诊断情景 · 非本次真实事件"}</p><h3 className="mt-2 text-sm font-semibold">可见信号</h3><p className="mt-1 text-xs leading-relaxed">{scenario.signal}</p><h3 className="mt-3 text-sm font-semibold">下一步检查</h3><p className="mt-1 text-xs leading-relaxed">{scenario.inspect}</p></div></PlaygroundPanel>;
}

export function ZhPipelinePlayground() {
  const stages = [
    {title:"数据与数据卡", artifact:`34 行来源记录 → ${tinyModelPack.manifest.trainingLines} train / ${tinyModelPack.manifest.validationLines} validation`, evidence:"training.corpus + trainCorpus + validationCorpus"},
    {title:"Tokenizer", artifact:`character vocab · ${tinyModelPack.config.vocab_size} 项`, evidence:"tokenizer.tokens + specialTokens"},
    {title:"样本与 batch", artifact:"input/target 错开一格 · batch size 24", evidence:"train/tiny_causal_lm.py"},
    {title:"训练与评估", artifact:`AdamW · ${tinyModelPack.manifest.trainingSteps} steps · train/val logs`, evidence:"training.history"},
    {title:"导出 Model Pack", artifact:`${tinyModelPack.manifest.parameterCount.toLocaleString()} 参数 + config + provenance`, evidence:"tinyZhChar13k.json"},
    {title:"浏览器对拍", artifact:"IDs / hidden / logits / top-5", evidence:`${tinyModelPack.validation.length} 个 validation probes`},
  ]; const [selected,setSelected]=useState(0); const stage=stages[selected]!;
  return <PlaygroundPanel purpose="把当前仓库真实 artifact 接成流水线。每个按钮都显示本项目中的输入输出证据，不是空流程图。"><div className="space-y-2">{stages.map((item,index) => <button key={item.title} type="button" onClick={() => setSelected(index)} className={`flex w-full items-center gap-3 rounded-xl border px-3 py-3 text-left ${selected === index ? "border-violet-600 bg-violet-50" : "border-line bg-white"}`}><span className="flex h-7 w-7 items-center justify-center rounded-full bg-violet-700 text-xs font-semibold text-white">{index+1}</span><span><strong className="block text-xs">{item.title}</strong><span className="mt-0.5 block text-[10px] text-ink-muted">{item.artifact}</span></span></button>)}</div><div className="rounded-xl bg-ink p-4 text-paper"><p className="text-[10px] text-slate-300">当前证据</p><p className="mt-1 font-mono text-xs">{stage.evidence}</p></div></PlaygroundPanel>;
}

function BirthCertificate() { return <div className="grid grid-cols-2 gap-2 text-xs"><InfoBox title="模型" body={`${tinyModelPack.manifest.kind}\n${tinyModelPack.manifest.parameterCount.toLocaleString()} 参数`} /><InfoBox title="数据" body={`${tinyModelPack.manifest.trainingLines} train + ${tinyModelPack.manifest.validationLines} validation`} /><InfoBox title="训练目标" body={tinyModelPack.training.task} /><InfoBox title="优化" body={`${tinyModelPack.training.optimizer} · lr ${tinyModelPack.training.learningRate}`} /></div>; }
function Metric({title,value}:{title:string;value:string}) { return <div className="rounded-xl border border-line bg-white p-3"><p className="text-[10px] text-ink-muted">{title}</p><p className="mt-1 font-mono text-lg font-semibold text-violet-800">{value}</p></div>; }
function StatusCard({title,ok,value}:{title:string;ok:boolean;value:string}) { return <div className={`rounded-xl border p-3 ${ok ? "border-emerald-300 bg-emerald-50" : "border-rose-300 bg-rose-50"}`}><p className="text-[10px] text-ink-muted">{title}</p><p className="mt-1 font-mono text-xs font-semibold">{ok ? "✓ " : "✗ "}{value}</p></div>; }
function TokenList({title,rows}:{title:string;rows:Array<{token:string;probability:number}>}) { return <div className="rounded-xl border border-line bg-white p-3"><p className="text-xs font-semibold">{title}</p><p className="mt-2 font-mono text-[10px] leading-relaxed text-ink-muted">{rows.map((row) => `${row.token} ${fmt(row.probability*100,3)}%`).join(" · ")}</p></div>; }
function InfoBox({title,body}:{title:string;body:string}) { return <div className="rounded-xl border border-line bg-white p-3"><p className="text-xs font-semibold">{title}</p><p className="mt-1 whitespace-pre-line break-words text-[10px] leading-relaxed text-ink-muted">{body}</p></div>; }
