import { useMemo, useState } from "react";
import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import { buildBigram, entropyBits, extractBigramTickets, lastChar, nextProbs, sampleFrom, temperatureDistribution, type BigramTicket } from "@/lib/bigramBirthday";
import { fmt } from "@/lib/format";
import { runTinyCausalLm, tinyModelPack, topTokens } from "@/lib/tinyCausalLm";

function useCourseBigram(corpus = tinyModelPack.training.corpus) {
  return useMemo(() => buildBigram(corpus, tinyModelPack.tokenizer.tokens, tinyModelPack.tokenizer.specialTokens.bos), [corpus]);
}

export function VocabLookupPlayground() {
  const tokens = tinyModelPack.tokenizer.tokens;
  const corpus = tinyModelPack.training.corpus;
  const [lab, setLab] = useState<"build" | "align" | "break">("build");
  const [selectedId, setSelectedId] = useState(10);
  const [query, setQuery] = useState("乐");
  const [misaligned, setMisaligned] = useState(false);
  const selected = tokens[selectedId]!;
  const sourceLines = selected.length === 1 ? corpus.map((line, index) => ({ line, index })).filter(({line}) => line.includes(selected)) : [];
  const lookup = () => { const id = tokens.indexOf(query); setSelectedId(id >= 0 ? id : 2); };
  const start = Math.max(0, Math.min(tokens.length - 9, selectedId - 4));
  const forward = useMemo(() => runTinyCausalLm("祝你生日快"), []);
  const winner = useMemo(() => topTokens(forward, forward.tokens.length - 1, 1)[0]!, [forward]);
  const swapA = tokens.indexOf("乐");
  const swapB = tokens.indexOf("也");
  const decodedWinner = misaligned ? swappedToken(tokens, winner.id, swapA, swapB) : winner.token;
  const encodedHappy = misaligned ? swapB : swapA;

  const chooseToken = (id: number) => {
    setSelectedId(id);
    setQuery(tokens[id]!);
  };

  return <PlaygroundPanel
    purpose="拆开课程模型真实使用的 153 项词表，并观察同一个 ID 怎样把文字、输入矩阵和输出矩阵锁在同一行。"
    steps={[
      "先在“词表怎么造”中查一个 Token，确认 153 项的真实来源。",
      "再打开“两张矩阵”，点击任意行，看相同 ID 同时点亮两张真实参数表。",
      "最后在“故意错一行”中交换两个标签，观察模型为什么会读错、说错。",
    ]}
  >
    <div className="rounded-2xl border-2 border-emerald-300 bg-emerald-50 p-3 text-xs leading-relaxed text-emerald-950">
      <strong className="text-sm">这里没有模拟矩阵。</strong>
      <p className="mt-1">页面只读取已经训练并保存的 <code className="rounded bg-white/70 px-1">tiny-zh-char-13k</code>：词表、Embedding 和 LM Head 都来自同一个 Model Pack。当前是在做冻结参数的推理观察，不会在浏览器里训练或修改模型。</p>
    </div>

    <div className="grid grid-cols-3 gap-1.5">
      {([
        ["build", "1 词表怎么造"],
        ["align", "2 看两张矩阵"],
        ["break", "3 故意错一行"],
      ] as const).map(([id, label]) => <button
        key={id}
        type="button"
        onClick={() => setLab(id)}
        className={`rounded-xl border-2 px-2 py-2 text-[10px] font-semibold transition sm:text-xs ${lab === id ? "border-violet-700 bg-violet-700 text-white" : "border-violet-200 bg-white text-violet-950 hover:border-violet-500"}`}
      >{label}</button>)}
    </div>

    {lab === "build" && <div className="space-y-4">
      <div className="grid grid-cols-3 gap-2"><Metric title="原始文本" value={`${corpus.length} 行`} /><Metric title="不同字符" value={`${tinyModelPack.tokenizer.corpusUniqueCharacters} 个`} /><Metric title="最终词表" value={`${tokens.length} 项`} /></div>
      <div className="grid gap-2 sm:grid-cols-[1fr_auto]"><label className="text-xs font-semibold">输入一个 Token，查它住在第几行<input value={query} onChange={(event) => setQuery(event.target.value)} className="mt-1 w-full rounded-lg border border-line bg-white px-3 py-2 text-sm" /></label><button type="button" onClick={lookup} className="self-end rounded-lg bg-violet-700 px-4 py-2 text-sm font-semibold text-white">查 Token 的 ID</button></div>
      <label className="block text-xs font-semibold">拖动行号，反查这一行住着谁 · #{selectedId}<input type="range" min={0} max={tokens.length - 1} value={selectedId} onChange={(event) => chooseToken(Number(event.target.value))} className="mt-2 w-full accent-violet-600" /></label>
      <div className="rounded-2xl border border-line bg-stone-50 p-3">
        <p className="text-[10px] font-semibold text-ink-muted">固定顺序的词表切片 · 点击任意一行</p>
        <div className="mt-2 space-y-1">{tokens.slice(start,start+9).map((token,index) => {const id=start+index; return <button key={`${token}-${id}`} type="button" onClick={() => chooseToken(id)} className={`grid w-full grid-cols-[4rem_1fr] rounded-lg border px-3 py-2 text-left text-xs ${id===selectedId ? "border-violet-600 bg-violet-50" : "border-line bg-white"}`}><span className="font-mono">#{id}</span><span>{token}</span></button>;})}</div>
      </div>
      <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-3 text-xs leading-relaxed text-emerald-950">
        <p className="font-semibold">#{selectedId}「{selected}」从哪里来？</p>
        <p className="mt-1">{selectedId < 3 ? "它由 tokenizer 规则预留，不来自某一行正文。" : `它先在 34 行语料里出现，再经过“逐字符拆分 → 去重 → 固定排序”，最终排到第 ${selectedId} 行；共有 ${sourceLines.length} 行原文包含它。`}</p>
        {sourceLines.slice(0, 3).map(({line,index}) => <p key={index} className="mt-1 rounded-lg bg-white/70 px-2 py-1 text-[10px]">第 {index + 1} 行 · {line}</p>)}
      </div>
      {selectedId === 2 && query !== "<UNK>" && <p className="rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-950">输入「{query}」不在固定词表中，所以编码时回退到 &lt;UNK&gt; 的 ID 2；词表本身没有因此新增一项。</p>}
      <button type="button" onClick={() => setLab("align")} className="w-full rounded-xl border-2 border-violet-300 bg-violet-50 px-3 py-2 text-sm font-semibold text-violet-950">下一步：用 #{selectedId} 点亮两张矩阵</button>
    </div>}

    {lab === "align" && <div className="space-y-4">
      <section className="rounded-2xl border border-violet-200 bg-violet-50 p-3 text-xs leading-relaxed">
        <p className="font-semibold text-violet-950">词表本身是一列“Token ↔ ID”，不是数值矩阵。</p>
        <p className="mt-1 text-ink-muted">但它给两张数值矩阵规定了共同的行号。点击下方任意行：输入侧和输出侧会一起选中相同 ID，但两行里的 24 个数并不相同，因为它们承担不同工作。</p>
      </section>
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-2 text-center text-xs">
        <div className="rounded-xl border border-line bg-white px-2 py-3"><span className="text-[9px] text-ink-muted">词表地址</span><strong className="mt-1 block">#{selectedId}「{selected}」</strong></div>
        <span className="text-violet-700">→</span>
        <div className="rounded-xl border border-line bg-white px-2 py-3"><span className="text-[9px] text-ink-muted">同时定位</span><strong className="mt-1 block">两张表的第 {selectedId} 行</strong></div>
      </div>
      <MatrixSlice title="输入矩阵 · Token Embedding" subtitle={`第 ${selectedId} 行把“${selected}”变成 24 个内部数字`} matrix={tinyModelPack.weights.tokenEmbedding} tokens={tokens} selectedId={selectedId} onSelect={chooseToken} tone="blue" />
      <div className="rounded-xl border border-blue-200 bg-blue-50 px-3 py-2 text-xs leading-relaxed text-blue-950">输入时，tokenizer 先把“{selected}”编码为 #{selectedId}，模型才读取上面矩阵的第 {selectedId} 行。训练会改变这 24 个数；当前页面只读取它们。</div>
      <MatrixSlice title="输出矩阵 · LM Head" subtitle={`第 ${selectedId} 行负责给词表位置 #${selectedId} 算 logit`} matrix={tinyModelPack.weights.lmHeadWeight} tokens={tokens} selectedId={selectedId} onSelect={chooseToken} tone="orange" />
      <div className="rounded-xl border border-orange-200 bg-orange-50 px-3 py-2 text-xs leading-relaxed text-orange-950">输出时，模型会同时使用全部 153 行给全部候选打分。页面高亮第 {selectedId} 行，只是把其中“{selected}”这一项单独拿出来观察；模型不是先选中“{selected}”才计算。</div>
      <div className="grid grid-cols-2 gap-2"><Metric title="两张矩阵的 shape" value="[153, 24]" /><Metric title={`输出槽 #${selectedId} 的 bias`} value={tinyModelPack.weights.lmHeadBias[selectedId]!.toFixed(3)} /></div>
      <button type="button" onClick={() => setLab("break")} className="w-full rounded-xl border-2 border-violet-300 bg-violet-50 px-3 py-2 text-sm font-semibold text-violet-950">下一步：故意破坏这个对齐</button>
    </div>}

    {lab === "break" && <div className="space-y-4">
      <section className="rounded-2xl border border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
        <p className="font-semibold">反事实实验：只交换词表标签，不动训练好的参数</p>
        <p className="mt-1">我们把 #10「乐」和 #11「也」的标签交换，却故意不交换 Embedding 与 LM Head 的权重行。这不是模型的正常状态，而是用来检验“共同地址为什么重要”。</p>
      </section>
      <button type="button" onClick={() => setMisaligned(value => !value)} className={`w-full rounded-xl border-2 px-4 py-3 text-sm font-semibold ${misaligned ? "border-rose-700 bg-rose-700 text-white" : "border-violet-700 bg-violet-700 text-white"}`}>{misaligned ? "恢复正确对齐" : "交换 #10「乐」和 #11「也」"}</button>
      <div className="grid gap-2 sm:grid-cols-2">
        <AlignmentCard title="输入“乐”" goodId={swapA} currentId={encodedHappy} token={tokens[encodedHappy]!} broken={misaligned} detail={misaligned ? "它会误读原本为“也”训练的 Embedding 第 11 行。" : "它正确读取为“乐”训练的 Embedding 第 10 行。"} />
        <AlignmentCard title="续写“祝你生日快”" goodId={winner.id} currentId={winner.id} token={decodedWinner} broken={misaligned} detail={misaligned ? `真实 forward 的最高分仍在数值槽 #${winner.id}，但错误词表会把它解码成“${decodedWinner}”。` : `真实 forward 的最高分在槽 #${winner.id}，词表把它正确解码成“${winner.token}”。`} />
      </div>
      <div className={`rounded-2xl border-2 px-4 py-4 text-center ${misaligned ? "border-rose-300 bg-rose-50" : "border-emerald-300 bg-emerald-50"}`}>
        <p className="text-[10px] font-semibold text-ink-muted">屏幕最后会显示</p>
        <p className="mt-2 text-2xl font-semibold">祝你生日快<span className={misaligned ? "text-rose-700" : "text-emerald-700"}>{decodedWinner}</span></p>
        <p className="mt-2 text-xs text-ink-muted">数值计算没有变；变的是“第 {winner.id} 格应该翻译成哪个 Token”。</p>
      </div>
      <p className="rounded-xl bg-stone-100 px-3 py-3 text-xs leading-relaxed text-ink-muted">结论：ID 的数值大小没有语言意义，但 ID 的位置关系不能乱。tokenizer 和模型权重必须成套保存、成套加载。</p>
    </div>}
  </PlaygroundPanel>;
}

function swappedToken(tokens: string[], id: number, firstId: number, secondId: number) {
  if (id === firstId) return tokens[secondId]!;
  if (id === secondId) return tokens[firstId]!;
  return tokens[id]!;
}

function matrixWindowIds(selectedId: number, rowCount: number) {
  const start = Math.max(0, Math.min(rowCount - 5, selectedId - 2));
  return Array.from({ length: Math.min(5, rowCount) }, (_, offset) => start + offset);
}

function MatrixSlice({ title, subtitle, matrix, tokens, selectedId, onSelect, tone }: { title: string; subtitle: string; matrix: number[][]; tokens: string[]; selectedId: number; onSelect: (id: number) => void; tone: "blue" | "orange" }) {
  const rows = matrixWindowIds(selectedId, matrix.length);
  const maxAbs = Math.max(...rows.flatMap((id) => matrix[id]!.map(Math.abs)), 0.0001);
  return <section className="rounded-2xl border border-line bg-stone-50 p-3">
    <div className="flex items-start justify-between gap-3"><div><h3 className="text-sm font-semibold">{title}</h3><p className="mt-1 text-[10px] leading-relaxed text-ink-muted">{subtitle}</p></div><span className="shrink-0 rounded-full bg-white px-2 py-1 font-mono text-[9px] text-ink-muted">[{matrix.length}, {matrix[0]!.length}]</span></div>
    <div className="mt-3 overflow-x-auto pb-1">
      <div className="min-w-[31rem] space-y-1">
        <div className="grid grid-cols-[5rem_repeat(24,1fr)] gap-0.5 px-1 font-mono text-[7px] text-ink-muted"><span>行 / 列 →</span>{matrix[0]!.map((_, index) => <span key={index} className="text-center">{index}</span>)}</div>
        {rows.map((id) => <button key={id} type="button" aria-label={`选择词表第 ${id} 行「${tokens[id]}」`} onClick={() => onSelect(id)} className={`grid w-full grid-cols-[5rem_repeat(24,1fr)] gap-0.5 rounded-lg border p-1 text-left transition ${id === selectedId ? "border-violet-600 bg-white ring-1 ring-violet-300" : "border-transparent hover:border-violet-300"}`}>
          <span className="truncate pr-1 font-mono text-[8px]">#{id} {tokens[id]}</span>
          {matrix[id]!.map((value, column) => <span key={column} title={`[${id}, ${column}] = ${value.toFixed(6)}`} className="aspect-square min-h-3 rounded-[2px] border border-white/50" style={{ backgroundColor: matrixCellColor(value, maxAbs, tone) }} />)}
        </button>)}
      </div>
    </div>
    <div className="mt-2 flex flex-wrap items-center gap-2 text-[8px] text-ink-muted">
      <span className={`h-2.5 w-2.5 rounded-[2px] ${tone === "blue" ? "bg-blue-600" : "bg-orange-600"}`} />
      <span>正数</span>
      <span className="h-2.5 w-2.5 rounded-[2px] bg-violet-700" />
      <span>负数</span>
      <span>颜色越深，绝对值越大；悬停格子可看完整数值。</span>
    </div>
    <p className="mt-2 font-mono text-[9px] leading-relaxed text-ink-muted">第 {selectedId} 行前 6 格：[{matrix[selectedId]!.slice(0, 6).map((value) => value.toFixed(3)).join(", ")}, …]</p>
  </section>;
}

function matrixCellColor(value: number, maxAbs: number, tone: "blue" | "orange") {
  const alpha = 0.15 + 0.8 * Math.min(1, Math.abs(value) / maxAbs);
  if (value >= 0) return tone === "blue" ? `rgba(37, 99, 235, ${alpha})` : `rgba(234, 88, 12, ${alpha})`;
  return `rgba(109, 40, 217, ${alpha})`;
}

function AlignmentCard({ title, goodId, currentId, token, broken, detail }: { title: string; goodId: number; currentId: number; token: string; broken: boolean; detail: string }) {
  return <div className={`rounded-2xl border p-3 text-xs leading-relaxed ${broken ? "border-rose-300 bg-rose-50" : "border-emerald-300 bg-emerald-50"}`}>
    <p className="font-semibold">{title}</p>
    <p className="mt-2 font-mono text-[10px]">应对齐 #{goodId} · 当前使用 #{currentId} →「{token}」</p>
    <p className="mt-2 text-ink-muted">{detail}</p>
  </div>;
}

export function CooccurrencePlayground() {
  const model = useCourseBigram();
  const tokens = tinyModelPack.tokenizer.tokens;
  const corpus = tinyModelPack.training.corpus;
  const bos = tinyModelPack.tokenizer.specialTokens.bos;
  const tokenToId = useMemo(() => new Map(tokens.map((token, id) => [token, id])), [tokens]);
  const tickets = useMemo(() => extractBigramTickets(corpus, bos), [corpus, bos]);
  const options = Object.keys(model.rowSum).sort((a,b) => model.rowSum[b]! - model.rowSum[a]!);
  const [lab, setLab] = useState<"split" | "count" | "matrix">("split");
  const [lineIndex, setLineIndex] = useState(0);
  const [previous, setPrevious] = useState("一");
  const [revealed, setRevealed] = useState(0);
  const lineTokens = [bos, ...corpus[lineIndex]!];
  const lineTickets = tickets.filter((ticket) => ticket.lineIndex === lineIndex);
  const selectedTickets = tickets.filter((ticket) => ticket.previous === previous);
  const fullRow = Object.entries(model.counts[previous] ?? {}).sort((left, right) => right[1] - left[1]);
  const partialRow = selectedTickets.slice(0, revealed).reduce<Record<string, number>>((counts, ticket) => {
    counts[ticket.next] = (counts[ticket.next] ?? 0) + 1;
    return counts;
  }, {});
  const currentTicket = revealed > 0 ? selectedTickets[revealed - 1] : undefined;
  const nonZero = Object.entries(model.counts).flatMap(([from, row]) => Object.entries(row).map(([to, count]) => ({ from, to, count, row: tokenToId.get(from), column: tokenToId.get(to) }))).filter((entry): entry is { from: string; to: string; count: number; row: number; column: number } => entry.row !== undefined && entry.column !== undefined);
  const matrixCells = tokens.length * tokens.length;

  const choosePrevious = (value: string) => {
    setPrevious(value);
    setRevealed(0);
  };

  return <PlaygroundPanel
    purpose="把 34 行真实文本拆成 373 张有方向的相邻 Token 票据，再把每张票落进 `[上一 Token ID, 下一 Token ID]` 的计数矩阵。"
    steps={[
      "先拆一行文本，确认每张票只记录紧挨着的两个 Token。",
      "再选一个上一 Token，逐张把真实票据落进它的计数行。",
      "最后缩小查看完整 `[153,153]` 矩阵，理解方向和稀疏性。",
    ]}
  >
    <div className="rounded-2xl border-2 border-emerald-300 bg-emerald-50 p-3 text-xs leading-relaxed text-emerald-950">
      <strong className="text-sm">这里没有概率，也没有神经网络训练。</strong>
      <p className="mt-1">页面只扫描课程的 34 行原文并做整数加法。柱长按“次数”绘制；除以行和、得到概率是 C06 才做的下一步。</p>
    </div>

    <div className="grid grid-cols-3 gap-1.5">
      {([[
        "split", "1 拆相邻票据",
      ], [
        "count", "2 逐票落进表",
      ], [
        "matrix", "3 看完整矩阵",
      ]] as const).map(([id, label]) => <button key={id} type="button" onClick={() => setLab(id)} className={`rounded-xl border-2 px-2 py-2 text-[10px] font-semibold transition sm:text-xs ${lab === id ? "border-violet-700 bg-violet-700 text-white" : "border-violet-200 bg-white text-violet-950 hover:border-violet-500"}`}>{label}</button>)}
    </div>

    {lab === "split" && <div className="space-y-4">
      <div className="grid grid-cols-3 gap-2"><Metric title="原始文本" value={`${corpus.length} 行`} /><Metric title="相邻票据" value={`${tickets.length} 张`} /><Metric title="当前这一行" value={`${lineTickets.length} 张`} /></div>
      <label className="block text-xs font-semibold">选择一行原文 · 第 {lineIndex + 1} 行<input type="range" min={0} max={corpus.length - 1} value={lineIndex} onChange={(event) => setLineIndex(Number(event.target.value))} className="mt-2 block w-full accent-violet-600" /></label>
      <div className="rounded-2xl border border-line bg-stone-50 p-3">
        <p className="text-[10px] font-semibold text-ink-muted">原文</p>
        <p className="mt-1 text-sm font-semibold">{corpus[lineIndex]}</p>
        <p className="mt-3 text-[10px] font-semibold text-ink-muted">先加句首标记，再按相邻位置两两取票</p>
        <div className="mt-2 flex flex-wrap items-center gap-1">
          {lineTokens.map((token, index) => <span key={`${token}-${index}`} className="contents"><span className="rounded-lg border border-line bg-white px-2 py-1.5 text-xs"><strong>{token}</strong><span className="ml-1 font-mono text-[8px] text-ink-muted">#{tokenToId.get(token)}</span></span>{index < lineTokens.length - 1 && <span className="text-violet-600">→</span>}</span>)}
        </div>
      </div>
      <div className="space-y-1.5">
        {lineTickets.map((ticket, index) => <div key={ticket.pairIndex} className="grid grid-cols-[2rem_1fr_auto] items-center gap-2 rounded-xl border border-line bg-white px-3 py-2 text-xs"><span className="font-mono text-[9px] text-ink-muted">票 {index + 1}</span><strong>{ticket.previous} → {ticket.next}</strong><span className="font-mono text-[9px] text-violet-800">C[{tokenToId.get(ticket.previous)}, {tokenToId.get(ticket.next)}] += 1</span></div>)}
      </div>
      <p className="rounded-xl bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-950">一张票只看两个紧邻位置。它没有保存整句话的意思，也不会因为“日”和“生”出现在同一句里，就额外产生“日 → 生”。</p>
      <button type="button" onClick={() => setLab("count")} className="w-full rounded-xl border-2 border-violet-300 bg-violet-50 px-3 py-2 text-sm font-semibold text-violet-950">下一步：把同类票据逐张落进一行</button>
    </div>}

    {lab === "count" && <div className="space-y-4">
      <label className="block text-xs font-semibold">固定“上一 Token”作为行地址<select value={previous} onChange={(event) => choosePrevious(event.target.value)} className="mt-1 block w-full rounded-lg border border-line bg-white px-3 py-2">{options.map((token) => <option key={token}>{token}</option>)}</select></label>
      <div className="rounded-xl border border-violet-200 bg-violet-50 p-3 text-xs leading-relaxed">
        <p className="font-semibold text-violet-950">现在只收集以“{previous}”开头的票</p>
        <p className="mt-1 text-ink-muted">“{previous}”的词表 ID 是 #{tokenToId.get(previous)}，所以所有票都会落在计数矩阵第 {tokenToId.get(previous)} 行；下一 Token 的 ID 决定列号。</p>
      </div>
      <div className="grid grid-cols-3 gap-2"><Metric title="找到的真实票据" value={`${selectedTickets.length} 张`} /><Metric title="已经落表" value={`${revealed} 张`} /><Metric title="当前行和" value={`${Object.values(partialRow).reduce((sum, count) => sum + count, 0)}`} /></div>

      {currentTicket ? <PairEvidence ticket={currentTicket} bos={bos} tokenToId={tokenToId} ticketNumber={revealed} /> : <div className="rounded-2xl border border-dashed border-line bg-stone-50 px-3 py-5 text-center text-xs text-ink-muted">还没有落票。点击下面的“落下下一张真实票据”。</div>}

      <div className="grid grid-cols-3 gap-1.5">
        <button type="button" disabled={revealed === 0} onClick={() => setRevealed(value => Math.max(0, value - 1))} className="rounded-xl border border-line bg-white px-2 py-2 text-xs font-semibold disabled:opacity-40">退回一张</button>
        <button type="button" disabled={revealed >= selectedTickets.length} onClick={() => setRevealed(value => Math.min(selectedTickets.length, value + 1))} className="rounded-xl bg-violet-700 px-2 py-2 text-xs font-semibold text-white disabled:opacity-40">落下下一张真实票据</button>
        <button type="button" onClick={() => setRevealed(selectedTickets.length)} className="rounded-xl border border-violet-300 bg-violet-50 px-2 py-2 text-xs font-semibold text-violet-950">全部落下</button>
      </div>

      <section className="rounded-2xl border border-line bg-white p-3">
        <p className="text-xs font-semibold">计数矩阵第 #{tokenToId.get(previous)} 行 · C(“{previous}”, 下一 Token)</p>
        <div className="mt-3 space-y-2">{fullRow.map(([next, finalCount]) => {
          const count = partialRow[next] ?? 0;
          const maxCount = Math.max(...fullRow.map(([, value]) => value), 1);
          return <div key={next} className="grid grid-cols-[4rem_1fr_4rem] items-center gap-2 text-xs"><strong>{next} <span className="font-mono text-[8px] text-ink-muted">#{tokenToId.get(next)}</span></strong><div className="h-3 rounded-sm bg-line/40"><div className="h-full rounded-sm bg-violet-600 transition-all" style={{width:`${count / maxCount * 100}%`}} /></div><span className="text-right font-mono">{count}{revealed === selectedTickets.length ? ` / ${finalCount}` : " 票"}</span></div>;
        })}</div>
        <p className="mt-3 text-[9px] text-ink-muted">柱长按这一行的最大整数计数缩放，不是百分比。当前没有做 softmax，也没有除以行和。</p>
      </section>
      {revealed === selectedTickets.length && <p className="rounded-xl bg-emerald-50 px-3 py-2 text-xs leading-relaxed text-emerald-950">核对完成：{selectedTickets.length} 张票全部落表，当前行和也是 {model.rowSum[previous]}。每个非零计数都能追回上方的一张或多张原文票据。</p>}
      <button type="button" onClick={() => setLab("matrix")} className="w-full rounded-xl border-2 border-violet-300 bg-violet-50 px-3 py-2 text-sm font-semibold text-violet-950">下一步：把这一行放回完整矩阵</button>
    </div>}

    {lab === "matrix" && <div className="space-y-4">
      <div className="grid grid-cols-2 gap-2"><Metric title="完整 shape" value={`[${tokens.length}, ${tokens.length}]`} /><Metric title="全部格子" value={matrixCells.toLocaleString("zh-CN")} /><Metric title="非零格子" value={`${nonZero.length}`} /><Metric title="非零比例" value={`${(nonZero.length / matrixCells * 100).toFixed(1)}%`} /></div>
      <label className="block text-xs font-semibold">高亮哪一个“上一 Token”行？<select value={previous} onChange={(event) => choosePrevious(event.target.value)} className="mt-1 block w-full rounded-lg border border-line bg-white px-3 py-2">{options.map((token) => <option key={token}>{token}</option>)}</select></label>
      <section className="rounded-2xl border border-line bg-white p-3">
        <div className="flex items-start justify-between gap-2"><div><p className="text-xs font-semibold">153 × 153 完整稀疏计数矩阵</p><p className="mt-1 text-[9px] text-ink-muted">纵轴：上一 Token ID · 横轴：下一 Token ID · 每个深色小格都是至少观察过一次的有方向相邻对</p></div><span className="rounded-full bg-violet-50 px-2 py-1 font-mono text-[9px] text-violet-800">高亮行 #{tokenToId.get(previous)}</span></div>
        <div className="mt-3 flex justify-center">
          <svg viewBox={`0 0 ${tokens.length} ${tokens.length}`} role="img" aria-label={`153 乘 153 稀疏计数矩阵，高亮上一 Token“${previous}”所在行`} className="aspect-square w-full max-w-[24rem] border border-line bg-stone-50" shapeRendering="crispEdges">
            <rect x="0" y={tokenToId.get(previous)} width={tokens.length} height="1" fill="rgba(245, 158, 11, 0.35)" />
            {nonZero.map((entry) => <rect key={`${entry.row}-${entry.column}`} x={entry.column} y={entry.row} width="1" height="1" fill={entry.from === previous ? "#ea580c" : "#6d28d9"}><title>{`C(${entry.from}, ${entry.to}) = ${entry.count}`}</title></rect>)}
          </svg>
        </div>
        <div className="mt-2 flex justify-between text-[8px] text-ink-muted"><span>上一 Token ID 0 → 152</span><span>下一 Token ID 0 → 152</span></div>
      </section>
      <section className="rounded-2xl border border-amber-300 bg-amber-50 p-3 text-xs leading-relaxed text-amber-950">
        <p className="font-semibold">方向不能交换</p>
        <div className="mt-2 grid grid-cols-2 gap-2 text-center"><div className="rounded-xl bg-white/80 px-2 py-3"><span className="font-mono text-[9px]">C(生, 日)</span><strong className="mt-1 block text-xl">{model.counts["生"]?.["日"] ?? 0}</strong></div><div className="rounded-xl bg-white/80 px-2 py-3"><span className="font-mono text-[9px]">C(日, 生)</span><strong className="mt-1 block text-xl">{model.counts["日"]?.["生"] ?? 0}</strong></div></div>
        <p className="mt-2">同样两个 Token，交换前后就换了矩阵格子。当前语料观察到 13 次“生 → 日”，没有观察到“日 → 生”；0 只代表这 34 行没有证据，不代表中文里永远不可能出现。</p>
      </section>
      <p className="rounded-xl bg-stone-100 px-3 py-3 text-xs leading-relaxed text-ink-muted">373 张票只点亮 {nonZero.length} 个格子，完整矩阵约 {(100 - nonZero.length / matrixCells * 100).toFixed(1)}% 仍是 0。这叫稀疏；C06 会先保留这些原始计数，只做一次除法把当前行变成概率。</p>
    </div>}
  </PlaygroundPanel>;
}

function PairEvidence({ ticket, bos, tokenToId, ticketNumber }: { ticket: BigramTicket; bos: string; tokenToId: Map<string, number>; ticketNumber: number }) {
  const tokens = [bos, ...ticket.line];
  return <section className="rounded-2xl border-2 border-violet-300 bg-violet-50 p-3">
    <div className="flex items-start justify-between gap-2"><div><p className="text-[10px] font-semibold text-violet-800">第 {ticketNumber} 张已落下的票 · 原文第 {ticket.lineIndex + 1} 行</p><p className="mt-1 text-xs font-semibold">{ticket.previous} → {ticket.next}</p></div><span className="rounded-full bg-white px-2 py-1 font-mono text-[9px]">C[{tokenToId.get(ticket.previous)}, {tokenToId.get(ticket.next)}] += 1</span></div>
    <div className="mt-3 flex flex-wrap items-center gap-1">{tokens.map((token, index) => <span key={`${token}-${index}`} className={`rounded-lg border px-2 py-1.5 text-xs ${index === ticket.pairIndex ? "border-blue-500 bg-blue-100 text-blue-950" : index === ticket.pairIndex + 1 ? "border-emerald-500 bg-emerald-100 text-emerald-950" : "border-line bg-white text-ink-muted"}`}>{token}</span>)}</div>
    <p className="mt-2 text-[9px] text-ink-muted">蓝色是已经知道的上一 Token，绿色是它后面紧挨着的下一 Token。</p>
  </section>;
}

export function TemperaturePlayground() {
  const model = useCourseBigram();
  const choices = ["一", "乐", "生", "快"].filter((token) => model.rowSum[token]);
  const [lab,setLab]=useState<"choose"|"temperature"|"repeat">("choose");
  const [previous,setPrevious]=useState("一");
  const [temperature,setTemperature]=useState(1);
  const [drawCursor,setDrawCursor]=useState(0);
  const [singleDraws,setSingleDraws]=useState<string[]>([]);
  const [sampleSize,setSampleSize]=useState<1|20|100>(20);
  const [sampleSeed,setSampleSeed]=useState(20260730);
  const [samples,setSamples]=useState<Record<string,number>>({});
  const raw=nextProbs(model,previous);
  const adjusted=temperatureDistribution(raw,temperature);
  const rowTotal=model.rowSum[previous]??0;
  const rawEntropy=entropyBits(raw.map((row)=>row.p));
  const adjustedEntropy=entropyBits(adjusted.map((row)=>row.adjustedP));

  const resetEvidence=()=>{setDrawCursor(0);setSingleDraws([]);setSamples({});};
  const chooseRow=(token:string)=>{setPrevious(token);resetEvidence();};
  const drawOne=()=>{const random=seededRandom(20260730);let value=0;for(let index=0;index<=drawCursor;index+=1)value=random();const token=sampleFrom(raw,1,()=>value);setSingleDraws((items)=>[...items,token]);setDrawCursor((value)=>value+1);};
  const runSamples=()=>{const random=seededRandom(sampleSeed);const counts:Record<string,number>={};for(let index=0;index<sampleSize;index+=1){const token=sampleFrom(raw,temperature,random);counts[token]=(counts[token]??0)+1;}setSamples(counts);};

  return <PlaygroundPanel
    purpose="把 C06 已经算好的 Bigram 模型分布冻结起来，分别实验 greedy、sampling 与 temperature。这里处于推理解码阶段，不会重扫语料或更新计数。"
    steps={["先从同一袋真实票据体验“永远拿第一名”和“按票抽一张”。","再只拧温度，对照原始模型分布与采样分布。","最后抽 1、20、100 次，比较有限实验频率与理论概率。"]}
  >
    <div className="rounded-2xl border-2 border-emerald-300 bg-emerald-50 p-3 text-xs leading-relaxed text-emerald-950"><strong className="text-sm">现在是推理中的解码实验。</strong><p className="mt-1">下方始终复用同一份 34 行语料和同一张 Bigram 计数表。改变按钮、温度或随机种子，都不会修改 <code className="rounded bg-white/70 px-1">count[上一 Token][下一 Token]</code>。</p></div>
    <label className="block text-xs font-semibold">固定模型要查询哪一行？<select value={previous} onChange={(event)=>chooseRow(event.target.value)} className="mt-1 block w-full rounded-lg border border-line bg-white px-3 py-2">{choices.map((token)=><option key={token}>{token}</option>)}</select></label>
    <div className="grid grid-cols-3 gap-2"><Metric title="模型行" value={`“${previous}”`} /><Metric title="原始票数" value={`${rowTotal}`} /><Metric title="非零候选" value={`${raw.length}`} /></div>
    <div className="grid grid-cols-3 gap-1.5">{([['choose','1 两种选法'],['temperature','2 拧温度'],['repeat','3 重复抽样']] as const).map(([id,label])=><button key={id} type="button" onClick={()=>setLab(id)} className={`rounded-xl border-2 px-2 py-2 text-[10px] font-semibold sm:text-xs ${lab===id?'border-violet-700 bg-violet-700 text-white':'border-violet-200 bg-white text-violet-950'}`}>{label}</button>)}</div>

    {lab==='choose'&&<div className="space-y-4">
      <section className="rounded-2xl border border-line bg-white p-3"><p className="text-xs font-semibold">把这一行还原成一袋真实票据</p><div className="mt-3 flex flex-wrap gap-1.5">{raw.flatMap((row)=>Array.from({length:row.count},(_,index)=><span key={`${row.token}-${index}`} className={`flex h-8 w-8 items-center justify-center rounded-full border text-xs font-semibold ${row.token===raw[0]?.token?'border-violet-400 bg-violet-100 text-violet-950':'border-stone-300 bg-stone-100'}`}>{row.token}</span>))}</div><p className="mt-2 text-[10px] text-ink-muted">每个圆片对应 C05 的一张相邻票据。数量多的 Token 更容易被抽中。</p></section>
      <div className="grid grid-cols-2 gap-2"><button type="button" onClick={()=>setSingleDraws((items)=>[...items,raw[0]!.token])} className="rounded-xl border-2 border-violet-700 bg-violet-700 px-3 py-3 text-xs font-semibold text-white">Greedy：拿票最多的</button><button type="button" onClick={drawOne} className="rounded-xl border-2 border-emerald-700 bg-emerald-700 px-3 py-3 text-xs font-semibold text-white">Sampling：蒙眼抽一张</button></div>
      <div className="rounded-2xl border border-line bg-stone-50 p-3"><p className="text-[10px] font-semibold text-ink-muted">实际拿到的 Token</p><div className="mt-2 flex min-h-9 flex-wrap gap-1.5">{singleDraws.length?singleDraws.map((token,index)=><span key={`${token}-${index}`} className="rounded-lg bg-white px-2 py-1 text-sm font-semibold shadow-sm">{token}</span>):<span className="text-xs text-ink-muted">先点击一种选法</span>}</div></div>
      <p className="rounded-xl bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-950">Greedy 只看排名，输入相同就永远拿第一名；sampling 保留整张分布，概率高只是“更容易中”，不是“保证中”。模型分布在两种操作中都没有改变。</p>
      <button type="button" onClick={()=>setLab('temperature')} className="w-full rounded-xl border-2 border-violet-300 bg-violet-50 px-3 py-2 text-sm font-semibold text-violet-950">下一步：不改模型，只改变抽签偏好</button>
    </div>}

    {lab==='temperature'&&<div className="space-y-4">
      <div className="grid grid-cols-3 gap-1.5">{([0.5,1,2] as const).map((value)=><button key={value} type="button" onClick={()=>{setTemperature(value);setSamples({});}} className={`rounded-xl border px-2 py-2 text-xs font-semibold ${temperature===value?'border-violet-700 bg-violet-700 text-white':'border-line bg-white'}`}>T = {value.toFixed(1)}</button>)}</div>
      <label className="block text-xs font-semibold">温度 T = {temperature.toFixed(1)}<input type="range" min={0.2} max={2} step={0.1} value={temperature} onChange={(event)=>{setTemperature(Number(event.target.value));setSamples({});}} className="mt-2 block w-full accent-violet-600" /></label>
      <div className="grid gap-3 sm:grid-cols-2"><DistributionColumn title="模型原始分布 · 冻结" rows={raw.map((row)=>({token:row.token,p:row.p}))} tone="stone" /><DistributionColumn title={`解码采样分布 · T=${temperature.toFixed(1)}`} rows={adjusted.map((row)=>({token:row.token,p:row.adjustedP}))} tone="violet" /></div>
      <div className="grid grid-cols-2 gap-2"><Metric title="原始 entropy" value={`${fmt(rawEntropy,2)} bit`} /><Metric title="调温后 entropy" value={`${fmt(adjustedEntropy,2)} bit`} /></div>
      {raw[0]&&adjusted[0]&&<p className="rounded-xl border border-blue-200 bg-blue-50 px-3 py-2 font-mono text-[10px] leading-relaxed text-blue-950">“{raw[0].token}”：原 {fmt(raw[0].p*100,1)}% → 先算 p^(1/T) → 重新除以全部候选之和 → {fmt(adjusted.find((row)=>row.token===raw[0]!.token)!.adjustedP*100,1)}%</p>}
      <p className="rounded-xl bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-950">低温让分布更尖，entropy 通常下降；高温让分布更平，entropy 通常上升。原始概率为 0 的词根本不在这行里，温度不能把它凭空变成候选。</p>
      <button type="button" onClick={()=>setLab('repeat')} className="w-full rounded-xl border-2 border-violet-300 bg-violet-50 px-3 py-2 text-sm font-semibold text-violet-950">下一步：一次结果能代表概率吗？</button>
    </div>}

    {lab==='repeat'&&<div className="space-y-4">
      <div className="grid grid-cols-3 gap-1.5">{([1,20,100] as const).map((value)=><button key={value} type="button" onClick={()=>{setSampleSize(value);setSamples({});}} className={`rounded-xl border px-2 py-2 text-xs font-semibold ${sampleSize===value?'border-violet-700 bg-violet-700 text-white':'border-line bg-white'}`}>抽 {value} 次</button>)}</div>
      <div className="grid grid-cols-[1fr_auto] gap-2"><button type="button" onClick={runSamples} className="rounded-xl bg-violet-700 px-3 py-3 text-sm font-semibold text-white">按 T={temperature.toFixed(1)} 抽 {sampleSize} 次</button><button type="button" onClick={()=>{setSampleSeed((value)=>value+1);setSamples({});}} className="rounded-xl border border-line bg-white px-3 py-2 text-xs">换随机序列</button></div>
      <p className="text-[10px] text-ink-muted">伪随机种子：{sampleSeed}。同一设置和种子会复现实验；换种子会换一条抽签序列。</p>
      {Object.keys(samples).length>0?<div className="space-y-3">{adjusted.map((row)=>{const count=samples[row.token]??0;const observed=count/sampleSize;return <div key={row.token} className="rounded-xl border border-line bg-white p-2 text-[10px]"><div className="flex justify-between"><strong>{row.token}</strong><span className="font-mono">理论 {fmt(row.adjustedP*100,1)}% · 实际 {count}/{sampleSize} = {fmt(observed*100,1)}%</span></div><div className="mt-1 h-2 rounded bg-stone-100"><div className="h-full rounded bg-violet-600" style={{width:`${observed*100}%`}} /></div></div>})}</div>:<p className="rounded-xl bg-stone-100 px-3 py-3 text-xs text-ink-muted">先选择抽取次数，再运行实验。</p>}
      <p className="rounded-xl bg-emerald-50 px-3 py-2 text-xs leading-relaxed text-emerald-950">一次抽样只是一件随机事件；重复次数增加后，观察频率通常更接近理论概率，但有限次数不要求一模一样。</p>
    </div>}
  </PlaygroundPanel>;
}

export function TableModelCheckpointPlayground() {
  const baseCorpus=tinyModelPack.training.corpus;
  const base=useCourseBigram();
  const [experiment,setExperiment]=useState<"tail"|"data"|"temperature"|"loop">("tail");
  const [completed,setCompleted]=useState<Array<"tail"|"data"|"temperature"|"loop">>([]);
  const [prefixA,setPrefixA]=useState("祝你生日快");
  const [prefixB,setPrefixB]=useState("完全不同的故事快");
  const [tailPrediction,setTailPrediction]=useState<"same"|"different"|null>(null);
  const [dataAdded,setDataAdded]=useState(false);
  const [checkpointTemperature,setCheckpointTemperature]=useState(1);
  const [trajectory,setTrajectory]=useState("祝你生日快");
  const [loopHistory,setLoopHistory]=useState<Array<{previous:string;next:string}>>([]);
  const extraLine="机器快，文字快，";
  const rebuilt=useMemo(()=>buildBigram(dataAdded?[...baseCorpus,extraLine]:baseCorpus,tinyModelPack.tokenizer.tokens,tinyModelPack.tokenizer.specialTokens.bos),[baseCorpus,dataAdded]);
  const rows=nextProbs(base,"快");
  const samplingRows=nextProbs(base,"一");
  const changed=nextProbs(rebuilt,"快");
  const tailA=nextProbs(base,lastChar(prefixA));
  const tailB=nextProbs(base,lastChar(prefixB));
  const actuallySame=distributionSignature(tailA)===distributionSignature(tailB);
  const temperatureRows=temperatureDistribution(samplingRows,checkpointTemperature);
  const next=nextProbs(base,lastChar(trajectory))[0];
  const mark=(id:"tail"|"data"|"temperature"|"loop")=>setCompleted((items)=>items.includes(id)?items:[...items,id]);
  const stepLoop=()=>{if(!next)return;setLoopHistory((items)=>[...items,{previous:lastChar(trajectory),next:next.token}]);setTrajectory((value)=>value+next.token);mark("loop");};

  return <PlaygroundPanel
    purpose="这不是回忆题。先作出预测，再用四个真实反例检验：表的 key 是什么、改数据改了谁、温度改了谁、完整输出在何时形成。"
    steps={["每项实验先判断结果，不要先读结论。","执行操作后，把证据归到“数据 / 模型 / 解码 / 运行轨迹”之一。","四项证据齐全后，再进入可学习参数。"]}
  >
    <div className="rounded-2xl border-2 border-violet-300 bg-violet-50 p-3"><div className="flex items-center justify-between gap-3"><div><p className="text-sm font-semibold text-violet-950">P1 结业证据</p><p className="mt-1 text-[10px] leading-relaxed text-ink-muted">完成不是访问过标签，而是至少执行一次能推翻误解的操作。</p></div><strong className="font-mono text-xl text-violet-800">{completed.length}/4</strong></div><div className="mt-2 grid grid-cols-4 gap-1">{(["tail","data","temperature","loop"] as const).map((id)=><span key={id} className={`h-2 rounded-full ${completed.includes(id)?'bg-emerald-500':'bg-violet-200'}`} />)}</div></div>
    <div className="grid grid-cols-2 gap-2">{([['tail','1 同尾字'],['data','2 改数据'],['temperature','3 改温度'],['loop','4 逐步生成']] as const).map(([id,label])=><button key={id} type="button" onClick={()=>setExperiment(id)} className={`rounded-xl border-2 px-3 py-2 text-xs font-semibold ${experiment===id?'border-violet-700 bg-violet-700 text-white':'border-violet-200 bg-white text-violet-950'}`}>{completed.includes(id)?'✓ ':''}{label}</button>)}</div>

    {experiment==='tail'&&<div className="space-y-4">
      <p className="text-xs font-semibold">预测：下面两段前文会得到相同还是不同的下一 Token 分布？</p>
      <div className="grid gap-2 sm:grid-cols-2"><label className="text-[10px] font-semibold text-ink-muted">前文 A<input value={prefixA} onChange={(event)=>{setPrefixA(event.target.value);setTailPrediction(null);}} className="mt-1 block w-full rounded-lg border border-line bg-white px-3 py-2 text-xs text-ink" /></label><label className="text-[10px] font-semibold text-ink-muted">前文 B<input value={prefixB} onChange={(event)=>{setPrefixB(event.target.value);setTailPrediction(null);}} className="mt-1 block w-full rounded-lg border border-line bg-white px-3 py-2 text-xs text-ink" /></label></div>
      <div className="grid grid-cols-2 gap-2"><button type="button" onClick={()=>{setTailPrediction('same');mark('tail');}} className="rounded-xl bg-violet-700 px-3 py-2 text-xs font-semibold text-white">我猜：完全相同</button><button type="button" onClick={()=>{setTailPrediction('different');mark('tail');}} className="rounded-xl border border-violet-300 bg-violet-50 px-3 py-2 text-xs font-semibold text-violet-950">我猜：会不同</button></div>
      {tailPrediction&&<><div className="grid gap-2 sm:grid-cols-2"><EvidenceDistribution label={`A 查“${lastChar(prefixA)}”行`} rows={tailA} /><EvidenceDistribution label={`B 查“${lastChar(prefixB)}”行`} rows={tailB} /></div><p className={`rounded-xl border px-3 py-3 text-xs leading-relaxed ${tailPrediction===(actuallySame?'same':'different')?'border-emerald-300 bg-emerald-50 text-emerald-950':'border-amber-300 bg-amber-50 text-amber-950'}`}><strong>{actuallySame?'实际结果：两张分布完全相同。':'实际结果：两张分布不同。'}</strong> Bigram 的 key 只有最后一个 Token；完整句子不是表的查询地址。</p></>}
    </div>}

    {experiment==='data'&&<div className="space-y-4">
      <section className="rounded-2xl border border-line bg-stone-50 p-3"><p className="text-[10px] font-semibold text-ink-muted">实验副本新增的一行</p><p className="mt-2 font-mono text-sm">{extraLine}</p><p className="mt-1 text-[10px] text-ink-muted">其中真实新增两张与“快”有关的票：快→， · 快→，。所有字符都已在 153 项词表中。</p></section>
      <button type="button" onClick={()=>{setDataAdded((value)=>!value);mark('data');}} className={`w-full rounded-xl border-2 px-3 py-3 text-sm font-semibold ${dataAdded?'border-rose-700 bg-rose-700 text-white':'border-violet-700 bg-violet-700 text-white'}`}>{dataAdded?'撤销实验行，重新统计 34 行':'加入实验行，重新统计 35 行'}</button>
      <div className="grid gap-2 sm:grid-cols-2"><EvidenceDistribution label="原模型 · 34 行" rows={rows} showCounts /><EvidenceDistribution label={`${dataAdded?'重建后':'等待重建'} · ${dataAdded?'35':'34'} 行`} rows={changed} showCounts /></div>
      <p className="rounded-xl bg-amber-50 px-3 py-3 text-xs leading-relaxed text-amber-950">只有加入数据并重新统计，Bigram count 和原始模型概率才会改变。这一步属于建模阶段；页面只修改实验副本，不会改课程语料文件。</p>
    </div>}

    {experiment==='temperature'&&<div className="space-y-4">
      <p className="text-xs font-semibold">预测：只把“一”这一行的温度从 1 改成 2，`一→个` 的计数会不会改变？</p>
      <div className="grid grid-cols-3 gap-2">{([0.5,1,2] as const).map((value)=><button key={value} type="button" onClick={()=>{setCheckpointTemperature(value);mark('temperature');}} className={`rounded-xl border px-2 py-2 text-xs font-semibold ${checkpointTemperature===value?'border-violet-700 bg-violet-700 text-white':'border-line bg-white'}`}>T={value.toFixed(1)}</button>)}</div>
      <div className="grid gap-2 sm:grid-cols-2"><EvidenceDistribution label="模型原始“一”行 · 始终冻结" rows={samplingRows} showCounts /><EvidenceDistribution label={`解码临时分布 · T=${checkpointTemperature.toFixed(1)}`} rows={temperatureRows.map((row)=>({token:row.token,count:row.count,p:row.adjustedP}))} /></div>
      <div className="grid grid-cols-2 gap-2"><Metric title="模型 count(一,个)" value={`${base.counts['一']?.['个']??0}`} /><Metric title="温度" value={checkpointTemperature.toFixed(1)} /></div>
      <p className="rounded-xl bg-emerald-50 px-3 py-3 text-xs leading-relaxed text-emerald-950">温度只产生一张供本次采样使用的临时分布，不回写语料、count 或原始概率。这一步属于推理解码。</p>
    </div>}

    {experiment==='loop'&&<div className="space-y-4">
      <div className="grid grid-cols-3 gap-2"><Metric title="当前只保存" value="前缀" /><Metric title="当前查表 key" value={`“${lastChar(trajectory)||'—'}”`} /><Metric title="下一候选" value={next?.token??'空行'} /></div>
      <p className="rounded-2xl border border-line bg-stone-50 px-3 py-4 font-mono text-base">{trajectory}</p>
      <button type="button" disabled={!next} onClick={stepLoop} className="w-full rounded-xl bg-violet-700 px-3 py-3 text-sm font-semibold text-white disabled:opacity-40">{next?`只执行一步：查“${lastChar(trajectory)}”行并追加“${next.token}”`:'没有下一行，轨迹停止'}</button>
      {loopHistory.length>0&&<div className="space-y-1.5">{loopHistory.map((step,index)=><div key={`${step.previous}-${index}`} className="grid grid-cols-[3rem_1fr] rounded-xl border border-line bg-white px-3 py-2 text-xs"><span className="text-ink-muted">第 {index+1} 步</span><strong>{step.previous} → {step.next}</strong></div>)}</div>}
      <button type="button" onClick={()=>{setTrajectory('祝你生日快');setLoopHistory([]);}} className="w-full rounded-xl border border-line bg-white px-3 py-2 text-xs font-semibold">清空运行轨迹并重置</button>
      <p className="rounded-xl bg-amber-50 px-3 py-3 text-xs leading-relaxed text-amber-950">表里没有“祝你生日快乐。”这条完整答案。页面只在每次点击时查一行、追加一个 Token；完整输出是运行轨迹，不是一次查询返回的记录。</p>
    </div>}

    {completed.length===4?<section className="rounded-2xl border-2 border-emerald-400 bg-emerald-50 p-4 text-xs leading-relaxed text-emerald-950"><p className="text-sm font-semibold">四项证据齐全</p><p className="mt-2">词表存地址，count table 存相邻次数，probability table 存局部条件分布；解码选择一个 Token，运行循环才逐步形成文本。下一部需要替换的是“精确查一行”的能力上限。</p></section>:<p className="text-xs leading-relaxed text-ink-muted">还差 {4-completed.length} 项证据。完成四项后再回答：它查的究竟是完整答案，还是局部条件分布？</p>}
  </PlaygroundPanel>;
}

function seededRandom(seed:number){let state=seed>>>0;return()=>{state=(1664525*state+1013904223)>>>0;return state/4294967296;};}
function distributionSignature(rows:Array<{token:string;p:number}>){return rows.map((row)=>`${row.token}:${row.p}`).join('|');}
function DistributionColumn({title,rows,tone}:{title:string;rows:Array<{token:string;p:number}>;tone:"stone"|"violet"}){return <section className={`rounded-2xl border p-3 ${tone==='violet'?'border-violet-300 bg-violet-50':'border-line bg-stone-50'}`}><p className="text-xs font-semibold">{title}</p><div className="mt-3 space-y-2">{rows.map((row)=><div key={row.token} className="grid grid-cols-[1.5rem_1fr_3.5rem] items-center gap-2 text-[10px]"><strong>{row.token}</strong><div className="h-2 rounded bg-white"><div className={`h-full rounded ${tone==='violet'?'bg-violet-600':'bg-stone-500'}`} style={{width:`${row.p*100}%`}} /></div><span className="text-right font-mono">{fmt(row.p*100,1)}%</span></div>)}</div></section>;}
function EvidenceDistribution({label,rows,showCounts=false}:{label:string;rows:Array<{token:string;p:number;count:number}>;showCounts?:boolean}){return <section className="rounded-2xl border border-line bg-white p-3"><p className="text-[10px] font-semibold text-ink-muted">{label}</p><div className="mt-2 flex flex-wrap gap-1.5">{rows.length?rows.map((row)=><span key={row.token} className="rounded-full bg-violet-50 px-2 py-1 text-[10px] text-violet-950">{row.token} · {showCounts?`${row.count} 票 / `:''}{fmt(row.p*100,1)}%</span>):<span className="text-[10px] text-rose-700">空行</span>}</div></section>;}
function Metric({title,value}:{title:string;value:string}){return <div className="rounded-xl border border-line bg-white p-3"><p className="text-[10px] text-ink-muted">{title}</p><p className="mt-1 font-mono text-lg font-semibold text-violet-800">{value}</p></div>;}
