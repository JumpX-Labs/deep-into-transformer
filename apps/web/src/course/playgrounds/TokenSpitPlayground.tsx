import { useMemo, useState } from "react";
import { PlaygroundPanel } from "@/components/course/PlaygroundPanel";
import { fmt } from "@/lib/format";
import { encodeForTinyModel, runTinyCausalLm, tinyModelPack } from "@/lib/tinyCausalLm";

type Lab = "tokenize" | "predict" | "training";
const LABS: Array<{id:Lab;index:string;label:string}> = [
  {id:"tokenize",index:"01",label:"拆文字"},
  {id:"predict",index:"02",label:"猜下一块"},
  {id:"training",index:"03",label:"训练现场"},
];
const INPUT_PRESETS = ["祝你生日快乐。", "机器正在学习文字。", "我正在学习自然语言处理。", "词表外🎂字符"];
const PREDICTION_PRESETS = ["祝你生日快", "机器正在学", "语言模型输出一排"];

export function TokenSpitPlayground() {
  const [lab,setLab]=useState<Lab>("tokenize");
  const [input,setInput]=useState(INPUT_PRESETS[0]!);
  const [generated,setGenerated]=useState(PREDICTION_PRESETS[0]!);
  const [temperature,setTemperature]=useState(1);
  const [steps,setSteps]=useState<string[]>([]);
  const [trainingLineIndex,setTrainingLineIndex]=useState(0);
  const [targetPosition,setTargetPosition]=useState(5);

  const encoded=useMemo(()=>encodeForTinyModel(input),[input]);
  const live=useMemo(()=>predictionRows(generated,temperature),[generated,temperature]);
  const trainingLine=tinyModelPack.training.trainCorpus[trainingLineIndex]!;
  const trainingChars=Array.from(trainingLine);
  const safePosition=Math.min(targetPosition,trainingChars.length-1);
  const trainingPrefix=trainingChars.slice(0,safePosition).join("");
  const trainingTarget=trainingChars[safePosition]!;
  const trainingRows=useMemo(()=>predictionRows(trainingPrefix,1),[trainingPrefix]);
  const targetRow=trainingRows.find((row)=>row.token===trainingTarget);
  const targetProbability=targetRow?.probability??0;
  const loss=-Math.log(Math.max(targetProbability,Number.EPSILON));

  const choosePrefix=(value:string)=>{setGenerated(value);setSteps([]);};
  const runStep=(mode:"greedy"|"sample")=>{
    const chosen=mode==="greedy"?live[0]:sample(live);
    if(!chosen)return;
    setGenerated((value)=>value+chosen.token);
    setSteps((value)=>[...value,`${chosen.token} · ${fmt(chosen.probability*100,2)}%`]);
  };

  return <PlaygroundPanel
    purpose="同一台真实 tiny Transformer，依次运行它的字符 tokenizer、浏览器 forward、softmax 与训练样本 Loss。参数已经训练完成；本面板不会假装在更新权重。"
    steps={["先看真实 Token 与 ID。","再让冻结模型逐 Token 生成。","最后把时间切到训练视角，查看真实训练文本怎样提供目标。"]}
  >
    <nav className="grid grid-cols-3 gap-1 rounded-xl bg-stone-100 p-1">{LABS.map((item)=><button key={item.id} type="button" onClick={()=>setLab(item.id)} className={`rounded-lg px-2 py-2 text-left ${lab===item.id?'bg-white text-ink shadow-sm':'text-ink-muted'}`}><span className="block font-mono text-[9px] text-violet-600">LAB {item.index}</span><span className="text-xs font-semibold">{item.label}</span></button>)}</nav>

    {lab==="tokenize"&&<div className="space-y-4">
      <header><p className="font-mono text-[10px] uppercase tracking-[0.18em] text-violet-700">Real tokenizer · tiny-zh-char-13k</p><h2 className="mt-1 text-base font-semibold">这台模型怎样把文字换成编号？</h2></header>
      <div className="flex flex-wrap gap-1.5">{INPUT_PRESETS.map((value)=><button key={value} type="button" onClick={()=>setInput(value)} className="rounded-full border border-line bg-white px-2.5 py-1 text-[11px] text-ink-muted">{value}</button>)}</div>
      <label className="block text-xs font-medium text-ink-muted">输入任何文字<textarea value={input} onChange={(event)=>setInput(event.target.value)} rows={2} className="mt-1.5 w-full resize-none rounded-xl border border-line bg-white px-3 py-2.5 text-base font-medium" /></label>
      <div className="rounded-2xl border border-line bg-stone-50 p-3"><div className="flex items-center justify-between"><span className="text-[11px] font-semibold text-ink-muted">真实切分结果</span><span className="font-mono text-[10px] text-ink-muted">{encoded.length} tokens（含句首）</span></div><div className="mt-3 flex min-h-16 flex-wrap content-start gap-1.5">{encoded.map((item,index)=><span key={`${item.id}-${index}`} className={`relative rounded-lg border bg-white px-2.5 pb-4 pt-1.5 text-sm font-semibold shadow-sm ${item.known?'border-violet-200':'border-dashed border-amber-400'}`}>{item.text}<span className="absolute inset-x-0 bottom-0.5 text-center font-mono text-[8px] font-normal text-ink-muted">#{item.id}</span></span>)}</div></div>
      <div className="rounded-xl bg-ink px-3 py-2.5 text-paper"><p className="font-mono text-[9px] uppercase tracking-wider text-stone-400">actual model input</p><p className="mt-1 break-all font-mono text-xs">[{encoded.map((item)=>item.id).join(", ")}]</p></div>
      <p className="rounded-xl border-l-2 border-amber-400 bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-950">本模型真的采用一字符一 Token，共 153 项；虚线字符不在词表，会得到 &lt;UNK&gt; 的 ID 2。它只代表这台课程模型，C31 会现场学习 BPE 子词。</p>
      <button type="button" onClick={()=>setLab("predict")} className="w-full rounded-xl bg-violet-700 px-3 py-2 text-sm font-semibold text-white">编号有了，运行真实 forward →</button>
    </div>}

    {lab==="predict"&&<div className="space-y-4">
      <header><p className="font-mono text-[10px] uppercase tracking-[0.18em] text-violet-700">Real inference · frozen weights</p><h2 className="mt-1 text-base font-semibold">模型交出的不是一个答案，是 153 个 logits</h2></header>
      <div className="flex flex-wrap gap-1.5">{PREDICTION_PRESETS.map((value)=><button key={value} type="button" onClick={()=>choosePrefix(value)} className={`rounded-full border px-2.5 py-1 text-[11px] ${generated===value?'border-violet-600 bg-violet-600 text-white':'border-line bg-white text-ink-muted'}`}>{value}</button>)}</div>
      <label className="block text-xs font-medium text-ink-muted">当前前文<input value={generated} onChange={(event)=>{setGenerated(event.target.value);setSteps([]);}} className="mt-1 w-full rounded-xl border border-line bg-white px-3 py-2 text-sm font-semibold" /></label>
      <div className="space-y-2">{live.slice(0,8).map((row,index)=><div key={row.id} className="grid grid-cols-[2rem_1fr_4rem] items-center gap-2 text-xs"><strong>{visible(row.token)}</strong><span className="h-4 overflow-hidden rounded-full bg-stone-100"><span className={`block h-full rounded-full ${index===0?'bg-violet-600':'bg-violet-300'}`} style={{width:`${Math.max(1,row.probability*100)}%`}} /></span><span className="text-right font-mono">{fmt(row.probability*100,2)}%</span></div>)}</div>
      <label className="block rounded-xl border border-line bg-white px-3 py-2 text-xs text-ink-muted"><span className="flex justify-between"><span>解码温度（权重保持冻结）</span><strong className="font-mono text-violet-700">{temperature.toFixed(1)}</strong></span><input type="range" min={0.3} max={1.8} step={0.1} value={temperature} onChange={(event)=>setTemperature(Number(event.target.value))} className="mt-2 w-full accent-violet-600" /></label>
      <div className="grid grid-cols-2 gap-2"><button type="button" onClick={()=>runStep("greedy")} className="rounded-xl bg-ink px-3 py-2 text-xs font-semibold text-white">取最高概率，走一步</button><button type="button" onClick={()=>runStep("sample")} className="rounded-xl border border-violet-300 bg-violet-50 px-3 py-2 text-xs font-semibold text-violet-900">按概率抽一个</button></div>
      {steps.length>0&&<p className="font-mono text-[9px] leading-relaxed text-ink-muted">真实生成轨迹：{steps.join(" · ")}</p>}
      <button type="button" onClick={()=>setLab("training")} className="w-full rounded-xl bg-violet-700 px-3 py-2 text-sm font-semibold text-white">切到训练时间线：目标从哪里来？ →</button>
    </div>}

    {lab==="training"&&<div className="space-y-4">
      <header><p className="font-mono text-[10px] uppercase tracking-[0.18em] text-violet-700">Training view · frozen replay</p><h2 className="mt-1 text-base font-semibold">训练文本的下一位置自动给出目标</h2></header>
      <p className="rounded-lg bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-950">当前页面加载的是训练结束后的冻结参数，只重放“这一位置怎样计算 Loss”；没有执行 backward 或 optimizer update。完整真实训练在 C26。</p>
      <label className="text-xs font-semibold">选择一条真实训练文本<select value={trainingLineIndex} onChange={(event)=>{setTrainingLineIndex(Number(event.target.value));setTargetPosition(1);}} className="mt-1 block w-full rounded-lg border border-line bg-white px-3 py-2">{tinyModelPack.training.trainCorpus.slice(0,8).map((line,index)=><option key={line} value={index}>{line}</option>)}</select></label>
      <label className="block text-xs font-semibold">目标位置 · {safePosition+1} / {trainingChars.length}<input type="range" min={1} max={trainingChars.length-1} value={safePosition} onChange={(event)=>setTargetPosition(Number(event.target.value))} className="mt-2 w-full accent-violet-600" /></label>
      <div className="rounded-2xl border border-line bg-stone-50 p-3 text-sm"><p><span className="text-ink-muted">模型看到：</span><strong>「{trainingPrefix}」</strong></p><p className="mt-2"><span className="text-ink-muted">文本下一位置实际出现：</span><strong className="text-emerald-700">「{trainingTarget}」</strong></p></div>
      <div className="grid gap-2 sm:grid-cols-3"><Metric label="目标 Token ID" value={`#${targetRow?.id??2}`} /><Metric label="冻结模型给它的概率" value={`${fmt(targetProbability*100,3)}%`} /><Metric label="Loss = −ln p" value={fmt(loss,4)} /></div>
      <div className="rounded-xl bg-ink p-3 font-mono text-[11px] leading-6 text-paper"><p className="text-stone-400"># 当前真实 forward 的 top-5</p>{trainingRows.slice(0,5).map((row)=><p key={row.id}>{visible(row.token)} · logit {fmt(row.logit,3)} · p {fmt(row.probability*100,3)}%</p>)}</div>
      <p className="text-xs leading-relaxed text-ink-muted">训练初期同一目标概率可能很低，Loss 很高；每次 update 改变参数后再做 forward，分布才可能改变。这里显示的是最终导出权重，因此模型可能已高度拟合这条训练文本。</p>
    </div>}
  </PlaygroundPanel>;
}

type Row={id:number;token:string;logit:number;probability:number};
function predictionRows(prefix:string,temperature:number):Row[]{const result=runTinyCausalLm(prefix);const logits=result.logits.at(-1)!;const scaled=logits.map((value)=>value/Math.max(temperature,0.05));const maximum=Math.max(...scaled);const exps=scaled.map((value)=>Math.exp(value-maximum));const total=exps.reduce((sum,value)=>sum+value,0);return logits.map((logit,id)=>({id,token:tinyModelPack.tokenizer.tokens[id]!,logit,probability:exps[id]!/total})).sort((a,b)=>b.probability-a.probability);}
function sample(rows:Row[]){let cursor=Math.random();for(const row of rows){cursor-=row.probability;if(cursor<=0)return row;}return rows.at(-1);}
function visible(token:string){return token===" "?"␠":token;}
function Metric({label,value}:{label:string;value:string}){return <div className="rounded-xl border border-line bg-white p-3"><p className="text-[10px] text-ink-muted">{label}</p><p className="mt-1 font-mono text-sm font-semibold text-violet-800">{value}</p></div>;}
