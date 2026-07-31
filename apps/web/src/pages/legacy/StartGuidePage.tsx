import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { scaledDotProductAttention } from "@dit/math";
import { StoryBanner } from "@/components/StoryBanner";
import { Term, TermCard } from "@/components/Term";
import { DEMO_K, DEMO_Q, DEMO_V, STORY } from "@/lib/demoData";
import { fmt } from "@/lib/format";
import { GLOSSARY } from "@/lib/glossary";

const STEPS = [
  { id: "human", title: "it 指谁" },
  { id: "mix", title: "三步计算" },
  { id: "qkv", title: "Q / K / V" },
  { id: "try", title: "比例" },
] as const;

export function StartGuidePage() {
  const [step, setStep] = useState(0);
  const [clickedIt, setClickedIt] = useState(false);
  const [queryIndex, setQueryIndex] = useState<number>(STORY.focusIndex);

  const result = useMemo(
    () =>
      scaledDotProductAttention({
        Q: DEMO_Q,
        K: DEMO_K,
        V: DEMO_V,
        mask: "none",
      }),
    [],
  );
  const weights = result.weights[queryIndex]!;

  const go = (delta: number) => {
    setStep((s) => Math.min(STEPS.length - 1, Math.max(0, s + delta)));
  };

  return (
    <div className="mx-auto max-w-2xl space-y-5">
      <StoryBanner
        activeIndex={
          step === 0
            ? clickedIt
              ? STORY.focusTargetIndex
              : STORY.focusIndex
            : step === 3
              ? queryIndex
              : STORY.focusIndex
        }
      />

      <div className="flex gap-1">
        {STEPS.map((s, i) => (
          <button
            key={s.id}
            type="button"
            onClick={() => setStep(i)}
            className={[
              "h-1.5 flex-1 rounded-full transition-colors",
              i <= step ? "bg-accent" : "bg-line",
            ].join(" ")}
            title={s.title}
          />
        ))}
      </div>

      <div className="min-h-[18rem] rounded-2xl border border-line bg-paper-elevated p-6 sm:p-8">
        {step === 0 && (
          <StepHuman clickedIt={clickedIt} onClickIt={() => setClickedIt(true)} />
        )}
        {step === 1 && <StepMix />}
        {step === 2 && <StepQkv />}
        {step === 3 && (
          <StepTry
            queryIndex={queryIndex}
            setQueryIndex={setQueryIndex}
            weights={weights}
          />
        )}
      </div>

      <div className="flex items-center justify-between gap-3">
        <button
          type="button"
          onClick={() => go(-1)}
          disabled={step === 0}
          className="rounded-lg border border-line px-4 py-2 text-sm disabled:opacity-30"
        >
          上一步
        </button>
        {step < STEPS.length - 1 ? (
          <button
            type="button"
            onClick={() => go(1)}
            disabled={step === 0 && !clickedIt}
            className="rounded-lg bg-ink px-5 py-2 text-sm font-medium text-paper disabled:opacity-40"
          >
            {step === 0 && !clickedIt ? "请先点 it" : "下一步"}
          </button>
        ) : (
          <Link
            to="/course/c21"
            className="rounded-lg bg-accent px-5 py-2 text-sm font-medium text-paper"
          >
            进入正式 Self-Attention 课程
          </Link>
        )}
      </div>
    </div>
  );
}

function StepHuman({
  clickedIt,
  onClickIt,
}: {
  clickedIt: boolean;
  onClickIt: () => void;
}) {
  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold sm:text-2xl">it 指的是谁？</h1>
      <p className="text-sm leading-relaxed text-ink-muted">{STORY.why}</p>
      <p className="text-sm text-ink-muted">
        点句子里的{" "}
        <button
          type="button"
          onClick={onClickIt}
          className="rounded bg-query/15 px-1.5 font-semibold text-query underline"
        >
          it
        </button>
      </p>
      {!clickedIt ? (
        <p className="text-sm text-warn">点 it</p>
      ) : (
        <div className="space-y-2 rounded-xl border border-accent/30 bg-accent-soft/50 p-4 text-sm">
          <p>
            → <strong className="text-accent">cat（猫）</strong>
            。累的是猫，睡着的是猫。
          </p>
          <p className="text-ink-muted">
            读 it 时你在<strong className="text-ink">回头看</strong>
            句中其他词，并给 cat 更高权重。下面看模型怎样用计算做同类的事。
          </p>
        </div>
      )}
    </div>
  );
}

function StepMix() {
  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold sm:text-2xl">处理 it 时的三步</h1>
      <p className="text-sm leading-relaxed text-ink-muted">
        每个词是一串数字（
        <Term id="vector" />
        ）：
      </p>
      <ol className="list-decimal space-y-3 pl-5 text-sm leading-relaxed">
        <li>对句中每个词打「该看多少」的分；</li>
        <li>
          拧成总和 100% 的比例（
          <Term id="softmax" />）；
        </li>
        <li>
          按比例混合各词信息进 it——有效时会多掺 <strong>cat</strong>。
        </li>
      </ol>
      <p className="text-sm text-ink-muted">
        名称：<Term id="attention" />；发生在同一句内则称{" "}
        <Term id="selfAttention" />。
      </p>
    </div>
  );
}

function StepQkv() {
  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold sm:text-2xl">每个词三套数字</h1>
      <p className="text-sm leading-relaxed text-ink-muted">
        it 用<strong>提问</strong>找「我指谁」；cat 用<strong>标签</strong>
        供匹配；匹配后按比例取各词的<strong>内容</strong>混合。
      </p>
      <div className="grid gap-3 sm:grid-cols-3">
        <TermCard entry={GLOSSARY.query} />
        <TermCard entry={GLOSSARY.key} />
        <TermCard entry={GLOSSARY.value} />
      </div>
    </div>
  );
}

function StepTry({
  queryIndex,
  setQueryIndex,
  weights,
}: {
  queryIndex: number;
  setQueryIndex: (i: number) => void;
  weights: number[];
}) {
  const topJ = weights.indexOf(Math.max(...weights));

  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold sm:text-2xl">
        处理「{STORY.tokens[queryIndex]}」时的比例
      </h1>
      <div className="flex flex-wrap gap-1.5">
        {STORY.tokens.map((t, i) => (
          <button
            key={t}
            type="button"
            onClick={() => setQueryIndex(i)}
            className={[
              "rounded-lg border px-2.5 py-1 text-xs font-medium",
              queryIndex === i
                ? "border-query bg-query/10 text-query"
                : "border-line bg-paper",
            ].join(" ")}
          >
            {t}
            <span className="ml-1 text-ink-muted">{STORY.gloss[i]}</span>
          </button>
        ))}
      </div>
      <div className="space-y-2 rounded-xl border border-line bg-paper p-4">
        {STORY.tokens.map((t, j) => (
          <div key={t}>
            <div className="mb-0.5 flex justify-between text-[11px]">
              <span>
                {t}{" "}
                <span className="text-ink-muted">{STORY.gloss[j]}</span>
                {j === STORY.focusTargetIndex &&
                queryIndex === STORY.focusIndex ? (
                  <span className="ml-1 text-accent">← cat</span>
                ) : null}
              </span>
              <span className="font-mono">{fmt(weights[j]! * 100, 1)}%</span>
            </div>
            <div className="h-2.5 overflow-hidden rounded-full bg-line/60">
              <div
                className="h-full rounded-full bg-accent transition-all duration-300"
                style={{ width: `${weights[j]! * 100}%` }}
              />
            </div>
          </div>
        ))}
        {queryIndex === STORY.focusIndex && topJ === STORY.focusTargetIndex ? (
          <p className="pt-1 text-xs text-accent">
            最高：{STORY.tokens[topJ]}（示意数字，规则与真模型相同）
          </p>
        ) : null}
      </div>
    </div>
  );
}
