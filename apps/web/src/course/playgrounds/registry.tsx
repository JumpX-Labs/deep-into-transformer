import type { ReactNode } from "react";
import type { ChapterDef, PlaygroundKind } from "@/course/catalog";
import { BigramPlayground } from "@/course/playgrounds/BigramPlayground";
import { PerceptronPlayground } from "@/course/playgrounds/PerceptronPlayground";
import { PlaceholderPlayground } from "@/course/playgrounds/PlaceholderPlayground";
import { TokenSpitPlayground } from "@/course/playgrounds/TokenSpitPlayground";
import { ForwardPassPlayground } from "@/course/playgrounds/ForwardPassPlayground";
import { VectorMatrixPlayground } from "@/course/playgrounds/VectorMatrixPlayground";
import {
  DotProductPlayground,
  LmComparePlayground,
  LossGradientPlayground,
  MlpBoundaryPlayground,
  TrainStepPlayground,
} from "@/course/playgrounds/LearningPlaygrounds";
import {
  AttentionIdeaPlayground,
  EmbeddingSpacePlayground,
  EncoderDecoderBottleneckPlayground,
  RnnUnrollPlayground,
  WhyTransformerPlayground,
} from "@/course/playgrounds/SequencePlaygrounds";
import {
  CausalMaskPlayground,
  LogitsTopKPlayground,
  MultiHeadStackPlayground,
  SelfAttentionMathPlayground,
  ShapeTracePlayground,
  TransformerBlockPlayground,
} from "@/course/playgrounds/TransformerPlaygrounds";
import {
  BpeLabPlayground,
  DataCardPlayground,
  ExplainerPackPlayground,
  ModelPackPlayground,
  TrainLogPlayground,
  TrainMediumPlayground,
  TrainTinyPlayground,
  ZhPipelinePlayground,
} from "@/course/playgrounds/EngineeringPlaygrounds";
import {
  AssistantStagesPlayground,
  LoraPlayground,
  RecapPlayground,
  ScaleMapPlayground,
} from "@/course/playgrounds/ModernLlmPlaygrounds";
import {
  CooccurrencePlayground,
  TableModelCheckpointPlayground,
  TemperaturePlayground,
  VocabLookupPlayground,
} from "@/course/playgrounds/TableModelPlaygrounds";

/** 已实现 kind → 组件；其余走 Placeholder */
const BY_KIND: Partial<Record<PlaygroundKind, () => ReactNode>> = {
  "token-spit": () => <TokenSpitPlayground />,
  "forward-pass": () => <ForwardPassPlayground />,
  "vector-toys": () => <VectorMatrixPlayground />,
  "vocab-lookup": () => <VocabLookupPlayground />,
  cooccur: () => <CooccurrencePlayground />,
  bigram: () => <BigramPlayground />,
  temperature: () => <TemperaturePlayground />,
  "checkpoint-quiz": () => <TableModelCheckpointPlayground />,
  perceptron: () => <PerceptronPlayground />,
  "mlp-boundary": () => <MlpBoundaryPlayground />,
  "loss-gradient": () => <LossGradientPlayground />,
  "train-step": () => <TrainStepPlayground />,
  "lm-compare": () => <LmComparePlayground />,
  "dot-product": () => <DotProductPlayground />,
  "embedding-space": () => <EmbeddingSpacePlayground />,
  "rnn-unroll": () => <RnnUnrollPlayground />,
  "enc-dec-contrast": () => <EncoderDecoderBottleneckPlayground />,
  "attn-heatmap": () => <AttentionIdeaPlayground />,
  "why-transformer": () => <WhyTransformerPlayground />,
  "transformer-block": () => <TransformerBlockPlayground />,
  "self-attn-math": () => <SelfAttentionMathPlayground />,
  "causal-mask": () => <CausalMaskPlayground />,
  "multi-head-stack": () => <MultiHeadStackPlayground />,
  "logits-topk": () => <LogitsTopKPlayground />,
  "shape-trace": () => <ShapeTracePlayground />,
  "train-tiny": () => <TrainTinyPlayground />,
  "train-log": () => <TrainLogPlayground />,
  "model-pack": () => <ModelPackPlayground />,
  "explainer-pack": () => <ExplainerPackPlayground />,
  "data-card": () => <DataCardPlayground />,
  "bpe-lab": () => <BpeLabPlayground />,
  "train-medium": () => <TrainMediumPlayground />,
  "zh-pipeline": () => <ZhPipelinePlayground />,
  "scale-map": () => <ScaleMapPlayground />,
  "vertical-task": () => <AssistantStagesPlayground />,
  lora: () => <LoraPlayground />,
  recap: () => <RecapPlayground />,
  none: () => (
    <div className="rounded-xl border border-dashed border-line px-4 py-10 text-center text-sm text-ink-muted">
      本关无独立 Playground（目录 / 检查点类）。
    </div>
  ),
};

export function renderPlayground(chapter: ChapterDef): ReactNode {
  const factory = BY_KIND[chapter.playground];
  if (factory) return factory();
  return <PlaceholderPlayground chapter={chapter} />;
}

export function implementedPlaygroundKinds(): PlaygroundKind[] {
  return Object.keys(BY_KIND) as PlaygroundKind[];
}
