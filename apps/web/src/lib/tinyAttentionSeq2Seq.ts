import rawPack from "@/model-packs/tinyZhEnAttention.json";

type Vector = number[];
type Matrix = number[][];

type TinyAttentionPack = {
  manifest: { name: string; kind: string; trained: boolean; mock: boolean; parameterCount: number; trainingSeed: number; trainingSteps: number; parallelPairs: number };
  config: { d_model: number; attention: string; source_vocab_size: number; target_vocab_size: number };
  tokenizers: {
    source: { tokens: string[]; specialTokens: { unk: string } };
    target: { tokens: string[]; specialTokens: { bos: string; eos: string; unk: string } };
  };
  training: { task: string; optimizer: string; learningRate: number; history: Array<{ step: number; loss: number }>; pairs: Array<{ source: string; target: string[] }>; sourceFile: string; reproduceCommand: string };
  weights: {
    sourceEmbedding: Matrix;
    targetEmbedding: Matrix;
    encoderInputWeight: Matrix;
    encoderRecurrentWeight: Matrix;
    encoderRecurrentBias: Vector;
    decoderInputWeight: Matrix;
    decoderContextWeight: Matrix;
    decoderRecurrentWeight: Matrix;
    decoderRecurrentBias: Vector;
    combineWeight: Matrix;
    combineBias: Vector;
    headWeight: Matrix;
    headBias: Vector;
  };
};

export type AttentionEncoderStep = { token: string; id: number; hidden: Vector };
export type AttentionDecoderStep = {
  inputToken: string;
  targetToken?: string;
  query: Vector;
  attentionScores: Vector;
  attentionWeights: Vector;
  context: Vector;
  fused: Vector;
  top: Array<{ token: string; id: number; probability: number }>;
};
export type AttentionSeq2SeqRun = { encoder: AttentionEncoderStep[]; decoder: AttentionDecoderStep[]; generated: string[] };

const pack = rawPack as unknown as TinyAttentionPack;
const sourceIds = new Map(pack.tokenizers.source.tokens.map((token, id) => [token, id]));
const targetIds = new Map(pack.tokenizers.target.tokens.map((token, id) => [token, id]));

const dot = (left: Vector, right: Vector) => left.reduce((sum, value, index) => sum + value * right[index]!, 0);
const linear = (input: Vector, weight: Matrix, bias?: Vector) => weight.map((row, index) => dot(row, input) + (bias?.[index] ?? 0));
const add = (...vectors: Vector[]) => vectors[0]!.map((_, index) => vectors.reduce((sum, vector) => sum + vector[index]!, 0));
const softmax = (values: Vector) => {
  const maximum = Math.max(...values);
  const exp = values.map((value) => Math.exp(value - maximum));
  const total = exp.reduce((sum, value) => sum + value, 0);
  return exp.map((value) => value / total);
};
const weightedSum = (weights: Vector, values: Matrix) => values[0]!.map((_, dimension) => weights.reduce((sum, weight, index) => sum + weight * values[index]![dimension]!, 0));

export function runTinyAttentionSeq2Seq(source: string, target?: string[]): AttentionSeq2SeqRun {
  const sourceUnknown = sourceIds.get(pack.tokenizers.source.specialTokens.unk)!;
  let encoderHidden = Array(pack.config.d_model).fill(0) as Vector;
  const encoder = Array.from(source).map((token) => {
    const id = sourceIds.get(token) ?? sourceUnknown;
    const inputContribution = linear(pack.weights.sourceEmbedding[id]!, pack.weights.encoderInputWeight);
    const recurrentContribution = linear(encoderHidden, pack.weights.encoderRecurrentWeight, pack.weights.encoderRecurrentBias);
    encoderHidden = add(inputContribution, recurrentContribution).map(Math.tanh);
    return { token, id, hidden: encoderHidden };
  });

  const encoderStates = encoder.map((step) => step.hidden);
  const bos = pack.tokenizers.target.specialTokens.bos;
  const eos = pack.tokenizers.target.specialTokens.eos;
  const targets = target ? [...target, eos] : undefined;
  let decoderHidden = encoderHidden;
  let previousContext = encoderHidden;
  let inputToken = bos;
  const decoder: AttentionDecoderStep[] = [];
  const generated: string[] = [];
  const maxSteps = targets?.length ?? 12;

  for (let step = 0; step < maxSteps; step += 1) {
    const inputId = targetIds.get(inputToken) ?? targetIds.get(pack.tokenizers.target.specialTokens.unk)!;
    const inputContribution = linear(pack.weights.targetEmbedding[inputId]!, pack.weights.decoderInputWeight);
    const contextContribution = linear(previousContext, pack.weights.decoderContextWeight);
    const recurrentContribution = linear(decoderHidden, pack.weights.decoderRecurrentWeight, pack.weights.decoderRecurrentBias);
    decoderHidden = add(inputContribution, contextContribution, recurrentContribution).map(Math.tanh);
    const attentionScores = encoderStates.map((state) => dot(state, decoderHidden) / Math.sqrt(pack.config.d_model));
    const attentionWeights = softmax(attentionScores);
    const context = weightedSum(attentionWeights, encoderStates);
    const fused = linear([...decoderHidden, ...context], pack.weights.combineWeight, pack.weights.combineBias).map(Math.tanh);
    const probabilities = softmax(linear(fused, pack.weights.headWeight, pack.weights.headBias));
    const top = probabilities.map((probability, id) => ({ token: pack.tokenizers.target.tokens[id]!, id, probability })).sort((left, right) => right.probability - left.probability).slice(0, 5);
    const next = top[0]!.token;
    decoder.push({ inputToken, targetToken: targets?.[step], query: decoderHidden, attentionScores, attentionWeights, context, fused, top });
    previousContext = context;
    if (!targets && next === eos) break;
    if (!targets) generated.push(next);
    inputToken = targets?.[step] ?? next;
  }
  return { encoder, decoder, generated };
}

export const tinyAttentionSeq2SeqPack = pack;
