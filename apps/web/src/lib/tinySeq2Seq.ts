import rawPack from "@/model-packs/tinyZhEnSeq2Seq.json";

type Vector = number[];
type Matrix = number[][];

type TinySeq2SeqPack = {
  manifest: { name: string; kind: string; trained: boolean; mock: boolean; parameterCount: number; trainingSeed: number; trainingSteps: number; parallelPairs: number };
  config: { d_model: number; source_vocab_size: number; target_vocab_size: number };
  tokenizers: {
    source: { tokens: string[]; specialTokens: { unk: string } };
    target: { tokens: string[]; specialTokens: { bos: string; eos: string; unk: string } };
  };
  training: { task: string; optimizer: string; learningRate: number; history: Array<{ step: number; loss: number }>; pairs: Array<{ source: string; target: string[] }>; sourceFile: string; reproduceCommand: string };
  weights: { sourceEmbedding: Matrix; targetEmbedding: Matrix; encoderInputWeight: Matrix; encoderRecurrentWeight: Matrix; encoderRecurrentBias: Vector; decoderInputWeight: Matrix; decoderRecurrentWeight: Matrix; decoderRecurrentBias: Vector; headWeight: Matrix; headBias: Vector };
};

export type Seq2SeqEncoderStep = { token: string; id: number; hidden: Vector };
export type Seq2SeqDecoderStep = { inputToken: string; targetToken?: string; top: Array<{ token: string; id: number; probability: number }>; hidden: Vector };
export type Seq2SeqRun = { encoder: Seq2SeqEncoderStep[]; context: Vector; decoder: Seq2SeqDecoderStep[]; generated: string[] };

const pack = rawPack as unknown as TinySeq2SeqPack;
const sourceIds = new Map(pack.tokenizers.source.tokens.map((token, id) => [token, id]));
const targetIds = new Map(pack.tokenizers.target.tokens.map((token, id) => [token, id]));

const dot = (left: Vector, right: Vector) => left.reduce((sum, value, index) => sum + value * right[index]!, 0);
const linear = (input: Vector, weight: Matrix, bias?: Vector) => weight.map((row, index) => dot(row, input) + (bias?.[index] ?? 0));
const softmax = (values: Vector) => {
  const maximum = Math.max(...values);
  const exp = values.map((value) => Math.exp(value - maximum));
  const total = exp.reduce((sum, value) => sum + value, 0);
  return exp.map((value) => value / total);
};

export function runTinySeq2Seq(source: string, target?: string[]): Seq2SeqRun {
  const sourceUnknown = sourceIds.get(pack.tokenizers.source.specialTokens.unk)!;
  let encoderHidden = Array(pack.config.d_model).fill(0) as Vector;
  const encoder = Array.from(source).map((token) => {
    const id = sourceIds.get(token) ?? sourceUnknown;
    encoderHidden = linear(pack.weights.sourceEmbedding[id]!, pack.weights.encoderInputWeight)
      .map((value, index) => Math.tanh(value + dot(pack.weights.encoderRecurrentWeight[index]!, encoderHidden) + pack.weights.encoderRecurrentBias[index]!));
    return { token, id, hidden: encoderHidden };
  });
  const context = encoderHidden;
  const bos = pack.tokenizers.target.specialTokens.bos;
  const eos = pack.tokenizers.target.specialTokens.eos;
  const targets = target ? [...target, eos] : undefined;
  let decoderHidden = context;
  let inputToken = bos;
  const decoder: Seq2SeqDecoderStep[] = [];
  const generated: string[] = [];
  const maxSteps = targets?.length ?? 12;
  for (let step = 0; step < maxSteps; step += 1) {
    const inputId = targetIds.get(inputToken) ?? targetIds.get(pack.tokenizers.target.specialTokens.unk)!;
    decoderHidden = linear(pack.weights.targetEmbedding[inputId]!, pack.weights.decoderInputWeight)
      .map((value, index) => Math.tanh(value + dot(pack.weights.decoderRecurrentWeight[index]!, decoderHidden) + pack.weights.decoderRecurrentBias[index]!));
    const probabilities = softmax(linear(decoderHidden, pack.weights.headWeight, pack.weights.headBias));
    const top = probabilities.map((probability, id) => ({ token: pack.tokenizers.target.tokens[id]!, id, probability })).sort((a, b) => b.probability - a.probability).slice(0, 5);
    const next = top[0]!.token;
    decoder.push({ inputToken, targetToken: targets?.[step], top, hidden: decoderHidden });
    if (!targets && next === eos) break;
    if (!targets) generated.push(next);
    inputToken = targets?.[step] ?? next;
  }
  return { encoder, context, decoder, generated };
}

export const tinySeq2SeqPack = pack;
