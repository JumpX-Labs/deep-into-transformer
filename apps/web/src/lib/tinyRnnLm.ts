import rawPack from "@/model-packs/tinyRnnLm.json";

type Vector = number[];
type Matrix = number[][];

type TinyRnnPack = {
  manifest: {
    name: string;
    kind: string;
    trained: boolean;
    mock: boolean;
    parameterCount: number;
    trainingSeed: number;
    trainingSteps: number;
    corpusLines: number;
  };
  config: { d_model: number; vocab_size: number };
  tokenizer: {
    type: "character";
    tokens: string[];
    specialTokens: { pad: string; bos: string; unk: string };
  };
  training: {
    task: "next-token prediction";
    optimizer: string;
    learningRate: number;
    gradientClipNorm: number;
    history: Array<{ step: number; loss: number }>;
    corpus: string[];
    sourceFile: string;
    reproduceCommand: string;
  };
  weights: {
    embedding: Matrix;
    inputWeight: Matrix;
    recurrentWeight: Matrix;
    recurrentBias: Vector;
    headWeight: Matrix;
    headBias: Vector;
  };
};

export type RnnStep = {
  token: string;
  id: number;
  embedding: Vector;
  previousHidden: Vector;
  inputContribution: Vector;
  recurrentContribution: Vector;
  bias: Vector;
  preActivation: Vector;
  hidden: Vector;
  top: Array<{ token: string; id: number; logit: number; probability: number }>;
};

const pack = rawPack as unknown as TinyRnnPack;
const tokenToId = new Map(pack.tokenizer.tokens.map((token, id) => [token, id]));

function dot(left: Vector, right: Vector): number {
  return left.reduce((sum, value, index) => sum + value * right[index]!, 0);
}

function linear(input: Vector, weight: Matrix, bias?: Vector): Vector {
  return weight.map((row, index) => dot(row, input) + (bias?.[index] ?? 0));
}

function softmax(values: Vector): Vector {
  const maximum = Math.max(...values);
  const exponents = values.map((value) => Math.exp(value - maximum));
  const total = exponents.reduce((sum, value) => sum + value, 0);
  return exponents.map((value) => value / total);
}

export function runTinyRnn(text: string): RnnStep[] {
  const unknownId = tokenToId.get(pack.tokenizer.specialTokens.unk)!;
  const ids = [
    tokenToId.get(pack.tokenizer.specialTokens.bos)!,
    ...Array.from(text).map((token) => tokenToId.get(token) ?? unknownId),
  ];
  let hidden = Array(pack.config.d_model).fill(0) as Vector;

  return ids.map((id) => {
    const previousHidden = hidden;
    const embedding = pack.weights.embedding[id]!;
    const inputContribution = linear(embedding, pack.weights.inputWeight);
    const recurrentContribution = linear(
      previousHidden,
      pack.weights.recurrentWeight,
    );
    const bias = pack.weights.recurrentBias;
    const preActivation = inputContribution.map(
      (value, index) =>
        value + recurrentContribution[index]! + bias[index]!,
    );
    hidden = preActivation.map((value) => Math.tanh(value));
    const logits = linear(hidden, pack.weights.headWeight, pack.weights.headBias);
    const probabilities = softmax(logits);
    const top = probabilities
      .map((probability, tokenId) => ({
        token: pack.tokenizer.tokens[tokenId]!,
        id: tokenId,
        logit: logits[tokenId]!,
        probability,
      }))
      .sort((left, right) => right.probability - left.probability)
      .slice(0, 5);
    return {
      token: pack.tokenizer.tokens[id]!,
      id,
      embedding,
      previousHidden,
      inputContribution,
      recurrentContribution,
      bias,
      preActivation,
      hidden,
      top,
    };
  });
}

export const tinyRnnPack = pack;
