import rawPack from "@/model-packs/tinyZhChar13k.json";

type Vector = number[];
type Matrix = number[][];

type ModelWeights = {
  tokenEmbedding: Matrix;
  positionEmbedding: Matrix;
  ln1Weight: Vector;
  ln1Bias: Vector;
  qWeight: Matrix;
  qBias: Vector;
  kWeight: Matrix;
  kBias: Vector;
  vWeight: Matrix;
  vBias: Vector;
  attnProjWeight: Matrix;
  attnProjBias: Vector;
  ln2Weight: Vector;
  ln2Bias: Vector;
  fc1Weight: Matrix;
  fc1Bias: Vector;
  fc2Weight: Matrix;
  fc2Bias: Vector;
  finalLnWeight: Vector;
  finalLnBias: Vector;
  lmHeadWeight: Matrix;
  lmHeadBias: Vector;
};

type ModelPack = {
  manifest: {
    name: string;
    kind: string;
    trained: boolean;
    mock: boolean;
    parameterCount: number;
    trainingSeed: number;
    trainingSteps: number;
    finalBatchLoss: number;
    corpusLines: number;
    trainingLines: number;
    validationLines: number;
  };
  config: {
    block_size: number;
    d_model: number;
    n_heads: number;
    d_ff: number;
    n_layers: number;
    layer_norm_eps: number;
    vocab_size: number;
  };
  tokenizer: {
    type: "character";
    tokens: string[];
    corpusUniqueCharacters: number;
    specialTokens: { pad: string; bos: string; unk: string };
  };
  training: {
    task: "next-token prediction";
    optimizer: string;
    learningRate: number;
    batchSize: number;
    tokenizerFrozen: boolean;
    embeddingPretrained: boolean;
    embeddingInitialization: string;
    initialTokenEmbedding: Matrix;
    history: Array<{ step: number; trainLoss: number; validationLoss: number }>;
    corpus: string[];
    trainCorpus: string[];
    validationCorpus: string[];
    corpusPreview: string[];
    sourceFile: string;
    reproduceCommand: string;
  };
  weights: ModelWeights;
  validation: Array<{
    prefix: string;
    inputIds: number[];
    top5: Array<{ token: string; probability: number }>;
    lastLogits: number[];
    lastHidden: number[];
  }>;
};

const pack = rawPack as unknown as ModelPack;
const tokenToId = new Map(pack.tokenizer.tokens.map((token, id) => [token, id]));

function add(a: Vector, b: Vector): Vector {
  return a.map((value, index) => value + b[index]!);
}

function dot(a: Vector, b: Vector): number {
  let value = 0;
  for (let index = 0; index < a.length; index += 1) {
    value += a[index]! * b[index]!;
  }
  return value;
}

function linearRow(input: Vector, weight: Matrix, bias: Vector): Vector {
  return weight.map((row, index) => dot(input, row) + bias[index]!);
}

function linear(input: Matrix, weight: Matrix, bias: Vector): Matrix {
  return input.map((row) => linearRow(row, weight, bias));
}

function layerNorm(input: Matrix, weight: Vector, bias: Vector): Matrix {
  return input.map((row) => {
    const mean = row.reduce((sum, value) => sum + value, 0) / row.length;
    const variance =
      row.reduce((sum, value) => sum + (value - mean) ** 2, 0) / row.length;
    const scale = 1 / Math.sqrt(variance + pack.config.layer_norm_eps);
    return row.map(
      (value, index) => (value - mean) * scale * weight[index]! + bias[index]!,
    );
  });
}

function softmax(values: Vector): Vector {
  const maximum = Math.max(...values);
  const exponents = values.map((value) => Math.exp(value - maximum));
  const total = exponents.reduce((sum, value) => sum + value, 0);
  return exponents.map((value) => value / total);
}

function gelu(value: number): number {
  const coefficient = Math.sqrt(2 / Math.PI);
  return 0.5 * value * (1 + Math.tanh(coefficient * (value + 0.044715 * value ** 3)));
}

function causalAttention(q: Matrix, k: Matrix, v: Matrix) {
  const { n_heads: headCount, d_model: modelWidth } = pack.config;
  const headWidth = modelWidth / headCount;
  const allWeights: number[][][] = [];
  const mixed = q.map(() => Array(modelWidth).fill(0) as Vector);

  for (let head = 0; head < headCount; head += 1) {
    const start = head * headWidth;
    const end = start + headWidth;
    const qHead = q.map((row) => row.slice(start, end));
    const kHead = k.map((row) => row.slice(start, end));
    const vHead = v.map((row) => row.slice(start, end));
    const weights: Matrix = [];

    for (let position = 0; position < q.length; position += 1) {
      const visibleScores = kHead
        .slice(0, position + 1)
        .map((key) => dot(qHead[position]!, key) / Math.sqrt(headWidth));
      const visibleWeights = softmax(visibleScores);
      const fullRow = Array(q.length).fill(0) as Vector;
      visibleWeights.forEach((weight, source) => {
        fullRow[source] = weight;
        for (let channel = 0; channel < headWidth; channel += 1) {
          mixed[position]![start + channel] += weight * vHead[source]![channel]!;
        }
      });
      weights.push(fullRow);
    }
    allWeights.push(weights);
  }

  return { mixed, weights: allWeights };
}

export type TokenizedInput = {
  text: string;
  token: string;
  id: number;
  known: boolean;
};

export function encodeForTinyModel(text: string): TokenizedInput[] {
  const bos = pack.tokenizer.specialTokens.bos;
  const unknown = pack.tokenizer.specialTokens.unk;
  const unknownId = tokenToId.get(unknown)!;
  const encoded: TokenizedInput[] = [
    { text: "句首", token: bos, id: tokenToId.get(bos)!, known: true },
    ...Array.from(text).map((character) => ({
      text: character,
      token: character,
      id: tokenToId.get(character) ?? unknownId,
      known: tokenToId.has(character),
    })),
  ];
  return encoded.slice(-pack.config.block_size);
}

export type TinyForwardResult = {
  tokens: TokenizedInput[];
  embeddings: Matrix;
  normalized1: Matrix;
  q: Matrix;
  k: Matrix;
  v: Matrix;
  attentionWeights: number[][][];
  attentionMixed: Matrix;
  attentionOutput: Matrix;
  afterAttention: Matrix;
  normalized2: Matrix;
  expanded: Matrix;
  contracted: Matrix;
  blockOutput: Matrix;
  hidden: Matrix;
  logits: Matrix;
  probabilities: Matrix;
};

export function runTinyCausalLm(text: string): TinyForwardResult {
  const tokens = encodeForTinyModel(text);
  const weights = pack.weights;
  const embeddings = tokens.map((token, position) =>
    add(weights.tokenEmbedding[token.id]!, weights.positionEmbedding[position]!),
  );

  const normalized1 = layerNorm(embeddings, weights.ln1Weight, weights.ln1Bias);
  const q = linear(normalized1, weights.qWeight, weights.qBias);
  const k = linear(normalized1, weights.kWeight, weights.kBias);
  const v = linear(normalized1, weights.vWeight, weights.vBias);
  const attention = causalAttention(q, k, v);
  const attentionOutput = linear(
    attention.mixed,
    weights.attnProjWeight,
    weights.attnProjBias,
  );
  const afterAttention = embeddings.map((row, index) => add(row, attentionOutput[index]!));

  const normalized2 = layerNorm(afterAttention, weights.ln2Weight, weights.ln2Bias);
  const expanded = linear(normalized2, weights.fc1Weight, weights.fc1Bias).map((row) =>
    row.map(gelu),
  );
  const contracted = linear(expanded, weights.fc2Weight, weights.fc2Bias);
  const blockOutput = afterAttention.map((row, index) => add(row, contracted[index]!));
  const hidden = layerNorm(blockOutput, weights.finalLnWeight, weights.finalLnBias);
  const logits = linear(hidden, weights.lmHeadWeight, weights.lmHeadBias);

  return {
    tokens,
    embeddings,
    normalized1,
    q,
    k,
    v,
    attentionWeights: attention.weights,
    attentionMixed: attention.mixed,
    attentionOutput,
    afterAttention,
    normalized2,
    expanded,
    contracted,
    blockOutput,
    hidden,
    logits,
    probabilities: logits.map(softmax),
  };
}

export type RankedToken = { id: number; token: string; logit: number; probability: number };

export type LmHeadLogitBreakdown = {
  candidateId: number;
  candidate: string;
  position: number;
  hidden: Vector;
  weightRow: Vector;
  bias: number;
  terms: Array<{ index: number; hidden: number; weight: number; product: number }>;
  productSum: number;
  logit: number;
};

/** 展开 LM head 的一行真实乘加：z_v = Σ h_j W_vj + b_v。 */
export function explainLmHeadLogit(
  result: TinyForwardResult,
  candidateId: number,
  position = result.tokens.length - 1,
): LmHeadLogitBreakdown {
  const hidden = result.hidden[position];
  const weightRow = pack.weights.lmHeadWeight[candidateId];
  const bias = pack.weights.lmHeadBias[candidateId];
  const candidate = pack.tokenizer.tokens[candidateId];

  if (!hidden || !weightRow || bias === undefined || candidate === undefined) {
    throw new Error("LM head breakdown index is outside the model pack");
  }

  const terms = hidden.map((value, index) => ({
    index,
    hidden: value,
    weight: weightRow[index]!,
    product: value * weightRow[index]!,
  }));
  const productSum = terms.reduce((sum, term) => sum + term.product, 0);

  return {
    candidateId,
    candidate,
    position,
    hidden,
    weightRow,
    bias,
    terms,
    productSum,
    logit: productSum + bias,
  };
}

export function topTokens(
  result: TinyForwardResult,
  position = result.tokens.length - 1,
  count = 5,
): RankedToken[] {
  return result.probabilities[position]!
    .map((probability, id) => ({
      id,
      token: pack.tokenizer.tokens[id]!,
      logit: result.logits[position]![id]!,
      probability,
    }))
    .sort((left, right) => right.probability - left.probability)
    .slice(0, count);
}

export const tinyModelPack = pack;
