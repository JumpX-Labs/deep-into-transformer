import { describe, expect, it } from "vitest";
import {
  explainLmHeadLogit,
  runTinyCausalLm,
  tinyModelPack,
  topTokens,
} from "./tinyCausalLm";

describe("tiny causal language model", () => {
  it("runs a real next-token forward pass", () => {
    const result = runTinyCausalLm("祝你生日快");
    expect(topTokens(result)[0]!.token).toBe("乐");
    expect(result.tokens.map((token) => token.text)).toEqual([
      "句首",
      "祝",
      "你",
      "生",
      "日",
      "快",
    ]);
    expect(result.tokens.map((token) => token.id)).toEqual([1, 115, 20, 110, 78, 64]);
  });

  it("ships real training provenance instead of a mock label", () => {
    expect(tinyModelPack.manifest.trained).toBe(true);
    expect(tinyModelPack.manifest.mock).toBe(false);
    expect(tinyModelPack.manifest.kind).toBe("decoder-only causal Transformer");
    expect(tinyModelPack.config.n_layers).toBe(1);
    expect(tinyModelPack.config.n_heads).toBe(2);
    expect(tinyModelPack.training.history[0]!.trainLoss).toBeGreaterThan(
      tinyModelPack.training.history.at(-1)!.trainLoss,
    );
    expect(tinyModelPack.training.validationCorpus).toHaveLength(4);
    expect(tinyModelPack.training.corpusPreview).toContain("祝你生日快乐。");
  });

  it("records exactly how the 153-token vocabulary was built", () => {
    expect(tinyModelPack.tokenizer.corpusUniqueCharacters).toBe(150);
    expect(tinyModelPack.tokenizer.tokens.slice(0, 3)).toEqual([
      "<PAD>",
      "<BOS>",
      "<UNK>",
    ]);
    expect(
      tinyModelPack.tokenizer.corpusUniqueCharacters +
        Object.keys(tinyModelPack.tokenizer.specialTokens).length,
    ).toBe(tinyModelPack.config.vocab_size);
  });

  it("ships real pre-training and post-training embedding snapshots", () => {
    expect(tinyModelPack.training.tokenizerFrozen).toBe(true);
    expect(tinyModelPack.training.embeddingPretrained).toBe(false);
    expect(tinyModelPack.training.initialTokenEmbedding).toHaveLength(
      tinyModelPack.config.vocab_size,
    );
    expect(tinyModelPack.training.initialTokenEmbedding[0]).toHaveLength(
      tinyModelPack.config.d_model,
    );

    const tokenId = tinyModelPack.tokenizer.tokens.indexOf("乐");
    const before = tinyModelPack.training.initialTokenEmbedding[tokenId]!;
    const after = tinyModelPack.weights.tokenEmbedding[tokenId]!;
    expect(before.some((value, index) => Math.abs(value - after[index]!) > 1e-6)).toBe(true);
  });

  it("keeps the same-position input embedding fixed while context changes hidden", () => {
    const left = runTinyCausalLm("机器正在学习");
    const right = runTinyCausalLm("语言模型学习");
    const leftPosition = left.tokens.length - 1;
    const rightPosition = right.tokens.length - 1;

    expect(left.tokens[leftPosition]!.token).toBe("习");
    expect(right.tokens[rightPosition]!.token).toBe("习");
    expect(leftPosition).toBe(rightPosition);
    expect(left.embeddings[leftPosition]).toEqual(right.embeddings[rightPosition]);
    expect(left.hidden[leftPosition]).not.toEqual(right.hidden[rightPosition]);
  });

  it("returns one vector and one vocabulary row per position", () => {
    const result = runTinyCausalLm("机器正在学");
    expect(result.embeddings).toHaveLength(result.tokens.length);
    expect(result.embeddings[0]).toHaveLength(tinyModelPack.config.d_model);
    expect(result.logits[0]).toHaveLength(tinyModelPack.config.vocab_size);
    expect(result.attentionWeights).toHaveLength(tinyModelPack.config.n_heads);
    expect(result.attentionWeights[0]).toHaveLength(result.tokens.length);
  });

  it("matches the exported PyTorch validation probe", () => {
    const probe = tinyModelPack.validation[0]!;
    const result = runTinyCausalLm(probe.prefix);
    const last = result.logits.at(-1)!;
    expect(Math.max(...last.map((value, index) => Math.abs(value - probe.lastLogits[index]!))))
      .toBeLessThan(2e-4);
    expect(topTokens(result)[0]!.token).toBe(probe.top5[0]!.token);
  });

  it("expands one real LM-head logit into 24 products plus bias", () => {
    const result = runTinyCausalLm("祝你生日快");
    const tokenId = tinyModelPack.tokenizer.tokens.indexOf("乐");
    const breakdown = explainLmHeadLogit(result, tokenId);

    expect(breakdown.terms).toHaveLength(24);
    expect(breakdown.logit).toBeCloseTo(result.logits.at(-1)![tokenId]!, 5);
    expect(breakdown.productSum + breakdown.bias).toBeCloseTo(
      result.logits.at(-1)![tokenId]!,
      5,
    );
  });

  it("uses a causal mask", () => {
    const result = runTinyCausalLm("祝你生日快");
    for (const head of result.attentionWeights) {
      head.forEach((row, position) => {
        expect(row.slice(position + 1).every((weight) => weight === 0)).toBe(true);
        expect(row.reduce((sum, weight) => sum + weight, 0)).toBeCloseTo(1, 8);
      });
    }
  });
});
