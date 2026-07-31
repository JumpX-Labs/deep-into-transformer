import { describe, expect, it } from "vitest";
import { runTinyAttentionSeq2Seq, tinyAttentionSeq2SeqPack } from "@/lib/tinyAttentionSeq2Seq";

describe("tiny attention Chinese-to-English Seq2seq", () => {
  it("ships trained, non-mock cross-attention parameters", () => {
    expect(tinyAttentionSeq2SeqPack.manifest.trained).toBe(true);
    expect(tinyAttentionSeq2SeqPack.manifest.mock).toBe(false);
    expect(tinyAttentionSeq2SeqPack.config.attention).toBe("scaled dot-product cross-attention");
    expect(tinyAttentionSeq2SeqPack.training.history.at(-1)!.loss).toBeLessThan(tinyAttentionSeq2SeqPack.training.history[0]!.loss);
  });

  it("normalises every real cross-attention row and mixes every encoder state", () => {
    const pair = tinyAttentionSeq2SeqPack.training.pairs[2]!;
    const run = runTinyAttentionSeq2Seq(pair.source, pair.target);
    for (const step of run.decoder) {
      expect(step.attentionWeights).toHaveLength(run.encoder.length);
      expect(step.attentionWeights.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 10);
      const recomputed = run.encoder[0]!.hidden.map((_, dimension) => step.attentionWeights.reduce((sum, weight, index) => sum + weight * run.encoder[index]!.hidden[dimension]!, 0));
      recomputed.forEach((value, dimension) => expect(step.context[dimension]).toBeCloseTo(value, 10));
    }
  });

  it("changes the reading distribution when the decoder question changes", () => {
    const pair = tinyAttentionSeq2SeqPack.training.pairs[2]!;
    const run = runTinyAttentionSeq2Seq(pair.source, pair.target);
    expect(run.decoder[0]!.attentionWeights).not.toEqual(run.decoder[2]!.attentionWeights);
  });

  it("greedily generates every memorised training target", () => {
    for (const pair of tinyAttentionSeq2SeqPack.training.pairs) {
      expect(runTinyAttentionSeq2Seq(pair.source).generated).toEqual(pair.target);
    }
  });
});
