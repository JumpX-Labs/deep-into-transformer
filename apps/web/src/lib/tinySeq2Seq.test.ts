import { describe, expect, it } from "vitest";
import { runTinySeq2Seq, tinySeq2SeqPack } from "@/lib/tinySeq2Seq";

describe("tiny Chinese-to-English Seq2seq", () => {
  it("ships a real paired-data training artifact", () => {
    expect(tinySeq2SeqPack.manifest.trained).toBe(true);
    expect(tinySeq2SeqPack.manifest.mock).toBe(false);
    expect(tinySeq2SeqPack.training.pairs).toHaveLength(9);
    expect(tinySeq2SeqPack.training.history.at(-1)!.loss).toBeLessThan(tinySeq2SeqPack.training.history[0]!.loss);
  });

  it("uses the final encoder state to initialise a real decoder forward", () => {
    const pair = tinySeq2SeqPack.training.pairs[0]!;
    const run = runTinySeq2Seq(pair.source, pair.target);
    expect(run.encoder).toHaveLength(Array.from(pair.source).length);
    expect(run.context).toEqual(run.encoder.at(-1)!.hidden);
    expect(run.decoder[0]!.inputToken).toBe("<BOS>");
    expect(run.decoder.map((step) => step.targetToken)).toEqual([...pair.target, "<EOS>"]);
    expect(run.decoder.every((step) => step.top[0]!.probability > 0)).toBe(true);
  });

  it("teacher forcing feeds the gold previous English token, even though the model also predicts", () => {
    const pair = tinySeq2SeqPack.training.pairs[0]!;
    const run = runTinySeq2Seq(pair.source, pair.target);
    expect(run.decoder.map((step) => step.inputToken)).toEqual(["<BOS>", "I", "like", "learning", "."]);
    expect(run.decoder.map((step) => step.targetToken)).toEqual(["I", "like", "learning", ".", "<EOS>"]);
  });

  it("makes more recurrent steps for a longer pair without widening the fixed context", () => {
    const shortPair = tinySeq2SeqPack.training.pairs[0]!;
    const longPair = tinySeq2SeqPack.training.pairs[3]!;
    const shortRun = runTinySeq2Seq(shortPair.source, shortPair.target);
    const longRun = runTinySeq2Seq(longPair.source, longPair.target);
    expect(longRun.encoder.length).toBeGreaterThan(shortRun.encoder.length);
    expect(longRun.decoder.length).toBeGreaterThan(shortRun.decoder.length);
    expect(shortRun.context).toHaveLength(tinySeq2SeqPack.config.d_model);
    expect(longRun.context).toHaveLength(tinySeq2SeqPack.config.d_model);
  });

  it("greedily generates the trained target for a known pair", () => {
    const pair = tinySeq2SeqPack.training.pairs[0]!;
    expect(runTinySeq2Seq(pair.source).generated).toEqual(pair.target);
  });
});
