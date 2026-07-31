import { describe, expect, it } from "vitest";
import { buildBigram, entropyBits, extractBigramTickets, nextProbs, sampleFrom, scoreBigramSequence, temperatureDistribution } from "./bigramBirthday";
import { tinyModelPack } from "./tinyCausalLm";

describe("course bigram", () => {
  const model = buildBigram(
    tinyModelPack.training.corpus,
    tinyModelPack.tokenizer.tokens,
    tinyModelPack.tokenizer.specialTokens.bos,
  );

  it("rebuilds counts from the same 34 source lines and 153-item vocabulary", () => {
    expect(model.corpus).toHaveLength(34);
    expect(model.vocab).toHaveLength(153);
    expect(model.rowSum["<BOS>"]).toBe(34);
    expect(model.counts["快"]?.["乐"]).toBe(10);
  });

  it("turns source lines into traceable directed adjacency tickets", () => {
    const tickets = extractBigramTickets(tinyModelPack.training.corpus, "<BOS>");
    expect(tickets).toHaveLength(373);
    expect(tickets[0]).toMatchObject({
      lineIndex: 0,
      pairIndex: 0,
      previous: "<BOS>",
      next: "祝",
      line: "祝你生日快乐。",
    });
    expect(tickets.filter((ticket) => ticket.previous === "一")).toHaveLength(11);
  });

  it("normalizes a row without inventing an unseen fallback", () => {
    const birthday = nextProbs(model, "生");
    expect(birthday.reduce((sum, row) => sum + row.p, 0)).toBeCloseTo(1, 12);
    expect(birthday[0]).toMatchObject({ token: "日", count: 13 });
    expect(nextProbs(model, "🎂")).toEqual([]);
  });

  it("scores a whole sequence as a product of adjacent conditional probabilities", () => {
    const score = scoreBigramSequence(model, "祝你生日快乐。");
    expect(score.terms[0]).toMatchObject({ previous: "<BOS>", next: "祝" });
    expect(score.terms.at(-1)).toMatchObject({ previous: "乐", next: "。", count: 8, rowTotal: 10 });
    expect(score.probability).toBeGreaterThan(0);

    const unseen = scoreBigramSequence(model, "日生");
    expect(unseen.terms.at(-1)?.probability).toBe(0);
    expect(unseen.probability).toBe(0);
  });

  it("temperature changes decoding probabilities but not raw counts", () => {
    const raw = nextProbs(model, "生");
    const cold = temperatureDistribution(raw, 0.2);
    const hot = temperatureDistribution(raw, 2);
    expect(cold[0]!.adjustedP).toBeGreaterThan(raw[0]!.p);
    expect(hot[0]!.adjustedP).toBeLessThan(raw[0]!.p);
    expect(model.counts["生"]?.["日"]).toBe(13);
  });

  it("matches the C07 temperature anchors and entropy direction", () => {
    const raw = nextProbs(model, "一");
    const cold = temperatureDistribution(raw, 0.5);
    const hot = temperatureDistribution(raw, 2);
    expect(raw[0]).toMatchObject({ token: "个", count: 5, p: 5 / 11 });
    expect(cold[0]?.adjustedP).toBeCloseTo(25 / 31, 12);
    expect(hot[0]?.adjustedP).toBeCloseTo(Math.sqrt(5) / (Math.sqrt(5) + 6), 12);
    expect(entropyBits(cold.map((row) => row.adjustedP))).toBeLessThan(entropyBits(raw.map((row) => row.p)));
    expect(entropyBits(hot.map((row) => row.adjustedP))).toBeGreaterThan(entropyBits(raw.map((row) => row.p)));

    const deterministic = temperatureDistribution(nextProbs(model, "快"), 2);
    expect(deterministic).toHaveLength(1);
    expect(deterministic[0]?.adjustedP).toBe(1);
  });

  it("accepts an injected random source for reproducible sampling", () => {
    const raw = nextProbs(model, "生");
    expect(sampleFrom(raw, 1, () => 0.99)).toBe("成");
    expect(sampleFrom(raw, 1, () => 0)).toBe("日");
  });
});
