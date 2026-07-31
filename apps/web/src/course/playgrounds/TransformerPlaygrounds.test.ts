import { createElement, type ComponentType } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import {
  CausalMaskPlayground,
  LogitsTopKPlayground,
  MultiHeadStackPlayground,
  SelfAttentionMathPlayground,
  ShapeTracePlayground,
  TransformerBlockPlayground,
} from "./TransformerPlaygrounds";

const render = (component: ComponentType) =>
  renderToStaticMarkup(createElement(component));

describe("formal Transformer playground migration", () => {
  it("starts C20 from the three architecture families", () => {
    const html = render(TransformerBlockPlayground);
    expect(html).toContain("Encoder-only");
    expect(html).toContain("Decoder-only");
    expect(html).toContain("Encoder–Decoder");
    expect(html).toContain("12,993");
  });

  it("starts C21 by proving where Q, K, and V come from", () => {
    const html = render(SelfAttentionMathPlayground);
    expect(html).toContain("Q/K/V 从哪来");
    expect(html).toContain("同一行 24 个数");
    expect(html).toContain("不是为了少算");
    expect(html).toContain("匹配条件和返回内容解开");
    expect(html).toContain("真实投影验算");
    expect(html).toContain("拆一行数字账");
    expect(html).toContain("Head 1");
  });

  it("separates the training and inference mask timelines", () => {
    const html = render(CausalMaskPlayground);
    expect(html).toContain("一句话七道题");
    expect(html).toContain("−∞ 怎样变 0%");
    expect(html).toContain("未来还没出生");
    expect(html).toContain("输入 X");
    expect(html).toContain("目标 Y");
    expect(html).toContain("读到 <strong>快</strong>，预测 <strong>乐</strong>");
  });

  it("shows both real heads before the complete block", () => {
    const html = render(MultiHeadStackPlayground);
    expect(html).toContain("Head 1");
    expect(html).toContain("Head 2");
    expect(html).toContain("放回完整 Block");
  });

  it("keeps distribution inspection separate from generation looping", () => {
    const html = render(LogitsTopKPlayground);
    expect(html).toContain("看完整候选");
    expect(html).toContain("接回继续生成");
    expect(html).toContain("Top-k");
  });

  it("closes P4 with all nine real forward stages", () => {
    const html = render(ShapeTracePlayground);
    expect(html).toContain("Token IDs");
    expect(html).toContain("点积 + 因果 Mask");
    expect(html).toContain("选出下一 Token");
    expect(html).toContain("第 1 / 9 站");
  });
});
