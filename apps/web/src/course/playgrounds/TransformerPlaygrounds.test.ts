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
  it("starts C20 from the real machine before architecture taxonomy", () => {
    const html = render(TransformerBlockPlayground);
    expect(html).toContain("先走真实整机");
    expect(html).toContain("Token + Position Embedding");
    expect(html).toContain("向前走一站");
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
    expect(html).toContain("24 个片段");
    expect(html).toContain("AdamW · 写入新 Q/K/V");
  });

  it("starts a full block from two understandable updates before the math", () => {
    const html = render(MultiHeadStackPlayground);
    expect(html).toContain("一块 Block 只做两次更新");
    expect(html).toContain("去前文收消息");
    expect(html).toContain("在当前位置内部加工");
    expect(html).toContain("Wₒ");
    expect(html).toContain("旧笔记 x [24]");
    expect(html).toContain("FFN 24→48→24");
  });

  it("separates model scoring, filtering, and choosing a token", () => {
    const html = render(LogitsTopKPlayground);
    expect(html).toContain("模型先打分");
    expect(html).toContain("变成可选分布");
    expect(html).toContain("选出并接回");
    expect(html).toContain("153 把评分尺");
    expect(html).toContain("Top-k");
  });

  it("starts the P4 recap by making B and T visible", () => {
    const html = render(ShapeTracePlayground);
    expect(html).toContain("Shape 是盒子");
    expect(html).toContain("九站真实链");
    expect(html).toContain("训练 / 推理");
    expect(html).toContain("B · 同时几条序列");
    expect(html).toContain("[3,9,24]");
    expect(html).toContain("&lt;PAD&gt;");
  });
});
