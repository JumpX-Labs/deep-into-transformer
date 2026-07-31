import type { CurriculumGraph } from "./types";

/**
 * Course graph — stable IDs for cross-chapter ports.
 * Display titles may change; IDs should not.
 */
export const curriculumGraph: CurriculumGraph = {
  courseId: "deep-into-dl-nlp",
  courseTitle: "从 MLP 到大语言模型",
  nodes: [
    {
      id: "ch02.mlp",
      title: "入门：多层感知器 MLP",
      shortTitle: "ch02 · MLP",
      chapter: 2,
      status: "stub",
      path: "/stub/ch02.mlp",
      summary: "线性投影、非线性、全连接 — FFN 与 QKV 投影的前置。",
      requires: [],
      provides: ["primitive.linear", "primitive.mlp"],
      rememberIfStub: [
        "线性层 = 向量乘矩阵 + 偏置，改变维度与坐标系。",
        "FFN 本质上是位置内的小型 MLP。",
      ],
      tutorialRef: "§2 入门：MLP",
    },
    {
      id: "ch04.rnn",
      title: "入门：循环神经网络 RNN",
      shortTitle: "ch04 · RNN",
      chapter: 4,
      status: "stub",
      path: "/stub/ch04.rnn",
      summary: "隐状态逐步更新；对比 Transformer 并行与位置编码动机。",
      requires: ["ch02.mlp"],
      provides: ["concept.hidden-state", "concept.sequential"],
      rememberIfStub: [
        "RNN 用隐状态压缩「到目前为止」的历史，逐步、难并行。",
        "全局注意力 ≠ 自动拥有顺序信息。",
      ],
      tutorialRef: "§4 入门：RNN",
    },
    {
      id: "ch06.nlp-lm",
      title: "入门：NLP 与语言模型",
      shortTitle: "ch06 · LM",
      chapter: 6,
      status: "stub",
      path: "/stub/ch06.nlp-lm",
      summary: "Token、词表、下一词预测 — Decoder 本质是 LM。",
      requires: [],
      provides: ["concept.token", "concept.language-model", "head.next-token"],
      rememberIfStub: [
        "语言模型：给定上文，预测下一个 token 的分布。",
        "自回归生成：当前输出写入下文条件。",
      ],
      tutorialRef: "§6 NLP & Language Model",
    },
    {
      id: "ch07.seq2seq-attention",
      title: "从 seq2seq 到 Attention（2015）",
      shortTitle: "ch07 · seq2seq Attn",
      chapter: 7,
      status: "stub",
      path: "/stub/ch07.seq2seq-attention",
      summary:
        "编码器–解码器读一个序列写另一个序列；Attention 让解码步对齐源端。",
      requires: ["ch04.rnn", "ch06.nlp-lm"],
      provides: [
        "concept.seq2seq",
        "concept.attention-role",
        "concept.teacher-forcing",
        "concept.cross-attention-role",
      ],
      rememberIfStub: [
        "Attention 的角色：解码第 k 步时，在源句上分配「该看哪里」的权重。",
        "Teacher forcing：训练时把标准答案前缀喂给解码器，加速学习。",
        "与 Transformer Cross-Attention 角色相同，实现形态不同（矩阵、可并行）。",
      ],
      tutorialRef: "§7 从 seq2seq 到 Attention",
    },
    {
      id: "ch09.transformer",
      title: "Attention is All You Need：Transformer（2017）",
      shortTitle: "ch09 · Transformer",
      chapter: 9,
      status: "live",
      path: "/ch09",
      summary:
        "Encoder–Decoder 枢纽：Self-Attention、因果掩码、Cross-Attention、并行训练。",
      requires: [
        "ch06.nlp-lm",
        "ch07.seq2seq-attention",
        "ch02.mlp",
      ],
      provides: [
        "attn.sdp",
        "attn.self",
        "attn.masked-self",
        "attn.cross",
        "mask.causal",
        "block.encoder",
        "block.decoder",
        "variant.enc-dec",
      ],
      tutorialRef: "§9 Transformer",
    },
    {
      id: "ch09.attn-lab",
      title: "Self-Attention 实验室",
      shortTitle: "Attention Lab",
      chapter: 9,
      status: "live",
      path: "/ch09/attn-lab",
      summary:
        "向量镜头 → 矩阵镜头：Q/K/V、缩放点积、softmax、加权 V。心脏模块。",
      requires: ["ch07.seq2seq-attention", "ch02.mlp"],
      provides: ["attn.sdp", "attn.self"],
      tutorialRef: "§10.2.2 Self-Attention",
    },
    {
      id: "ch09.mask-lab",
      title: "因果掩码实验室",
      shortTitle: "Mask Lab",
      chapter: 9,
      status: "live",
      path: "/ch09/mask-lab",
      summary: "训练整表并行 + 上三角 −∞；推理逐步可见长度。",
      requires: ["ch09.attn-lab"],
      provides: ["mask.causal", "attn.masked-self"],
      tutorialRef: "§10.3.1 带掩码的自注意力",
    },
    {
      id: "ch12.gpt-family",
      title: "GPT / GPT-2 / GPT-3",
      shortTitle: "ch12 · GPT",
      chapter: 12,
      status: "stub",
      path: "/stub/ch12.gpt-family",
      summary: "Decoder-only：砍掉 Encoder 与 Cross-Attn，保留因果 Self-Attention。",
      requires: ["ch09.transformer", "ch09.mask-lab"],
      provides: ["variant.decoder-only"],
      rememberIfStub: [
        "GPT = Transformer 解码器栈 + 因果掩码 + 语言模型头。",
        "没有 Encoder / Cross-Attention；条件全来自已生成（与 prompt）token。",
      ],
      tutorialRef: "§12 GPT 家族",
    },
    {
      id: "ch14.bert",
      title: "BERT 与双向编码",
      shortTitle: "ch14 · BERT",
      chapter: 14,
      status: "stub",
      path: "/stub/ch14.bert",
      summary: "Encoder-only：双向 Self-Attention，无因果掩码（MLM 等任务）。",
      requires: ["ch09.transformer", "ch09.attn-lab"],
      provides: ["variant.encoder-only", "mask.bidirectional"],
      rememberIfStub: [
        "BERT = Transformer 编码器栈 + 双向注意力。",
        "与 GPT 的关键分叉：mask 是「无」还是「因果」。",
      ],
      tutorialRef: "§14 BERT",
    },
  ],
};

export function getNode(id: string) {
  return curriculumGraph.nodes.find((n) => n.id === id);
}

export function getNodeByPath(path: string) {
  return curriculumGraph.nodes.find((n) => n.path === path);
}

export function getLiveNodes() {
  return curriculumGraph.nodes.filter((n) => n.status === "live");
}

export function resolveRequires(id: string) {
  const node = getNode(id);
  if (!node) return [];
  return node.requires
    .map((rid) => getNode(rid))
    .filter((n): n is NonNullable<typeof n> => Boolean(n));
}
