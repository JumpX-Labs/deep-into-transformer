/** Plain-language glossary. Technical term is secondary; 白话 is primary. */

export type GlossaryEntry = {
  id: string;
  /** What learners see first */
  plain: string;
  /** Jargon they will meet in papers / code */
  term: string;
  /** One more sentence if needed */
  detail?: string;
};

export const GLOSSARY: Record<string, GlossaryEntry> = {
  token: {
    id: "token",
    plain: "一个词（或词的片段）",
    term: "token",
    detail: "模型一次处理一个序列里的一个位置。教学里先把 token 当成「一个词」。",
  },
  vector: {
    id: "vector",
    plain: "一串数字，用来代表一个词的含义",
    term: "向量 / embedding",
    detail: "比如 [0.2, 1.0, …]。格子越多（维度越高），能装的信息越多。这里用很短的数字串，只为让你看清步骤。",
  },
  attention: {
    id: "attention",
    plain: "读某个词时，决定「要看句子里哪些词、各看多少」",
    term: "attention 注意力",
    detail: "结果是一组加起来为 1 的权重，再按权重把其他词的信息混进来。",
  },
  selfAttention: {
    id: "selfAttention",
    plain: "在同一句话内部互相看",
    term: "self-attention 自注意力",
    detail: "「自」= 提问的词和被看的词都在同一边（同一句），不是一边源句、一边译文。",
  },
  query: {
    id: "query",
    plain: "提问卡：我现在是谁、我想找什么",
    term: "Query / Q",
    detail: "每个词都有一张提问卡。用它去和别人的「标签卡」比对合不合。",
  },
  key: {
    id: "key",
    plain: "标签卡：我是谁、别人搜我时怎么匹配",
    term: "Key / K",
    detail: "和提问卡对一下「合不合得上」，合得上分数就高。",
  },
  value: {
    id: "value",
    plain: "内容卡：如果别人决定看我，我贡献什么信息",
    term: "Value / V",
    detail: "匹配只决定「看多少」；真正混进结果里的是内容卡上的数字。",
  },
  score: {
    id: "score",
    plain: "合拍分数：提问卡和标签卡有多合得来",
    term: "attention score（点积）",
    detail: "数字越大，越倾向多看这个词。还不是最终比例。",
  },
  softmax: {
    id: "softmax",
    plain: "把一串分数拧成「加起来等于 1 的比例」",
    term: "softmax",
    detail: "像切蛋糕：每块都是正的，全部拼起来刚好一整块。这些比例就是注意力权重。",
  },
  weight: {
    id: "weight",
    plain: "看各词的比例（加起来 = 1）",
    term: "attention weight / α",
  },
  mask: {
    id: "mask",
    plain: "遮罩：禁止去看某些位置（比如还没生成的未来词）",
    term: "mask",
    detail: "不是把词删掉，而是在打分表上把禁止的格子打成「极小」，比例变成 0。",
  },
  causal: {
    id: "causal",
    plain: "只能看自己和左边已经出现的词，不能偷看右边",
    term: "causal mask 因果掩码",
  },
  matrix: {
    id: "matrix",
    plain: "一张表：行是「谁在提问」，列是「看向谁」",
    term: "矩阵",
    detail: "格子里的数可以是合拍分数，或最后的比例。",
  },
  transformer: {
    id: "transformer",
    plain: "一种主要靠「互相看」来处理句子的神经网络结构",
    term: "Transformer",
    detail: "ChatGPT 等大模型的骨架。我们先把「一个词如何看其他词」这件事拆开。",
  },
};
