import type { ChapterId } from "@/course/catalog";

export type ConceptId =
  | "vector"
  | "scalar"
  | "matrix"
  | "linear-layer"
  | "weight-bias"
  | "perceptron"
  | "decision-boundary"
  | "linear-separability"
  | "hidden-layer"
  | "activation"
  | "mlp"
  | "vocabulary"
  | "conditional-probability"
  | "bigram"
  | "sampling"
  | "temperature"
  | "entropy"
  | "sparsity"
  | "smoothing"
  | "backoff"
  | "interpolation"
  | "forward-pass"
  | "loss"
  | "negative-log-likelihood"
  | "cross-entropy"
  | "derivative"
  | "gradient"
  | "chain-rule"
  | "gradient-descent"
  | "learning-rate"
  | "backpropagation"
  | "dot-product"
  | "cosine-similarity"
  | "embedding"
  | "position-embedding"
  | "hidden-state"
  | "rnn"
  | "bptt"
  | "seq2seq"
  | "teacher-forcing"
  | "encoder-decoder"
  | "context-bottleneck"
  | "serial-dependency"
  | "cross-attention"
  | "self-attention"
  | "attention"
  | "transformer"
  | "decoder-only"
  | "encoder-decoder-transformer"
  | "causal-mask"
  | "multi-head"
  | "residual"
  | "layer-norm"
  | "ffn"
  | "logit"
  | "softmax"
  | "decoding"
  | "shape"
  | "self-supervised"
  | "batch"
  | "optimizer"
  | "validation-set"
  | "overfitting"
  | "perplexity"
  | "checkpoint"
  | "model-pack"
  | "parity-check"
  | "corpus"
  | "data-contamination"
  | "data-card"
  | "bpe"
  | "gradient-accumulation"
  | "reproducibility"
  | "scaling-law"
  | "pretraining"
  | "base-model"
  | "sft"
  | "preference-optimization"
  | "in-context-learning"
  | "prompting"
  | "rag"
  | "full-fine-tuning"
  | "lora";

export type ConceptDef = {
  id: ConceptId;
  term: string;
  plain: string;
  /** 真正承担完整解释的章节。 */
  formalChapter: ChapterId;
  /** 学习者会实际遇到该对象的章节，包括正式解释章。 */
  appearsIn: ChapterId[];
};

export const CONCEPTS: ConceptDef[] = [
  {
    id: "vector",
    term: "向量",
    plain: "一排有顺序的数；每个位置都有自己的含义。",
    formalChapter: "C03",
    appearsIn: ["C02", "C03", "C14"],
  },
  {
    id: "scalar",
    term: "标量（Scalar）",
    plain: "单独一个数；与一排数构成的向量相对。",
    formalChapter: "C14",
    appearsIn: ["C14"],
  },
  {
    id: "matrix",
    term: "矩阵",
    plain: "按行和列排好的数表，可以一次处理一整排向量。",
    formalChapter: "C03",
    appearsIn: ["C02", "C03", "C14"],
  },
  {
    id: "linear-layer",
    term: "线性层",
    plain: "用一组可学习的权重做乘加，再加上偏置。",
    formalChapter: "C03",
    appearsIn: ["C02", "C03", "C09", "C10", "C14"],
  },
  {
    id: "weight-bias",
    term: "权重与偏置",
    plain: "模型内部可学习的数字；它们决定输入怎样影响下一步分数。",
    formalChapter: "C09",
    appearsIn: ["C02", "C03", "C09", "C10", "C12", "C13", "C14", "C16"],
  },
  {
    id: "perceptron",
    term: "感知机（Perceptron）",
    plain: "用一组权重和偏置为输入算分，再用门槛输出类别的最小参数化分类器。",
    formalChapter: "C09",
    appearsIn: ["C09", "C10", "C12", "C13"],
  },
  {
    id: "decision-boundary",
    term: "决策边界",
    plain: "模型刚好改变预测类别的位置集合；二维线性分类器的边界是一条直线。",
    formalChapter: "C09",
    appearsIn: ["C09", "C10"],
  },
  {
    id: "linear-separability",
    term: "线性可分",
    plain: "存在一条直线或更高维超平面，能把不同类别完全分开的数据性质。",
    formalChapter: "C09",
    appearsIn: ["C09", "C10"],
  },
  {
    id: "hidden-layer",
    term: "隐藏层",
    plain: "位于输入与最终输出之间、把中间结果交给下一层的计算层。",
    formalChapter: "C10",
    appearsIn: ["C10", "C13"],
  },
  {
    id: "activation",
    term: "激活函数",
    plain: "在线性乘加之后加入非线性，使多层网络不再等价于单层直线。",
    formalChapter: "C10",
    appearsIn: ["C09", "C10", "C16"],
  },
  {
    id: "mlp",
    term: "MLP（多层感知机）",
    plain: "由线性层与非线性激活交替构成的前馈神经网络。",
    formalChapter: "C10",
    appearsIn: ["C10", "C20", "C23"],
  },
  {
    id: "vocabulary",
    term: "词表",
    plain: "模型允许输入和输出的全部 Token 与编号的对照表。",
    formalChapter: "C04",
    appearsIn: ["C01", "C02", "C03", "C04", "C05", "C06", "C13", "C14"],
  },
  {
    id: "conditional-probability",
    term: "条件概率",
    plain: "已知一部分信息时，另一件事发生的概率；条件写在竖线右侧。",
    formalChapter: "C06",
    appearsIn: ["C01", "C05", "C06", "C08"],
  },
  {
    id: "bigram",
    term: "Bigram（二元语言模型）",
    plain: "只用前一个 Token 作为条件，预测下一个 Token 的统计语言模型。",
    formalChapter: "C06",
    appearsIn: ["C05", "C06", "C07", "C08", "C13"],
  },
  {
    id: "sampling",
    term: "采样",
    plain: "按照概率分布随机选择一个 Token，而不是永远选择概率最高项。",
    formalChapter: "C07",
    appearsIn: ["C01", "C06", "C07", "C08", "C24"],
  },
  {
    id: "temperature",
    term: "温度",
    plain: "解码时调整概率集中程度的参数；不修改模型训练出的权重或计数。",
    formalChapter: "C07",
    appearsIn: ["C01", "C07", "C08", "C24"],
  },
  {
    id: "entropy",
    term: "Entropy（熵）",
    plain: "概率分布不确定程度的量；概率越平均，熵通常越高。",
    formalChapter: "C07",
    appearsIn: ["C07", "C24"],
  },
  {
    id: "sparsity",
    term: "稀疏",
    plain: "一张表的大多数可能位置没有观察值；Bigram 中表现为大量计数格为 0。",
    formalChapter: "C08",
    appearsIn: ["C05", "C06", "C08", "C13"],
  },
  {
    id: "smoothing",
    term: "平滑",
    plain: "从已见事件挪出少量概率给未见事件，避免未见组合全部得到 0。",
    formalChapter: "C08",
    appearsIn: ["C06", "C08"],
  },
  {
    id: "backoff",
    term: "回退",
    plain: "长上下文缺少可靠计数时，退回更短上下文的统计。",
    formalChapter: "C08",
    appearsIn: ["C08"],
  },
  {
    id: "interpolation",
    term: "插值",
    plain: "按权重混合长、短上下文给出的多个概率分布。",
    formalChapter: "C08",
    appearsIn: ["C08"],
  },
  {
    id: "loss",
    term: "Loss（损失）",
    plain: "把一次预测错得多不多压成一个可优化的数字。",
    formalChapter: "C11",
    appearsIn: ["C01", "C02", "C10", "C11", "C12", "C16"],
  },
  {
    id: "negative-log-likelihood",
    term: "负对数似然（NLL）",
    plain: "对实际出现项的概率取负对数；概率越高，数值越低。",
    formalChapter: "C11",
    appearsIn: ["C01", "C11", "C27"],
  },
  {
    id: "cross-entropy",
    term: "交叉熵（Cross-entropy）",
    plain: "衡量目标分布与模型分布不吻合程度；one-hot 目标下等于实际项的负对数似然。",
    formalChapter: "C11",
    appearsIn: ["C01", "C11", "C25", "C26", "C27"],
  },
  {
    id: "derivative",
    term: "导数（Derivative）",
    plain: "描述一个输入在当前位置发生微小变化时，输出大约朝哪边、以多快速度变化。",
    formalChapter: "C12",
    appearsIn: ["C12"],
  },
  {
    id: "gradient",
    term: "梯度",
    plain: "Loss 对每个参数的局部变化率；它指出怎样调整参数能最快增大 Loss，训练通常向反方向走。",
    formalChapter: "C12",
    appearsIn: ["C11", "C12", "C16", "C26", "C27"],
  },
  {
    id: "chain-rule",
    term: "链式法则（Chain rule）",
    plain: "把计算链各段的局部变化率连接起来，得到前面变量对最终结果的影响。",
    formalChapter: "C12",
    appearsIn: ["C12", "C26"],
  },
  {
    id: "gradient-descent",
    term: "梯度下降（Gradient descent）",
    plain: "让参数沿着 Loss 梯度的反方向移动，使 Loss 在当前位置附近倾向于下降。",
    formalChapter: "C12",
    appearsIn: ["C12", "C26", "C32"],
  },
  {
    id: "learning-rate",
    term: "学习率",
    plain: "优化器一次沿梯度方向更新参数时迈出的步长。",
    formalChapter: "C12",
    appearsIn: ["C12", "C26", "C27", "C32"],
  },
  {
    id: "forward-pass",
    term: "Forward pass（前向传播）",
    plain: "输入沿模型的计算路线向前流动，直到得到输出。",
    formalChapter: "C12",
    appearsIn: ["C02", "C03", "C10", "C12", "C16"],
  },
  {
    id: "backpropagation",
    term: "反向传播",
    plain: "从损失向后计算每个参数应怎样变化。",
    formalChapter: "C12",
    appearsIn: ["C01", "C02", "C12", "C16"],
  },
  {
    id: "dot-product",
    term: "点积",
    plain: "把两个同维向量逐项相乘再相加，得到一个匹配分数。",
    formalChapter: "C14",
    appearsIn: ["C03", "C09", "C14", "C15", "C16", "C18", "C21"],
  },
  {
    id: "cosine-similarity",
    term: "余弦相似度（Cosine similarity）",
    plain: "把点积除以两边长度，只保留两个向量的方向关系。",
    formalChapter: "C14",
    appearsIn: ["C14", "C15"],
  },
  {
    id: "embedding",
    term: "Embedding（嵌入）",
    plain: "把 Token ID 查成模型内部可以计算的向量。",
    formalChapter: "C15",
    appearsIn: ["C02", "C15", "C16"],
  },
  {
    id: "position-embedding",
    term: "Position Embedding（位置嵌入）",
    plain: "为序列中的位置编号查出一行可训练向量，让并行处理的 Token 带上顺序身份。",
    formalChapter: "C20",
    appearsIn: ["C15", "C20", "C25"],
  },
  {
    id: "hidden-state",
    term: "隐状态",
    plain: "序列模型在当前位置保存的中间向量，用来把过去的信息带到下一步。",
    formalChapter: "C16",
    appearsIn: ["C02", "C13", "C14", "C16", "C17"],
  },
  {
    id: "rnn",
    term: "RNN（循环神经网络）",
    plain: "按时间步重复使用同一组参数，用当前输入和上一步状态产生新状态。",
    formalChapter: "C16",
    appearsIn: ["C16", "C17", "C18", "C19"],
  },
  {
    id: "bptt",
    term: "BPTT（通过时间的反向传播）",
    plain: "把 RNN 的循环按时间展开，再从各位置 Loss 向后计算共享参数梯度。",
    formalChapter: "C16",
    appearsIn: ["C16"],
  },
  {
    id: "seq2seq",
    term: "Seq2seq",
    plain: "把一个序列映射成另一个序列的框架，经典形式由 Encoder 与 Decoder 组成。",
    formalChapter: "C17",
    appearsIn: ["C17", "C18"],
  },
  {
    id: "teacher-forcing",
    term: "Teacher forcing（教师强制）",
    plain: "训练序列生成模型时，用训练文本中真实出现的上一个目标 Token 作为下一步输入，而不是接回模型刚预测的 Token。",
    formalChapter: "C17",
    appearsIn: ["C17"],
  },
  {
    id: "encoder-decoder",
    term: "Encoder / Decoder",
    plain: "Encoder 把输入变成内部表示，Decoder 根据内部表示逐步产生输出。",
    formalChapter: "C17",
    appearsIn: ["C17", "C18", "C19"],
  },
  {
    id: "context-bottleneck",
    term: "固定长度上下文瓶颈",
    plain: "整段输入被压进固定维度向量，生成端无法直接返回各输入位置读取信息。",
    formalChapter: "C17",
    appearsIn: ["C16", "C17", "C18"],
  },
  {
    id: "serial-dependency",
    term: "串行依赖（Serial dependency）",
    plain: "后一步必须读取前一步尚未产生的结果，因此这些步骤不能在同一轮同时完成。",
    formalChapter: "C19",
    appearsIn: ["C16", "C19"],
  },
  {
    id: "attention",
    term: "Attention（注意力）",
    plain: "让当前位置按相关程度读取其他位置的信息。",
    formalChapter: "C18",
    appearsIn: ["C02", "C17", "C18", "C19", "C20", "C21"],
  },
  {
    id: "cross-attention",
    term: "Cross-Attention（交叉注意力）",
    plain: "Query 来自一组序列，Key 与 Value 来自另一组序列的注意力。",
    formalChapter: "C18",
    appearsIn: ["C17", "C18"],
  },
  {
    id: "self-attention",
    term: "Self-Attention（自注意力）",
    plain: "Query、Key、Value 都来自同一条序列，让序列内部各位置交换信息。",
    formalChapter: "C21",
    appearsIn: ["C18", "C19", "C20", "C21", "C22"],
  },
  {
    id: "causal-mask",
    term: "因果掩码",
    plain: "只允许当前位置读取自己与更早位置；在 softmax 前把未来分数压到负无穷，使其权重严格为 0。",
    formalChapter: "C22",
    appearsIn: ["C02", "C18", "C20", "C21", "C22", "C25"],
  },
  {
    id: "multi-head",
    term: "多头注意力",
    plain: "把模型宽度分成多个子空间，独立读取信息后再拼接投影。",
    formalChapter: "C23",
    appearsIn: ["C02", "C20", "C21", "C23", "C25"],
  },
  {
    id: "residual",
    term: "残差连接",
    plain: "把子层输入直接加回子层输出，为信息和梯度保留较短通路。",
    formalChapter: "C23",
    appearsIn: ["C20", "C23"],
  },
  {
    id: "layer-norm",
    term: "Layer Normalization",
    plain: "在每个位置内部归一化特征，并使用可学习参数重新缩放与平移。",
    formalChapter: "C23",
    appearsIn: ["C20", "C21", "C23", "C24"],
  },
  {
    id: "ffn",
    term: "FFN（前馈网络）",
    plain: "Transformer 块中独立作用于每个位置的 MLP，负责位置内部的特征加工。",
    formalChapter: "C23",
    appearsIn: ["C10", "C19", "C20", "C23", "C25"],
  },
  {
    id: "transformer",
    term: "Transformer",
    plain: "以注意力和前馈网络等部件反复处理序列的神经网络架构。",
    formalChapter: "C20",
    appearsIn: ["C02", "C13", "C19", "C20"],
  },
  {
    id: "decoder-only",
    term: "Decoder-only Transformer",
    plain: "只使用因果 Transformer 块，根据已有左侧前文自回归地产生下一 Token。GPT 属于这条架构路线。",
    formalChapter: "C20",
    appearsIn: ["C02", "C13", "C20", "C24", "C25"],
  },
  {
    id: "encoder-decoder-transformer",
    term: "Encoder–Decoder Transformer",
    plain: "Encoder 处理源序列，Decoder 在生成目标序列时通过 Cross-Attention 读取 Encoder 表示。",
    formalChapter: "C20",
    appearsIn: ["C17", "C18", "C20"],
  },
  {
    id: "logit",
    term: "Logit",
    plain: "变成概率之前，模型给每个候选 Token 的原始分数。",
    formalChapter: "C24",
    appearsIn: ["C01", "C02", "C03", "C13", "C14", "C16", "C24"],
  },
  {
    id: "softmax",
    term: "Softmax",
    plain: "把一排任意实数分数转换成总和为 1 的概率。",
    formalChapter: "C24",
    appearsIn: ["C01", "C02", "C07", "C14", "C16", "C24"],
  },
  {
    id: "decoding",
    term: "解码",
    plain: "模型产生概率分布之后，决定怎样从中选出实际 Token 的过程。",
    formalChapter: "C07",
    appearsIn: ["C01", "C07", "C08", "C13", "C24"],
  },
  {
    id: "shape",
    term: "Shape（张量形状）",
    plain: "一张数字表沿每个轴各有多长；每个轴都应能说清楚在数什么。",
    formalChapter: "C25",
    appearsIn: ["C02", "C03", "C20", "C21", "C22", "C23", "C24", "C25"],
  },
  {
    id: "self-supervised",
    term: "自监督学习",
    plain: "从数据本身构造监督信号；下一 Token 训练用文本错位自动产生目标。",
    formalChapter: "C26",
    appearsIn: ["C01", "C11", "C25", "C26", "C34"],
  },
  {
    id: "batch",
    term: "Batch",
    plain: "一次参数更新共同处理的一组训练样本。",
    formalChapter: "C26",
    appearsIn: ["C25", "C26", "C32", "C33"],
  },
  {
    id: "optimizer",
    term: "Optimizer（优化器）",
    plain: "读取参数与梯度并计算具体参数更新的训练组件。",
    formalChapter: "C12",
    appearsIn: ["C12", "C26", "C27", "C32"],
  },
  {
    id: "validation-set",
    term: "训练集 / 验证集 / 测试集",
    plain: "分别用于更新参数、选择方案和最终独立报告的数据划分。",
    formalChapter: "C27",
    appearsIn: ["C11", "C26", "C27", "C30", "C32", "C33"],
  },
  {
    id: "overfitting",
    term: "过拟合",
    plain: "训练数据表现继续改善，但未参与训练的数据不再改善甚至变差。",
    formalChapter: "C27",
    appearsIn: ["C11", "C26", "C27", "C30", "C32"],
  },
  {
    id: "perplexity",
    term: "困惑度",
    plain: "平均负对数似然的指数形式；比较时必须固定 tokenizer 与评估方式。",
    formalChapter: "C27",
    appearsIn: ["C01", "C08", "C27", "C32"],
  },
  {
    id: "checkpoint",
    term: "Checkpoint",
    plain: "训练过程中保存的可恢复状态快照，通常包含参数、优化器和进度状态。",
    formalChapter: "C27",
    appearsIn: ["C27", "C28", "C32", "C33"],
  },
  {
    id: "model-pack",
    term: "Model Pack",
    plain: "把重建推理所需的 tokenizer、配置、权重与来源信息装在一起的课程交付契约。",
    formalChapter: "C28",
    appearsIn: ["C02", "C28", "C29", "C33"],
  },
  {
    id: "parity-check",
    term: "数值对拍",
    plain: "让两套实现处理同一输入，逐层比较输出是否在容差内一致。",
    formalChapter: "C29",
    appearsIn: ["C02", "C29", "C33"],
  },
  {
    id: "corpus",
    term: "语料",
    plain: "为某个语言任务收集和组织，并带有来源与处理上下文的文本集合。",
    formalChapter: "C30",
    appearsIn: ["C04", "C05", "C13", "C26", "C30", "C31", "C33"],
  },
  {
    id: "data-contamination",
    term: "数据污染",
    plain: "评估样本或高度相似内容进入训练数据，使评估不能真实反映泛化。",
    formalChapter: "C30",
    appearsIn: ["C27", "C30", "C32"],
  },
  {
    id: "data-card",
    term: "数据卡",
    plain: "记录数据目的、来源、处理、许可、局限和已知风险的结构化说明。",
    formalChapter: "C30",
    appearsIn: ["C26", "C30", "C33"],
  },
  {
    id: "bpe",
    term: "BPE",
    plain: "反复合并语料中高频相邻 Token 对，从基础单位学习子词词表。",
    formalChapter: "C31",
    appearsIn: ["C04", "C31", "C33"],
  },
  {
    id: "gradient-accumulation",
    term: "梯度累积",
    plain: "连续汇总多个 micro-batch 的梯度，再进行一次参数更新。",
    formalChapter: "C32",
    appearsIn: ["C26", "C32", "C33"],
  },
  {
    id: "reproducibility",
    term: "可复现性",
    plain: "给定代码、数据、配置与环境后，能够重新得到可比较结果。",
    formalChapter: "C33",
    appearsIn: ["C26", "C27", "C28", "C29", "C30", "C32", "C33"],
  },
  {
    id: "scaling-law",
    term: "Scaling law（规模定律）",
    plain: "在特定模型家族、数据分布和训练设置下，规模与 Loss 等指标之间观察到的经验关系。",
    formalChapter: "C34",
    appearsIn: ["C34"],
  },
  {
    id: "pretraining",
    term: "预训练",
    plain: "先在大规模通用数据上训练模型，使它获得可迁移的表示与计算规律。",
    formalChapter: "C34",
    appearsIn: ["C26", "C33", "C34", "C35", "C37"],
  },
  {
    id: "base-model",
    term: "基础模型",
    plain: "完成预训练、但还没有被完整塑造成产品助手的模型。",
    formalChapter: "C34",
    appearsIn: ["C34", "C35", "C37"],
  },
  {
    id: "sft",
    term: "SFT（监督微调）",
    plain: "用指令与目标回答等带标签示范，继续更新预训练模型参数。",
    formalChapter: "C35",
    appearsIn: ["C35", "C36", "C37"],
  },
  {
    id: "preference-optimization",
    term: "偏好优化",
    plain: "利用回答之间的相对偏好，调整模型对不同输出的倾向。",
    formalChapter: "C35",
    appearsIn: ["C35", "C37"],
  },
  {
    id: "in-context-learning",
    term: "上下文学习",
    plain: "仅凭当前输入中的说明或示例改变任务行为，推理时通常不更新参数。",
    formalChapter: "C35",
    appearsIn: ["C35", "C37"],
  },
  {
    id: "prompting",
    term: "Prompting",
    plain: "在推理时组织指令、上下文和示例，引导已训练模型输出。",
    formalChapter: "C36",
    appearsIn: ["C35", "C36", "C37"],
  },
  {
    id: "rag",
    term: "RAG（检索增强生成）",
    plain: "生成前检索外部资料，并把相关片段放进本次模型上下文。",
    formalChapter: "C36",
    appearsIn: ["C35", "C36", "C37"],
  },
  {
    id: "full-fine-tuning",
    term: "全量微调",
    plain: "在特定任务数据上继续训练，并更新所选模型的大量或全部原参数。",
    formalChapter: "C36",
    appearsIn: ["C36"],
  },
  {
    id: "lora",
    term: "LoRA",
    plain: "冻结原权重，训练两个小矩阵，让它们的低秩乘积提供权重增量。",
    formalChapter: "C36",
    appearsIn: ["C36", "C37"],
  },
];

export function getConcept(id: ConceptId): ConceptDef {
  const concept = CONCEPTS.find((item) => item.id === id);
  if (!concept) throw new Error(`Unknown concept: ${id}`);
  return concept;
}

export function conceptsForChapter(chapterId: ChapterId): ConceptDef[] {
  return CONCEPTS.filter((concept) => concept.appearsIn.includes(chapterId));
}

export function conceptHref(id: ConceptId): string {
  const concept = getConcept(id);
  return `/course/${concept.formalChapter.toLowerCase()}?concept=${id}#concept-map`;
}
