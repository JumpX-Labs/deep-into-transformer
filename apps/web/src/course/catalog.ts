/**
 * 全课结构真相源（前端）——与 docs/curriculum/CHAPTERS_OUTLINE 对齐。
 * 只描述骨架：部 / 章 / demo / playground 槽位。正文不在此写。
 */

export type ChapterStatus =
  | "planned"
  | "shell"
  | "playground-ready"
  | "content-wip"
  | "ready-for-review";

export type PartId =
  | "P0"
  | "P1"
  | "P2"
  | "P3"
  | "P4"
  | "P5"
  | "P6"
  | "P7";

export type ChapterId =
  | "C01"
  | "C02"
  | "C03"
  | "C04"
  | "C05"
  | "C06"
  | "C07"
  | "C08"
  | "C09"
  | "C10"
  | "C11"
  | "C12"
  | "C13"
  | "C14"
  | "C15"
  | "C16"
  | "C17"
  | "C18"
  | "C19"
  | "C20"
  | "C21"
  | "C22"
  | "C23"
  | "C24"
  | "C25"
  | "C26"
  | "C27"
  | "C28"
  | "C29"
  | "C30"
  | "C31"
  | "C32"
  | "C33"
  | "C34"
  | "C35"
  | "C36"
  | "C37";

export type PlaygroundKind =
  | "token-spit"
  | "forward-pass"
  | "bigram"
  | "perceptron"
  | "vector-toys"
  | "vocab-lookup"
  | "cooccur"
  | "temperature"
  | "mlp-boundary"
  | "loss-gradient"
  | "train-step"
  | "lm-compare"
  | "dot-product"
  | "embedding-space"
  | "rnn-unroll"
  | "attn-heatmap"
  | "enc-dec-contrast"
  | "why-transformer"
  | "checkpoint-quiz"
  | "transformer-block"
  | "self-attn-math"
  | "causal-mask"
  | "multi-head-stack"
  | "logits-topk"
  | "shape-trace"
  | "train-tiny"
  | "train-log"
  | "model-pack"
  | "explainer-pack"
  | "data-card"
  | "bpe-lab"
  | "train-medium"
  | "zh-pipeline"
  | "vertical-task"
  | "scale-map"
  | "lora"
  | "recap"
  | "none";

export type ChapterDef = {
  id: ChapterId;
  part: PartId;
  /** 目录短标题 */
  title: string;
  /** 本关 Playground/Demo 要承载的能力（给开发用，非学员长文） */
  playground: PlaygroundKind;
  playgroundBrief: string;
  /** md 文件名（docs/chapters/ 下）；无则左栏空壳 */
  mdFile?: string;
  status: ChapterStatus;
  mvp?: boolean;
};

export type PartDef = {
  id: PartId;
  title: string;
  blurb: string;
  learnerInfo?: {
    /** 为什么此时要学这一部。 */
    purpose: string;
    /** 学完后应能亲手完成或准确解释的动作。 */
    takeaways: string[];
    /** 它怎样承前启后。 */
    bridge: string;
  };
};

export type CourseStoryStage = {
  part: PartId;
  /** 学员视角的幕标题，不是知识分类名。 */
  action: string;
  /** 上一幕留下、这一幕必须回答的问题。 */
  question: string;
  /** 这一幕完成后新增的因果解释。 */
  gain: string;
};

export const PARTS: PartDef[] = [
  {
    id: "P0",
    title: "开场：为何一个字一个字吐",
    blurb: "正确问题 + 路线 + 数字直觉",
    learnerInfo: {
      purpose:
        "先从一台已经训练好的小 Transformer 外面走一圈：文字怎样变成 Token 和 ID，模型怎样给候选打分，又怎样一次吐出一个 Token。这样后面拆开零件时，你不会忘记整台机器最终在做什么。",
      takeaways: [
        "区分 Token、Token ID、logit、概率与最终选中的 Token",
        "沿真实 tiny Transformer 的一次 forward 追到词表 logits",
        "用 hidden 与输出权重的一次乘加复算一个 logit",
        "区分训练时参数会更新，与推理时使用冻结参数生成",
      ],
      bridge:
        "P0 先让你看见一台训练好模型的输入、输出与时间线；P1 会暂时盖住神经网络，只用同一份文本亲手造出最小语言模型，追问下一 Token 概率最初从哪里来。",
    },
  },
  {
    id: "P1",
    title: "世界一：猜下一个字（表）",
    blurb: "先造一台像极简输入法联想的透明语言模型，再看清 GPT 升级了哪里",
    learnerInfo: {
      purpose:
        "先把神经网络拿掉，只保留“根据前文给下一 Token 分配概率 → 选一项 → 接回去继续”的骨架。这样进入 Transformer 时，你知道哪些是所有自回归语言模型共有的，哪些才是神经网络带来的升级。",
      takeaways: [
        "从 34 行文本造出词表与相邻 Token 计数",
        "把计数变成条件概率，并让 Bigram 逐 Token 生成",
        "区分模型分布、温度、采样和实际生成轨迹",
        "指出 Bigram 为什么像输入法联想，又为什么远远不是 GPT",
      ],
      bridge:
        "P0 让你看见 GPT 的输入与输出；P1 造出最小可解释版本；它暴露的“看不远、表太稀、不会共享规律”会直接逼出 P2 的可学习参数。",
    },
  },
  {
    id: "P2",
    title: "世界二：旋钮怎样自己学会拧",
    blurb: "从可调分数到损失、梯度与神经网络猜字",
    learnerInfo: {
      purpose:
        "P1 的计数表只能记住精确 Token 对：前文一变，地址就变；表也无法共享相似情况。现在需要认识另一种模型内部数字——它们根据输入现场算分，并能在犯错后自动调整。",
      takeaways: [
        "手动改变权重与偏置，观察同一输入的分数和边界怎样变化",
        "解释单个感知机为什么不够，以及 MLP 怎样增加可表达的形状",
        "把预测偏差压成 Loss，并追踪一次 forward、backward、optimizer update",
        "回到下一 Token 任务，比较 Bigram 与神经语言模型怎样使用前文",
      ],
      bridge:
        "P1 从数据直接数出概率；P2 让参数从预测错误中学会调整。可是输入仍是一串离散 Token，参数又该怎样接住它们、保存它们的先后关系？P3 开始解决信息怎样跨位置流动。",
    },
  },
  {
    id: "P3",
    title: "世界三：看远处",
    blurb: "词向量、RNN、翻译瓶颈与 Attention 的诞生",
    learnerInfo: {
      purpose:
        "P2 让一组参数能够学习，但语言不是一个孤立的二维点：Token 有离散 ID，句子有顺序，远处信息还可能决定当前含义。P3 要让可学习数字真正处理一段序列。",
      takeaways: [
        "区分没有语义大小的 Token ID、可学习的 Embedding 与上下文化 hidden state",
        "沿真实 RNN 的时间步观察信息怎样被带到下一位置",
        "解释固定长度 context 为什么会形成信息瓶颈",
        "亲手看见 Attention 让当前位置直接读取相关位置，并理解它为何通向 Transformer",
      ],
      bridge:
        "P2 回答参数怎样学，P3 回答序列信息怎样流动。RNN 的顺序计算与固定瓶颈留下的限制，将把我们带到 P4：拆开真实 decoder-only Transformer 的注意力、掩码与输出闭环。",
    },
  },
  {
    id: "P4",
    title: "世界四：Transformer 骨架",
    blurb: "自注意力、掩码、完整积木与出词闭环",
    learnerInfo: {
      purpose:
        "P3 已经看见 Attention 为什么能直接读取相关位置，但还没有走进一台真实 GPT 的零件内部。P4 用同一个 tiny Transformer 的真实数值，把“能看远处”落实成可检查的数据流与计算模块。",
      takeaways: [
        "从 Token ID 沿真实 decoder-only Transformer 追到每个位置的 logits",
        "用 Q、K、V、缩放点积和 softmax 算出一次 self-attention 的读取比例",
        "解释因果掩码为何阻止模型偷看未来 Token",
        "说明多头、残差、LayerNorm、FFN 和 Shape 在整块 Transformer 中各做什么",
      ],
      bridge:
        "P3 给出“信息可以跨位置流动”的机制直觉；P4 把它组装为真实的 Transformer forward。模型此刻仍是冻结的——P5 要把时间拨回它出生前，追问这些参数怎样被训练、保存和验证。",
    },
  },
  {
    id: "P5",
    title: "世界五：自造小 GPT",
    blurb: "训练、checkpoint、Model Pack",
    learnerInfo: {
      purpose:
        "看懂一趟冻结 forward 还不等于知道模型从哪里来。P5 用课程 tiny GPT 的真实训练记录、权重产物和数值对拍，补齐“参数被怎样更新，结果怎样可信地交付”的整条链。",
      takeaways: [
        "把文本自动错位成自监督下一 Token 训练样本，并说明 batch、Loss、backward 与 AdamW 的顺序",
        "读懂训练/验证曲线，识别这台小模型真实发生的过拟合",
        "解释 checkpoint 保存的状态，以及为什么网页回放不等于网页正在训练",
        "检查 Model Pack 与 Python/浏览器 forward 的数值对拍",
      ],
      bridge:
        "P4 解释一台 Transformer 怎样计算；P5 解释它怎样出生、保存和复现。可训练的模型并不自动可靠：P6 转向训练之前的输入世界——数据、切分和中文工程链路。",
    },
  },
  {
    id: "P6",
    title: "世界六：训得像回事",
    blurb: "数据、BPE、中文链路",
    learnerInfo: {
      purpose:
        "P5 的过拟合已经证明：模型结构和优化步骤只是故事的一半。它读什么文本、怎样切成 Token、数据是否可用且没有污染，同样决定模型最后会长成什么样。",
      takeaways: [
        "用数据卡追踪语料来源、处理、许可、局限与数据污染风险",
        "亲手观察 BPE 怎样从字符合并出常见子词，并理解词表大小与序列长度的取舍",
        "区分真实训练证据与明确标注的工程诊断情景",
        "把中文文本从数据到 tokenizer、训练、评估和交付串成一条工程链",
      ],
      bridge:
        "P5 让模型训练过程可追溯，P6 让输入与工程过程也可追溯。到这里已经具备造小模型的完整视野；P7 再把同一条机制放到当代大语言模型的规模、后训练与产品适配中。",
    },
  },
  {
    id: "P7",
    title: "世界七：从小 GPT 到当代助手",
    blurb: "规模化预训练、后训练、上下文学习与模型适配",
    learnerInfo: {
      purpose:
        "小 GPT 已经让我们看清基本机制，但 ChatGPT 还经历了规模化训练、后训练和运行时上下文适配。P7 只在前面已经建立的因果链上放大尺度，避免把当代助手讲成突然出现的魔法。",
      takeaways: [
        "同时看参数量、训练 Token 和计算量，理解规模化预训练仍以预测下一 Token 为核心",
        "区分预训练、SFT、偏好优化与推理时上下文学习哪些会改变参数",
        "解释 Prompt、RAG、全量微调与 LoRA 分别在什么位置适配模型",
        "带着整条 Token→训练→Transformer→交付链评估一个 LLM 产品或研究说法",
      ],
      bridge:
        "P6 给出可靠数据和训练工程的底座；P7 将其扩展到真实研究与产品决策。学完后，新的模型、论文或能力宣称都可以沿全课因果链继续拆解，而不必把它们当作黑箱。",
    },
  },
];

/**
 * 课程前言使用的总故事线。
 * 每一部必须由上一部尚未解决的问题推出，不能退化为 NLP 名词清单。
 */
export const COURSE_STORY: CourseStoryStage[] = [
  {
    part: "P0",
    action: "先看它吐",
    question: "你输入一句话后，一个 Token 究竟怎样从屏幕里跳出来？",
    gain: "先沿训练好的模型走通输入、打分、选取和继续生成，记住整台机器的任务。",
  },
  {
    part: "P1",
    action: "造一台透明版本",
    question: "先拿掉神经网络，下一 Token 的概率能不能直接从文本里数出来？",
    gain: "亲手造出 Bigram，分清语言模型的概率目标与 GPT 使用的神经网络。",
  },
  {
    part: "P2",
    action: "让旋钮自己学",
    question: "计数表不会共享规律，模型犯错后怎样知道参数应该往哪边改？",
    gain: "让权重、Loss、梯度和参数更新第一次组成真正的学习循环。",
  },
  {
    part: "P3",
    action: "让信息看得更远",
    question: "Token 变成向量以后，前面读过的内容怎样影响现在？",
    gain: "从 Embedding 走到 RNN 的随身笔记，再由瓶颈逼出 Attention。",
  },
  {
    part: "P4",
    action: "打开 Transformer",
    question: "有了 Attention，怎样把它组装成今天 GPT 使用的完整计算骨架？",
    gain: "拆开 Q、K、V、因果掩码、多头、FFN、残差和输出闭环。",
  },
  {
    part: "P5",
    action: "让小 GPT 真正出生",
    question: "看懂一次 forward 之后，这些参数究竟怎样被训练、保存和复现？",
    gain: "真实训练一台小 GPT，并检查 Loss、checkpoint、Model Pack 与数值对拍。",
  },
  {
    part: "P6",
    action: "让训练像回事",
    question: "会运行训练代码就够了吗？数据和 tokenizer 会把模型塑造成什么样？",
    gain: "补齐语料、BPE、验证、污染风险与中文训练工程链。",
  },
  {
    part: "P7",
    action: "从小 GPT 走到当代助手",
    question: "同一台预测下一 Token 的机器，为什么放大后会问答、写作和编程？",
    gain: "把规模化预训练、后训练、上下文学习与模型适配接回同一条因果链。",
  },
];

/** 全课目录（顺序即学习建议顺序） */
export const CHAPTERS: ChapterDef[] = [
  // P0
  {
    id: "C01",
    part: "P0",
    title: "机器怎样读一句话，又怎样写出下一块？",
    playground: "token-spit",
    playgroundBrief: "文字切分 → Token ID → 下一 Token 分布 → 自回归循环 → 训练损失",
    mdFile: "C01_why-gpt-spits-tokens.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C02",
    part: "P0",
    title: "Token ID 怎样变成一排 logits？",
    playground: "forward-pass",
    playgroundBrief: "用真实 tiny Transformer 追踪 Token IDs → embedding → context → logits",
    mdFile: "C02_forward-pass.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C03",
    part: "P0",
    title: "数字工具箱①：向量 · 矩阵 · 乘加",
    playground: "vector-toys",
    playgroundBrief: "小维向量展示、矩阵×向量逐步高亮",
    mdFile: "C03_math-toolbox-1.md",
    status: "ready-for-review",
    mvp: true,
  },
  // P1
  {
    id: "C04",
    part: "P1",
    title: "词表是怎样造出来的？",
    playground: "vocab-lookup",
    playgroundBrief: "从 34 行语料造出 153 项词表；联动查看真实 Embedding / LM Head 矩阵，并用错位实验理解 ID 对齐",
    mdFile: "C04_vocab.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C05",
    part: "P1",
    title: "把语料摊开：谁后面常跟谁？",
    playground: "cooccur",
    playgroundBrief: "把 34 行语料拆成 373 张相邻票据，逐票累加真实计数，并查看完整 153×153 稀疏矩阵与方向反例",
    mdFile: "C05_counts.md",
    status: "ready-for-review",
  },
  {
    id: "C06",
    part: "P1",
    title: "Bigram：只看最后一个 Token，也能生成",
    playground: "bigram",
    playgroundBrief: "亲手执行 count ÷ row total；并排验证同尾前文共享分布；展开五步贪心生成与整段 Bigram 概率",
    mdFile: "C06_bigram-birthday.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C07",
    part: "P1",
    title: "同一张概率表，为什么每次吐得不一样？",
    playground: "temperature",
    playgroundBrief: "用真实票袋区分 greedy 与 sampling；并排观察原始/调温分布与 entropy；按可复现种子抽 1、20、100 次",
    mdFile: "C07_temperature.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C08",
    part: "P1",
    title: "它明明在查表，为什么不是查答案？",
    playground: "checkpoint-quiz",
    playgroundBrief: "先预测再执行四项真实反例：同尾查询、35 行副本重建、冻结 count 调温、单步运行轨迹；累计 4/4 证据",
    mdFile: "C08_checkpoint-generate.md",
    status: "ready-for-review",
    mvp: true,
  },
  // P2
  {
    id: "C09",
    part: "P2",
    title: "固定表不够用：先造一台可调分数机",
    playground: "perceptron",
    playgroundBrief: "从故意 4/8 分对出发；点击任意点展开真实乘加；拖动三颗共享参数观察全部输入与分界线一起变化",
    mdFile: "C09_perceptron-playground.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C10",
    part: "P2",
    title: "一刀分不开怎么办：从一个单元到 MLP",
    playground: "mlp-boundary",
    playgroundBrief: "从 XOR 的 3/4 单线失败出发；点选四角逐步核验真实 2→2→1 ReLU MLP，看到两条边界组成绿区",
    mdFile: "C10_mlp-layer.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C11",
    part: "P2",
    title: "到底错了多少：把预测错误变成 Loss",
    playground: "loss-gradient",
    playgroundBrief: "从 51%/99% 同为答对的粗尺出发；拖动目标概率观察真实 NLL 曲线，并读取 tiny Transformer 五个位置的真实概率与平均 Loss",
    mdFile: "C11_loss-gradient.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C12",
    part: "P2",
    title: "模型怎样自己改一次参数：先跑通训练循环",
    playground: "train-step",
    playgroundBrief: "默认只跑通单参数 Forward → Loss → Backward 调节报告 → Update；可选数学层再用有限差分和链式法则复算梯度；只有第四站写入参数",
    mdFile: "C12_train-loop.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C13",
    part: "P2",
    title: "回到猜字：神经网络怎样比 Bigram 多看一步",
    playground: "lm-compare",
    playgroundBrief: "用两组同尾不同前文做真实对照：Bigram 两次严格读取同一分布，冻结 tiny Transformer 分别 forward，并用完整 153 项概率计算分布差异",
    mdFile: "C13_lm-meet.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C14",
    part: "P2",
    title: "数字工具箱②：点积怎样算出一个合拍分",
    playground: "dot-product",
    playgroundBrief: "从二维箭头的同向/垂直/反向与逐格乘加出发，再读取真实 tiny Transformer 的 24 维 hidden、候选权重行与偏置，复算一个 LM Head logit",
    mdFile: "C14_dot-product.md",
    status: "ready-for-review",
    mvp: true,
  },
  // P3
  {
    id: "C15",
    part: "P3",
    title: "Token ID 没有意义，Embedding 怎样学出位置",
    playground: "embedding-space",
    playgroundBrief: "读取真实随机初始化与 2200 步训练后 Token Embedding 快照；再用等长同尾前文证明静态输入相同、上下文化 hidden 不同",
    mdFile: "C15_embeddings.md",
    status: "ready-for-review",
  },
  {
    id: "C16",
    part: "P3",
    title: "一句话怎样边读边记：RNN 与隐状态",
    playground: "rnn-unroll",
    playgroundBrief: "真实 4,125 参数 vanilla RNN：逐步展开 Embedding、previous hidden、两路贡献、偏置、pre-activation、tanh 与 LM Head，并用同 Token 严格对照证明上下文来自 recurrent state",
    mdFile: "C16_rnn.md",
    status: "ready-for-review",
  },
  {
    id: "C17",
    part: "P3",
    title: "中文为什么能接上英文？Seq2seq 与一扇太窄的门",
    playground: "enc-dec-contrast",
    playgroundBrief: "真实 7,389 参数中英 Seq2seq：9 组平行句对、teacher forcing 与 greedy 推理、中文/英文双词表、每个 Encoder hidden 与只用最终 `[32]` context 初始化 Decoder 的瓶颈",
    mdFile: "C17_attention-idea.md",
    status: "ready-for-review",
  },
  {
    id: "C18",
    part: "P3",
    title: "别只靠最后一份笔记：Attention 让生成时回头看",
    playground: "attn-heatmap",
    playgroundBrief: "真实 10,493 参数 Attention Seq2seq：三幕比较固定/动态交接、查看完整目标×源位置热力图、逐格复算 score → weight → context",
    mdFile: "C18_enc-dec-contrast.md",
    status: "ready-for-review",
  },
  {
    id: "C19",
    part: "P3",
    title: "Attention 已经出现了，为什么还要 Transformer？",
    playground: "why-transformer",
    playgroundBrief: "先区分 Cross/Self 的数据来源与串行/并行的依赖结构，再用调度器观察 RNN 每轮解锁一格、Self-Attention 一轮处理整段及 T² 位置对",
    mdFile: "C19_checkpoint-why-tf.md",
    status: "ready-for-review",
  },
  // P4
  {
    id: "C20",
    part: "P4",
    title: "Transformer 第一次点亮：从 Token 到完整 Block",
    playground: "transformer-block",
    playgroundBrief: "默认从真实 tiny GPT 整机逐站追踪，再按需比较三种架构与同 Shape Block 堆叠",
    mdFile: "C20_transformer-block.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C21",
    part: "P4",
    title: "自注意力：同一句话怎样自己读自己",
    playground: "self-attn-math",
    playgroundBrief: "三幕真实显微镜：验算同一输入的 Q/K/V 投影 → 读取完整 [T,T] 矩阵 → 逐项复算 weight × V",
    mdFile: "C21_self-attention.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C22",
    part: "P4",
    title: "因果掩码：答案明明在右边，怎样不偷看",
    playground: "causal-mask",
    playgroundBrief: "三幕真实实验：错位训练题与 batch 更新时间线 → −∞/softmax/0% 数字账与无 Mask 反事实 → 未来尚不存在的推理前缀",
    mdFile: "C22_causal-mask.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C23",
    part: "P4",
    title: "一块 Transformer 怎样把消息写回笔记",
    playground: "multi-head-stack",
    playgroundBrief: "先用两次“主干 + 支路”建立完整 Block 地图，再下潜两个真实 Head、Wₒ、残差与 24→48→24 FFN",
    mdFile: "C23_depth-heads.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C24",
    part: "P4",
    title: "153 个候选怎样变成屏幕上的下一个 Token",
    playground: "logits-topk",
    playgroundBrief: "三幕分开真实 logits、温度/Top-k 后的采样分布与解码选择；支持 greedy、真实抽样并接回重新 forward",
    mdFile: "C24_logits-pick.md",
    status: "ready-for-review",
    mvp: true,
  },
  {
    id: "C25",
    part: "P4",
    title: "Shape 不是暗号：把一批文本从 Token 追到下一 Token",
    playground: "shape-trace",
    playgroundBrief: "可变 batch 盒子 → 同一次真实 forward 九站 → 训练更新/推理生成双时间线，逐轴解释 Shape 与参数状态",
    mdFile: "C25_checkpoint-shape.md",
    status: "ready-for-review",
    mvp: true,
  },
  // P5
  {
    id: "C26",
    part: "P5",
    title: "让参数真的动起来：训练字符级小 GPT",
    playground: "train-tiny",
    playgroundBrief: "在浏览器或本地脚本真实训练小模型，展示数据批次、loss、梯度和参数更新",
    mdFile: "C26_train-tiny.md",
    status: "content-wip",
  },
  {
    id: "C27",
    part: "P5",
    title: "它是在学习还是背答案：验证集、困惑度与 checkpoint",
    playground: "train-log",
    playgroundBrief: "日志字段说明 UI",
    mdFile: "C27_train-checkpoint.md",
    status: "content-wip",
  },
  {
    id: "C28",
    part: "P5",
    title: "训练结束不是一个模型：把权重与出生证明装进 Model Pack",
    playground: "model-pack",
    playgroundBrief: "Pack 目录树示意 + 字段",
    mdFile: "C28_model-pack.md",
    status: "content-wip",
  },
  {
    id: "C29",
    part: "P5",
    title: "把自己的模型送进显微镜：加载并核对一次 forward",
    playground: "explainer-pack",
    playgroundBrief: "Explainer 加载占位",
    mdFile: "C29_explainer-pack.md",
    status: "content-wip",
  },
  // P6
  {
    id: "C30",
    part: "P6",
    title: "模型吃什么就长成什么：语料、清洗与许可",
    playground: "data-card",
    playgroundBrief: "表单式数据卡",
    mdFile: "C30_data-card.md",
    status: "content-wip",
  },
  {
    id: "C31",
    part: "P6",
    title: "字符太碎、整词太多：BPE 怎样学习子词词表",
    playground: "bpe-lab",
    playgroundBrief: "合并步骤动画 / minbpe 链",
    mdFile: "C31_bpe.md",
    status: "content-wip",
  },
  {
    id: "C32",
    part: "P6",
    title: "模型大一点以后：训练配置、评估与常见翻车",
    playground: "train-medium",
    playgroundBrief: "案例卡片浏览",
    mdFile: "C32_train-medium.md",
    status: "content-wip",
  },
  {
    id: "C33",
    part: "P6",
    title: "把中文小模型流水线完整串起来",
    playground: "zh-pipeline",
    playgroundBrief: "流程图可点阶段",
    mdFile: "C33_zh-pipeline.md",
    status: "content-wip",
  },
  // P7
  {
    id: "C34",
    part: "P7",
    title: "小 GPT 怎样长成大语言模型：规模化自监督预训练",
    playground: "scale-map",
    playgroundBrief: "交互比较参数、数据、计算量与验证损失，区分规模效应、涌现观测和架构变化",
    mdFile: "C34_vertical.md",
    status: "content-wip",
  },
  {
    id: "C35",
    part: "P7",
    title: "预训练模型怎样变成助手：指令、偏好与上下文学习",
    playground: "vertical-task",
    playgroundBrief: "沿预训练 → SFT → 偏好优化 → 推理时上下文演示同一输入如何获得不同任务行为",
    mdFile: "C35_scale.md",
    status: "content-wip",
  },
  {
    id: "C36",
    part: "P7",
    title: "想让模型多一项本事：Prompt、RAG、SFT 还是 LoRA？",
    playground: "lora",
    playgroundBrief: "按任务条件选择适配方式，并用真实低秩矩阵计算 LoRA 增量参数与 forward 变化",
    mdFile: "C36_lora.md",
    status: "content-wip",
  },
  {
    id: "C37",
    part: "P7",
    title: "全课复盘：从一张概率表到当代 GPT 助手",
    playground: "recap",
    playgroundBrief: "选择任一阶段，用输入、参数状态、计算与输出复述全课因果链；不把点击冒充完成度",
    mdFile: "C37_recap.md",
    status: "content-wip",
  },
];

export function getChapter(id: string): ChapterDef | undefined {
  return CHAPTERS.find((c) => c.id === id);
}

export function chaptersInPart(part: PartId): ChapterDef[] {
  return CHAPTERS.filter((c) => c.part === part);
}

export function adjacentChapter(id: ChapterId): {
  prev?: ChapterDef;
  next?: ChapterDef;
} {
  const i = CHAPTERS.findIndex((c) => c.id === id);
  if (i < 0) return {};
  return {
    prev: i > 0 ? CHAPTERS[i - 1] : undefined,
    next: i < CHAPTERS.length - 1 ? CHAPTERS[i + 1] : undefined,
  };
}

export function chapterPath(id: ChapterId): string {
  return `/course/${id.toLowerCase()}`;
}
