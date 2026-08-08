# Demo / Playground 库存

> 状态：C01–C25 已完成逐章深度审核；C26–C37 保留实验草稿并标记为“未完成”（2026-08-08）。
> 前端真相：`apps/web/src/course/catalog.ts` 与 `playgrounds/registry.tsx`

## P0–P1 · 从文字到透明概率表

| 章 | kind | 实际能力与数据 |
|---|---|---|
| C01 | `token-spit` | 真实字符 tokenizer、真实 tiny Transformer forward、153 logits、逐步生成、冻结权重训练样本 Loss |
| C02 | `forward-pass` | 同一模型的 Embedding → Transformer → LM Head；真实 train/validation history |
| C03 | `vector-toys` | 同一次 forward 的 hidden × “乐”输出权重行，24 项乘积复算 logit |
| C04 | `vocab-lookup` | 三段式真实实验：从 34 行语料追踪 153 项词表来源；联动查看 `[153,24]` Embedding / LM Head 数值矩阵；交换 #10/#11 标签制造 tokenizer–权重错位反事实 |
| C05 | `cooccur` | 三段式真实计数实验：一行文本拆成带 ID 的有向相邻票据；选择上一 Token 逐票执行 `C[i,j] += 1`；查看完整 `[153,153]` 稀疏矩阵、254 个非零格与方向反例 |
| C06 | `bigram` | 三段式真实统计实验：将同一语料的整数计数逐格除成最大似然条件概率；并排验证同尾前文必得同分布；展开五步 greedy 自回归并计算整段路径概率 |
| C07 | `temperature` | 三段式真实解码实验：把“一”行还原成 11 张票区分 greedy / sampling；并排观察原始/调温分布与 entropy；用可复现种子抽 1、20、100 次比较理论概率和实验频率 |
| C08 | `checkpoint-quiz` | 四项先预测后取证的结业实验：同尾查询 key；向 35 行实验副本真实加入两张 `快→，` 票并重建；冻结 count 调温；逐 Token 暂停运行轨迹；累计 4/4 证据 |

## P2 · 参数怎样学习

| 章 | kind | 实际能力与数据 |
|---|---|---|
| C09 | `perceptron` | 真实二维感知机显微镜：从故意 4/8 分对起步；点击任意输入展开 `w₁x₁+w₂x₂+b`；三颗共享参数同步重算全部 8 点与决策边界；明确这是手动调参而非训练 |
| C10 | `mlp-boundary` | 真实 XOR 2→2→1 ReLU MLP：先以单条边界 3/4 失败；点击四角展开两颗隐藏单元与输出单元的完整乘加；两条边界组合为中间绿区；明确固定手工参数、只做 forward |
| C11 | `loss-gradient` | 下一 Token Loss 刻度尺：比较 51%/99% 同为答对的差异；滑条真实计算 `−ln p`；一键读取冻结 tiny Transformer 的“祝你生日快→乐”概率；展开整句五个真实位置及平均 NLL；明确反事实滑条与计算回放均不训练 |
| C12 | `train-step` | 一参数二分类器分双层：默认只观察左右 Loss 并逐站执行 Forward、Loss、Backward 调节报告、Optimizer 写入；可选数学层才展开有限差分、三段链式法则和导数/梯度关系；只有第四站改参数并记录 Loss；明确不是 NLP 模型或预录动画 |
| C13 | `lm-compare` | 两组完全由已知 Token 构成的“同尾、不同前文”测试；Bigram 两次严格复用同一真实计数分布，冻结 tiny Transformer 执行两次真实 forward，并按完整 153 项概率显示总变差距离；明确比较的是依赖范围而非模型排行榜 |
| C14 | `dot-product` | 二维箭头同向/垂直/反向预设、四个可拖分量、逐项乘加、长度与 cosine；用 hidden → 153 个候选 → 153 把 24 格评分尺 → 153 个 logits 的四步图解释 `[153,24]` 来源，再读取真实 tiny Transformer 的候选权重行与偏置，展开全部乘积并复算 logit；明确真实系统同时算 153 行 |

## P3–P4 · 序列与 Transformer

| 章 | kind | 实际能力与数据 |
|---|---|---|
| C15 | `embedding-space` | 真实模型包保存 `[153,24]` Token Embedding 的随机初始化与 2200 步训练后快照；固定 Token ID 对比 24 维参数变化；用“机器正在学习 / 语言模型学习”两个等长同尾前文执行真实 forward，证明输入向量距离为 0 而 hidden 已分开；保留完整 24 维余弦邻居并明确小数据过拟合边界 |
| C16 | `rnn-unroll` | 4,125 参数真实 vanilla RNN：逐 Token 展开 Embedding、上一 hidden、`Wₓxₜ`、`Wₕhₜ₋₁`、偏置、pre-activation、tanh 与真实 top-5；可逐格复算，并以同一“习”的严格对照验证上下文状态 |
| C17 | `enc-dec-contrast` | 真实 7,389 参数字符→词 vanilla RNN Seq2seq：9 组中英平行句对、中文/英文双词表；显式展示 Decoder 只在 29 个英文目标 Token 中选、训练只改变其中候选的概率；teacher forcing 逐格标出“英文原文输入”与真实 top-1，不偷喂英文的 greedy 推理；长度账本联动展示源端/目标端步数增加而 context 固定为 `[32]`；可点每个真实 Encoder hidden，确认旧式模型只用最终 context 初始化 Decoder；明确训练集极小、只能演示机制 |
| C18 | `attn-heatmap` | 真实 10,493 参数字符→词 RNN Attention Seq2seq：复用 C17 的 9 组句对；三幕先并排显示“只交最后 h”与“全部 h 动态配比”，再展示完整英文目标步×中文源位置真实热力图，最后展开 `context[d0]` 的全部乘积并复算总和；不把最大权重冒充完整因果解释 |
| C19 | `why-transformer` | 先用对照卡明确 Cross/Self 回答 Q/K/V 来自哪里、串行/并行回答是否等待上一步；同一段已知训练文本逐轮推进，RNN 每轮仅解锁一个依赖位置，一层 Self-Attention 首轮可处理全部位置；长度滑条联动 `T` 个串行轮次、1 个位置等待轮次与 `T²` 位置对；明确是架构计数而非硬件测速，并区分训练并行与自回归推理 |
| C20 | `transformer-block` | 三幕整机课：默认让“祝你生日快”的同一次真实 forward 穿过 Embedding、Pre-LN Block 与 LM Head；第二遍再切换 Encoder-only / Decoder-only / Encoder–Decoder；用 1/2/6 层结构图解释同 Shape 堆叠而不伪造多层张量 |
| C21 | `self-attn-math` | 三幕真实显微镜：先用同一 LayerNorm 输入与三套训练参数逐项验算 Q/K/V 投影来源；再展开一个头完整 `[T,T]` 权重图；最后选择 Query 行，同时复算 Q·K、softmax、每项 `weight × V[0]` 与 mixed 结果 |
| C22 | `causal-mask` | 三幕真实实验：把语料“祝你生日快乐！”错位成 7 道输入/目标题，并把一个片段放回真实 batch=24、Loss→backward→AdamW 更新时间线；用 Head 1 真实 Q/K 分数逐列展示 `S + M → softmax`，可关闭 Mask 查看泄漏；推理视角每次拖动前缀都重新 forward |
| C23 | `multi-head-stack` | 四幕 Block 装配：默认先看“跨位置收消息 / 位置内加工”两次主干更新；再并排两个真实 Head；先认 `x+a=x₁` 再按需展开 Wₒ 24 项；最后真实展示 FFN 24→48→24、第二次残差与参数更新时间 |
| C24 | `logits-topk` | 三幕真实解码：hidden × 153 把评分尺产生原始 logits；温度调整后的解码概率、Top-k 保留与重归一化采样概率分列；greedy 或真实 sampling 选出 Token，接回前缀后重新 forward |
| C25 | `shape-trace` | 三幕 P4 闭环：1–3 条真实示例组成可变 batch 盒子并显示 PAD/B/T；同一次真实 forward 九站；训练 step 与推理生成双时间线精确标出 Shape、标签、Loss、backward、AdamW 与参数状态 |

## P5–P6 · 训练与工程（以下均为未完成草稿）

| 章 | kind | 实际能力与数据 |
|---|---|---|
| C26 | `train-tiny` | 真实 2,200-step 日志回放与出生证明；网页不声称 live training |
| C27 | `train-log` | 真实 train/validation Loss、PPL 与 checkpoint 选择 |
| C28 | `model-pack` | 读取真实 pack 的 manifest/config/tokenizer/training/weight Shapes/probes |
| C29 | `explainer-pack` | 浏览器 forward 与 PyTorch IDs/logits/top-5 数值对拍 |
| C30 | `data-card` | 课程真实 34 行语料的数据卡 |
| C31 | `bpe-lab` | 浏览器现场 pair count 与 merge；不替换主模型字符 tokenizer |
| C32 | `train-medium` | 真实过拟合日志 + 明确标注的 NaN/OOM/错位诊断情景 |
| C33 | `zh-pipeline` | 数据 → tokenizer → batch → 训练 → pack → 对拍的真实 artifact 链 |

## P7 · 当代助手（以下均为未完成草稿）

| 章 | kind | 实际能力与数据 |
|---|---|---|
| C34 | `scale-map` | Gopher/Chinchilla 论文公开参数与训练 Token 对照；不伪造能力曲线 |
| C35 | `vertical-task` | 预训练/SFT/偏好优化/推理时上下文的输入、目标与参数状态 |
| C36 | `lora` | 全量/LoRA 参数计数与 `Wx + BAx` 真实矩阵计算 |
| C37 | `recap` | 选择任一因果阶段复述；不把点击记录为学习完成度 |

所有 catalog kind 已在 registry 登记。`PlaceholderPlayground` 仅保留为开发防护，不在 C01–C37 正常路径出现。
