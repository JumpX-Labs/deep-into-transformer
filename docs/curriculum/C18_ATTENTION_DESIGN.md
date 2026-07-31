# C18 单课设计 brief · 别只靠最后一份笔记

## 参数

- 长期交互课程资产；学员刚完成 C17，知道 basic Seq2seq、teacher forcing、推理和固定 `[32]` context。
- 承接：C17 已让学员亲眼看到 Encoder 全部页都算了，但 Decoder 只能从最终 `c=h_T` 开始。
- 去向：C19 检查 Attention 解决信息瓶颈后，RNN 骨架为什么仍必须排队。

## 灵魂

- 主线：先用“固定最后一页 vs 每步重新配比”的图看见结构改变，再把一行热力图还原成 score → weight → context。
- 认知跃迁：从“Attention 选中一个相关词”到“Attention 对全部 Value 做随当前 Query 改变的加权混合”。
- 原来如此 ①：目标英文步一换，真实 Query、整排 score 和 weight 会一起变。
- 原来如此 ②：热力图不是装饰；任一 context 维度都能由所有 `weight × hidden` 乘积复算出来。

## 主锚点

1. C17 的“最后一页窄门”：C18 不丢掉前页，并在每个输出步重新配一杯混合信息。
2. 同一中英句对贯穿：不换成“猫睡着”或生日续写，避免学习者误判为另一个任务。

## Playground

- 真实 10,493 参数 RNN Attention Seq2seq，复用 C17 的 9 组平行句对。
- 三幕分层：旧门/新门结构图 → 完整目标×源位置热力图 → `context[d0]` 数字账。
- 点击目标英文 Token 联动结构图与热力图；最后验证加权和与 forward 数值一致。
- 明示小数据过拟合和 Attention weight 的解释边界。

## 衔接

- 向前：固定 `c` → 动态 `c_s`。
- 向后：读信息的路修好了，但 Encoder / Decoder 仍逐步等待，引出 C19。

## 砍掉了什么

- 不混入课程 tiny GPT 的 causal Self-Attention；那会让 Cross / Self 两种任务在入口打架。
- 不提前展开 Q/K/V 投影矩阵、参数来源和多头；C21–C23 偿还。

## 本节要现造的血肉

- 已完成：同一真实翻译模型的逐目标动态权重与逐维 context 复算。
