# C19 单课设计 brief · Attention 已经出现了，为什么还要 Transformer？

## 参数

- 长期交互课程资产；P3 收束章。
- 承接：C18 已用真实 Cross-Attention 松开固定 context 瓶颈。
- 去向：C20 进入 Decoder-only Transformer 块地图。

## 灵魂

- 主线：Attention 修的是信息入口，Transformer 还要拆掉 RNN 位置间的串行等待。
- 认知跃迁：从“Attention = Transformer”到“Attention 是读取机制；Transformer 是以它替换循环信息交换后组成的新骨架”。
- 原来如此 ①：Cross-Attention 可以让 Decoder 直读 h₁，却不能让 Encoder 的 h₃ 绕过 h₂ 提前算。
- 原来如此 ②：Cross / Self 区分“谁读谁”，串行 / 并行区分“是否等上一步”；训练可并行与生成逐 Token 也不矛盾。

## 主锚点

1. 两条队伍：RNN 每轮只让下一位拿到上一位结果；Self-Attention 本层所有输入位置已就位。
2. 代价换形：`T` 个串行轮次换成一层内 `T²` 个可并行位置对。

## Playground

- 学员亲手推进轮次；第 1 轮后 RNN 完成 1 格，Self-Attention 完成整段。
- 序列长度 4–12 联动 RNN 关键轮数与全注意力位置对。
- 明示比较依赖图而非墙钟测速；单列训练与自回归推理边界。

## 衔接

- 向前：动态读取解决固定摘要。
- 向后：去掉循环后还需位置、FFN、残差、归一化与多头，C20 先给地图。
- Encoder–Decoder 与 decoder-only 的关系不在 C19 插入，由 C20 的架构家族图统一偿还。

## 砍掉了什么

- 不提前讲完整 QKV 数字、多头或 KV cache 实现。
- 不做浏览器性能测速，避免把硬件偶然结果冒充结构事实。

## 本节要现造的血肉

- 已完成：可逐轮推进、能被学员预测结果的依赖调度器。
