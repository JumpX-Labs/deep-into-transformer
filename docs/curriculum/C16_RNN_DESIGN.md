# C16 单课设计 brief · 一句话怎样边读边记

## 参数

- 形式：长期交互式课程资产
- 学员：完成 C01–C15、但不默认具备线性代数或神经网络背景的 15 岁学习者
- 上一章：C15 分清 Token ID、静态 Embedding 与上下文化 hidden
- 下一章：C17 把最后一个 RNN hidden 作为整句 context，暴露固定长度瓶颈

## 灵魂

- 主线一句话：RNN 像一份固定 12 格、每读一个 Token 就重写一次的数字笔记；当前输入和上一页笔记共同决定下一页。
- 认知跃迁：从“每个 Token 只有自己的静态向量”到“上下文可以通过连续更新的状态沿时间向前流动”。
- 原来如此①：读 `<BOS>` 时旧状态全为 0；再读“祝”时，上一页 hidden 第一次真实参与新状态。
- 原来如此②：两段等长前文最后都是“习”，查到的 Embedding 完全相同，但上一页 hidden 不同，所以新 hidden 不同。

## 当前对象的门牌

- 大类：循环神经网络（RNN）
- 具体实例：字符级 vanilla / Elman-type RNN language model
- 结构：153 项词表 → 12 维 Embedding → 12 维 recurrent hidden → 153 项 LM Head
- 真实性：4,125 个真实训练参数；34 行语料；next-token prediction；AdamW 训练 1,800 步；网页只加载冻结 checkpoint 做 forward

## Playground

### 站 1：逐步读一句话

1. 选择真实输入，点击明确的“读下一个 Token”。
2. 显示当前 Token 的 Embedding 与上一状态。
3. 分开显示 `W_x x_t`、`W_h h_{t-1}` 和 `b`。
4. 选择 hidden 任一维，复算“相加 → tanh → 新 hidden”的真实数字。
5. 保存每一步状态轨迹，并显示当前 LM Head 的 top-5 下一 Token 分布。

### 站 2：同一个 Token，不同前文

严格对比“机器正在学习”与“语言模型学习”：最后的“习”及其位置相同。Embedding 距离为 0；previous hidden 与 new hidden 距离非 0。

## 退出任务

学完后，学员应能：

1. 指出每一步会变化的 `x_t`、`h_{t-1}`、`h_t` 与重复使用的 `W_x`、`W_h`、`b`；
2. 用 Playground 的真实数字复算一格 hidden；
3. 解释 RNN 的“循环”是状态参与下一步，而非重复读同一个 Token；
4. 区分训练时 BPTT 汇总共享参数梯度与当前页面的冻结 forward；
5. 说出固定宽度状态与串行信息路径会给下一章留下什么问题。

## 砍掉或下潜

- 不在主线推导完整 BPTT Jacobian；只在可选层解释梯度沿时间链返回。
- 不展开 LSTM/GRU 门公式；只给出它们为何出现的准确门牌。
- 不把网页说成正在训练；训练证据来自真实 Model Pack。
- 不把 hidden 说成可直接翻译回中文的“摘要句”；它是为降低下一 Token Loss 学出的内部向量。
