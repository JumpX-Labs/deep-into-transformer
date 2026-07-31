---
id: C20
title: Transformer 第一次点亮：从 Token 到完整 Block
part: P4
status: ready-for-review
demo: /course/c20
updated: 2026-07-31
---

C19 结束时，我们已经知道 Transformer 为什么不再沿用 RNN 的逐位置接力：==green|同一层开始时，所有位置都已经有输入表示，因此 Self-Attention 可以让它们直接交换信息。==

但这还不是一台 Transformer。

如果只留下 Attention，位置之间虽然能“聊天”，每个位置却没有足够的内部加工；如果不断堆加工层，原来的信息又可能在长链路中难以保留。最终产生下一 Token 之前，模型还必须从内部向量重新走回词表。

==coral|本章只完成一次整机认知：认清 Transformer 的三种装法，并沿真实课程模型走通“输入准备 → 位置间通信 → 位置内加工 → 词表输出”。具体乘法分别由 C21–C24 展开。==

## 先把三张常见的 Transformer 图分开

“Transformer”不是唯一一张固定线路图。研究和产品里经常遇到三种装法。

### Encoder-only：整段文本互相理解

```text
完整输入
  ↓
双向 Self-Attention
  ↓
FFN
  ↓
每个位置的上下文表示
```

每个位置可以读取左右两侧，常用于产生文本表示。BERT 是最著名的代表之一。

### Decoder-only：根据左侧前文继续生成

```text
已有前缀
  ↓
因果 Self-Attention
  ↓
FFN
  ↓
LM Head → 下一 Token
```

每个位置只能读取自己和更早位置。==blue|[**Decoder-only Transformer**](/course/c20?concept=decoder-only#concept-map) 是只使用因果 Transformer 块进行自回归生成的架构。GPT 属于这条路线。==

### Encoder–Decoder：把一条序列变成另一条

```text
源序列 → Encoder ─────────┐
                          ↓ Cross-Attention
目标前缀 → Decoder → 下一个目标 Token
```

==blue|[**Encoder–Decoder Transformer**](/course/c20?concept=encoder-decoder-transformer#concept-map) 让 Encoder 处理源序列，Decoder 在生成目标序列时通过 Cross-Attention 读取 Encoder 表示。== 这就是 2017 年原始 Transformer 论文使用的翻译结构。C17–C18 的中文 Encoder、英文 Decoder 和 Cross-Attention，正是在为这张图铺路。

==orange|著名的“双塔 Transformer 图”和 GPT 都是 Transformer，但不是同一套装法。GPT 没有翻译 Encoder，也没有每层 Cross-Attention；它沿 decoder-only 主干生成下一 Token。==

右侧 Playground 第一幕可以在三张图之间切换。先确认当前课程为什么选择 GPT 式 decoder-only，再进入真实整机。

## 一块 Transformer 反复做两件大事

我们继续追踪同一句前文：

```text
祝你生日快
```

Tokenizer 会在开头加入 `<BOS>`，所以本次 forward 共有 6 个位置。每个位置先得到一个 24 维向量：

```text
Token ID
  ├─ 查 Token Embedding：它是什么
  └─ 查 Position Embedding：它在第几个位置
             ↓ 相加
          块输入 X
```

为什么还要位置？RNN 的先后顺序写在逐步计算里；Transformer 已经取消这条接力。如果不给每个位置额外身份，它不能仅靠 Token 集合分清“人咬狗”和“狗咬人”的排列。

进入 Transformer Block 后，主线可以先压缩成两件事：

```text
X
│
├─ ① 位置之间通信：Causal Self-Attention
│       “我应该读取前文哪些位置？”
│
└─ ② 每个位置内部加工：FFN
        “读完别人以后，我自己的 24 个特征怎样继续变化？”
```

==blue|Self-Attention 负责位置之间的信息交换。==

==blue|前馈网络（Feed-Forward Network, FFN）是独立应用在每个位置上的同一组 MLP；它不直接在位置之间传递信息。==

这两个动作不能互相替代。Attention 擅长把别处的信息搬过来，FFN 擅长在一个位置内部重新组合特征。

## 为什么图里还有 LayerNorm 和残差？

Attention 与 FFN 都不是直接覆盖主干。课程模型使用 Pre-LN 结构：

```text
X ────────────────────────┐
│                         │
└→ LayerNorm → Attention ─┴→ 相加得到 X₁

X₁ ───────────────────┐
│                     │
└→ LayerNorm → FFN ───┴→ 相加得到 X₂
```

先只用人话理解两个零件。

==blue|残差连接（residual connection）把加工支路的输出加回原输入，让原信息拥有一条更直接的通路。==

==blue|Layer Normalization 在每个位置内部整理特征的数值尺度，再用训练学到的缩放和偏移继续调整。==

它们不是装饰。Transformer 要堆很多层，信息与梯度都必须穿过很长的计算链。残差提供直通路线，归一化帮助各层在更可控的数值尺度上工作。C23 会用真实数字重新展开这两条支路。

## 现在让同一个位置穿过整机

右侧第二幕加载的是课程真实模型：

- 字符级 decoder-only causal Transformer；
- 12,993 个训练参数；
- 词表 153；
- 内部宽度 24；
- 2 个注意力头；
- 1 个 Transformer Block；
- 实际训练 2,200 步，目前页面只加载冻结参数做 forward。

选择“快”，再按“向前走一站”：

```text
Token + Position Embedding       [6,24]
→ LayerNorm ①                    [6,24]
→ Causal Self-Attention          [6,24]
→ 残差相加 ①                     [6,24]
→ LayerNorm ②                    [6,24]
→ FFN：24 → 48 → 24              [6,24]
→ 残差相加 ② / Block 输出         [6,24]
→ Final LayerNorm                [6,24]
→ LM Head                        [6,153]
```

这里最值得观察的不是某个小数，而是每一站的职责与外形：

- Attention 改变信息来源，却保持每个位置仍为 24 维；
- FFN 中间暂时扩到 48 维，离开支路时又压回 24；
- 两次残差都要求支路输出与主干拥有相同外形；
- LM Head 才把最后一维从内部宽度 24 变成词表候选数 153。

==orange|Transformer 主干一直加工“每个位置的内部表示”；只有进入 LM Head，最后一维才重新对应词表候选。==

## 为什么同一种 Block 可以堆很多层？

一块输入是 `[T,d]`，输出仍是 `[T,d]`。所以下一块可以直接接住上一块：

```text
[T,d]
  ↓ Block 1：通信一次 + 加工一次
[T,d]
  ↓ Block 2：再通信一次 + 再加工一次
[T,d]
  ↓ ...
```

配方相同不等于参数共享。标准 Transformer 的不同层通常各自拥有 Attention、FFN 和归一化参数。更深的模型不是复制同一答案，而是增加连续的可学习变换。

右侧第三幕可以把结构画成 1、2、6 层。课程模型真实只有 1 层，因此页面只演示装配关系，不伪造不存在的多层 hidden。

## 本章退出任务

读完后，你应当能不用公式回答：

- 原版 Encoder–Decoder Transformer 与 GPT 式 decoder-only 有什么结构差别？
- 一块 Transformer 中，哪个部件负责位置之间通信，哪个部件负责位置内部加工？
- 残差为什么不是“把前一步清空后重算”？
- 为什么多个 Block 能首尾相接？
- 从 `[T,24]` 什么时候变成 `[T,153]`，这两个最后维度分别表示什么？

整机已经第一次点亮。下一章只进入其中一个部件：同一个位置怎样制造 Query，怎样与每个 Key 打分，又怎样按比例混合 Value。
