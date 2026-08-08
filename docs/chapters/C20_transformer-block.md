---
id: C20
title: Transformer 第一次点亮：从 Token 到完整 Block
part: P4
status: ready-for-review
demo: /course/c20
updated: 2026-08-08
---

C19 结束时，我们已经知道 Transformer 为什么不再沿用 RNN 的逐位置接力：==green|同一层开始时，所有位置都已经有输入表示，因此 Self-Attention 可以让它们直接交换信息。==

但“可以并行交换信息”仍然不是一台完整的语言模型。这一章先不拆螺丝，只把本课程真正研究的 GPT 式 Transformer 点亮一次。

==coral|本章只完成一次认知跃迁：你能指着一条线路，说清楚 Token 从哪里进入，表示在哪里被加工，153 个候选分数又从哪里出去。==

:::entry 第一次读，只追这一根主线

现在不需要记住 LayerNorm、残差、Q/K/V 或矩阵 Shape。先把整台机器压成四站：

```text
Token 和位置
→ Transformer Block 加工每个位置的笔记
→ LM Head 为 153 个候选打分
→ 解码程序选出下一个 Token
```

这一章读完，只要你能指出“文字从左边进，候选分数从右边出”，就可以进入 C21。陌生零件会在后面逐个偿还。

:::

## 先点亮本课程真正要拆的机器

我们继续追踪同一句前文：

```text
祝你生日快
```

本课程模型属于 ==blue|[**Decoder-only Transformer**](/course/c20?concept=decoder-only#concept-map)==：它只接收已经出现的前文，根据左侧内容继续预测下一个 Token。GPT 属于同一类装法。

先把完整线路摆出来：

```text
文字“祝你生日快”
→ Tokenizer：<BOS> 祝 你 生 日 快
→ Token + Position Embedding：每个位置得到 24 格起始笔记
→ Transformer Block：位置间收消息 + 位置内加工
→ Final LayerNorm
→ LM Head：每个位置得到 153 个 logits
→ 只取最后位置的 153 个分数，交给解码程序
```

这不是“模型先在脑中想出乐，再把它换成数字”。直到 LM Head 结束，机器手里仍然只有一排排数字；真正选出哪个 Token 是 C24 的解码步骤。

右侧 Playground 默认打开“真实整机”。它加载的是同一台课程模型：

- 字符级 decoder-only causal Transformer；
- 12,993 个训练参数；
- 词表 153，内部宽度 24；
- 2 个 Attention Head，1 个 Transformer Block；
- 实际训练 2,200 步；当前网页只加载冻结参数做 forward。

==orange|这台模型很小，但线路是真的：Embedding、Attention、FFN、LM Head 与 logits 都来自真实训练后的 Model Pack，不是手写动画。==

## 进入 Block 前：一个位置要知道“我是谁”和“我在哪”

Tokenizer 会在开头加入 `<BOS>`，所以本次 forward 有 6 个位置。每个位置先查两张表：

```text
Token ID
  ├─ Token Embedding：这个 Token 的起始参数
  └─ [[concept:position-embedding|Position Embedding]]：这个座位编号的起始参数
             ↓ 逐格相加
          Block 输入 X
```

C15 已经见过 Token Embedding：相同 Token ID 会查到同一行起始向量。但 Transformer 同一层会同时处理所有位置；若完全不提供位置身份，只看 Token 集合就无法区分“人咬狗”和“狗咬人”的排列。

:::entry “位置”不是在汉字旁边写一个自然数

可以先把 Token Embedding 想成“姓名卡”，把 Position Embedding 想成“座位卡”：

```text
“快”的姓名卡 [24]
+ 第 5 号座位卡 [24]
= “第 5 个位置上的快”的起始笔记 [24]
```

真实模型不是把数字 5 直接塞进向量。课程模型保存了一张可训练的位置参数表；第 5 个位置会查第 5 行。这些参数与 Token Embedding 一起在训练中被更新。

类比只说明“内容身份 + 顺序身份”两种来源。向量的 24 格没有人类事先写好的“姓名格”或“座位格”。

:::

## 一块 Transformer 反复做两件大事

进入 Block 后，每个位置都带着自己的 24 格笔记。Block 主线可以先压缩成两种动作：

```text
每个位置的起始笔记 X
  ↓
① Causal Self-Attention：跨位置收消息
  ↓
② FFN：留在当前位置内部加工
  ↓
每个位置的新笔记 X₂
```

==blue|Self-Attention 负责位置之间的信息交换。== “快”位置可以根据当前笔记读取 `<BOS>、祝、你、生、日、快` 已经存在的位置。

==blue|前馈网络（Feed-Forward Network, FFN）是独立应用在每个位置上的同一组 MLP。== 它不重新读取其他位置，而是继续加工已经收进当前位置笔记的信息。

:::entry 用同一个生日例子分清 Attention 和 FFN

为了理解职责，可以暂时这样想：

- Attention 像把“祝、你、生、日”等位置交来的数字消息搬到“快”的桌面；
- FFN 像“快”坐在自己的桌面前，把已经收到的数字重新组合。

边界要守住：这不是说模型里真的有一个格子写着“生日含义”，也不能只看某个 Attention 权重就宣布模型理解了生日。这个例子只对应“跨位置搬运”和“当前位置加工”的区别。

:::

两种动作不能互相替代。只有 FFN，每个位置无法直接得到别处的信息；只有 Attention，收回来的信息又缺少足够的非线性加工。

## LayerNorm 和残差先只认门牌

课程模型使用 Pre-LN 结构。Attention 与 FFN 各走一条支路，主干同时保留直接通路：

```text
X ────────────────────────┐
└→ LayerNorm → Attention ─┴→ 相加得到 X₁

X₁ ───────────────────┐
└→ LayerNorm → FFN ───┴→ 相加得到 X₂
```

==blue|残差连接（residual connection）把支路加工结果加回支路开始前的主干表示。==

==blue|Layer Normalization 在每个位置内部整理特征的数值尺度，再使用训练学到的缩放与偏移。==

:::entry 这一遍允许只记“整理”和“加回”

如果你第一次看到这张线路图，先只认两个动作：

```text
LayerNorm：支路开工前，先整理数字尺度
残差：支路算完后，不覆盖旧笔记，而是把结果逐格加回去
```

“为什么这样有利于深层网络训练”“均值和方差怎样计算”都不是本章的退出条件。C23 会跟着一格真实数字重新走一遍。

:::

## 让“快”位置真实走完整机

在 Playground 选择“快”，再反复点击“向前走一站”：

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

:::entry 方括号不是一道现在必须会算的题

`[6,24]` 先读成一句普通话：

> 现在有 6 个 Token 位置，每个位置各有 24 个内部数字。

`[6,153]` 则表示：

> 仍然有 6 个预测位置，但每个位置现在为 153 个词表候选各保存一个分数。

C25 会正式给这些轴命名。这一章只观察：Block 前后仍是每位置 24 格，LM Head 才把最后一条轴换成词表候选。

:::

这里最值得观察的是职责和外形：

- Attention 改变信息来源，但离开支路时仍回到每位置 24 格；
- FFN 中间暂时扩成 48 格，离开支路时再压回 24；
- 残差相加要求主干与支路拥有相同外形；
- LM Head 才把最后一维从内部宽度 24 换成词表大小 153。

==orange|Transformer 主干一直加工“每个位置的内部表示”；只有进入 LM Head，最后一维才重新对应词表候选。==

## 为什么同一种 Block 可以堆很多层？

一块输入是 `[T,d]`，输出仍是 `[T,d]`，所以下一块可以直接接住上一块：

```text
[T,d] → Block 1 → [T,d] → Block 2 → [T,d] → …
```

配方相同不等于参数共享。标准 Transformer 的不同层通常各自拥有 Attention、FFN 和归一化参数。课程模型真实只有 1 个 Block；Playground 的 2 层和 6 层只展示装配关系，不伪造不存在的 hidden。

:::details 第二遍再看：Transformer 还有哪两种常见装法？

“Transformer”不是唯一一张固定线路图。除了本课程主线 decoder-only，还常见：

### Encoder-only：整段文本互相理解

每个位置通常可以读取左右两侧，常用于产生文本表示。BERT 是著名代表。

### Encoder–Decoder：把一条序列变成另一条

源序列先进入 Encoder；Decoder 生成目标序列时通过 Cross-Attention 读取 Encoder 表示。2017 年原始 Transformer 论文使用的是这种翻译结构，C17–C18 已经用 RNN 版本铺过同样的角色关系。

==orange|著名的“双塔 Transformer 图”和 GPT 都使用 Transformer 积木，但不是同一套装法。GPT 没有翻译 Encoder，也没有每层 Cross-Attention。==

右侧“三种装法”允许并排切换它们。这是架构地图，不是本章第一次通读必须背下来的分类题。

:::

## 本章退出任务

第一次阅读只需要完成前三项；第四项属于完整学习：

1. 在 Playground 把“快”从 Embedding 一路送到 153 个 logits。
2. 说出 Attention 与 FFN 分别在“跨位置”还是“当前位置内部”工作。
3. 用普通话读出 `[6,24]` 与 `[6,153]`，不用解释矩阵乘法。
4. 解释为什么多个 Block 可以首尾相接，以及不同层是否通常共享参数。

整机已经第一次点亮。C21 只进入其中一个部件：当前位置怎样产生 Query，怎样与每个 Key 打分，又怎样按比例混合 Value。
