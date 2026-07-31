---
id: C19
title: Attention 已经出现了，为什么还要 Transformer？
part: P3
status: ready-for-review
demo: /course/c19
updated: 2026-07-31
---

C18 给 RNN Seq2seq 加上了 Attention。Decoder 不再只拿最后一份中文摘要，而能在每个英文位置重新读取全部 Encoder states。

那不就已经解决了吗？为什么后来还要发明 Transformer？

==coral|本章区分两个容易混在一起的问题：Attention 修复的是“信息只能挤过最后 hidden”；Transformer 还要改造“序列位置必须一个等一个地计算”。理解这一区别，才不会把 Attention 和 Transformer 当成同义词。==

## 先纠正一个最容易形成的误解

Self-Attention 与 C18 的 Attention，区别不在“一个并行、一个不能并行”。**Attention 是一整类读取动作，Cross 和 Self 描述的是读取双方来自哪里：**

- C18 的 **Cross-Attention**：Query 来自英文 Decoder，Key / Value 来自中文 Encoder；
- **Self-Attention**：Query、Key、Value 来自同一条序列。

Cross-Attention 的多个位置对同样可以组成矩阵并行计算；Self-Attention 也可以带因果限制。所谓“Self-Attention 带来并行”，准确说是：**Transformer 用没有循环依赖的 Self-Attention 替换 RNN 的序列信息交换后，完整训练序列的各位置不再必须等待上一位置的本层输出。**

==orange|Cross / Self 回答“谁在读谁”；串行 / 并行回答“计算是否必须等待上一步”。这是两组不同问题。==

## C18 新修了一条路，但旧车队还在排队

C18 的结构仍然是：

```text
RNN Encoder → Cross-Attention → RNN Decoder
```

Cross-Attention 让 Decoder 当前步骤能直接读取任意 Encoder state。这缩短了**源句信息到当前输出**的通路。

可是 Encoder 生成这些 states 时仍必须：

```text
h₀ → h₁ → h₂ → h₃ → … → h_T
```

计算 $h_3$ 必须先知道 $h_2$，而 $h_2$ 又必须等 $h_1$。这不是程序员忘了同时点击几个按钮，而是公式本身存在先后依赖。

==blue|[[concept:serial-dependency|串行依赖（serial dependency）]]是后一步计算必须读取前一步尚未产生的结果，因此这些步骤不能在同一轮同时完成。==

右侧 Playground 初始停在第 0 轮。每点一次“推进 1 轮计算”，RNN 侧只能多完成一个位置。请先实际点几次，再继续读。

## “并行”不是更快的同义词

假设一排学生要填写表格。

- RNN 的规则像是：每个人必须先拿到左边同学刚算完的答案，才能开始填自己的格；
- Self-Attention 的规则像是：这一层开始时，每个人已经拿到自己的输入，可以同时写出查询，并查看规则允许读取的其他输入位置。

这里的“同时”就是**可并行**：这些位置之间没有“必须先等左边产出本层结果”的依赖。硬件可以把大量相同形状的乘法排在一起做。

它不保证真实运行时间一定缩短固定倍数。模型宽度、矩阵大小、GPU、内存、batch 和软件实现都会改变墙钟时间。右侧展示的是依赖图与计算量形状，不是假装做了一次性能测速。

## Self-Attention 怎样拿掉位置间的等待？

C18 是 Decoder 去读 Encoder，属于 Cross-Attention。现在把读取动作放到**同一条序列内部**：

1. 本层开始时，所有位置各自已经有一份输入表示；
2. 所有位置可以同时准备自己的 Query、Key、Value；
3. 所有允许的位置对一起计算分数；
4. 每个位置同时混合自己读到的信息，得到本层输出。

==blue|[[concept:self-attention|Self-Attention（自注意力）]]让同一条序列中的位置彼此读取：Query、Key、Value 都来自这条序列的本层输入。==

关键在于，第 $t$ 个输出不需要等待第 $t-1$ 个**本层输出**先算完。对一段训练文本而言，一层 Self-Attention 的所有位置可以组成大矩阵一起计算。

任意两个位置的信息通路也缩短了。RNN 中，第一个位置的信息要沿 $h_1→h_2→…→h_T$ 走很多跳才能到最后位置；一层全 Self-Attention 中，最后位置可以直接给第一个位置非零权重，形成一跳连接。

## 训练可以并行，不等于生成可以一次吐完

这里必须重新划分时间线。

### 训练时

整段训练文本已经存在。例如目标序列是 `I like learning .`，程序同时拥有所有 Token。为了继续训练下一 Token 预测，我们用因果 mask 遮住每个位置右侧的未来答案，但仍可以把所有位置的 Q/K/V 和注意力矩阵一次排进并行计算。

### 推理时

模型刚开始只有 `<BOS>`，第二个 Token 还没有生成。不存在的 Token 没有 Embedding，也没有可计算的 hidden，所以自回归生成依旧必须一个 Token 一个 Token 往外吐。

==orange|Transformer 没有让自回归生成摆脱“一次产生一个新 Token”；它主要取消了训练时序列位置之间的 RNN 等待，并让远距离信息更容易直接相连。==

现代推理会缓存已经生成位置的 K/V，避免每一步重新计算全部旧位置，但下一个新 Token 仍要等上一个生成结果。这是工程加速，不是把自回归依赖变没了。

## 代价没有消失，只是换了形状

长度为 $T$ 的全 Self-Attention 中，每个位置可能查看 $T$ 个位置，因此要形成约：

\[
T\times T=T^2
\]

个位置对。

右侧把序列从 4 拉到 12：

- RNN 的关键串行轮数从 4 增长到 12；
- 一层 Self-Attention 仍没有位置间串行等待；
- 但全注意力位置对从 $4^2=16$ 增长到 $12^2=144$。

所以这不是“RNN 慢，Attention 免费”。RNN 的难题是时间步依赖难以并行；标准全注意力的难题是长序列位置对随 $T^2$ 增长。后来的稀疏注意力、滑动窗口、线性注意力和状态空间模型，都在重新寻找这组取舍。

## Attention 还不等于完整 Transformer

如果去掉 RNN，仅靠一次 Attention 仍不够组成我们今天说的 Transformer：

- 没有循环顺序，需要让模型知道 Token 位于第几个位置；
- Attention 负责位置之间交换信息，还需要每个位置内部继续加工特征；
- 堆很多层时，需要稳定的信息直通与数值控制；
- 一组读取方式可能太单一，需要多组读取子空间。

==blue|[[concept:transformer|Transformer]]是以 Attention 为主要序列信息交换机制，并结合位置表示、前馈网络、残差连接和归一化等部件堆叠而成的神经网络架构。==

这些名词现在只需要当作门牌。C20 会先把 Encoder-only、Decoder-only 与 Encoder–Decoder 放在同一张架构家族图中，再让真实 tiny GPT 穿过完整主干；C21–C23 依次拆开 Q/K/V、因果 mask、多头、残差、归一化和 FFN。

## P3 到这里结束：我们究竟走了多远？

从 C15 到 C19，我们一直沿着同一个问题往里走：

```text
Token 的固定起点：Embedding
  → 让过去留下痕迹：RNN hidden
  → 把源句变成输出序列：Encoder–Decoder
  → 不只靠最后摘要：Cross-Attention
  → 不再让位置逐个排队：Self-Attention 成为新骨架
```

下一部不是突然换题。P4 要做的是把最后一行真正组装成 Transformer，并一路追到它怎样重新产生下一 Token logits。

## 退出任务

读完后，你应当能回答：

1. C18 的 Attention 修复了什么信息瓶颈，为什么没有消除 RNN 串行依赖？
2. 对一段完整训练文本，Self-Attention 的位置为什么可以并行计算？
3. 为什么 Transformer 推理仍然一次生成一个新 Token？
4. 序列长度 $T$ 增长时，RNN 串行轮数和全注意力位置对分别怎样增长？
5. 为什么 Attention 是 Transformer 的核心部件，却不等于完整 Transformer？
