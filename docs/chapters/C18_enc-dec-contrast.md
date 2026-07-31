---
id: C18
title: 别只靠最后一份笔记：Attention 让生成时回头看
part: P3
status: ready-for-review
demo: /course/c18
updated: 2026-07-31
---

C17 的 Encoder 明明为每个中文位置都写过一份 hidden，basic Seq2seq 却只把最后一份 `h_T` 交给 Decoder。

于是问题很具体：**Decoder 准备写不同英文词时，能不能重新回看整句中文，决定这一步从每个位置读多少？**

==coral|本章只建立一个新动作：每个英文生成步骤，都重新计算一组中文读取比例，再把所有 Encoder hidden 按比例混成本步 context。先看图和真实例子，再给它数学名字。==

## 先看两种交接规则

继续使用 C17 的句对：

```text
中文：我喜欢吃生日蛋糕。
英文：I like birthday cake .
```

### C17：永远只交最后一页

```text
[h₁ 我] [h₂ 喜] [h₃ 欢] … [h₉ 。]
                              │
                              └── 只有 h₉ → 固定 context → Decoder
```

不论 Decoder 准备写 `I`、`like` 还是 `birthday`，源句都只能从同一个最终状态进入。

### C18：每一步重新分配读取比例

```text
[h₁ 我] [h₂ 喜] [h₃ 欢] … [h₉ 。]
   1.4%    2.1%    1.1%       4.2%   ← 准备写 birthday 时的一次真实分配
      \      |      |        /
       按比例混合成这一步的 context → Decoder
```

上面的比例会随 Decoder 当前步骤改变。准备写另一个英文 Token 时，它会重新算一排比例，而不是继续使用同一份配方。

右侧 Playground 的第一幕把两种交接并排画出来。先点击 `I`、`like`、`birthday` 和 `cake`，只观察绿色深浅是否变化，不必立刻看公式。

==orange|C17 每一步只能继承同一份源句摘要；C18 每一步都重新决定“这次从每个中文位置读多少”。==

## 再看整张真实热力图

右侧第二幕把完整翻译过程铺成一张表：

- 横轴：中文 Encoder 的各个位置；
- 纵轴：Decoder 准备预测的英文 Token；
- 每一行总和：100%；
- 颜色越深：该中文位置在这一次 context 混合中占比越大。

例如，这台课程小模型准备写 `birthday` 时，会把较大的比例放在中文“日”附近；准备写其他英文词时，整行颜色会改变。这些不是人工填写的对齐答案，而是冻结模型真实 forward 产生的数值。

==yellow|本章模型只有 9 组训练句对，主要用于拆机制。颜色能准确表示本次 context 怎样混合，却不等于模型决策的完整人类解释。==

## 最后把图变成三个计算动作

热力图里每一行都经历同样三步。

### 1. 打分：这一页和当前需要有多匹配？

Decoder 当前状态是一排 `[32]` 数。它与每个 Encoder hidden 做 C14 学过的点积，为每个中文位置得到一个 score：

\[
e_{s,t}=\frac{q_s\cdot h_t}{\sqrt{32}}
\]

$s$ 表示当前英文步骤，$t$ 表示中文位置。中文有 $T$ 个位置，就会得到 `[T]` 个 score。

### 2. 变成比例：让整行加起来等于 100%

Score 可以是负数，也不会自动加起来等于 1。Softmax 把整排 score 一起变成非负权重：

\[
\alpha_{s,1},\alpha_{s,2},\ldots,\alpha_{s,T}
\]

这些权重的总和为 1。

### 3. 混合：不是只拿颜色最深的一页

每页 hidden 都乘自己的权重，再全部相加：

\[
c_s=\sum_{t=1}^{T}\alpha_{s,t}h_t
\]

右侧第三幕只展开 `context[d0]`。你会看到每个中文位置的 `weight × h_t[d0]`，并验证所有乘积之和恰好等于模型 forward 的 `context[d0]`。其余 31 格完全同理。

==blue|[[concept:attention|Attention（注意力）]]是为一组可读取位置计算匹配分数，把分数变成权重，再对各位置信息做加权求和。==

## 现在再给三个角色命名

到这里，我们已经实际看过三个角色：

- 当前 Decoder 状态负责“我这一步想读什么”，叫 **Query**；
- 每个 Encoder hidden 要接受匹配打分，充当 **Key**；
- 每个 Encoder hidden 也提供最终被混合的信息，充当 **Value**。

本章小模型为了保持透明，直接把 Encoder hidden 同时当作 Key 和 Value。C21 才会解释 Transformer 怎样用训练参数分别制造 Q、K、V。

==blue|[[concept:cross-attention|Cross-Attention（交叉注意力）]]指 Query 来自一组序列，而 Key、Value 来自另一组序列。本章中，Query 来自英文 Decoder，Key 和 Value 来自中文 Encoder。==

注意：`Cross` 描述的是**跨两组序列读取**，不是“不能并行”；`Self` 描述的是**在同一条序列内部读取**，也不是“并行”的同义词。C19 会把定义差别和计算结果正式拆开。

## Attention 解决了什么，还没解决什么？

它解决了 C17 的固定摘要瓶颈：Decoder 不再只能从最后一页间接取得全部中文信息。

但本章两侧仍是 RNN：Encoder 的 $h_3$ 仍要等 $h_2$，Decoder 下一步仍要等上一步状态。Attention 修了一条信息通路，没有拆掉原来的排队计算。

这就是 C19 的问题：怎样让同一条序列内部的位置直接交换信息，并用这种机制替换 RNN 的循环依赖？

## 退出任务

读完后，你应当能回答：

1. C17 的固定 context 与 C18 的动态 context 有什么区别？
2. 一行 Attention 怎样从 score 变成权重，再变成 context？
3. 为什么 Attention 不是“只选颜色最深的那个 Token”？
4. Cross-Attention 中 Query、Key、Value 分别来自哪里？
