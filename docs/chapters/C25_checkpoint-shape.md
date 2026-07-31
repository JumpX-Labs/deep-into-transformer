---
id: C25
title: 闭环：指着每个 Shape，从 Token 讲到下一 Token
part: P4
status: content-wip
demo: /course/c25
updated: 2026-07-30
---

这一章不引入新结构，只把 P0–P4 的对象放在同一条时间线上。右侧沿同一次真实 forward 设置了 9 站：Token IDs → Embedding → Q/K/V → 点积与 Mask → Attention 权重 → 混合 Value → Block hidden → logits → 选出下一 Token。之前为了看清一句话，经常省略 batch 维；真实训练通常一次处理多条序列。

设：

- (B)：一个 batch 中的序列数；
- (T)：每条序列保留的位置数；
- (d)：模型内部宽度；
- (H)：注意力头数；
- (d_h=d/H)：每头宽度；
- (V)：词表大小。

## 输入与 Embedding

Token IDs 的 Shape 是：

\[
[B,T]
\]

每个整数都是词表位置。查 Token Embedding 并加入位置表示后：

\[
[B,T]\rightarrow[B,T,d]
\]

新增的 (d) 维不是多出 (d) 个 Token，而是每个 Token 位置现在由 (d) 个内部数字描述。

## Self-Attention

线性层产生 Q、K、V，仍是 ([B,T,d])。拆成多头后通常重排为：

\[
[B,H,T,d_h]
\]

每个 Query 位置与每个 Key 位置打分，注意力权重为：

\[
[B,H,T,T]
\]

最后的两个 (T) 含义不同：倒数第二维选择“谁在发问”，最后一维选择“它正在读取谁”。权重乘 V、拼回多头后又成为 ([B,T,d])。

## Transformer 块与词表输出

残差与 FFN 处理后，块对外保持 ([B,T,d])。LM Head 为每个位置产生完整词表分数：

\[
[B,T,d]\rightarrow[B,T,V]
\]

==orange|Logits 的最后一维 (V) 才对应候选 Token；hidden 的最后一维 (d) 是内部特征，二者不能因为都是“一排数”就混为一谈。==

训练标签也是 ([B,T])：每个位置存放文本实际出现的下一 Token ID。交叉熵用标签 ID 去读取 ([B,T,V]) 中相应候选的 log-probability，再对有效位置求平均，得到一个标量 Loss。

## 训练与推理在这里分开

训练的一步：

```text
一批文本 → [B,T] IDs → [B,T,V] logits
→ 与 [B,T] 下一 Token 标签比较 → scalar Loss
→ backward → gradients → optimizer 更新参数
```

推理生成的一步：

```text
当前前缀 → [1,T] IDs → [1,T,V] logits
→ 取最后位置 [V] → 概率与解码 → 1 个新 Token
→ 追加后再次 forward
```

==orange|同一模型在两种阶段都做 forward；训练额外拥有标签、Loss、backward 和参数更新，生成额外拥有选 Token 与追加循环。==

## 你现在已经能从外到内再走回来

“祝你生日快”先切成 Token 与 ID；ID 查成向量；Self-Attention 在因果范围内混合前文；FFN 逐位置加工；LM Head 产生整张 logits 表；最后位置经过 softmax 和解码选出“乐”。训练时，“乐”来自文本下一个位置并用于 Loss，不是模型生成后再由人补写的标准答案。

到这里，我们理解的是一台已经训练好的模型怎样计算，以及训练一步怎样改变参数。下一部不再只查看别人准备好的权重：我们会从随机参数开始，真的训练一台字符级小 GPT，并记录它从胡乱猜到学会局部规律的全过程。
