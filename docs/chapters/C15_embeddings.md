---
id: C15
title: Token ID 没有意义，Embedding 怎样学出位置
part: P3
status: ready-for-review
demo: /course/c15
updated: 2026-07-31
---

P2 已经走完“参数怎样学习、hidden 怎样变成词表分数”的闭环。现在进入 P3，把镜头移到 hidden 的另一侧：它最初从哪里来，又怎样带上前文信息？

C14 说明了向量可以通过点积产生匹配分数。但模型最初拿到的不是一排有意义的数字，而只是 Token ID。

这时很容易产生一个合理问题：

> Embedding 是不是像以前的“预训练词向量”一样，先由别人训练好，再塞进语言模型？我们的课程模型似乎没有单独训练词向量，它们从哪里来？

这个问题没有胡说，只是把 ==blue|Tokenizer==、==blue|Token Embedding== 和以前常说的“预训练词向量”混到了一起。本章先把三者拆开。

==coral|本章要完成三件事：看懂 Token ID 怎样查到一行向量；亲眼核对课程 Embedding 的训练前后变化；分清从头预训练、继续预训练和复用预训练词向量三种情况。==

## 先把门牌、抽屉和里面的数字分开

还是看“乐”。在课程模型里，它经过的是三步：

```text
文字“乐”
   ↓ Tokenizer 按固定规则切分并查词表
Token ID #10
   ↓ 用 #10 当作行号，查 Token Embedding 表
第 #10 行的 24 个数
```

这三样东西不是同一个对象。

- “乐”是人能读的文字；
- `#10` 是词表分配的地址；
- 第 `#10` 行的 24 个数，才是神经网络会参与计算的参数。

可以把 Token ID 想成抽屉编号。编号只负责告诉模型“打开哪一格”，并不等于抽屉里的内容。

==orange|Tokenizer 的输出是 Token 和 ID，不是语义向量。Embedding 层拿到 ID 后，才从另一张参数表中查出向量。==

如果“猫”的 ID 是 80，“狗”的 ID 是 20，不能因此说猫是狗的四倍；ID 相邻的两个 Token 也未必相似。编号的大小本身没有语义。

## Token Embedding 是一张什么表？

课程词表大小为 $V=153$，模型内部宽度为 $d=24$。Token Embedding 是一张 $153\times24$ 的参数表：

\[
E\in\mathbb{R}^{V\times d}
\]

不要让公式抢跑。它只是下面这张表的缩写：

```text
Token ID #0   → 24 个数
Token ID #1   → 24 个数
……
Token ID #10  → 24 个数  ← “乐”查这一行
……
Token ID #152 → 24 个数
```

==blue|[[concept:embedding|Token Embedding（Token 嵌入）]]是用 Token ID 查出一行可训练向量的参数表，也是这个查表动作的名称。==

输入 Token ID 为 $i$ 时，模型读取参数表编号为 $i$ 的那一行：

\[
x=E[i]
\]

为什么每行恰好有 24 个数？因为课程 Transformer 的内部通道宽度是 24。后面的 Attention、MLP 和 hidden 都准备接收 24 格输入，所以每个 Token 也要先变成 24 格。

==green|课程 tiny Transformer 的词表有 153 项，所以输入表有 153 行；每行 24 个数，所以一个 Token 进入网络后先成为 24 维向量。==

这里的行号与 tokenizer 词表 ID 必须严格对齐。“乐”的 ID 是 `#10`，模型就读取编号 `#10` 的输入 Embedding 行。它不是“乐”天生携带的一组数字，而是模型参数中分配给这个词表位置的一行。

## 最容易混淆的地方：这里发生了两种“训练”

“训练 tokenizer”和“训练 Embedding”都带有“训练”两个字，但它们学的东西、使用的方法和产物都不同。

### 第一件事：先建立 tokenizer

真实大模型通常会先用一批文本建立 tokenizer。BPE 或 Unigram 等算法会根据文字片段的统计规律，决定词表中保留哪些 Token，并保存切分规则。

这个过程的产物大致是：

```text
Token 列表 + 每个 Token 的 ID + 文本切分规则
```

它的目标主要是把文字变成一串适合模型处理的离散编号，不是在训练“快乐是什么意思”的神经网络向量。

课程模型更简单，连 BPE 合并都没有做。它从 34 行课程语料中收集所有不同汉字，按固定顺序排列，再加上：

```text
<PAD>  补齐短序列
<BOS>  标记句子开始
<UNK>  接住词表外字符
```

最终得到：

```text
150 个不同字符 + 3 个特殊 Token = 153 个词表位置
```

这一步结束后，`“乐” ↔ Token ID #10` 的地址关系就冻结了。后面的 2200 步模型训练不会因为 Loss 变化而把“乐”改成另一个 ID。

### 第二件事：再训练语言模型的 Embedding

词表确定以后，程序才创建一张 `[153,24]` 的 Token Embedding 表。

我们没有下载任何预训练词向量。课程代码执行 `nn.Embedding(153,24)`，由 PyTorch 按固定随机种子产生训练起点。此时每一行都只是随机数字，还不能可靠表示词义。

然后 Embedding 和模型的其他参数一起进入 C12 已经见过的训练循环：

```text
Token ID 查出 Embedding
        ↓
Forward 产生下一 Token 概率
        ↓
Loss 衡量预测误差
        ↓
Backward 为参与计算的参数求梯度
        ↓
AdamW 更新 Embedding、Attention、MLP、LM Head……
```

==orange|Embedding 不是在语言模型训练前就自动懂词义。对这台课程模型，它从随机数开始，在同一个下一 Token 训练目标下，与整台 Transformer 一起改变了 2200 步。==

右侧 Playground 读取模型包中真实保存的两张快照：

- “训练前”：刚随机初始化、尚未执行第 1 次参数更新的 Token Embedding；
- “训练后”：完成 2200 步后网页当前使用的 Token Embedding。

点击“乐”等 Token 时，ID 始终不变，但 24 个数字会变化。这就是“Tokenizer 冻结、Embedding 被训练”的直接证据。当前网页本身只负责读取这两张快照，不会在浏览器里重新训练。

## 那我记得的“预训练词向量”是什么？

你的记忆主要来自较早或较小的 NLP 系统。Word2Vec、GloVe 等方法可以先在大语料上训练一张词向量表，其他分类器、序列模型再把这张表加载进来：

```text
别人训练好的词向量
        ↓
加载进自己的模型
        ↓
选择冻结，或者继续微调
```

这种做法今天仍然存在。但现代 GPT 类模型还有另外两种常见起点。

### 从头预训练一个新模型

常见流程是：

```text
准备大规模文本
   ↓
建立并冻结 tokenizer
   ↓
按词表大小创建 Embedding 和模型其他参数
   ↓
随机初始化模型参数
   ↓
用下一 Token 目标联合训练整台模型
```

这里可以复用一个已经设计好的 tokenizer，也可以为新语料重新建立 tokenizer；这取决于语言覆盖、代码与数字处理、训练成本和兼容目标。但 ==yellow|“复用 tokenizer”只表示复用切分规则与 ID 词表，不等于已经获得训练好的 Embedding。==

### 在已有大模型上继续训练

如果是继续预训练、微调或后训练，通常加载的是完整模型 checkpoint：

```text
tokenizer 文件
+ 已训练的 Embedding
+ 已训练的 Transformer 参数
+ 已训练的 LM Head
```

这时 Embedding 确实不是随机起点，因为它本来就是已有模型参数的一部分。训练者可以继续更新它，也可以按任务需要冻结某些参数。

所以不能笼统地问“公司是不是用预训练好的分词器做嵌入”。更准确的问题是：

> 这次是在从头预训练模型，还是从已有 checkpoint 继续？Tokenizer 是新建还是复用？Embedding 是随机初始化、从 checkpoint 加载，还是加载后被冻结？

## Token Embedding 还不是模型看到的完整输入

目前我们只打开了“这个 Token 是谁”。但同一个 Token 出现在句首和句尾，模型还需要知道它位于哪里。

课程 tiny Transformer 实际送进第一层的是：

\[
x_t=E_{token}[id_t]+E_{position}[t]
\]

翻成人话：

```text
Token Embedding：它是哪个 Token
Position Embedding：它出现在第几个位置
两排数逐格相加：交给第一层的输入
```

==yellow|C15 先专注 Token Embedding。[[concept:position-embedding|Position Embedding]] 也是可训练参数，但“为什么模型必须知道顺序”会在 C20 正式展开。==

## 输入 Embedding 与 C14 的输出评分尺不是同一件事

C14 看过 LM Head 中“乐”对应的一行输出权重。现在又出现输入 Embedding 的“乐”这一行，两者职责不同：

- 输入 Token Embedding 行：当“乐”已经出现在前文时，把它变成进入网络的向量；
- 输出权重行：当模型考虑把“乐”作为下一个 Token 时，与 hidden 做点积产生“乐”的 logit。

可以记成：

```text
“乐”已经在输入中 → 查输入 Embedding
模型正在考虑输出“乐” → 使用 LM Head 评分尺
```

有些语言模型会让两张表共享同一组参数，称为 ==blue|Weight tying（权重绑定）==；也有模型不共享。课程 tiny Transformer 当前不共享，因此这两行是分别训练的两组数字。

## 为什么训练后，相近向量可能靠在一起？

训练不会直接告诉模型：

```text
“生日”和“快乐”很接近，请把它们画在一起。
```

例如，“生日”周围经常出现“祝”“快乐”“蛋糕”，为了降低下一 Token Loss，训练可能推动这些 Token 的表示形成对预测有帮助的关系。模型不是收到了一张人写的“词义坐标表”，而是从任务压力中长出可用表示。

==orange|Embedding 的每一维通常没有稳定的人类命名；意义更多存在于许多维度共同形成的方向、距离和后续计算中。==

Playground 使用完整 24 维向量计算余弦相似度，列出当前 Token 最接近的五行。但课程模型只有 30 行参数更新文本，数据极少而且已经明显过拟合；这些邻居只能证明“真实参数确实形成了某些方向关系”，不能证明它学到了稳定的人类词义。

## 同一个 Token 的 Embedding 固定，hidden 却可以变化

Playground 还会比较两段等长前文：

```text
机器正在学习
语言模型学习
```

最后一个 Token 都是“习”，而且位于同一个位置。因此：

- 两次查到的 Token Embedding 行完全相同；
- 两次使用的 Position Embedding 也相同；
- 经过 Attention 和 MLP 后，最后位置的 hidden 却不同。

==blue|输入 Embedding 是不看上下文的静态起点；上下文化表示（contextual representation）是它与其他位置交换信息后得到的结果。==

这也说明“Embedding 就是模型对一个词的全部理解”并不准确。真正用于下一步预测的是经过许多层上下文计算后的 hidden，而不是刚查表得到的静态一行。

## 下一步：一排向量怎样开始记住顺序？

现在每个 Token 都有了自己的数字起点，但如果只分别查表，它们仍然彼此看不见：

```text
机 → 一排数
器 → 一排数
学 → 一排数
习 → 一排数
```

一句话的先后信息怎样向前流动？早期序列模型怎样一边读 Token，一边保存“到目前为止发生了什么”？C16 从 RNN 的 hidden state 开始，第一次把一排孤立的 Embedding 串成时间序列。

==gray|想核对真实工程流程，可以继续看 [SentencePiece 论文](https://arxiv.org/abs/1808.06226)与[项目说明](https://github.com/google/sentencepiece)中的“先确定词表再训练神经模型”，以及 Hugging Face 的[从头训练因果语言模型](https://huggingface.co/docs/course/chapter7/6)教程：教程先加载已经建立好的 tokenizer，再 freshly initialize 一台 GPT-2，而不是从 tokenizer 里取出预训练 Embedding。==
