# 吐字之路（deep-into-transformer）

从陌生术语起步、走向 NLP 研究与工程的交互式长课：从“猜下一个 Token”到神经网络、小 GPT 与当代 LLM。仓名是历史遗留；**不是**「只讲 Transformer 的专题站」。

在线课程：[deep-into-transformer.pages.dev/course](https://deep-into-transformer.pages.dev/course)

源码与课程进度：[JumpX-Labs/deep-into-transformer](https://github.com/JumpX-Labs/deep-into-transformer)

## 这门课写给谁

它不要求你入门前已经会 Token、向量、概率、矩阵、导数或神经网络；但它也不是“看几篇科普就能懂 GPT”的轻松教程。

适合的是：愿意跟着 Playground 操作、愿意在一个算式前停下来复算、能接受第一次不完全懂而之后回读的学习者。课程会从直观现象起步，却不会在比喻处停下：你将逐步进入真实的参数、张量、训练目标、代码、工程取舍与研究问题。

如果你只想快速获得几个 AI 名词解释，这个仓库并不合适；如果你想把“模型为什么能这样做”一路追到可检查的计算，它为你而写。

## 导学：怎样使用这份课程

先记住两条贯穿全课的链：

```text
一次输出：文本 → Token → 向量 → 上下文 → logits → 概率 → 新 Token
一次学习：训练目标 → Loss → 梯度 → 参数更新 → 新的预测
```

课程不是按术语清单堆出来的。每一部都回答前一部留下的一个问题：

1. 先看已经训练好的模型怎样吐出一个 Token；
2. 亲手造 Bigram 概率表，发现它看不远也不会共享规律；
3. 让参数借助 Loss 和梯度自己改变；
4. 用 Embedding、RNN 与 Attention 让信息跨位置流动；
5. 把这些机制装成 Transformer，并追到下一 Token；
6. 再进入训练、验证、数据工程、规模化与模型适配。

每章先玩或观察一个真实现象，再追问“为什么会这样”，然后才命名机制、复算数字、进入公式或代码。第一次阅读不必在每个公式前停住；先让整台机器连起来，之后沿自己最关心的计算一路下潜。

### 现在从哪里读

- 想先建立全局直觉：`C01 → C03 → C06 → C08 → C14 → C17 → C18 → C20 → C22 → C24`。
- 想真正理解模型怎样学：从 `C01` 顺序读到 `C25`；每章 Playground 都是正文的一部分。
- 想参与后续课程建设：先读 [`docs/HANDOFF.md`](./docs/HANDOFF.md)、[`AGENTS.md`](./AGENTS.md) 和 [`docs/STATUS.md`](./docs/STATUS.md)。

目前 C01–C25 已完成逐章审核；C26–C37 保留草稿和实验入口，并在页面中明确标为“未完成”。不要把后半段的存在误解为已经交付。

章页提供三档阅读深度：默认“第一次读”会增加初级补桥和具体例子；“完整学习”保留正式主线；“研究下潜”自动展开数学与工程补充。三档共享同一条高阶课程主干，不是三份难度不同、彼此割裂的教程。

## 北极星

> **让没有既有 NLP 背景、但愿意认真学习的读者，最终达到 NLP 研究生甚至更高层级的理解。**

## 分工

| 角色 | 主战场 |
|------|--------|
| **课程内容** | `docs/chapters/*.md` |
| **Playground 实施** | `apps/web/src/course/playgrounds/` |
| **进度** | `docs/STATUS.md` |
| **完整交接** | **[`docs/HANDOFF.md`](./docs/HANDOFF.md)** ← 新人先读 |

## 本地运行

```bash
pnpm install
pnpm dev
```

| URL | 说明 |
|-----|------|
| http://localhost:5173/course | **主路径：大纲** |
| http://localhost:5173/course/c01 | 章页：左图文 · 右 Playground |

上游参考库：`./references/clone-references.sh`（克隆到 `references/github/`，不进 git）。

## 目录（整理后）

```text
docs/           内容、大纲、HANDOFF、STATUS、外部资料
apps/web/       站点（course = 主路径，pages/legacy = 旧 lab）
packages/math   矩阵/注意力纯函数
packages/curriculum  旧课程图（legacy map）
references/     开源零件索引与本地克隆
archive/        迁移说明
```

## 文档索引

| 文档 | 用途 |
|------|------|
| [docs/HANDOFF.md](./docs/HANDOFF.md) | **分工、北极星、共识、怎么开工** |
| [docs/STATUS.md](./docs/STATUS.md) | 进度看板 |
| [docs/curriculum/CHAPTERS_OUTLINE.md](./docs/curriculum/CHAPTERS_OUTLINE.md) | 37 章大纲与完成状态 |
| [docs/curriculum/DEMO_INVENTORY.md](./docs/curriculum/DEMO_INVENTORY.md) | Playground 库存 |
| [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) | 仓库分层 |
