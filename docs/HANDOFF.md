# Deep Into Transformer · 交接

> 日期：2026-08-01
> 当前状态：C01–C22 已按完整课程标准逐章重做；C23–C37 的草稿与实验入口暂时标记为“未完成”，等待逐章重写与验证，见 [`STATUS.md`](./STATUS.md)。

## 30 秒说明

这是一个带真实 Playground 的交互式 LLM 底层原理教程。入口假设很低：学员可以不知道 Token、概率、向量、矩阵、神经网络和训练；终点很高：学完应能追踪真实张量、读训练日志、理解 Transformer 与后训练，并继续进入 NLP 研究和工程。

唯一不可推翻的目标写在仓库 [`AGENTS.md`](../AGENTS.md)：

> 让真正零基础的学习者最终达到 NLP 研究生甚至更高层级的理解。

现有章节、例子和代码都可以为了这个目标重写。catalog 中的 `ready-for-review` 只说明章节已通过当前完整课程审核；`content-wip` 在学员页面显示为“未完成”，表示可查看草稿但尚不能当作课程交付。两者都不代表通过真实目标学员验证。

2026-07-31 从 C04 暴露出一个系统性问题：一次性铺完 37 章让若干章节更像知识小结，Playground 也只有最小功能。此后不再把“有正文 + 有控件”当作完成；按 `AGENTS.md` 的“完整课程门槛”逐章精修。P1 的 C04–C08 已完成首轮：词表与矩阵对齐 → 相邻票据与完整稀疏计数矩阵 → 亲手归一化与 Bigram 自回归 → greedy / sampling / temperature / entropy → 四项反例结业取证。C09–C14 已把 P2 连成完整闭环：共享参数 → 单线结构上限 → 多层与非线性 → 连续 Loss → 分层训练循环 → Bigram/Transformer 同尾对照 → 点积与真实 LM Head。C12 不再让第一次阅读者先学三段偏导，而以默认主线和可选数学下潜分层；C13/C14 均从可操作现象起步，再抵达完整概率分布与真实 24 维权重计算。

## 学员怎样进入

`/course` 先用正式前言固定全课故事：学员一路追踪“文本 → Token → 向量 → 上下文 → logits → 新 Token”和“目标 → Loss → 梯度 → 参数更新”两条链；八幕均由上一种方法留下的问题推出，并可直接进入对应部分。随后提供三条路线：

1. 快速理解 LLM：15 关，先回答“下一 Token 为什么能长成助手”。
2. 真懂工作原理：28 关，补齐参数学习、序列与 Transformer。
3. 从原理到动手造：37 关，继续训练、交付、数据工程和模型适配。

路线是导航顺序，不是三份复制内容。URL 使用 `?route=fast|deep|build` 保持选择；本地只记录上次访问位置，不记录虚假的学习完成度。

目录页的完整课程地图默认展开，但其中每一部的导学默认收起；所有章页顶部的位置卡也使用同一套受控折叠。P0–P7 均提供“为什么此时学习、学完应能完成什么动作、它怎样承接前一部并把问题交给下一部”；这不是访问完成度或进度条。

## 全课因果链

```text
文字 → Token/ID → 词表概率
 → 用计数造 Bigram，暴露短上下文与稀疏
 → 用共享参数现场算分，Loss/梯度/optimizer 让参数学习
 → Embedding/RNN/Attention 让信息跨位置流动
 → Transformer block → logits → 解码
 → 数据/训练/验证/checkpoint/Model Pack/对拍
 → 规模化预训练 → SFT/偏好优化/上下文学习
 → Prompt/RAG/全量微调/LoRA 的适配选择
```

每一章结尾都应自然提出下一章的问题。发现依赖专家自行补桥时，按 `AGENTS.md` 的“小白断点审查”修正文，而不是只加术语定义。

## 仓库真相源

| 对象 | 位置 |
|---|---|
| 协作与教学硬规则 | `AGENTS.md` |
| 章节标题、顺序、状态、Playground kind | `apps/web/src/course/catalog.ts` |
| 公开前言的八幕故事 | `apps/web/src/course/catalog.ts` 的 `COURSE_STORY` |
| 总叙事与课程裁决原则 | `docs/curriculum/SPINE_NARRATIVE.md` |
| 学习路线 | `apps/web/src/course/routes.ts` |
| 正文 | `docs/chapters/C*.md` |
| 正文静态加载 | `apps/web/src/course/loadChapterMarkdown.ts` |
| Playground 注册 | `apps/web/src/course/playgrounds/registry.tsx` |
| 概念双向链接 | `apps/web/src/course/concepts.ts` |
| 模型 forward | `apps/web/src/lib/tinyCausalLm.ts`、`tinyRnnLm.ts` |
| 训练脚本 | `train/tiny_causal_lm.py`、`train/tiny_rnn_lm.py` |
| 模型产物 | `models/`、`apps/web/src/model-packs/` |
| Demo 库存 | `docs/curriculum/DEMO_INVENTORY.md` |

## 两台课程模型

### tiny-zh-char-13k

- 字符级 decoder-only causal Transformer；1 block、2 heads、`d_model=24`。
- 12,993 参数，词表 153：3 个特殊 Token + 34 行语料中的 150 个不同字符。
- 30 行更新参数，4 行只算验证 Loss；AdamW，2,200 steps。
- Python 导出 weights、config、tokenizer、provenance、training history 和 validation probes；浏览器独立重建 forward。
- 真实结果严重过拟合。这是教学证据，不是需要遮掩的成绩。

### tiny-zh-rnn-4k

- 字符 RNN，4,125 参数，1,800 steps。
- 用于展示同一输入沿时间步产生的真实 hidden states。
- C17 的固定上下文瓶颈借用该 RNN 做结构观察，不冒充翻译质量。

## Playground 真实性

- C01–C08 复用真实 tokenizer、语料、Transformer 或现场统计模型。
- C09–C14 的小型数学网络是真的计算和更新，不声称是线上大模型。
- C15–C16 使用真实模型权重；C18 同时展示明确标注的手设 Attention 与真实 self-attention。
- C26 的网页是训练日志回放，不称作网页正在训练；真实训练由 Python 脚本完成。
- C32 的 NaN/OOM/标签错位是明确标注的诊断情景，只有过拟合来自本次真实日志。
- C34 使用论文公开模型规模记录，不用假公式生成“能力分数”。
- C35 是阶段与参数状态图，不伪造助手输出；C36 的 LoRA 是真实矩阵计算。

新增 Playground 时，能从模型取得的 ID、logits、概率、embedding、attention、Loss 不得手写冒充。

## 开发与验收

```bash
pnpm install
pnpm dev
pnpm --filter @dit/web test -- --run
pnpm --filter @dit/web typecheck
pnpm --filter @dit/web build
```

交付一关不能只看编译：打开实际 `/course/cxx`，检查正文、公式、底色、按钮可发现性、状态变化和窄屏布局。涉及模型数字时还要运行 Python/浏览器对拍测试。

完成内容节点要同步 `STATUS.md`；新增或升级 Playground 要同步 `curriculum/DEMO_INVENTORY.md`。

## 下一轮最有价值的工作

不是继续堆 C38，也不是再次批量重写余下章节。C04–C22 已建立“观察现象 → 拆真实计算 → 严格对照 → 可选数学下潜 → 下一章问题”的深审样板；下一步从 C23 开始逐章继续。每次只确认一条认知跃迁、一个贯穿对象、一组真实可操作实验和一个退出任务，再进入下一章。遇到像 C12、C16、C20–C22 这样必须同时服务零基础入口与研究生终点的章节，优先使用“默认主线 + 可选下潜”，而不是让高级推导堵住顺序阅读。同时请目标学员记录每一次“这个词从哪来”“为什么能这么做”“刚才是不是切换到训练了”的停顿。
