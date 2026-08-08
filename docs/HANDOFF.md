# Deep Into Transformer · 交接

> 日期：2026-08-08
> 当前状态：C01–C25 已按完整课程标准逐章重做；C26–C37 的草稿与实验入口暂时标记为“未完成”，等待逐章重写与验证，见 [`STATUS.md`](./STATUS.md)。

## 30 秒说明

这是一个带真实 Playground 的交互式 LLM 底层原理教程。入口假设很低：学员可以不知道 Token、概率、向量、矩阵、神经网络和训练；终点很高：学完应能追踪真实张量、读训练日志、理解 Transformer 与后训练，并继续进入 NLP 研究和工程。

唯一不可推翻的目标写在仓库 [`AGENTS.md`](../AGENTS.md)：

> 让真正零基础的学习者最终达到 NLP 研究生甚至更高层级的理解。

现有章节、例子和代码都可以为了这个目标重写。catalog 中的 `ready-for-review` 只说明章节已通过当前完整课程审核；`content-wip` 在学员页面显示为“未完成”，表示可查看草稿但尚不能当作课程交付。两者都不代表通过真实目标学员验证。

2026-07-31 从 C04 暴露出一个系统性问题：一次性铺完 37 章让若干章节更像知识小结，Playground 也只有最小功能。此后不再把“有正文 + 有控件”当作完成；按 `AGENTS.md` 的“完整课程门槛”逐章精修。2026-08-08 已继续完成 C22–C25：C22 交代一条文本怎样进入真实 batch、整批 Loss 后何时更新 Q/K/V；C23 先建立“两次主干更新”的 Block，再下潜多头、Wₒ、残差、FFN 与 LayerNorm；C24 分开模型分布、截断后采样分布和解码选择；C25 用 batch 盒子和双时间线把 Shape、训练与推理串成 P4 闭环。数学终点保留，但不再堵在第一次阅读的入口。

同日又以“只保留初中数学”的 15 岁角色连续走读 C20–C25，并把解决方案做成全局能力：章页可切换“第一次读 / 完整学习 / 研究下潜”。`:::entry` 只在第一次读显示，用来补当前动作、具体映射与可暂缓边界；`:::details` 在研究模式自动展开。P4 另有六站整机位置地图，持续提示学员仍在同一次“祝你生日快 → 乐”的计算中。详细断点记录见 `docs/curriculum/P4_READING_LEVEL_AUDIT.md`。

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
- C15–C16 使用真实模型权重；C17–C18 分别使用真实训练的 RNN Seq2seq 与 Cross-Attention Seq2seq。
- C20–C25 复用真实 tiny Transformer Model Pack；C22 的 batch 与更新时间线严格来自训练脚本，C23–C25 的中间张量与 logits 来自冻结权重的真实 forward。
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

不是继续堆 C38，也不是再次批量重写余下章节。C04–C25 已建立“观察现象 → 拆真实计算 → 严格对照 → 可选数学下潜 → 下一章问题”的深审样板；下一步从 C26 开始逐章继续。每次只确认一条认知跃迁、一个贯穿对象、一组真实可操作实验和一个退出任务，再进入下一章。涉及训练日志、checkpoint 与 Model Pack 时，首先保证 15 岁学员能说清“这一步正在读什么、谁在变化、何时保存”，再进入研究级指标与工程取舍。同时请目标学员记录每一次“这个词从哪来”“为什么能这么做”“刚才是不是切换到训练了”的停顿。
