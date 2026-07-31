# 课程地图 · 24 周（工作版）

- **Status:** draft-v0（2026-07-30）  
- **主轴:** 语言模型（预测下一 Token）——从语言/神经网络一路到 **当代 GPT 级模型**  
- **不是:** 「Transformer 一门课」或 NLP 通史；Transformer = 路径中段（约 P4）  
- **远端对齐:** 能把小模型上练会的机制，迁移到理解 GPT‑5/6 一代（规模、数据、后训练、产品形态会变，**下一 token + Transformer 块** 的脊梁仍在）  
- **参考原文：** 仅保存在本地工作归档；公开仓库不分发原文，见 [`../sources/README.md`](../sources/README.md)。
- **节奏:** 每周 8–10 小时（理论 2 / 编码 4 / 训练 2 / 可视化 1 / 口述 1）

## 三个终点（必须同时成立）

| ID | 层级 | 可检验标准 |
|----|------|------------|
| G1 | 看懂 GPT（含当代模型在算什么） | 给定一句文本，能沿 Shape 从 Token ID 讲到下一 Token 概率；能说明「GPT‑5/6 类模型仍是此骨架的放大 + 工程/后训练，不是另一种魔法」 |
| G2 | 造出 GPT | PyTorch 从零实现并训练 10M–100M；能解释训练循环与 checkpoint |
| G3 | 训练有用模型 | 300M 从零预训练（垂直任务）+ 4B 级基座垂直微调（先 LoRA 证伪/证真）；建立「小模型机制 → 大模型使用/微调」的迁移 |

## 阶段总览

```text
P1 语言与概率     → P2 神经网络与反传 → P3 词向量·RNN·Attention
    → P4 Transformer → P5 从零 GPT → P6 中文训练流程 → P7 毕业项目
```

| 阶段 ID | 周次 | 一句话 | 核心交付 |
|---------|------|--------|----------|
| `P1_lm_basics` | 1–3 | LM = P(下一 token \| 前文) | 中文 Bigram；「祝你生日快」下一字分布 + 温度 |
| `P2_nn_backprop` | 4–6 | 参数如何被 Loss 更新 | 纯 Python 反传 → 小 MLP → PyTorch 循环 |
| `P3_emb_rnn_attn` | 7–10 | 为何需要 Transformer | 词向量；字符 RNN；微 Seq2Seq + Attention 热力图 |
| `P4_transformer` | 11–14 | 拆开 Decoder-only 块 | NumPy 单头；PyTorch Block；字符级 Decoder-only；可视化 |
| `P5_gpt_from_scratch` | 15–18 | microgpt → nanoGPT 阶梯 | Tiny→Small→Medium Model Pack |
| `P6_zh_training` | 19–22 | 会训练，不只会搭 | 语料/Tokenizer/调度/混合精度/断点；框架顺序见下 |
| `P7_capstone` | 23–24+ | 有用，不泛聊 | A: 300M ASR 清洗；B: 4B 口述整理（LoRA 优先） |

## 框架使用顺序（P6，勿反）

1. **nanoGPT Teaching Fork**（主线，代码全掌控）  
2. **UER-py**（中文预训练模块化，非入门第一套）  
3. **MiniMind**（SFT/LoRA/DPO 等全链路复盘）  
4. **Hugging Face**（工程标准，手册而非替代从零）

## 每章四问（强制）

1. 解决了什么问题？  
2. 输入/输出 Shape？  
3. 参数如何经 Loss 更新？  
4. 删掉该模块会怎样？

## 暂不深挖（明确砍掉）

HMM/CRF 全推导、传统分类大全、全体 RNN 变体、BERT 全下游、复杂 RLHF、分布式训练底层——需要时再补。

## 与现有交互 demo

见 `docs/mapping/demo-to-curriculum.md`。  
**结论：** 现 web 主要落在 **P4（及部分 P3 概念）**，且连贯性不足 → **P4 开工前大改**；P1–P2 需新实验，不宜硬塞进当前站首页。

## 与 Reference Map

可运行零件与 License 见 `docs/curriculum/REFERENCE_MAP.md`。  
本地上游代码：`./references/clone-references.sh`。  
**原创边界：** 叙事编排 + Model Pack 适配 + 中文实验；不重写 nanoGPT / Explainer 内核。

## 主例子（建议统一）

- **生成主线:** 「祝你生日快 → 乐」（与 P1 Bigram、旧 generate 页一致）  
- **对照支线:** 翻译 / Encoder–Decoder（P3 Seq2Seq、历史动机）— 不与主线抢首页
