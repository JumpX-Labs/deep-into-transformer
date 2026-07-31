# Reference Map（工作版）

- **Status:** draft-v0（2026-07-30）  
- **参考原文：** 仅保存在本地工作归档；公开仓库不分发原文，见 [`../sources/README.md`](../sources/README.md)。
- **本地克隆:** `references/github/`（见 `references/README.md`，默认不进 git）  
- **与 24 周地图:** `ROADMAP_24W.md` 的阶段由本表的 Reference 填满「可运行实验」

## 我们真正原创的四件事（不重复造轮子）

1. **中文初学者叙事顺序**（与 Karpathy 故事线对齐，语言与例子本地化）  
2. **把分散 repo 组装成连续课程**（阶段门禁、作业、完成标准）  
3. **自训练模型 → 统一 Model Pack → 可视化**（适配层，不是重写 Explainer）  
4. **递进实验 + 可复现 checkpoint**（每级 Model Pack 同契约）

## 知识三角

| 角色 | 来源 | 用途 |
|------|------|------|
| 故事线 | Karpathy Zero to Hero / makemore / nanoGPT | 教学节奏 |
| 完整教材/作业 | Raschka LLMs-from-scratch | 章结构、练习 |
| 高阶工程 | Stanford CS336 | 挑战作业、系统课 |
| 中文实战 | MiniMind + UER-py | P6–P7 |
| 浏览器显微镜 | Transformer Explainer（+ 我们的导出器） | 统一前端底座 |
| Notebook 深潜 | TransformerLens / CircuitsVis / BertViz / Ecco | 分析，不挡主路径 |

## 与 ROADMAP_24W 阶段对齐

| ROADMAP 阶段 | Reference 主零件 | 克隆目录名 |
|--------------|------------------|------------|
| P1 | makemore (bigram) | `makemore` |
| P2 | micrograd, nn-zero-to-hero | `micrograd`, `nn-zero-to-hero` |
| P3 | makemore, minbpe, tiktoken, attn_vis | 同左 |
| P4 | transformer-explainer, CircuitsVis, D2L(链) | `transformer-explainer`, `CircuitsVis` |
| P5 | build-nanogpt*, nanoGPT, LLMs-from-scratch | `build-nanogpt`, `nanoGPT`, `LLMs-from-scratch` |
| P6 | MiniMind, UER-py | `minimind`, `UER-py` |
| P7 / 高阶 | CS336(链), llm.c, nanochat | `llm.c`, `nanochat` |

\* License 不清者：**只读思路 / 链接**，不复制进商业课产物（见下节）。

## License 红线（课程生产必查）

### 可作代码基础（注明保留版权声明）

- MIT: micrograd, makemore, minGPT, nanoGPT, nanochat, Transformer Explainer, TransformerLens, CircuitsVis, Netron, minbpe…  
- Apache-2.0: MiniMind, UER-py, BertViz, Transformers.js；Raschka **代码**（书中文字图片另论）  
- BSD-3: Ecco  

### 谨慎 / 勿直接改编进商业课

- Happy-LLM: CC BY-NC-SA  
- DIY-LLM, Build nanoGPT, llm-viz: 许可不清 → 链接 + 自实现  
- LLM101n: 已归档设想，不当完整教程  

## Model Pack 契约（与 ARCHITECTURE 一致，字段以本表为准）

```text
my-model/
├── manifest.json
├── config.json
├── tokenizer.json
├── model.onnx
├── tensor-map.json
├── examples.json
└── validation.json
```

**缺失零件 = 统一导出器**（nanoGPT/MiniMind/UER → Pack），不是重做可视化站。  
Explainer 现状：固定 GPT-2 ONNX，**不能**热插拔任意 checkpoint —— 适配层是 P5 里程碑。

## 十段重组课（启发用阶段编号，可与 24 周粗对齐）

| # | 主题 | 核心 Reference |
|---|------|----------------|
| 1 | 神经元/梯度 | Playground + micrograd |
| 2 | Bigram→MLP LM | makemore |
| 3 | BPE | minbpe + tiktoken |
| 4 | RNN/Seq2Seq/Attn | D2L + Colah + attn_vis |
| 5 | Transformer 拆解 | Annotated Transformer + Explainer |
| 6 | 从零 GPT-2 | Z2H + build-nanogpt + Raschka |
| 7 | 训练自己的 GPT | nanoGPT + TB/W&B |
| 8 | 中文全链路 | MiniMind + UER-py |
| 9 | Scaling/分布式 | CS336 + llm.c |
| 10 | SFT/对齐 | MiniMind + nanochat |

## 维护

- 新增启发材料 → `docs/sources/` + 本表追加一行  
- 新 clone → `references/clone-references.sh` + README 索引  
- 每章开做前：本表勾选「本章 Reference 是否已本地可读」
