# 项目架构与内容维护（v0）

> 目标：体量变大时仍能「找得到、分得清、改得起」。

## 1. 仓库分层（物理）

```
deep-into-transformer/          # 仓名可暂保留；语义升级为「LM 主轴学习系统」
├── docs/                       # 内容与治理（Markdown 真相源）
├── references/                 # 上游项目索引 + 本地浅克隆（github/ 不进 git）
├── apps/
│   └── web/                    # 交互教学 SPA（旧 Transformer demo；暂冻结大改）
├── packages/
│   ├── math/                   # 可单测的注意力/矩阵原语
│   └── curriculum/             # 章节图（可后续对齐 24 周阶段 ID）
├── train/                      # 【预留】PyTorch / nanoGPT fork / 训练脚本（尚未建）
├── models/                     # 【预留】Model Pack 输出约定（配置/权重/探针）
└── notebooks/                  # 【预留】探索性实验（不进主路径评分）
```

### 边界铁律

| 层 | 放什么 | 不放什么 |
|----|--------|----------|
| `docs/` | 大纲、阶段契约、决策、资料原文 | 可运行训练代码、巨大权重 |
| `apps/web/` | 浏览器可交互的教学 UI | 预训练全流程、中文语料库 |
| `packages/math/` | 纯函数、无 UI | 业务文案、课程叙事 |
| `train/`（未来） | 训练入口、数据管线脚本 | 讲义长文 |

**一条原则：** 叙事在 `docs/`，可运行实验在 `apps/` 或 `train/`，用 `docs/mapping/` 交叉引用，禁止只在 UI 文案里藏「唯一真相」。

## 2. 课程内容分层（逻辑）

对齐资料中的三个终点 + 七阶段：

| 层级 | 含义 | 主要载体 |
|------|------|----------|
| L1 看懂 GPT | 矩阵运算 → 下一 token | docs + 可视化（web） |
| L2 造出 GPT | PyTorch 从零 10M–100M | train/ + 教学 fork |
| L3 训练有用模型 | 300M 预训练 + 4B 微调 | train/ + models/ packs |

24 周阶段 ID（稳定字符串，勿随意改名）：

- `P1_lm_basics`（1–3 周）
- `P2_nn_backprop`（4–6）
- `P3_emb_rnn_attn`（7–10）
- `P4_transformer`（11–14）← 现有 web demo 主要对应这里
- `P5_gpt_from_scratch`（15–18）
- `P6_zh_training`（19–22）
- `P7_capstone`（23–24 / 毕业项目）

每阶段文档最少包含：

1. 解决什么问题  
2. 必会概念清单  
3. 必做项目  
4. 完成标准（可检验句子）  
5. 暂不深挖列表  
6. 与 demo/代码映射（若有）

## 3. Model Pack 约定（P5 起强制；字段对齐 REFERENCE_MAP）

```
models/<name>-<params>/
  manifest.json       # 名称、版本、License、校验
  config.json         # 层数、隐维、头数、上下文
  tokenizer.json
  model.onnx          # 浏览器推理（Explainer / transformers.js）
  tensor-map.json     # Q/K/V、Attn、MLP、Logits 映射
  examples.json
  validation.json     # PyTorch vs ONNX 误差
  # 可选扩展：
  weights/            # 原生 ckpt
  probes/             # 中间张量、topk
  eval.md
  README.md           # 数据许可、步数、硬件、复现命令
```

**缺失零件是导出器 + Pack，不是重做可视化站。**  
浏览器层优先 fork/对接 Transformer Explainer；Notebook 层用 TransformerLens/CircuitsVis。

## 4. 内容维护流程

| 动作 | 做法 |
|------|------|
| 新外部资料 | 原文进 `docs/sources/`，摘要进 curriculum 或 decision |
| 改主路径 | 只改 `docs/curriculum/`，并在 decision 记「为何改」 |
| 改旧 demo | 先查 mapping：是否仍冻结；大改需决策「本阶段是否开工」 |
| 会话交接 | 新 agent 先读 `docs/README.md` → ARCHITECTURE → ROADMAP |

## 5. 当前状态（2026-07-30）

- **主交付重心：** 建立 docs 中枢与 24 周地图，而非继续堆 Transformer 局部页。  
- **`apps/web`：** 功能冻结倾向（可修 bug）；P4 再开工时按 mapping 重写/迁入。  
- **第二份外部资料：** 若后续到达，继续 `sources/` 编号归档。

## 6. 命名与语言

- 文档：中文为主；阶段 ID、目录名英文 slug。  
- 代码：英文标识符。  
- 版本：课程地图用 `ROADMAP_24W.md` 文内 `Status` 字段，不做复杂 semver，直到公开课再加。
