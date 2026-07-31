# References · 上游项目本地镜

> **目的:** 分析与后用，**不是** 我们的原创课代码。  
> **原则:** 浅克隆、可删除重拉；默认 **不提交** `github/` 内容（见根 `.gitignore`）。

## 快速开始

```bash
# 在仓库根目录
./references/clone-references.sh
# 或只拉主干
./references/clone-references.sh --core
```

克隆位置：`references/github/<name>/`

## 索引

### 主干教程 / 训练

| 目录 | 上游 | License 摘要 | 课程用途 |
|------|------|--------------|----------|
| `micrograd` | karpathy/micrograd | MIT | P2 自动微分 |
| `makemore` | karpathy/makemore | MIT | P1–P3 LM 进化 |
| `nn-zero-to-hero` | karpathy/nn-zero-to-hero | MIT | Notebook 主线 |
| `build-nanogpt` | karpathy/build-nanogpt | ⚠️ 查仓库 | GPT 讲解顺序（慎复制） |
| `nanoGPT` | karpathy/nanoGPT | MIT | 统一训练框架 |
| `minGPT` | karpathy/minGPT | MIT | 对照实现 |
| `LLMs-from-scratch` | rasbt/LLMs-from-scratch | Apache-2.0 代码 | 教材/作业 |
| `minbpe` | karpathy/minbpe | MIT | BPE |
| `tiktoken` | openai/tiktoken | MIT | 工业 tokenizer 对照 |
| `llm.c` | karpathy/llm.c | MIT | 高性能对照 |
| `nanochat` | karpathy/nanochat | MIT | 对齐/聊天链路 |

### 中文

| 目录 | 上游 | License 摘要 | 课程用途 |
|------|------|--------------|----------|
| `happy-llm` | datawhalechina/happy-llm | CC BY-NC-SA | 参考 only |
| `diy-llm` | datawhalechina/diy-llm | ⚠️ 不明 | 参考 only |
| `minimind` | jingyaogong/minimind | Apache-2.0 | P6–P7 |
| `UER-py` | dbiir/UER-py | Apache-2.0 | 中文预训练模块化 |
| `self-llm` | datawhalechina/self-llm | 查仓库 | 后期部署案例 |

### 可视化 / 可解释

| 目录 | 上游 | License 摘要 | 课程用途 |
|------|------|--------------|----------|
| `transformer-explainer` | poloclub/transformer-explainer | MIT | **浏览器显微镜底座** |
| `llm-viz` | bbycroft/llm-viz | ⚠️ 不明 | 视觉参考 |
| `attn_vis` | abisee/attn_vis | 查仓库 | Seq2Seq 热力 |
| `bertviz` | jessevig/bertviz | Apache-2.0 | Notebook 注意力 |
| `ecco` | jalammar/ecco | BSD-3 | Logit 解释 |
| `TransformerLens` | TransformerLensOrg/TransformerLens | MIT | 机制分析 |
| `CircuitsVis` | TransformerLensOrg/CircuitsVis | MIT | UI 组件 |
| `netron` | lutzroeder/netron | MIT | 结构查看 |
| `torchview` | mert-kurttutan/torchview | MIT | 计算图 |
| `transformers.js` | huggingface/transformers.js | Apache-2.0 | 浏览器推理备选 |

### 仅链接不克隆（书/课站）

- Zero to Hero 站点、CS336、D2L、Jurafsky SLP、Colah LSTM、Jay Seq2Seq 文、TF Playground、Embedding Projector  

详见 `docs/curriculum/REFERENCE_MAP.md`。

## 分析笔记

每人/每项目若做笔记，写在：

```text
references/notes/<name>.md
```

（可提交 git；与上游源码分离。）
