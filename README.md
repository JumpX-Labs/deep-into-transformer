# 吐字之路（deep-into-transformer）

面向**小白用户**的长课：从猜下一个 token / 神经网络直觉，到小 GPT 与当代 GPT 理解。  
仓名是历史遗留；**不是**「只讲 Transformer 的专题站」。

目前 C01–C22 已完成逐章审核；C23–C37 保留草稿和实验入口，并在页面中明确标为“未完成”。

## 北极星

> **让小白学员彻底学明白。**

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
