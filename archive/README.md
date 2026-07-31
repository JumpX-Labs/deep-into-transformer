# archive · 归档区

放「当前主路径不再依赖、但可能回看」的说明与迁移记录。

## 2026-07-30 目录整理

| 原位置 | 现位置 | 原因 |
|--------|--------|------|
| `apps/web/src/pages/*Lab*`、`TransformerStructure*`、`Start/Map/Stub` 等 | `apps/web/src/pages/legacy/` | 早期 Transformer 实验室；主路径改为 `/course` |
| `apps/web/src/content/jayEncoder.ts` | `apps/web/src/content/legacy/` | 仅 legacy 结构页引用 |
| 未使用 `Ch09OverviewPage` | `pages/legacy/` | 未挂路由 |

**未移动：** `components/*` 大量仍被 legacy 页引用，继续留在原路径，避免大爆炸重构；文档中标注为 legacy 组件。

**未删除：** 任何实验代码；路由 `/ch09/*` 仍可访问。

主路径与分工见 `docs/HANDOFF.md`。
