# tiny-zh-char-13k

供 C01–C03 拆解原理的课程模型。它是一个真实训练、真实执行的单层 decoder-only causal Transformer，不是人工填写概率的演示表。

- tokenizer：字符级，含 `<BOS>` / `<UNK>` / `<PAD>`
- 结构：1 层、2 个注意力头、`d_model=24`、`d_ff=48`
- 训练数据：`train/tiny_causal_lm.py` 中 34 行课程自有示例文本
- 训练：2200 steps，AdamW，固定 seed `20260730`
- 训练记录：Model Pack 内含真实 step/loss 采样、8 行语料预览与复现命令
- 复现：在仓库根目录执行 `uv run --with torch python train/tiny_causal_lm.py`

它只用于看清语言模型内部的数据流，不代表通用中文能力。字符级切分、极小语料和极小参数量都是有意保留的教学约束。网页加载的是训练结束后冻结的参数；网页中的“训练时怎样用”只展示 target 对齐，不会执行反向传播或更新参数。
