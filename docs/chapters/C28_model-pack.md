---
id: C28
title: 训练结束不是一个模型：把权重与出生证明装进 Model Pack
part: P5
status: content-wip
demo: /course/c28
updated: 2026-07-30
---

C27 的 checkpoint 主要服务训练恢复。要把模型交给另一个程序做推理，还需要回答一串看似琐碎、实际会决定结果的问题：网络有几层？每层多宽？Token ID 17 是谁？LayerNorm 的 epsilon 是多少？权重矩阵按哪种方向保存？

只有一个 `weights.bin`，通常不是一个可使用的模型。

## Model Pack 的四类内容

==blue|Model Pack 是课程定义的一种模型交付契约：把重建 forward 所需的数据、参数与来源信息放在一起。==它不是业界唯一格式；Hugging Face、GGUF、ONNX 等生态有各自契约。

课程 pack 包含：

```text
manifest        模型名称、类型、版本、参数量、是否真实训练
config          block size、d_model、层数、头数、FFN 宽度
tokenizer       Token 列表、特殊 Token、切分类型
weights         Embedding、QKV、FFN、LayerNorm、LM Head 参数
training        数据划分、目标、优化器、日志、复现命令
validation      Python 导出时保存的参考输入与输出
```

## 为什么 tokenizer 必须同行

权重表的行号只通过词表 ID 获得意义。若训练时 ID 64 是“快”，加载时另一个 tokenizer 把 64 解释成“猫”，输入 Embedding 与输出权重的所有对应关系都会错。

==orange|Tokenizer 是模型接口的一部分，不是可以随意替换的文本预处理插件。==

特殊 Token 同样必须一致：`<BOS>`、`<PAD>`、`<UNK>` 的 ID、用途和是否参与 Loss 都会影响 forward。

## 配置怎样决定权重 Shape

例如 (d=24,H=2,d_{ff}=48,V=153)：

- Token Embedding：([153,24])；
- Q/K/V 各自权重：([24,24])；
- FFN 第一层：([48,24])；
- LM Head：([153,24])。

加载器应先依据 config 验证这些 Shape，再执行计算。直接让数组越界或悄悄广播，可能产生“能跑但完全错误”的输出。

## 出生证明为何属于模型文件

参数本身无法告诉你它来自合法数据还是泄漏数据、训练目标是什么、是否经过后训练、验证指标如何。manifest 与 training metadata 不能保证所有陈述为真，但它们让模型至少具备可审计入口。

研究和生产环境还会加入模型卡、数据卡、许可证、哈希、代码版本、依赖版本、安全评估与签名。课程 pack 是一个缩小但真实的起点。

右边展示当前 JSON pack 的真实目录和关键字段，可以展开核对而不是看手画示意图。

下一章要做一次交付验收：浏览器不用 PyTorch，按照 pack 自己重建每层 forward；只要 tokenizer、配置、权重方向或公式有一处不一致，结果就无法与 Python 参考输出对上。
