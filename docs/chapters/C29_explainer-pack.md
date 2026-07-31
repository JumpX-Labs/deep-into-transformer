---
id: C29
title: 把自己的模型送进显微镜：加载并核对一次 forward
part: P5
status: content-wip
demo: /course/c29
updated: 2026-07-30
---

C28 已经把模型装箱。现在浏览器需要独立完成三件事：使用 pack 中的 tokenizer 编码输入；根据 config 和 weights 重建网络；把结果与导出时保存的 PyTorch 参考值比较。

这不是为了证明 JavaScript 比 PyTorch 更好，而是验证模型文件具有足够信息、两套实现理解了同一份数学。

## 对拍从外到内进行

对固定前缀“祝你生日快”，Python 导出时保存：

- input IDs；
- 最后位置的 hidden；
- 153 个 logits；
- top-5 Token 与概率。

浏览器加载同一 pack 后重新计算。首先检查 Token IDs 完全相等；若这里不同，应立即回到 tokenizer，而不是继续怀疑 Attention。

然后逐层比较张量。浮点计算在不同后端、指令顺序和精度下可能产生微小差异，因此通常使用绝对误差与相对误差容忍范围，而不是要求二进制逐位相同。

==blue|数值对拍（numerical parity check）是让两套实现处理同一输入，并比较关键中间张量与输出是否在容差内一致。==

若最后 logits 不一致，可以沿计算路线向前寻找第一个超出容差的张量：

```text
IDs → Embedding → QKV → Attention → FFN → hidden → logits
```

第一个分叉点通常比最终错误更接近根因。

## 常见适配错误

- 权重保存为 ([out,in])，加载器却按 ([in,out]) 乘；
- 忘记某个 bias；
- LayerNorm epsilon 不同；
- GELU 精确版与近似版不一致；
- 多头 reshape 或 transpose 顺序错误；
- causal mask 对角线偏移一格；
- tokenizer 的 Unicode 处理不同。

这些错误很多不会让程序崩溃，只会让输出悄悄变坏。因此“页面能显示概率”不是验收证据。

==orange|可解释界面首先必须忠于模型计算；漂亮的动画若没有数值对拍，只能说明动画自己前后一致。==

右边运行的正是 C02–C24 一直使用的浏览器 forward，并与 pack 内 PyTorch reference 比较。选择不同参考前缀，可以查看最大 logit 误差和 top-5 是否一致。

P5 到这里完成：我们从随机参数训练出模型，识别过拟合，理解 checkpoint，再把模型交给另一套运行时验证。下一部不再接受“数据已经准备好”这个前提，而是进入真正决定模型上限的语料和 tokenizer 工程。
