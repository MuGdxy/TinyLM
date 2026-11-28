# 延伸笔记：为什么输出头（LM Head）只用线性投影？Softmax Bottleneck 与工程妥协

> 返回主文：[Step 01 · 从零手搓 TinyLM](../README.md)

在 §06 中，模型用一次纯线性映射 $z_t = h_t W_{\text{out}} + b_{\text{out}}$ 把隐层向量投到词表维度 $V$，再过 Softmax 得到概率分布。**这不是因为线性输出头在理论上最优，而是现代大模型在“表达力”与“超大词表显存/算力开销”之间的工程妥协。**

## 1. 理论瓶颈：Softmax Bottleneck（ICLR 2018）

线性输出头产出的对数几率矩阵满足 $\operatorname{rank}(H W_{\text{out}}) \le d \ll V$。Yang 等人（[Breaking the Softmax Bottleneck, arXiv:1711.03953](https://arxiv.org/abs/1711.03953)）证明：当真实语言分布的对数概率矩阵秩高于 $d$ 时，单层线性投影 + Softmax 存在数学上的低秩表达瓶颈。

## 2. 非线性输出头的代表探索

- **Mixture of Softmaxes (MoS, 2018)**：用 $K$ 路带 $\tanh$ 的非线性分支分别输出 Softmax 再加权混合，有效打破低秩限制，但输出头算力与显存开销乘以 $K$ 倍。
- **输出头前接 MLP（如 BERT）**：在 LM Head 前加 `Linear + GELU + LayerNorm`，功能上接近主干多半层 FFN。
- **Logit Soft-Capping（Gemma 2）**：对 logits 施加 $c\tanh(z/c)$，主要服务于数值稳定而非打破低秩。

## 3. 为什么主流大模型最终坚持纯线性（工程妥协）

1. **超大词表开销**：$d = 7168,\; V = 128{,}000$ 时，单层线性 LM Head 就约 9.2 亿参数，`(B×L, 128000)` logits 极吃显存；非线性多路输出头性价比极低。
2. **把非线性留给主干 FFN + 深度**：LM Head 前紧邻最后一层 FFN，在大维度 $d$ + 深层架构下，把预算投入主干层收益更高。
3. **权重共享（Weight Tying）**：纯线性输出头与输入 Embedding 几何对偶，允许中小模型共享 $W_{\text{out}} = E^\top$ 省去一半词表参数。
