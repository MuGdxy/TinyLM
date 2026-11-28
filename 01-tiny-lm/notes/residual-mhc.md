# 延伸笔记：为什么残差连接偏偏是“简单加法”？从梯度高速公路到 DeepSeek mHC

> 返回主文：[Step 01 · 从零手搓 TinyLM](../README.md)

看到残差公式 $x^{(\ell+1)} = x^{(\ell)} + \mathcal{F}_\ell(x^{(\ell)})$ 时，很自然会问：为什么偏偏是系数严格为 1 的简单加法，而不是乘法、拼接或复杂门控？

## 1. 优化上的杀手锏：把反向传播的“连乘”变成“连加”

没有残差时，深层网络反向求导是 $L$ 个雅可比矩阵连乘：

$$\frac{\partial \mathcal{L}}{\partial x^{(0)}} = \frac{\partial \mathcal{L}}{\partial x^{(L)}} \prod_{\ell=0}^{L-1} \frac{\partial \mathcal{F}_\ell}{\partial x^{(\ell)}}$$

只要每层缩放略偏离 1（如 $0.9$ 或 $1.1$），连乘 61 层就会指数级消失或爆炸。加上 $x + \mathcal{F}(x)$ 后，每层导数变为 $\mathbf{I} + \frac{\partial \mathcal{F}_\ell}{\partial x^{(\ell)}}$，展开必含恒定单位阵 $\mathbf{I}$，让梯度可以零衰减直通最底层词嵌入。

## 2. 训练起步友好 + 高维公共白板

- **默认恒等映射**：子层输出初始化接近 0 时，$x + \mathcal{F}(x) \approx x$，每层只需学修补差值（Residual），不破坏前层特征。
- **维度恒定 + 正交叠加**：不像 Concat 会让维度每层翻倍；高维空间里的不同语义特征可占据近似正交的子空间共存。

## 3. 前沿演进：DeepSeek mHC（Manifold-Constrained Hyper-Connections）

如果把单条残差高速公路拓宽成多条并行车道并用自由矩阵混合（Hyper-Connections），放开单位阵约束后深层信号会再次爆炸。

DeepSeek 的 [mHC (arXiv:2512.24880)](https://arxiv.org/abs/2512.24880) 把每层的多流残差混合矩阵严格投影到**双随机矩阵流形（Birkhoff 多面体：元素非负、行和列和均为 1）**上——由于双随机矩阵在乘法下封闭且谱范数 $\le 1$，从而在拓宽残差流的同时从数学上死守了深层训练稳定性。
