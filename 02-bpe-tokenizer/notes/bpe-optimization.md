# 延伸阅读：合词规则如何显式参数化？把 BPE 写成严格的数学优化问题

> 对应交互网页：[`docs/02-bpe-tokenizer/bpe-optimization.html`](../../docs/02-bpe-tokenizer/bpe-optimization.html)

## 1. 核心问题：任意结构的规则无法优化，BPE 的显式参数是什么？

因为第 $k$ 步新造出的 Token ID 固定为 $c_k = 255 + k$，整套 BPE 合并规则可以 **100% 无损地显式参数化为一个 $K \times 2$ 离散整数矩阵**（共 $2K$ 个整数参数，直接对应 `tokenizer.json` 里的 `merges` 字段）：

$$\mathbf{M} = \begin{bmatrix} a_1 & b_1 \\ a_2 & b_2 \\ \vdots & \vdots \\ a_K & b_K \end{bmatrix} \in \mathbb{Z}^{K \times 2}$$

## 2. 三角形可行域与目标函数

第 $k$ 行只能从前 $k-1$ 步已存在的 ID 中选两个整数：

$$\Omega = \left\{\, \mathbf{M} \in \mathbb{Z}^{K \times 2} \;\Big|\; (a_k, b_k) \in \{0, 1, \dots, 255 + k - 1\}^2,\; \forall k = 1, \dots, K \,\right\}$$

优化目标是最小化整份语料编码后的总 Token 数：

$$\min_{\mathbf{M} \in \Omega} \; J(\mathbf{M}) := \sum_{s \in \mathcal{D}} \big|\operatorname{Encode}_{\mathbf{M}}(s)\big|$$

哪怕 $K = 61$，可行域规模 $|\Omega| = \prod_{k=1}^{61}(255 + k)^2 > 256^{122} \approx 10^{293}$，且离散跨行耦合不可导、求全局最优是 NP-hard，因此 BPE 采用**逐行固定、单行精确求解（Greedy Sequential Optimization）**：固定前 $k-1$ 行得到中间语料 $\mathcal{D}^{(k-1)}$，取 $(a_k^*, b_k^*) = \arg\max_{(a,b)} f^{(k-1)}(a,b)$ 使单步长度降幅最大（$\Delta J = -f^{(k-1)}(a,b)$）。

## 3. 能否改造成连续参数优化？—— Unigram LM（SentencePiece）

Google 提出的 **Unigram LM**（[`arXiv:1804.10959`](https://arxiv.org/abs/1804.10959)）将离散合并矩阵换成了候选词池上的**连续概率向量** $\mathbf{p} \in \Delta^{|\mathcal{V}_{\text{seed}}|-1}$，通过 **EM 算法 + Viterbi** 最大化语料对数似然 $\sum_{s \in \mathcal{D}} \log P_{\mathbf{p}}(s)$，再自顶向下剪枝至预算大小 $V$。
