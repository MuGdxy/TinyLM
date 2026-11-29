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

### 2.1 形式语言与自动机视角：BPE = 基于文法的压缩（Grammar-Based Compression）
把 256 个原始字节看作终结符 $\Sigma$、新造 Token ID $c_k = 255 + k$ 看作非终结符 $N$，则矩阵 $\mathbf{M}$ 的第 $k$ 行对应一条无环的乔姆斯基范式（CNF）上下文无关文法产生式 $c_k \to a_k\,b_k$。编码新句子时，按 **Merge Rank 优先级消歧表**不断执行**自底向上规约** $a_k\,b_k \Rightarrow c_k$，保证规约出唯一确定的语法树。最小化 $J(\mathbf{M})$ 正对应理论计算机科学中著名的**基于文法的压缩（Kieffer & Yang 2000）**与**最小文法问题（Smallest Grammar Problem，Charikar et al. 2005，已证明 NP-hard）**。

## 3. 能否改造成连续参数优化？—— Unigram LM（SentencePiece）完整拆解

Google 提出的 **Unigram LM**（[`arXiv:1804.10959`](https://arxiv.org/abs/1804.10959)）将离散合并矩阵换成了候选词池上的**连续概率向量** $\mathbf{p} \in \Delta^{|\mathcal{V}_{\text{seed}}|-1}$，按「建超大候选池 → EM 连续校准概率 → 自顶向下剪枝」三阶段把词表收敛至目标大小 $V$：

### 3.1 高频子串怎么取？超大候选词池 $\mathcal{V}_{\text{seed}}$ 怎么选？
1. **保底防 OOV**：先把语料全部单字符（或 Byte-Fallback 的 256 基础字节）永久锁定进 $\mathcal{V}_{\text{seed}}$，禁止剪枝；
2. **增强后缀数组（ESA，Enhanced Suffix Array）线性扫高频子串**：用后缀数组 + LCP（最长公共前缀）数组在 $O(N)$ 时间内一次性枚举所有长度 $2 \le |w| \le L_{\max}$（默认 16）、频次 $c(w) \ge 2$ 且不跨词边界的高频子串；
3. **截断与初始化**：按压缩潜力（频次 × 长度）排序取 Top-100 万（`seed_sentencepiece_size = 1,000,000`），并按频次归一化初始化 $p_w^{(0)} = c(w) / \sum_u c(u)$。

### 3.2 EM 算法如何交替更新连续概率向量 $\mathbf{p}$？
同一句子 $s$ 在当前词表下通常有多条合法切分路径（构成 DAG 分词格 Lattice），总边缘概率 $P_{\mathbf{p}}(s) = \sum_{x \in \mathcal{S}(s)} \prod_{w \in x} p_w$。由于真实切法 $x$ 是隐变量，采用 **EM 算法**：
- **E-step（Forward-Backward 前向-后向算法）**：用前向值 $\alpha(i)$ 与后向值 $\beta(j)$ 在 $O(|s|\cdot L_{\max})$ 时间内算出每条边 $w=s[i:j]$ 的精确后验概率 $\alpha(i)p_w\beta(j)/\alpha(|s|)$，汇总全语料得到每个词的连续期望计数 $\mathbb{E}[c(w)]$；
- **M-step（闭式更新）**：拉格朗日归一化更新 $p_w^{(t+1)} = \mathbb{E}[c(w)] / \sum_u \mathbb{E}[c(u)]$（SentencePiece 工程实现带稀疏狄利克雷先验，用双伽马函数 $p_w \propto \exp(\psi(\mathbb{E}[c(w)]))$ 加速长尾词归零）。

### 3.3 自顶向下剪枝 & Forward-Backward vs Viterbi 的区别
- **按似然损失 $\Delta\mathcal{L}(w)$ 剪枝（而非直接删小 $p_w$）**：先用 Viterbi 统计各词在最优切分里的实际使用次数 $n_w$，再只对每个词本身求「禁用 $w$ 后的替代切分」$\hat{x}_{\setminus w}(w)$，估算删除损失 $\Delta\mathcal{L}(w) \approx n_w \big(\log p_w - \sum_{u\in\hat{x}_{\setminus w}(w)}\log p_u\big)$；每轮按 $\Delta\mathcal{L}(w)$ 从小到大砍掉 25% 非单字符词（`shrinking_factor = 0.75`），然后重跑 EM 校准，循环直至缩小至目标 $V$。
- **Forward-Backward vs Viterbi**：两者在同一个分词格 DAG 上运行相同框架，前者在训练 **E-step** 对所有路径做 **Sum（求和）** 算期望计数；后者在**推理 Encode** 与剪枝替代阶段做 **Max（取最大）**：$\mathrm{dp}[j] = \max_{0 \le i < j,\, s[i:j]\in\mathcal{V}}(\mathrm{dp}[i] + \log p_{s[i:j]})$，回溯输出唯一最优切分 $x^*(s)$。
