# Step 02：从零手造 Byte-Level BPE 分词器

在 **Step 01（TinyLM）** 中，为了先把 Transformer 内部算清楚，我们“偷了一个懒”：手工写死了 12 个词的词表，把切好的词列表直接喂给模型。

但真实世界的大语言模型（GPT-2 / GPT-4 / LLaMA 3 / DeepSeek-V3）收到的不是切好的词列表，而是**任意原始 Unicode 字符串**（中文、英文、代码、数字、标点、空格、Emoji）。本步补齐这缺失的第一环——亲手实现一个完整的 **Byte-Level BPE（字节级字节对编码）分词器**。

## 本步解决的核心问题

1. **三难困境**：为什么既不能直接“按词切”（OOV 爆表、词表过大），也不能直接“按 UTF-8 字节切”（一个汉字占 3 字节，注意力 \(O(L^2)\) 和 KV Cache 暴涨）？
2. **UTF-8 字节基石**：为什么以 256 个原始字节（`0x00 ~ 0xFF`）作为初始词表，就能保证 **0 `<UNK>`**、任何语言与 Emoji 100% 无损编解码？
3. **BPE 3 步训练循环**：统计相邻对 → 选最高频合并分配新 ID（`256, 257, ...`）→ 重复迭代。
4. **预分词（Pre-tokenization）与特殊标记**：为什么必须先用正则隔离标点/数字（防止把 `dog.` 粘成死词、避免数字乱切），以及 `<BOS>` / `<EOS>` 为何绝不参与普通合并？
5. **严格按 Merge Rank 编码 & 流式解码乱码 `` 的由来**：为什么推理编码必须按训练时的合并优先级（而非当前句频率）执行，以及半个汉字字节在流式输出时为何需要缓冲？

## 本步材料

| 文件 | 角色 | 说明 |
|---|---|---|
| [`../docs/02-bpe-tokenizer/index.html`](../docs/02-bpe-tokenizer/index.html) | 交互式中文教程 + 浏览器内实验室 | 内置 **UTF-8 字节透视器** + **可单步慢放的 Byte-Level BPE 训练与编解码实验室** |
| [`bpe_tokenizer.py`](bpe_tokenizer.py) | 手写原理版 Byte-Level BPE | 完整实现 `train / encode / decode`、预分词对比、零 OOV 无损校验，以及 CPU 分词打包成 `torch.long` 张量送入 GPU `nn.Embedding` 的闭环演示 |
| [`hf_tokenizer_demo.py`](hf_tokenizer_demo.py) | 工业库实战版（HuggingFace `tokenizers`） | 直接调用 Rust 后端的 `huggingface/tokenizers` 训练 Byte-Level BPE、导出/加载标准 `tokenizer.json`，以及批量并发编码 + 自动 Padding 送入 PyTorch `nn.Embedding` |
| [`notes/bpe-optimization.md`](notes/bpe-optimization.md) / [`../docs/02-bpe-tokenizer/bpe-optimization.html`](../docs/02-bpe-tokenizer/bpe-optimization.html) | 延伸阅读：BPE 的显式参数化与离散优化 | 把合词规则显式写成 $K \times 2$ 离散整数矩阵与三角形可行域，并对比 Unigram LM 的连续概率参数优化 |

## 运行方式（`uv`）

```bash
# 同步依赖（含 torch 与 HuggingFace tokenizers）
uv sync

# 1. 手写教学版 Byte-Level BPE（看透底层每一步）
uv run python 02-bpe-tokenizer/bpe_tokenizer.py

# 2. 工业库实战版 HuggingFace tokenizers（Rust 后端训练、tokenizer.json 与批量编码）
uv run python 02-bpe-tokenizer/hf_tokenizer_demo.py

# 3. 启动交互式网页（访问 http://127.0.0.1:8000/02-bpe-tokenizer/）
uv run python -m http.server 8000 --directory docs
```
