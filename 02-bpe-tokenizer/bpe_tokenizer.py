"""
Step 02: 从零手造 Byte-Level BPE（字节级字节对编码）分词器
=========================================================
零第三方依赖（纯 Python 标准库），完整演示现代 LLM（GPT-2/4、LLaMA 3、DeepSeek-V3）
分词器的核心机制：
  1. UTF-8 字节基石（基础词表 0~255，保证 0 OOV，任何汉字/代码/Emoji 都能无损编解码）
  2. 预分词正则（Pre-tokenization）：防止跨词/跨标点乱合并（如把 "dog." 粘成一个词）
  3. 贪心迭代合并（Train）：每轮找最高频相邻 token 对 (a, b) -> 分配新 ID (256, 257, ...)
  4. 严格按 Merge Rank 优先级编码（Encode）+ 特殊标记（<BOS>/<EOS>）隔离处理
  5. 安全 UTF-8 解码（Decode）+ 端到端无损闭环验证

运行方式:
    uv run python 02-bpe-tokenizer/bpe_tokenizer.py
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

# 轻量级预分词正则（教学版，灵感来自 GPT-2 / LLaMA 3）：
# - 英文词（保留前导空格，形成 " cat" 这类常见子词）
# - 中文/CJK 连续块
# - 单数字切分（1 位一格，避免把 2026 切成奇怪的 20+26，参考 DeepSeek / LLaMA 3 思路）
# - 标点/符号与换行符各自独立
PRETOKENIZE_PATTERN = re.compile(
    r""" ?[A-Za-z]+|[\u4e00-\u9fff]+|[0-9]|\r?\n| ?[^\sA-Za-z0-9\u4e00-\u9fff]+|\s+"""
)


def count_pairs(chunks: list[list[int]]) -> Counter[tuple[int, int]]:
    """统计所有分块内部的相邻 token 对频次（绝不跨越预分词边界统计）。"""
    counts: Counter[tuple[int, int]] = Counter()
    for ids in chunks:
        for a, b in zip(ids, ids[1:]):
            counts[(a, b)] += 1
    return counts


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """把序列中所有相邻的 pair=(a, b) 从左到右替换成 new_id。"""
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteLevelBPETokenizer:
    """极简 Byte-Level BPE 分词器（与网页端 Step 02 实验室算法 100% 一致）。"""

    def __init__(self, use_pretokenize: bool = True) -> None:
        self.use_pretokenize = use_pretokenize
        # merges: (left_id, right_id) -> new_id（字典插入顺序即为合并优先级 rank）
        self.merges: dict[tuple[int, int], int] = {}
        # vocab: token_id -> bytes（基础 0..255 为单字节）
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # 特殊标记（绝不参与 BPE 合并，单独注册高位 ID）
        self.special_tokens: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}

    def _split_chunks(self, text: str) -> list[str]:
        if not self.use_pretokenize:
            return [text] if text else []
        return PRETOKENIZE_PATTERN.findall(text)

    def register_special_tokens(self, tokens: Iterable[str]) -> None:
        """在当前词表末尾注册特殊控制标记（如 <BOS>, <EOS>, <think>）。"""
        next_id = max(self.vocab.keys(), default=-1) + 1
        for tok in tokens:
            if tok in self.special_tokens:
                continue
            self.special_tokens[tok] = next_id
            self.id_to_special[next_id] = tok
            self.vocab[next_id] = tok.encode("utf-8")
            next_id += 1

    def train(
        self,
        text: str,
        vocab_size: int = 285,
        verbose: bool = True,
    ) -> list[tuple[tuple[int, int], int, int]]:
        """
        从 256 个原始 UTF-8 字节出发，迭代合并最高频相邻对，直到词表达到 vocab_size。
        返回每步合并历史: [((a, b), new_id, freq), ...]
        """
        assert vocab_size >= 256, "Byte-Level BPE 词表至少需要 256 个基础字节"
        num_merges = vocab_size - 256

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special_tokens = {}
        self.id_to_special = {}

        # 1. 预分词 -> UTF-8 字节流（每个字节都是 0..255 的整数）
        chunks = [list(c.encode("utf-8")) for c in self._split_chunks(text)]
        raw_bytes = sum(len(c) for c in chunks)
        history: list[tuple[tuple[int, int], int, int]] = []

        # 2. 核心 3 步循环：统计 -> 选最高频 -> 合并替换
        for step in range(num_merges):
            stats = count_pairs(chunks)
            if not stats:
                break
            # 最高频优先；频次相同时按语料首次出现顺序稳定打破平局（同 minbpe / tiktoken 习惯）
            best_pair = max(stats, key=stats.__getitem__)
            best_freq = stats[best_pair]
            if best_freq < 2:
                break

            new_id = 256 + step
            chunks = [merge_pair(c, best_pair, new_id) for c in chunks]
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            history.append((best_pair, new_id, best_freq))

            if verbose:
                piece = self.vocab[new_id].decode("utf-8", errors="replace")
                hex_str = self.vocab[new_id].hex(" ")
                print(
                    f"Merge #{step + 1:2d}: ({best_pair[0]:3d}, {best_pair[1]:3d}) -> ID {new_id:3d} "
                    f"| freq={best_freq:2d} | text={piece!r:10s} | bytes=[{hex_str}]"
                )

        if verbose:
            cur_tokens = sum(len(c) for c in chunks)
            ratio = raw_bytes / max(cur_tokens, 1)
            print(
                f"\n训练完成: 原始 {raw_bytes} 字节 -> 压缩为 {cur_tokens} tokens "
                f"(压缩比 {ratio:.2f} bytes/token, 词表大小 {len(self.vocab)})"
            )
        return history

    def _encode_ordinary_chunk(self, chunk_bytes: bytes) -> list[int]:
        """对单个普通文本块严格按 Merge Rank（先学先合）编码。"""
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            # 找出当前序列中所有在 merges 表里的相邻对，挑 rank（即 new_id）最小的
            best_pair = min(
                zip(ids, ids[1:]),
                key=lambda p: self.merges.get(p, float("inf")),
            )
            if best_pair not in self.merges:
                break
            ids = merge_pair(ids, best_pair, self.merges[best_pair])
        return ids

    def encode(self, text: str, allowed_special: bool = True) -> list[int]:
        """将任意 Unicode 文本编码为 Token ID 列表（永不出现 <UNK>）。"""
        if not text:
            return []

        if allowed_special and self.special_tokens:
            # 用正则切出所有特殊标记，保证它们绝不被拆碎或参与普通合并
            special_re = "(" + "|".join(re.escape(k) for k in self.special_tokens) + ")"
            parts = re.split(special_re, text)
        else:
            parts = [text]

        out_ids: list[int] = []
        for part in parts:
            if not part:
                continue
            if allowed_special and part in self.special_tokens:
                out_ids.append(self.special_tokens[part])
                continue
            for chunk in self._split_chunks(part):
                out_ids.extend(self._encode_ordinary_chunk(chunk.encode("utf-8")))
        return out_ids

    def decode(self, ids: list[int]) -> str:
        """把 Token ID 列表还原回字符串（遇到不完整 UTF-8 字节时安全替换为 U+FFFD）。"""
        buf = bytearray()
        pieces: list[str] = []
        for tid in ids:
            if tid in self.id_to_special:
                if buf:
                    pieces.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                pieces.append(self.id_to_special[tid])
            else:
                buf.extend(self.vocab[tid])
        if buf:
            pieces.append(buf.decode("utf-8", errors="replace"))
        return "".join(pieces)

    def format_token(self, tid: int) -> str:
        """便于教学展示：返回 token 的可读表示（如果是半个汉字字节则显示十六进制）。"""
        if tid in self.id_to_special:
            return self.id_to_special[tid]
        raw = self.vocab[tid]
        try:
            return repr(raw.decode("utf-8"))
        except UnicodeDecodeError:
            return f"0x{raw.hex()}"


def main() -> None:
    print("=" * 68)
    print("实验 1：在 Step 01 的 4 句中文语料上训练 Byte-Level BPE")
    print("=" * 68)
    step01_corpus = "\n".join([
        "小猫喜欢吃鱼",
        "小狗喜欢吃骨头",
        "小猫正在追蝴蝶",
        "小狗正在追飞盘",
    ])
    tok = ByteLevelBPETokenizer(use_pretokenize=True)
    # 256 个原始字节 + 32 次合并（看着 3 字节汉字先拼成单字，再拼成“小猫”“喜欢”“正在”！）
    tok.train(step01_corpus, vocab_size=256 + 32, verbose=True)
    tok.register_special_tokens(["<BOS>", "<EOS>"])

    print("\n" + "=" * 68)
    print("实验 2：用训练好的分词器编码【从未见过的文本】（零 OOV 无损往返！）")
    print("=" * 68)
    unseen_samples = [
        "<BOS>小猫喜欢吃鱼<EOS>",
        "<BOS>小猫正在吃飞盘🐟<EOS>",
        "Hello, 小狗2026!",
    ]
    for s in unseen_samples:
        ids = tok.encode(s)
        decoded = tok.decode(ids)
        assert decoded == s, f"往返解码失败: {decoded!r} != {s!r}"
        pretty = [f"{i}:{tok.format_token(i)}" for i in ids]
        print(f"原文: {s}")
        print(f"IDs ({len(ids):2d} tokens): {ids}")
        print(f"拆解: {' | '.join(pretty)}")
        print(f"解码: {decoded}  [✓ 100% 无损]\n")

    print("=" * 68)
    print("实验 3：对比【开启 vs 关闭】预分词正则（为什么不能让标点和词粘连？）")
    print("=" * 68)
    toy_en = "dog. dog. dog! dog! cat. cat. cat? "
    for flag in (False, True):
        t = ByteLevelBPETokenizer(use_pretokenize=flag)
        t.train(toy_en, vocab_size=256 + 10, verbose=False)
        merged_words = [t.format_token(256 + i) for i in range(len(t.merges))]
        print(f"use_pretokenize={str(flag):5s} -> 学到的子词: {merged_words}")

    # 实验 4：衔接 PyTorch / GPU 视角（CPU 分词 -> 打包成定长 Batch 张量 -> GPU nn.Embedding）
    import torch
    import torch.nn as nn

    print("\n" + "=" * 68)
    print("实验 4：CPU 分词 -> PyTorch Batch 张量 -> GPU/设备端 nn.Embedding")
    print("=" * 68)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok.register_special_tokens(["<PAD>"])
    pad_id = tok.special_tokens["<PAD>"]

    batch_texts = ["<BOS>小猫喜欢吃鱼<EOS>", "<BOS>小狗正在吃飞盘🐟<EOS>"]
    encoded_batch = [tok.encode(s) for s in batch_texts]
    max_len = max(len(seq) for seq in encoded_batch)
    padded = [seq + [pad_id] * (max_len - len(seq)) for seq in encoded_batch]

    # CPU 侧整理为连续内存 int64 (torch.long) 张量，再搬运至 GPU 显存
    input_ids = torch.tensor(padded, dtype=torch.long, device=device)  # (B=2, L=max_len)
    emb = nn.Embedding(len(tok.vocab), 8, padding_idx=pad_id).to(device)
    x = emb(input_ids)  # (B=2, L=max_len, d=8) —— 直接送入 Step 01 Transformer！
    print(f"运行设备: {device} | 词表大小 V = {len(tok.vocab)}")
    print(f"input_ids 形状: {tuple(input_ids.shape)} (dtype={input_ids.dtype})")
    print(f"Embedding 输出形状: {tuple(x.shape)} (dtype={x.dtype}) -> 已就绪送入 Transformer Block!")


if __name__ == "__main__":
    main()
