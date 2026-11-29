"""
Step 02 工业实战版：用 HuggingFace `tokenizers`（Rust 后端）直接分词
==================================================================
与旁边的手写教学版 `bpe_tokenizer.py` 形成直接对照：
手写版让你看清 Byte-Level BPE 的每一行原理，而真实项目里不会用纯 Python
写循环，而是直接调用 Rust 编写的 `huggingface/tokenizers`（DeepSeek / Qwen /
Llama 3 底层同款分词引擎）！

本脚本演示 4 个工业界最常用的核心流程：
  1. 几行代码配置并训练 Byte-Level BPE（与 GPT-2 / DeepSeek 同款流水线）
  2. 单句编解码 + 0 OOV 无损往返校验（含中英混排、数字与 Emoji）
  3. 导出/加载标准 `tokenizer.json`（看懂 HuggingFace 仓库里的词表文件结构）
  4. CPU Rust 批量并发分词 (`encode_batch`) + 自动 Padding → PyTorch / GPU `nn.Embedding`

运行方式：
    uv sync
    uv run python 02-bpe-tokenizer/hf_tokenizer_demo.py
"""

from __future__ import annotations

import json
import torch
import torch.nn as nn
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

CORPUS = [
    "小猫喜欢吃鱼。",
    "小狗喜欢吃骨头。",
    "小猫正在追蝴蝶。",
    "小狗正在追飞盘。",
    "小猫喜欢吃鱼，小狗喜欢吃骨头！",
    "小猫正在追蝴蝶，小狗正在追飞盘！",
    "TinyLM loves PyTorch on GPU in 2026.",
] * 4  # 重复几次让中文高频词达到训练阈值


def train_hf_byte_level_bpe(corpus: list[str], vocab_size: int = 320) -> Tokenizer:
    """
    用 HuggingFace tokenizers 的模块化积木拼出标准 Byte-Level BPE：
      PreTokenizer(ByteLevel) -> Model(BPE) -> PostProcessor(ByteLevel) -> Decoder(ByteLevel)
    """
    tokenizer = Tokenizer(models.BPE())

    # 1) 预分词器：与 GPT-2 / Llama 3 一致，先按正则/空格切块，再把 256 字节映射到可打印 Unicode
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    # 2) 解码器：把 ByteLevel 符号无损还原回 UTF-8 原始字符串
    tokenizer.decoder = decoders.ByteLevel()

    # 3) 后处理器：保留准确的字符偏移量 (offsets)
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    # 4) 训练器：从 256 基础字节 + 3 个特殊标记开始，合并到目标词表大小 vocab_size
    special_tokens = ["<PAD>", "<BOS>", "<EOS>"]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(corpus, trainer=trainer)
    return tokenizer


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 74)
    print(f"Step 02 工业实战：HuggingFace `tokenizers` (Rust 后端) + PyTorch ({device})")
    print("=" * 74)

    # ------------------------------------------------------------------
    # 实验 1：训练 Byte-Level BPE
    # ------------------------------------------------------------------
    tok = train_hf_byte_level_bpe(CORPUS, vocab_size=320)
    print(f"\n[实验 1] Rust 后端训练完成！词表大小 V = {tok.get_vocab_size()}")
    print(f"  特殊标记 ID: <PAD>={tok.token_to_id('<PAD>')}, "
          f"<BOS>={tok.token_to_id('<BOS>')}, <EOS>={tok.token_to_id('<EOS>')}")

    # ------------------------------------------------------------------
    # 实验 2：0 OOV 无损编解码（含未见过的组合、英文、数字与 Emoji）
    # ------------------------------------------------------------------
    test_text = "小猫正在吃飞盘🐟, hello TinyLM 2026!"
    enc = tok.encode(test_text)
    decoded = tok.decode(enc.ids)

    print("\n[实验 2] 单句编码与 0 OOV 无损往返校验：")
    print(f"  原文   : {test_text}")
    print(f"  IDs    : {enc.ids}  (共 {len(enc.ids)} 个 token，原始 UTF-8 共 {len(test_text.encode('utf-8'))} 字节)")
    print(f"  Tokens : {enc.tokens}")
    print(f"  还原   : {decoded}")
    assert decoded == test_text, f"往返不一致: {decoded!r} != {test_text!r}"
    print("  ✓ 无损往返 assert 通过（零 <UNK>、Emoji 与中英混排 100% 还原）！")

    # ------------------------------------------------------------------
    # 实验 3：查看工业界标准 `tokenizer.json` 的真实结构
    # ------------------------------------------------------------------
    raw_json = tok.to_str()
    spec = json.loads(raw_json)
    reloaded = Tokenizer.from_str(raw_json)
    assert reloaded.encode(test_text).ids == enc.ids

    print("\n[实验 3] 标准 `tokenizer.json` 序列化结构（即你在 HuggingFace 模型仓库看到的文件）：")
    print(f"  顶层字段 : {list(spec.keys())}")
    print(f"  模型类型 : {spec['model']['type']} | 词表项数 = {len(spec['model']['vocab'])} | 合并规则数 = {len(spec['model']['merges'])}")
    print(f"  前 5 条合并规则 : {spec['model']['merges'][:5]}")
    print("  ✓ 导出为 JSON 字符串并 `Tokenizer.from_str()` 重载后编码结果完全一致！")

    # ------------------------------------------------------------------
    # 实验 4：CPU Rust 多线程批量编码 + 自动 Padding -> PyTorch/GPU nn.Embedding
    # ------------------------------------------------------------------
    pad_id = tok.token_to_id("<PAD>")
    tok.enable_padding(pad_id=pad_id, pad_token="<PAD>")

    batch_texts = [
        "<BOS>小猫喜欢吃鱼。<EOS>",
        "<BOS>小狗喜欢吃骨头。<EOS>",
        "<BOS>小猫正在追蝴蝶🐟<EOS>",
        "<BOS>TinyLM on GPU!<EOS>",
    ]
    encodings = tok.encode_batch(batch_texts)  # Rust 底层自动释放 GIL 并行编码 + 右侧补齐到同长度！

    input_ids = torch.tensor([e.ids for e in encodings], dtype=torch.long, device=device)          # (B, L)
    attention_mask = torch.tensor([e.attention_mask for e in encodings], dtype=torch.long, device=device)  # (B, L)

    d_model = 8
    torch.manual_seed(42)
    emb = nn.Embedding(tok.get_vocab_size(), d_model, padding_idx=pad_id).to(device)
    x = emb(input_ids)  # (B, L, d_model)

    print("\n[实验 4] CPU Rust 批量并发分词 -> PyTorch / GPU 张量闭环：")
    print(f"  input_ids 形状      : {tuple(input_ids.shape)}  dtype={input_ids.dtype}  device={input_ids.device}")
    print(f"  attention_mask 形状 : {tuple(attention_mask.shape)}  (1=真实 token, 0=<PAD> 掩码)")
    print(f"  Embedding 输出形状  : {tuple(x.shape)}  (可直接送入 Step 01 的 Transformer Block！)")
    print("  每句有效长度        :", attention_mask.sum(dim=-1).tolist())


if __name__ == "__main__":
    main()
