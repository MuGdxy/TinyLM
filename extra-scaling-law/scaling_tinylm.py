"""
EXTRA 专题 #2：Scaling Law 实战 —— 不改核心架构，只堆层数与宽度，在 RTX 5090 上见证中文故事智能涌现！
====================================================================================================
从 Step 01–03 的单层微型 TinyLM 出发，保留完全相同的底层积木：
  RMSNorm + RoPE + Causal Multi-Head Attention + SiLU FFN + Byte-Level BPE
仅仅把单层 Block 堆叠成 N 层、拉宽隐藏维 d_model（外加 3 个 Step 03 已预告的工程标配：
  1. Weight Tying 词表权重共享；
  2. Sequence Packing 无 <PAD> 拼接切块；
  3. BF16 混合精度 + PyTorch SDPA FlashAttention）

在真实开源中文童话语料 `RobinChen2001/TinyStories-Zh-2M`（自动流式下载单分片 ~67 万篇故事）上，
同台训练 XS (0.6M) -> S (3.0M) -> M (11.6M) -> L (30.3M) 四档模型，亲眼对比：
  • Log-Log 坐标下的 Scaling Law 验证集 Loss 下降规律；
  • 同一句中文 Prompt 下，模型如何从「胡言乱语复读机」一步步涌现出「通顺且脑洞大开的编故事能力」！

运行方式：
    # 一键跑完数据准备 + 四档 Scaling Law 全对比（RTX 5090 约 2~3 分钟）
    uv run python extra-scaling-law/scaling_tinylm.py run-all

    # 只跑单档（例如 L 档 30M 参数，限时或限 Token 数）
    uv run python extra-scaling-law/scaling_tinylm.py train --size L --max-tokens 40000000

    # 用训好的中文故事模型自由续写！
    uv run python extra-scaling-law/scaling_tinylm.py infer --size L --prompt "从前，有一只小猫，它特别喜欢吃鱼。"
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors, trainers

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
CKPT_ROOT = ROOT_DIR / "checkpoints"
RESULTS_PATH = ROOT_DIR / "scaling_results.json"

DATASET_REPO = "RobinChen2001/TinyStories-Zh-2M"
PARQUET_FILE = "data/train-00000-of-00003.parquet"
VOCAB_SIZE = 8192
SPECIAL_TOKENS = ["<EOS>", "<BOS>"]

EVAL_PROMPTS = [
    "从前，有一只小猫，它特别喜欢吃鱼。有一天，",
    "在一个阳光明媚的早晨，小男孩小明背着书包走进森林，突然发现",
    "从前，有一只勇敢的小狗，名叫豆豆。它最喜欢和好朋友一起",
    "夜深了，天上的月亮亮晶晶的。小女孩莉莉看着窗外，小声问妈妈：“",
]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    n_layers: int
    d_model: int
    n_heads: int
    d_ff: int
    lr: float


# 4 档同数据预算 Scaling 阶梯 + 1 档同架构 3× 数据 Chinchilla 验证
SCALING_SPECS: dict[str, ModelSpec] = {
    "XS":   ModelSpec("XS",   "XS · 单层微缩（Step 03 级）",         n_layers=1,  d_model=64,  n_heads=4, d_ff=176,  lr=3e-3),
    "S":    ModelSpec("S",    "S · 4 层小模型",                      n_layers=4,  d_model=192, n_heads=6, d_ff=512,  lr=1.5e-3),
    "M":    ModelSpec("M",    "M · 6 层涌现拐点",                    n_layers=6,  d_model=384, n_heads=6, d_ff=1024, lr=1e-3),
    "L":    ModelSpec("L",    "L · 10 层大模型（40M 欠训练对比）",    n_layers=10, d_model=512, n_heads=8, d_ff=1408, lr=8e-4),
    "L_3X": ModelSpec("L_3X", "L+ · 同架构 3× 数据（Chinchilla）",   n_layers=10, d_model=512, n_heads=8, d_ff=1408, lr=8e-4),
}


# ===========================================================================
# 1. 模型定义：原汁原味的 Step 01 TinyLM，仅堆叠 N 层 + Weight Tying + SDPA
# ===========================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def precompute_rope(seq_len: int, d_head: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_head, 2, device=device, dtype=torch.float32) / d_head))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = pos[:, None] * inv_freq[None, :]  # (L, dh/2)
    return angles.cos().to(dtype)[None, None], angles.sin().to(dtype)[None, None]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, dh), cos/sin: (1, 1, L, dh/2)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out


class TransformerBlock(nn.Module):
    """与 Step 01 完全一致的 Pre-RMSNorm Transformer Block：RoPE MHA + SiLU FFN"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,  # (B, L, D)
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, L, D = x.shape
        u = self.norm1(x)
        q, k, v = self.qkv(u).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, L, dh)
        k = k.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        # 训练/Prefill (L > 1) 使用 FlashAttention 因果掩码；单步 Decode (L == 1) 无需掩码
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=(L > 1 and kv_cache is None))
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.wo(attn_out)
        x = x + self.w2(F.silu(self.w1(self.norm2(x))))
        return x, new_cache


class ScaledTinyLM(nn.Module):
    """Step 01 TinyLM 的多层缩放版：堆叠 n_layers 个 Block + 词表 Weight Tying"""

    def __init__(self, vocab_size: int, n_layers: int, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight Tying（复习 Step 02/03）：让输出头与输入词表共享同一块 (V, D) 矩阵，省掉一半词表参数！
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # 残差出口按 1/sqrt(2*n_layers) 缩放初始化（GPT-2 经典稳深层训练技巧）
        scale = 0.02 / math.sqrt(2.0 * n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.wo.weight, mean=0.0, std=scale)
            nn.init.normal_(blk.w2.weight, mean=0.0, std=scale)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        x_ids: torch.Tensor,  # (B, L)
        start_pos: int = 0,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        _, L = x_ids.shape
        h = self.tok_emb(x_ids)  # (B, L, D)
        cos_all, sin_all = precompute_rope(start_pos + L, self.d_head, h.device, h.dtype)
        cos = cos_all[:, :, start_pos : start_pos + L, :]
        sin = sin_all[:, :, start_pos : start_pos + L, :]

        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            past = kv_caches[idx] if kv_caches is not None else None
            h, cache = blk(h, cos, sin, kv_cache=past)
            new_caches.append(cache)

        logits = self.lm_head(self.norm_f(h))  # (B, L, V)
        return logits, new_caches


# ===========================================================================
# 2. 数据准备：下载中文故事集 -> 训大语料工业 BPE (V=8192) -> Sequence Packing (0 <PAD>!)
# ===========================================================================
def prepare_data(max_stories: int = 350_000, val_stories: int = 2_000) -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = DATA_DIR / "tokenizer_zh_8192.json"
    train_bin = DATA_DIR / "train_tokens.pt"
    val_bin = DATA_DIR / "val_tokens.pt"
    meta_path = DATA_DIR / "dataset_meta.json"

    if tok_path.exists() and train_bin.exists() and val_bin.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"[数据就绪] 已缓存中文故事集：{meta['train_tokens']:,} 训练 Token / {meta['val_tokens']:,} 验证 Token（V={meta['vocab_size']}）")
        return meta

    t0 = time.perf_counter()
    print(f"[1/3 下载数据] 从 HuggingFace 拉取 {DATASET_REPO} ({PARQUET_FILE}) ...")
    parquet_local = hf_hub_download(repo_id=DATASET_REPO, filename=PARQUET_FILE, repo_type="dataset")
    table = pq.read_table(parquet_local, columns=["text"])
    total_avail = table.num_rows
    n_use = min(max_stories + val_stories, total_avail)
    texts = [t for t in table["text"].slice(0, n_use).to_pylist() if isinstance(t, str) and len(t.strip()) >= 40]
    val_texts = texts[:val_stories]
    train_texts = texts[val_stories:]
    print(f"               加载完成：共 {len(train_texts):,} 篇训练故事 + {len(val_texts):,} 篇验证故事（总可用 {total_avail:,} 篇）")

    # 2) 用大语料工业正则训练 V=8192 Rust Byte-Level BPE（验证 Step 02/03 结论：大语料放开连续中文，自然学出多字词！）
    print(f"[2/3 训练分词器] 在 80,000 篇中文故事上训练 Rust Byte-Level BPE (V={VOCAB_SIZE}) ...")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(
            Regex(r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
            behavior="isolated",
        ),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=5,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(train_texts[:80_000], trainer=trainer)
    tok.save(str(tok_path))

    sample_probe = "从前，有一只小猫，它特别喜欢吃鱼。"
    sample_pieces = [tok.decode([i]) for i in tok.encode(sample_probe).ids]
    print(f"               分词抽检：{sample_probe!r} -> {sample_pieces}")

    # 3) Sequence Packing（复习 Step 03：用 <EOS> 首尾拼接成超长 1D Token 流，全程 0 <PAD>！）
    print("[3/3 编码与 Sequence Packing] 多线程 Rust 批量编码并打包为 uint16 连续张量流 ...")
    eos_id = tok.token_to_id("<EOS>")

    def pack_split(split_texts: list[str]) -> torch.Tensor:
        ids_all: list[int] = []
        chunk = 16_384
        for i in range(0, len(split_texts), chunk):
            batch = split_texts[i : i + chunk]
            for enc in tok.encode_batch(batch):
                ids_all.extend(enc.ids)
                ids_all.append(eos_id)
        return torch.tensor(ids_all, dtype=torch.uint16)

    val_tensor = pack_split(val_texts)
    train_tensor = pack_split(train_texts)
    torch.save(val_tensor, val_bin)
    torch.save(train_tensor, train_bin)

    meta = {
        "dataset": DATASET_REPO,
        "vocab_size": tok.get_vocab_size(),
        "eos_id": eos_id,
        "train_stories": len(train_texts),
        "val_stories": len(val_texts),
        "train_tokens": int(train_tensor.numel()),
        "val_tokens": int(val_tensor.numel()),
        "sample_probe": sample_probe,
        "sample_pieces": sample_pieces,
        "prepare_sec": round(time.perf_counter() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[数据完成] {meta['train_tokens']:,} 训练 Token + {meta['val_tokens']:,} 验证 Token，耗时 {meta['prepare_sec']}s")
    return meta


# ===========================================================================
# 3. 采样推理（复用 KV Cache，支持 Temperature + Top-K）
# ===========================================================================
@torch.no_grad()
def generate_story(
    model: ScaledTinyLM,
    tok: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 123,
) -> str:
    model.eval()
    eos_id = tok.token_to_id("<EOS>")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    prompt_ids = tok.encode(prompt).ids
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    use_bf16 = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        logits, kv_caches = model(x, start_pos=0, kv_caches=None)

    generated: list[int] = []
    cur_pos = len(prompt_ids)
    for _ in range(max_new_tokens):
        next_logits = logits[0, -1].float()
        if temperature <= 0:
            next_id = int(next_logits.argmax().item())
        else:
            scaled = next_logits / temperature
            if top_k > 0:
                vals, idx = scaled.topk(min(top_k, scaled.size(-1)))
                probs = F.softmax(vals, dim=-1)
                next_id = int(idx[int(torch.multinomial(probs, 1, generator=gen).item())].item())
            else:
                probs = F.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probs, 1, generator=gen).item())
        if next_id == eos_id:
            break
        generated.append(next_id)
        nxt = torch.tensor([[next_id]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, kv_caches = model(nxt, start_pos=cur_pos, kv_caches=kv_caches)
        cur_pos += 1

    return prompt + tok.decode(generated, skip_special_tokens=True)


# ===========================================================================
# 4. 单档训练（严格按 --max-tokens 控制预算，自动 BF16 + Cosine LR + 周期验证）
# ===========================================================================
@torch.no_grad()
def evaluate_val_loss(
    model: ScaledTinyLM,
    val_tokens: torch.Tensor,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    eval_batches: int = 32,
) -> float:
    model.eval()
    use_bf16 = device.type == "cuda"
    n_slots = (val_tokens.numel() - 1) // seq_len
    stride = max(1, n_slots // (eval_batches * batch_size))
    losses: list[float] = []
    cursor = 0
    for _ in range(eval_batches):
        starts = [(cursor + b) * seq_len for b in range(batch_size)]
        cursor = (cursor + batch_size * stride) % max(1, n_slots - batch_size)
        x = torch.stack([val_tokens[s : s + seq_len] for s in starts]).to(device=device, dtype=torch.long)
        y = torch.stack([val_tokens[s + 1 : s + 1 + seq_len] for s in starts]).to(device=device, dtype=torch.long)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), y.reshape(-1))
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def train_tier(
    spec: ModelSpec,
    max_tokens: int = 40_000_000,
    seq_len: int = 256,
    batch_size: int = 64,
    seed: int = 42,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
        torch.set_float32_matmul_precision("high")

    tok = Tokenizer.from_file(str(DATA_DIR / "tokenizer_zh_8192.json"))
    train_tokens = torch.load(DATA_DIR / "train_tokens.pt", weights_only=True)
    val_tokens = torch.load(DATA_DIR / "val_tokens.pt", weights_only=True)

    model = ScaledTinyLM(
        vocab_size=tok.get_vocab_size(),
        n_layers=spec.n_layers,
        d_model=spec.d_model,
        n_heads=spec.n_heads,
        d_ff=spec.d_ff,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    emb_params = model.tok_emb.weight.numel()
    non_emb_params = total_params - emb_params

    tokens_per_step = batch_size * seq_len
    total_steps = max(20, max_tokens // tokens_per_step)
    warmup_steps = max(10, int(total_steps * 0.05))
    eval_every = max(1, total_steps // 10)

    print("\n" + "=" * 78)
    print(f"[TRAIN {spec.name}] {spec.label} | L={spec.n_layers}, D={spec.d_model}, H={spec.n_heads}, d_ff={spec.d_ff}")
    print(
        f"  参数量 = {total_params:,}（Embedding/Tied Head={emb_params:,}, Transformer主体={non_emb_params:,}）"
        f" | 预算 = {total_steps * tokens_per_step:,} tokens ({total_steps} steps) | 设备 = {device}"
    )
    print("=" * 78)

    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, betas=(0.9, 0.95), weight_decay=0.1)
    use_bf16 = device.type == "cuda"
    max_start = train_tokens.numel() - seq_len - 1
    rng = torch.Generator()
    rng.manual_seed(seed + spec.n_layers * 100)

    curve: list[dict] = []
    init_val = evaluate_val_loss(model, val_tokens, seq_len, batch_size, device)
    curve.append({"step": 0, "tokens": 0, "val_loss": round(init_val, 4), "val_ppl": round(math.exp(min(init_val, 20.0)), 2)})
    print(f"  Step    0/{total_steps} | Tokens =      0.0M | Val Loss = {init_val:.4f} | PPL = {math.exp(min(init_val, 20.0)):7.2f}")

    t_start = time.perf_counter()
    model.train()
    for step in range(1, total_steps + 1):
        # Cosine LR 调度（带 5% 线性 Warmup）
        if step <= warmup_steps:
            lr = spec.lr * step / warmup_steps
        else:
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr = spec.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        starts = torch.randint(0, max_start, (batch_size,), generator=rng)
        offsets = torch.arange(seq_len + 1)
        idx = starts[:, None] + offsets[None, :]  # (B, L+1)
        chunk = train_tokens[idx].to(device=device, dtype=torch.long, non_blocking=True)
        x, y = chunk[:, :-1], chunk[:, 1:]

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), y.reshape(-1))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == total_steps:
            elapsed = time.perf_counter() - t_start
            seen = step * tokens_per_step
            tps = seen / max(elapsed, 1e-6)
            val_loss = evaluate_val_loss(model, val_tokens, seq_len, batch_size, device)
            val_ppl = math.exp(min(val_loss, 20.0))
            curve.append({"step": step, "tokens": seen, "val_loss": round(val_loss, 4), "val_ppl": round(val_ppl, 2)})
            print(
                f"  Step {step:4d}/{total_steps} | Tokens = {seen / 1e6:5.1f}M | "
                f"Train = {loss.item():.4f} | Val = {val_loss:.4f} | PPL = {val_ppl:6.2f} | {tps / 1e3:5.1f}k tok/s"
            )

    total_sec = time.perf_counter() - t_start
    seen_total = total_steps * tokens_per_step
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0

    # 保存权重与配置
    ckpt_dir = CKPT_ROOT / spec.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        **asdict(spec),
        "vocab_size": tok.get_vocab_size(),
        "seq_len": seq_len,
        "total_params": total_params,
        "non_emb_params": non_emb_params,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save(model.state_dict(), ckpt_dir / "model.pt")

    # 在同一组中文故事 Prompt 上采样续写
    samples: list[dict] = []
    print(f"\n[生成抽检 {spec.name}]（temperature=0.8, top_k=40）:")
    for pi, p in enumerate(EVAL_PROMPTS):
        out = generate_story(model, tok, p, device=device, max_new_tokens=140, temperature=0.8, top_k=40, seed=100 + pi)
        samples.append({"prompt": p, "output": out})
        preview = out.replace("\n", " ")[:120]
        print(f"  [{pi + 1}] {preview}...")

    return {
        "spec": asdict(spec),
        "total_params": total_params,
        "emb_params": emb_params,
        "non_emb_params": non_emb_params,
        "tokens_trained": seen_total,
        "train_sec": round(total_sec, 1),
        "tokens_per_sec": int(seen_total / max(total_sec, 1e-6)),
        "peak_vram_mb": peak_vram_mb,
        "final_val_loss": curve[-1]["val_loss"],
        "final_val_ppl": curve[-1]["val_ppl"],
        "approx_flops_6nd": int(6 * total_params * seen_total),
        "curve": curve,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXTRA #2: Scaling Law 实战（中文故事 4 档模型对比）")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("prepare", help="下载中文故事语料、训练 V=8192 BPE 并打包为 0 <PAD> 序列流")

    p_train = sub.add_parser("train", help="训练指定档位（XS/S/M/L/L_3X/all）")
    p_train.add_argument("--size", choices=["XS", "S", "M", "L", "L_3X", "all"], default="all")
    p_train.add_argument("--max-tokens", type=int, default=40_000_000, help="单档训练 Token 预算（默认 40M；L_3X 在 all 模式下自动 3×）")
    p_train.add_argument("--seq-len", type=int, default=256)
    p_train.add_argument("--batch-size", type=int, default=64)

    p_run = sub.add_parser("run-all", help="一键 prepare + 训练全部档位并生成 scaling_results.json")
    p_run.add_argument("--max-tokens", type=int, default=40_000_000)
    p_run.add_argument("--seq-len", type=int, default=256)
    p_run.add_argument("--batch-size", type=int, default=64)

    p_infer = sub.add_parser("infer", help="用训好的某档模型续写中文故事")
    p_infer.add_argument("--size", choices=["XS", "S", "M", "L", "L_3X"], default="L_3X")
    p_infer.add_argument("--prompt", type=str, required=True)
    p_infer.add_argument("--max-new-tokens", type=int, default=180)
    p_infer.add_argument("--temperature", type=float, default=0.8)
    p_infer.add_argument("--top-k", type=int, default=40)
    p_infer.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    cmd = args.cmd or "run-all"

    if cmd == "prepare":
        prepare_data()

    elif cmd in ("train", "run-all"):
        meta = prepare_data()
        run_all_mode = cmd == "run-all" or args.size == "all"
        sizes = ["XS", "S", "M", "L", "L_3X"] if run_all_mode else [args.size]
        existing = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else {"tiers": {}}
        existing["meta"] = meta
        existing["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        existing["seq_len"] = args.seq_len
        existing["batch_size"] = args.batch_size
        for s in sizes:
            budget = args.max_tokens * 3 if (run_all_mode and s == "L_3X") else args.max_tokens
            res = train_tier(SCALING_SPECS[s], max_tokens=budget, seq_len=args.seq_len, batch_size=args.batch_size)
            existing["tiers"][s] = res
            RESULTS_PATH.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[全部完成] 实验快照已保存至 {RESULTS_PATH}")

    elif cmd == "infer":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_dir = CKPT_ROOT / args.size
        cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        tok = Tokenizer.from_file(str(DATA_DIR / "tokenizer_zh_8192.json"))
        model = ScaledTinyLM(
            vocab_size=cfg["vocab_size"],
            n_layers=cfg["n_layers"],
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            d_ff=cfg["d_ff"],
        ).to(device)
        model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location=device, weights_only=True))
        print(generate_story(model, tok, args.prompt, device, args.max_new_tokens, args.temperature, args.top_k, args.seed))


if __name__ == "__main__":
    main()
