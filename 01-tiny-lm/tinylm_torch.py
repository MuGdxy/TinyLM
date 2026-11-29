"""
TinyLM 极简 PyTorch / GPU 版（带完整张量形状注释 + 显式 KV Cache 推理对比）
===========================================================================
目标：全程站在 PyTorch 与 GPU 张量并行视角，用极简代码写透 740 参数微型 Transformer，
并用 30 行代码直观演示 Prefill（并行预填充）与 Decode（逐词复用 KV Cache）的数值等价性。

运行方式：
    uv run python 01-tiny-lm/tinylm_torch.py
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = ["<BOS>", "<EOS>", "小猫", "小狗", "喜欢", "正在", "吃", "追", "鱼", "骨头", "蝴蝶", "飞盘"]
WORD2ID = {w: i for i, w in enumerate(VOCAB)}  # {"<BOS>": 0, "<EOS>": 1, "小猫": 2, ...}
ID2WORD = {i: w for i, w in enumerate(VOCAB)}
EOS_ID = WORD2ID["<EOS>"]


def encode(tokens: list[str]) -> list[int]:
    """把词列表映射成 ID 列表，例如 ['<BOS>', '小猫', '喜欢'] -> [0, 2, 4]"""
    return [WORD2ID[w] for w in tokens]


def decode(ids: list[int]) -> list[str]:
    """把 ID 列表还原成词列表"""
    return [ID2WORD[i] for i in ids]


CORPUS_TEXT = [
    ["<BOS>", "小猫", "喜欢", "吃", "鱼",   "<EOS>"],
    ["<BOS>", "小狗", "喜欢", "吃", "骨头", "<EOS>"],
    ["<BOS>", "小猫", "正在", "追", "蝴蝶", "<EOS>"],
    ["<BOS>", "小狗", "正在", "追", "飞盘", "<EOS>"],
]
CORPUS = [encode(sent) for sent in CORPUS_TEXT]

SHANNON_ENTROPY_BOUND = (2.0 * math.log(2.0)) / 5.0  # ≈ 0.277259


class RMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D) -> 每个词除以自身均方根
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms


def apply_rope(x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
    """RoPE（Rotary Position Embedding，旋转位置编码）：
    对 (B, n_heads, L, d_head) 的每 2 维按位置 t 逆时针旋转 t * theta。
    无任何可学习参数，推理 Decode 时只需传入当前新词的位置 start_pos。"""
    L, dh = x.size(2), x.size(3)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dh, 2, device=x.device, dtype=x.dtype) / dh))
    pos = torch.arange(start_pos, start_pos + L, device=x.device, dtype=x.dtype)
    angles = pos[:, None] * inv_freq[None, :]                 # (L, dh/2)
    cos, sin = angles.cos()[None, None], angles.sin()[None, None]
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 512) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        # 预分配大上三角因果掩码（True=未来词需遮挡），前向直接切片零拷贝，避免每步动态申请内存
        # persistent=False: 不写入 state_dict（保持权重精简），但仍随 model.to(device) 自动迁移到 GPU
        causal_mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,                                          # (B, L_new, D)
        start_pos: int = 0,                                       # 当前段起始位置下标
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,  # 历史 (K, V)
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, L_new, D = x.shape

        # 1. 线性投影并沿特征维劈成多头: (B, n_heads, L_new, d_head)
        q = self.wq(x).view(B, L_new, self.n_heads, self.d_head).transpose(1, 2)
        k = self.wk(x).view(B, L_new, self.n_heads, self.d_head).transpose(1, 2)
        v = self.wv(x).view(B, L_new, self.n_heads, self.d_head).transpose(1, 2)

        # 2. 对新词的 Q、K 按各自位置下标施加 RoPE 旋转（旋转后的 K 直接存入 KV Cache）
        q = apply_rope(q, start_pos=start_pos)
        k = apply_rope(k, start_pos=start_pos)

        # 3. 如果处于 Decode 阶段，把历史 KV Cache 拼在新词前面（零重复计算！）
        if kv_cache is not None:
            k_past, v_past = kv_cache
            k = torch.cat([k_past, k], dim=2)  # (B, n_heads, L_total, d_head)
            v = torch.cat([v_past, v], dim=2)
        new_cache = (k, v)
        L_total = k.size(2)

        # 4. 缩放点积打分: (B, n_heads, L_new, L_total)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)

        # 5. 因果掩码：直接从大上三角切片出最底下 L_new 行（单步 Decode 时全为 False，直接跳过）
        if L_new > 1:
            past_len = L_total - L_new
            mask = self.causal_mask[past_len:L_total, :L_total]  # (L_new, L_total)
            scores = scores.masked_fill(mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)  # (B, n_heads, L_new, L_total)

        # 6. 加权求和 Value -> 拼回 (B, L_new, D) -> 过 Wo 融合多头
        ctx = (attn @ v).transpose(1, 2).contiguous().view(B, L_new, D)
        return self.wo(ctx), attn, new_cache


class TinyLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 12,
        d_model: int = 8,
        n_heads: int = 2,
        d_ff: int = 16,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.norm1 = RMSNorm()
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len=max_seq_len)
        self.norm2 = RMSNorm()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        ids: torch.Tensor,                                          # (B, L_new)
        start_pos: int = 0,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # 查词嵌入表（一维映射 ID -> 8 个浮点数）: (B, L_new, D)
        x = self.tok_emb(ids)

        # Attention 子层（内部用 RoPE 注入位置下标 start_pos..）+ 残差连接
        attn_out, attn_weights, new_cache = self.attn(
            self.norm1(x), start_pos=start_pos, kv_cache=kv_cache
        )
        x = x + attn_out

        # FFN 子层（升维 -> SiLU 非线性 -> 降维）+ 残差连接
        x = x + self.w2(F.silu(self.w1(self.norm2(x))))

        # LM Head 输出词表 logits: (B, L_new, V)
        logits = self.lm_head(x)
        return logits, attn_weights, new_cache


@torch.no_grad()
def generate_with_kv_cache(model: TinyLM, prompt: list[str] | list[int], max_len: int = 6) -> list[str]:
    """显式演示 Prefill（一次并行）-> Decode（每次只送 1 个新词 + 复用 KV Cache）"""
    model.eval()
    device = next(model.parameters()).device
    prompt_ids = encode(prompt) if prompt and isinstance(prompt[0], str) else list(prompt)
    seq = list(prompt_ids)

    # 第一幕：Prefill —— 一次性并行处理全部 Prompt，填满初始 KV Cache
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)  # (1, L_prompt)
    logits, _, kv_cache = model(prompt_tensor, start_pos=0, kv_cache=None)
    next_id = int(logits[0, -1].argmax().item())
    seq.append(next_id)

    # 第二幕：Decode —— 每拍只送入刚生成的 1 个新词，历史 KV 直接复用
    while len(seq) < max_len and next_id != EOS_ID:
        cur_pos = len(seq) - 1
        new_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)  # (1, 1)
        logits, _, kv_cache = model(new_tok, start_pos=cur_pos, kv_cache=kv_cache)

        # 顺手校验：用 KV Cache 算出的 logits 与全量重算在 FP32 精度内完全一致！
        full_logits, _, _ = model(torch.tensor([seq], dtype=torch.long, device=device))
        max_diff = (logits[0, -1] - full_logits[0, -1]).abs().max().item()
        assert max_diff < 1e-4, f"KV Cache mismatch: {max_diff}"

        next_id = int(logits[0, -1].argmax().item())
        seq.append(next_id)
    return decode(seq)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    model = TinyLM().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TinyLM (PyTorch on {device}) 总参数量: {n_params}")

    data = torch.tensor(CORPUS, dtype=torch.long, device=device)  # (4, 6)
    x_train = data[:, :-1]                                        # (4, 5) 输入序列
    y_train = data[:, 1:]                                         # (4, 5) 右移一位的目标序列

    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    print(f"理论香农熵下界 H* = 2*ln(2)/5 = {SHANNON_ENTROPY_BOUND:.4f}")
    print("-" * 52)
    for step in range(1, 151):
        logits, _, _ = model(x_train)  # (4, 5, 12)
        loss = F.cross_entropy(logits.reshape(-1, len(VOCAB)), y_train.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (1, 10, 30, 60, 100, 150):
            kl = max(0.0, loss.item() - SHANNON_ENTROPY_BOUND)
            print(f"Step {step:3d} | Loss = {loss.item():.4f} | KL 余量 = {kl:.4f}")

    # 打印句 1 在位置 3 ('吃') 的多头注意力分布
    model.eval()
    with torch.no_grad():
        _, attn, _ = model(x_train[:1])  # (1, 2, 5, 5)
    tokens0 = decode(x_train[0].tolist())
    print(f"\n句 1 {tokens0} 在位置 3 ('吃') 的两个注意力头权重:")
    for h in range(2):
        row = "  ".join(f"{tokens0[s]}:{attn[0, h, 3, s].item():.2f}" for s in range(4))
        print(f"  Head {h + 1}: {row}")

    print("\nPrefill + KV Cache 逐拍 Decode 测试（已逐拍校验与全量重算零误差 ✓）：")
    test_prompts = [
        ["<BOS>", "小猫", "喜欢"],
        ["<BOS>", "小狗", "喜欢"],
        ["<BOS>", "小猫", "正在"],
        ["<BOS>", "小狗", "正在"],
    ]
    for prompt in test_prompts:
        out_tokens = generate_with_kv_cache(model, prompt)
        print(f"  输入 [{' '.join(prompt)}]  ==>  {' '.join(out_tokens)}")


if __name__ == "__main__":
    main()
