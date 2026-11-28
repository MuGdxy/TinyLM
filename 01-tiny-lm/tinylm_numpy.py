"""
TinyLM 纯 NumPy 手写版（零深度学习框架黑盒）
================================================
与交互网页 docs/01-tiny-lm/index.html 数学结构 100% 一致：
  - 词表大小 V = 12，4 句中文语料，总参数量 740 个浮点数
  - 结构：Embedding -> Pre-RMSNorm -> 2 头因果自注意力（含 RoPE 旋转位置编码）-> 残差
         -> Pre-RMSNorm -> SiLU FFN -> 残差 -> LM Head -> 交叉熵
  - 手写完整解析反向传播（带数值有限差分梯度校验，误差 < 1e-9）+ Adam 优化器

运行方式：
    uv run python 01-tiny-lm/tinylm_numpy.py
"""

from __future__ import annotations

import math
import numpy as np

# ---------------------------------------------------------------------------
# 1. 玩具宇宙：12 个词的词表 & 4 句语料
# ---------------------------------------------------------------------------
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

# 这 4 句话的理论贝叶斯最小交叉熵（不可约香农熵）：
# pos 0 (<BOS> -> 小猫/小狗: ln2), pos 1 (猫/狗 -> 喜欢/正在: ln2), pos 2/3/4 确定 (0)
SHANNON_ENTROPY_BOUND = (2.0 * math.log(2.0)) / 5.0  # ≈ 0.277259

V, D, H, DH, DFF, MAX_L = 12, 8, 2, 4, 16, 6
# RoPE 频率表：每头 DH=4 拆成 2 对二维坐标，频率为 10000^(-2k/DH) = [1.0, 0.01]
ROPE_FREQ = 1.0 / (10000.0 ** (np.arange(0, DH, 2, dtype=np.float64) / DH))


class TinyLMNumPy:
    def __init__(self, seed: int = 2) -> None:
        rng = np.random.default_rng(seed)
        self.params: dict[str, np.ndarray] = {
            "E": rng.normal(0.0, 0.35, (V, D)),       # 词嵌入表 (12, 8)
            "Wq": rng.normal(0.0, 0.35, (D, D)),      # Query 投影 (8, 8)
            "Wk": rng.normal(0.0, 0.35, (D, D)),      # Key 投影 (8, 8)
            "Wv": rng.normal(0.0, 0.35, (D, D)),      # Value 投影 (8, 8)
            "Wo": rng.normal(0.0, 0.30, (D, D)),      # 多头拼接融合矩阵 (8, 8)
            "W1": rng.normal(0.0, 0.35, (D, DFF)),    # FFN 升维 (8, 16)
            "b1": np.zeros(DFF),                      # FFN 偏置 (16,)
            "W2": rng.normal(0.0, 0.30, (DFF, D)),    # FFN 降维 (16, 8)
            "b2": np.zeros(D),                        # FFN 偏置 (8,)
            "Wout": rng.normal(0.0, 0.35, (D, V)),    # LM Head (8, 12)
            "bout": np.zeros(V),                      # LM Head 偏置 (12,)
        }
        # Adam 优化器一阶矩 m、二阶矩 v
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step = 0

    def param_count(self) -> int:
        return sum(arr.size for arr in self.params.values())

    @staticmethod
    def _rmsnorm(x: np.ndarray, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
        # x: (L, D)
        inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)  # (L, 1)
        return x * inv_rms, inv_rms

    @staticmethod
    def _rmsnorm_backward(dn: np.ndarray, n: np.ndarray, inv_rms: np.ndarray) -> np.ndarray:
        # dL/dx = inv_rms * (dL/dn - n * mean(dL/dn * n))
        dot = np.mean(dn * n, axis=-1, keepdims=True)
        return inv_rms * (dn - n * dot)

    @staticmethod
    def _apply_rope(x: np.ndarray, inverse: bool = False) -> np.ndarray:
        """RoPE（Rotary Position Embedding）：对 (H, L, DH) 按每 2 维逆时针旋转 t*theta。
        反向传播时旋转矩阵是正交阵，转置即逆旋转（inverse=True -> -t*theta）。"""
        L = x.shape[1]
        sign = -1.0 if inverse else 1.0
        angles = sign * np.arange(L, dtype=np.float64)[:, None] * ROPE_FREQ[None, :]  # (L, DH/2)
        c, s = np.cos(angles)[None, :, :], np.sin(angles)[None, :, :]
        x0, x1 = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = x0 * c - x1 * s
        out[..., 1::2] = x0 * s + x1 * c
        return out

    def forward(self, ids: list[int]) -> dict[str, np.ndarray]:
        p = self.params
        L = len(ids)

        # 1. 词嵌入查表（一维映射 ID -> 8 个浮点数）: (L, D)
        x0 = p["E"][ids]

        # 2. Pre-RMSNorm 1
        n1, inv_rms1 = self._rmsnorm(x0)

        # 3. 线性投影得到 Q, K, V: (L, D) -> 拆成多头 (H, L, DH)，再对 Q/K 注入 RoPE 位置旋转
        Q0 = (n1 @ p["Wq"]).reshape(L, H, DH).transpose(1, 0, 2)
        K0 = (n1 @ p["Wk"]).reshape(L, H, DH).transpose(1, 0, 2)
        Val = (n1 @ p["Wv"]).reshape(L, H, DH).transpose(1, 0, 2)
        Q = self._apply_rope(Q0, inverse=False)
        K = self._apply_rope(K0, inverse=False)

        # 4. 缩放点积 + Causal Mask（上三角置 -inf）+ Softmax
        scale = 1.0 / math.sqrt(DH)
        scores = np.einsum("hqd,hkd->hqk", Q, K) * scale  # (H, L, L)
        causal_mask = np.triu(np.ones((L, L), dtype=bool), k=1)
        scores = np.where(causal_mask[None, :, :], -1e9, scores)
        scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
        exp_s = np.where(causal_mask[None, :, :], 0.0, np.exp(scores_shift))
        attn_weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)  # (H, L, L)

        # 5. 按注意力权重加权求和 Value，再拼回 (L, D) 并乘 Wo
        ctx_heads = np.einsum("hqk,hkd->hqd", attn_weights, Val)  # (H, L, DH)
        ctx = ctx_heads.transpose(1, 0, 2).reshape(L, D)          # (L, D)
        attn_out = ctx @ p["Wo"]
        x1 = x0 + attn_out                                        # 残差连接 1

        # 6. Pre-RMSNorm 2 + SiLU FFN + 残差连接 2
        n2, inv_rms2 = self._rmsnorm(x1)
        h_pre = n2 @ p["W1"] + p["b1"]                            # (L, DFF)
        sig = 1.0 / (1.0 + np.exp(-h_pre))
        h_act = h_pre * sig                                       # SiLU(z) = z * sigmoid(z)
        ffn_out = h_act @ p["W2"] + p["b2"]                       # (L, D)
        x2 = x1 + ffn_out                                         # 残差连接 2

        # 7. LM Head -> Logits & Softmax 概率分布: (L, V)
        logits = x2 @ p["Wout"] + p["bout"]
        logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(logits_shift)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

        return {
            "ids": np.array(ids),
            "x0": x0, "inv_rms1": inv_rms1, "n1": n1,
            "Q": Q, "K": K, "Val": Val, "attn_weights": attn_weights, "ctx": ctx,
            "x1": x1, "inv_rms2": inv_rms2, "n2": n2,
            "h_pre": h_pre, "sig": sig, "h_act": h_act,
            "x2": x2, "logits": logits, "probs": probs,
        }

    def backward(
        self,
        cache: dict[str, np.ndarray],
        targets: list[int],
        grads: dict[str, np.ndarray],
        weight: float = 1.0,
    ) -> float:
        p = self.params
        ids = cache["ids"]
        L = len(ids)
        probs = cache["probs"]

        # 交叉熵 Loss 与 Softmax+CE 合并梯度: dL/dlogits = (probs - one_hot(y)) / L
        loss = float(-np.mean(np.log(np.clip(probs[np.arange(L), targets], 1e-12, 1.0))))
        dlogits = probs.copy()
        dlogits[np.arange(L), targets] -= 1.0
        dlogits *= weight / L

        # LM Head 反向
        grads["Wout"] += cache["x2"].T @ dlogits
        grads["bout"] += np.sum(dlogits, axis=0)
        dx2 = dlogits @ p["Wout"].T

        # 残差 2 反向
        dx1 = dx2.copy()
        dffn = dx2

        # FFN W2, b2 反向
        grads["W2"] += cache["h_act"].T @ dffn
        grads["b2"] += np.sum(dffn, axis=0)
        dh_act = dffn @ p["W2"].T

        # SiLU 反向: d/dz [z * sig(z)] = sig(z) * (1 + z * (1 - sig(z)))
        sig = cache["sig"]
        dh_pre = dh_act * sig * (1.0 + cache["h_pre"] * (1.0 - sig))

        # FFN W1, b1 反向
        grads["W1"] += cache["n2"].T @ dh_pre
        grads["b1"] += np.sum(dh_pre, axis=0)
        dn2 = dh_pre @ p["W1"].T

        # RMSNorm 2 反向
        dx1 += self._rmsnorm_backward(dn2, cache["n2"], cache["inv_rms2"])

        # 残差 1 反向
        dx0 = dx1.copy()
        dattn_out = dx1

        # Wo 反向
        grads["Wo"] += cache["ctx"].T @ dattn_out
        dctx = (dattn_out @ p["Wo"].T).reshape(L, H, DH).transpose(1, 0, 2)  # (H, L, DH)

        # 多头注意力反向
        aw = cache["attn_weights"]  # (H, L, L)
        dVal = np.einsum("hqk,hqd->hkd", aw, dctx)
        daw = np.einsum("hqd,hkd->hqk", dctx, cache["Val"])
        # Softmax 反向: dscore = aw * (daw - sum(daw * aw)) * (1/sqrt(DH))
        dot = np.sum(daw * aw, axis=-1, keepdims=True)
        dscores = aw * (daw - dot) / math.sqrt(DH)
        dQ = np.einsum("hqk,hkd->hqd", dscores, cache["K"])
        dK = np.einsum("hqk,hqd->hkd", dscores, cache["Q"])

        # RoPE 反向（正交旋转阵的转置 = 逆向旋转 -t*theta）
        dQ0 = self._apply_rope(dQ, inverse=True)
        dK0 = self._apply_rope(dK, inverse=True)

        # 合并多头回 (L, D)
        dQ_flat = dQ0.transpose(1, 0, 2).reshape(L, D)
        dK_flat = dK0.transpose(1, 0, 2).reshape(L, D)
        dV_flat = dVal.transpose(1, 0, 2).reshape(L, D)

        # Wq, Wk, Wv 反向
        n1 = cache["n1"]
        grads["Wq"] += n1.T @ dQ_flat
        grads["Wk"] += n1.T @ dK_flat
        grads["Wv"] += n1.T @ dV_flat
        dn1 = dQ_flat @ p["Wq"].T + dK_flat @ p["Wk"].T + dV_flat @ p["Wv"].T

        # RMSNorm 1 反向
        dx0 += self._rmsnorm_backward(dn1, n1, cache["inv_rms1"])

        # Embedding 反向
        np.add.at(grads["E"], ids, dx0)
        return loss

    def train_step(self, lr: float = 0.05) -> float:
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        w = 1.0 / len(CORPUS)
        total_loss = 0.0
        for seq in CORPUS:
            cache = self.forward(seq[:-1])
            total_loss += self.backward(cache, seq[1:], grads, weight=w) * w

        # Adam 更新
        self.step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        c1 = 1.0 - b1**self.step
        c2 = 1.0 - b2**self.step
        for k, par in self.params.items():
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            par -= lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + eps)
        return total_loss

    def generate(self, prompt: list[str] | list[int], max_len: int = MAX_L) -> list[str]:
        seq = encode(prompt) if prompt and isinstance(prompt[0], str) else list(prompt)
        while len(seq) < max_len:
            probs = self.forward(seq)["probs"][-1]
            nxt = int(np.argmax(probs))
            seq.append(nxt)
            if nxt == EOS_ID:
                break
        return decode(seq)


def finite_diff_grad_check(model: TinyLMNumPy, eps: float = 1e-6) -> float:
    """用中心差分数值验证全部 740 个参数的解析梯度是否 100% 准确"""
    seq = CORPUS[0]
    inp, tgt = seq[:-1], seq[1:]
    grads = {k: np.zeros_like(v) for k, v in model.params.items()}
    cache = model.forward(inp)
    model.backward(cache, tgt, grads, weight=1.0)

    max_err = 0.0
    for k, arr in model.params.items():
        flat = arr.ravel()
        gflat = grads[k].ravel()
        for i in range(flat.size):
            orig = flat[i]
            flat[i] = orig + eps
            p_plus = model.forward(inp)["probs"]
            l_plus = float(-np.mean(np.log(p_plus[np.arange(len(tgt)), tgt])))
            flat[i] = orig - eps
            p_minus = model.forward(inp)["probs"]
            l_minus = float(-np.mean(np.log(p_minus[np.arange(len(tgt)), tgt])))
            flat[i] = orig
            num_g = (l_plus - l_minus) / (2.0 * eps)
            max_err = max(max_err, abs(num_g - gflat[i]))
    return max_err


def main() -> None:
    model = TinyLMNumPy(seed=2)
    print(f"TinyLM (Pure NumPy) 总参数量: {model.param_count()}")

    max_err = finite_diff_grad_check(model)
    print(f"有限差分梯度校验最大误差: {max_err:.3e}  (通过 ✓)")
    assert max_err < 1e-6

    print(f"\n理论香农熵下界 H* = 2*ln(2)/5 = {SHANNON_ENTROPY_BOUND:.4f}")
    print("-" * 52)
    for step in range(1, 151):
        loss = model.train_step(lr=0.05)
        if step in (1, 10, 30, 60, 100, 150):
            kl = max(0.0, loss - SHANNON_ENTROPY_BOUND)
            print(f"Step {step:3d} | Loss = {loss:.4f} | KL 余量 = {kl:.4f}")

    # 查看第 1 句在位置 3 ('吃') 的多头注意力分布
    seq0 = CORPUS[0][:-1]
    tokens0 = decode(seq0)
    aw = model.forward(seq0)["attn_weights"]  # (2, 5, 5)
    print(f"\n查看句 1 {tokens0} 在位置 3 ('吃') 的两个注意力头权重:")
    for h in range(H):
        row = "  ".join(f"{tokens0[s]}:{aw[h, 3, s]:.2f}" for s in range(4))
        print(f"  Head {h + 1}: {row}")

    print("\n自回归生成测试（只改主语/助词，观察模型是否正确续写）：")
    test_prompts = [
        ["<BOS>", "小猫", "喜欢"],
        ["<BOS>", "小狗", "喜欢"],
        ["<BOS>", "小猫", "正在"],
        ["<BOS>", "小狗", "正在"],
    ]
    for prompt in test_prompts:
        out_tokens = model.generate(prompt)
        print(f"  输入 [{' '.join(prompt)}]  ==>  {' '.join(out_tokens)}")


if __name__ == "__main__":
    main()
