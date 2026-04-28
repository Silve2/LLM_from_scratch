import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, d_k, max_seq_len=2048, base=10000.0, device=None):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, d_k, 2, device=device).float() / d_k))
        self.register_buffer('inv_freq', inv_freq)
        self._build_cache(max_seq_len, device)

    def _build_cache(self, seq_len, device):
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer('cos_cached', emb.cos())
        self.register_buffer('sin_cached', emb.sin())

    def forward(self, seq_len, offset=0):
        return (self.cos_cached[offset:offset + seq_len],
                self.sin_cached[offset:offset + seq_len])


def apply_rope(x, cos, sin):
    d_half = x.shape[-1] // 2
    x1 = x[..., :d_half]
    x2 = x[..., d_half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos.unsqueeze(0).unsqueeze(0) + rotated * sin.unsqueeze(0).unsqueeze(0)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, max_seq_len=2048, device=None):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads

        self.q_norm = nn.RMSNorm(self.d_k)
        self.k_norm = nn.RMSNorm(self.d_k)

        self.query_linear = nn.Linear(d_model, d_model, device=device)
        self.key_linear = nn.Linear(d_model, n_kv_heads * self.d_k, device=device)
        self.value_linear = nn.Linear(d_model, n_kv_heads * self.d_k, device=device)
        self.out_proj = nn.Linear(d_model, d_model, device=device)

        self.rope = RotaryPositionalEmbedding(self.d_k, max_seq_len, device=device)

        self.k_cache = None
        self.v_cache = None

    def clear_cache(self):
        self.k_cache = None
        self.v_cache = None

    def forward(self, x, mask=None, use_cache=False):
        B, seq_len, _ = x.shape

        q = self.query_linear(x).view(B, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.key_linear(x).view(B, seq_len, self.n_kv_heads, self.d_k).transpose(1, 2)
        v = self.value_linear(x).view(B, seq_len, self.n_kv_heads, self.d_k).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        offset = self.k_cache.shape[2] if self.k_cache is not None else 0
        cos, sin = self.rope(seq_len, offset)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if use_cache:
            if self.k_cache is not None:
                k = torch.cat([self.k_cache, k], dim=2)
                v = torch.cat([self.v_cache, v], dim=2)
            self.k_cache = k.detach()
            self.v_cache = v.detach()

        r_k = torch.repeat_interleave(k, self.n_rep, dim=1)
        r_v = torch.repeat_interleave(v, self.n_rep, dim=1)

        attn_out = F.scaled_dot_product_attention(
            q, r_k, r_v,
            attn_mask=mask,
            is_causal=(mask is None and not use_cache)
        )

        return self.out_proj(attn_out.transpose(1, 2).contiguous().view(B, seq_len, self.d_model))


def causal_mask(seq_len, device):
    return torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
