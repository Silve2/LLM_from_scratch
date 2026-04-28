import torch.nn as nn

from .attention import MultiHeadAttention
from .moe import ShareExpertMoE


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, n_kv_heads, d_ff, n_expert):
        super().__init__()

        self.mha = MultiHeadAttention(d_model, num_heads, n_kv_heads, max_seq_len=512)
        self.moe = ShareExpertMoE(2, d_model, d_ff, n_expert, 2)

        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)

    def forward(self, x, mask=None, use_cache=False):
        attn_out = self.mha(self.norm1(x), mask, use_cache)
        x = x + attn_out

        ffn_output, _ = self.moe(self.norm2(x))
        x = x + ffn_output

        return x
