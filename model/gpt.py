import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import causal_mask
from .transformer import TransformerBlock


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=256,
        num_heads=8,
        n_kv_heads=4,
        num_layers=6,
        d_ff=None,
        max_seq_len=512,
        n_expert=4,
    ):
        super().__init__()

        if d_ff is None:
            d_ff = int(4 * d_model * 2 / 3)
            d_ff = ((d_ff + 255) // 256) * 256

        self.max_seq_len = max_seq_len
        self.num_layers = num_layers

        self.token_embedding = nn.Embedding(vocab_size, d_model)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, n_kv_heads, d_ff, n_expert)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        self._init_residual_scaling()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            if module.weight.shape[0] > module.weight.shape[1]:
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
            else:
                nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_residual_scaling(self):
        scale = (2 * self.num_layers) ** -0.5
        for block in self.blocks:
            nn.init.normal_(block.mha.out_proj.weight, mean=0.0, std=0.02 * scale)
            for expert in block.moe.moe_model.experts:
                nn.init.normal_(expert.w3.weight, mean=0.0, std=0.02 * scale)
            for expert in block.moe.shared_experts:
                nn.init.normal_(expert.w3.weight, mean=0.0, std=0.02 * scale)

    def forward(self, idx, targets=None):
        batch_size, seq_len = idx.shape

        x = self.token_embedding(idx)
        mask = causal_mask(seq_len, idx.device)

        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )

            z_loss = 1e-4 * (torch.logsumexp(logits, dim=-1) ** 2).mean()
            loss = loss + z_loss

            aux_loss = sum(block.moe.aux_loss for block in self.blocks)
            loss = loss + 0.01 * aux_loss

        return logits, loss

    def clear_kv_cache(self):
        for block in self.blocks:
            block.mha.clear_cache()

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_p=0.9, eos_token_id=None):
        self.clear_kv_cache()

        x = self.token_embedding(idx)
        mask = causal_mask(idx.shape[1], idx.device)
        for block in self.blocks:
            x = block(x, mask, use_cache=True)
        logits = self.lm_head(self.ln_f(x))
        idx_next = self._sample(logits[:, -1, :], temperature, top_p)
        idx = torch.cat([idx, idx_next], dim=1)

        for _ in range(max_new_tokens - 1):
            x = self.token_embedding(idx_next)
            for block in self.blocks:
                x = block(x, mask=None, use_cache=True)
            logits = self.lm_head(self.ln_f(x))
            idx_next = self._sample(logits[:, -1, :], temperature, top_p)
            idx = torch.cat([idx, idx_next], dim=1)

            if eos_token_id is not None and (idx_next == eos_token_id).any():
                break

        self.clear_kv_cache()
        return idx

    def _sample(self, logits, temperature, top_p):
        logits = logits / temperature
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits[sorted_mask] = torch.finfo(sorted_logits.dtype).min

        probs = F.softmax(sorted_logits, dim=-1)
        sampled_index = torch.multinomial(probs, num_samples=1)
        return torch.gather(sorted_indices, -1, sampled_index)
