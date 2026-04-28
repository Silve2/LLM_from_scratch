import torch
import torch.nn as nn
import torch.nn.functional as F


class MoE_Expert(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_model, d_ff)
        self.w3 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class MoERouter(nn.Module):
    def __init__(self, n_experts, top_k, hidden_dim, bias_update_speed=0.001):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.hidden_dim = hidden_dim
        self.gate = nn.Linear(hidden_dim, n_experts)

        self.register_buffer('expert_bias', torch.zeros(n_experts))
        self.bias_update_speed = bias_update_speed

    def forward(self, hidden_states, training=True):
        router_logits = self.gate(hidden_states)
        scores = torch.sigmoid(router_logits)

        scores_for_selection = scores + self.expert_bias
        _, score_index = torch.topk(scores_for_selection, self.top_k, dim=-1)

        score_weights = torch.gather(scores, dim=-1, index=score_index)
        router_weights = score_weights / score_weights.sum(dim=-1, keepdim=True)

        if training and self.training:
            self._update_bias(score_index)

        expert_mask = F.one_hot(score_index, self.n_experts)
        expert_mask = expert_mask.permute(2, 1, 0)

        return router_logits, router_weights, score_index, expert_mask

    def _update_bias(self, selected_experts):
        with torch.no_grad():
            flat_selections = selected_experts.flatten()
            expert_counts = torch.bincount(
                flat_selections,
                minlength=self.n_experts
            ).float()

            total_assignments = selected_experts.numel()
            target_count = total_assignments / self.n_experts

            load_diff = expert_counts - target_count
            self.expert_bias -= self.bias_update_speed * load_diff


class Moe(nn.Module):
    def __init__(self, d_model, d_ff, n_expert, top_k):
        super().__init__()
        self.experts = nn.ModuleList([
            MoE_Expert(d_model, d_ff) for _ in range(n_expert)
        ])
        self.router = MoERouter(n_expert, top_k, d_model)
        self.d_model = d_model
        self.n_expert = n_expert

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)

        router_logits, router_weights, score_index, expert_mask = self.router(x_flat)

        final_hidden_states = torch.zeros_like(x_flat)

        for expert_idx, expert in enumerate(self.experts):
            token_uses_expert = expert_mask[expert_idx].any(dim=0)

            if not token_uses_expert.any():
                continue

            selected_tokens = token_uses_expert.nonzero(as_tuple=False).reshape(-1)
            expert_out = expert(x_flat[selected_tokens])

            mask = (score_index == expert_idx)
            weights = (router_weights * mask.float()).sum(dim=1)
            weights = weights[selected_tokens].unsqueeze(-1)

            final_hidden_states.index_add_(0, selected_tokens, expert_out * weights)

        final_hidden_states = final_hidden_states.view(batch_size, seq_len, d_model)

        router_probs = F.softmax(router_logits, dim=-1)
        expert_usage = router_probs.mean(dim=0)
        target_usage = 1.0 / self.n_expert
        self.aux_loss = ((expert_usage - target_usage) ** 2).sum()

        return final_hidden_states, router_logits


class ShareExpertMoE(nn.Module):
    def __init__(self, n_shared_expert, d_model, d_ff, n_expert, top_k):
        super().__init__()
        self.moe_model = Moe(d_model, d_ff, n_expert, top_k)
        self.shared_experts = nn.ModuleList([
            MoE_Expert(d_model, d_ff) for _ in range(n_shared_expert)
        ])

    def forward(self, x):
        sparse_out, sparse_logits = self.moe_model(x)
        shared_out = sum(expert(x) for expert in self.shared_experts)
        self.aux_loss = self.moe_model.aux_loss
        return sparse_out + shared_out, sparse_logits
