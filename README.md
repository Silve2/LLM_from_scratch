# LLM-from-scratch

A decoder-only language model built from scratch in PyTorch, combining several techniques from modern LLM research: Grouped-Query Attention with RoPE, Mixture-of-Experts feed-forward blocks with shared experts, KV cache for autoregressive inference. Trained on FineWeb-Edu.

The goal is not to compete with frontier models but to implement, understand, and justify every component of a modern transformer training pipeline from positional encoding.

![Model Architecture](./docs/lorenzo-gpt.svg)

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Configuration](#configuration)
- [Compute-Optimal Scaling](#compute-optimal-scaling)
- [Architecture Deep Dive](#architecture-deep-dive)
  - [Attention](#attention-modelattentionpy)
  - [Mixture-of-Experts](#mixture-of-experts-modelmoepy)
  - [Transformer Block](#transformer-block-modeltransformerpy)
  - [GPT Model](#gpt-model-modelgptpy)
- [Data Pipeline](#data-pipeline)
- [Training Loop](#training-loop)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Runtime Pipeline](#runtime-pipeline)

---

## Repository Structure

```text
LLM_from_scratch/
├── README.md                # This file
├── requirements.txt         # Python dependencies (torch, numpy, datasets, transformers, wandb)
├── config.py                # Central config: device selection, model/training/data hyperparameters
├── train.py                 # Full training loop with AMP, LR scheduling, eval, W&B logging
├── generate.py              # CLI for text generation from a saved checkpoint
├── main.py                  # Minimal smoke-test script for local inference
├── evaluate.py              # Model evaluation: perplexity, generation quality, parameter analysis
├── pretokenize.py           # Offline pre-tokenization of HuggingFace datasets into NumPy arrays
├── data.py                  # Tokenizer setup, Dataset classes, DataLoader construction
├── model/
│   ├── __init__.py          # Public exports for all model components
│   ├── attention.py         # RoPE, GQA multi-head attention, QK-Norm, KV cache, causal mask
│   ├── moe.py               # SwiGLU experts, sigmoid router with bias balancing, shared experts
│   ├── transformer.py       # Pre-norm transformer block: attention → MoE with residual connections
│   └── gpt.py               # Full GPT model assembly, composite loss, top-p generation
└── data/
    └── train_tokens.npy     # Memory-mapped pre-tokenized corpus
```

The separation is intentional: `model/` contains only architecture (no I/O, no training logic), root scripts handle orchestration and `data.py`/`pretokenize.py` manage the data pipeline. This makes each piece testable and replaceable independently.

---

## Configuration

All hyperparameters live in `config.py` as three dictionaries. The motivation is a single reproducible control point one file change reconstructs an entire experiment.

### `MODEL_CONFIG`

| Parameter | Value | Motivation |
|-----------|-------|------------|
| `vocab_size` | 50257 | GPT-2 BPE tokenizer vocabulary. Reusing a mature tokenizer avoids training one from scratch while still covering general English well. |
| `d_model` | 384 | Hidden dimension. Chosen to be large enough for meaningful representation capacity while staying trainable on a single consumer GPU. |
| `num_heads` | 6 | Query heads. At `d_k = 64` per head, this follows the standard scaling where `d_k = d_model / num_heads`. |
| `n_kv_heads` | 3 | GQA: every 2 query heads share 1 KV head. Halves KV memory and bandwidth vs full MHA with minimal quality loss. |
| `num_layers` | 6 | Depth. Enough layers for the model to learn non-trivial compositional patterns while keeping training fast. |
| `n_expert` | 8 | Routed experts per MoE layer (top_k=2 active per token). Combined with 2 shared experts, this gives 4 active expert paths per token while allowing specialization across 10 total experts. |
| `max_seq_len` | 256 | Context window. Short by modern standards, but sufficient for learning local coherence on educational text and keeps memory manageable. |

### `TRAIN_CONFIG`

| Parameter | Value | Motivation |
|-----------|-------|------------|
| `lr` | 3e-4 | Peak learning rate. The "Karpathy constant"  empirically robust for small-to-mid transformers with AdamW. |
| `batch_size` | 40 | Micro-batch size. Tuned to fit on L4 (24GB) with 93M parameters and AMP. With grad_accum=2, the effective batch is 80. |
| `grad_accum` | 2 | Gradient accumulation steps. Effective batch = 40x2 = 90, matching the original throughput while fitting in VRAM with the larger MoE (8 experts). |
| `max_steps` | 130000 | Total steps. At 12K effective tokens/step, this processes ~1.6B tokens total. |
| `warmup_steps` | 2500 | Linear warmup. Prevents early instability when the model's randomly initialized weights produce high-variance gradients. |
| `weight_decay` | 0.1 | AdamW decoupled decay. Standard regularization that penalizes large weights without interacting with the adaptive learning rate. |
| `grad_clip` | 1.0 | Global norm clipping. Prevents gradient explosions, especially important in early training and with MoE routing. |
| `eval_interval` | 1000 | Validation + sample generation every 1000 steps. Frequent enough to catch divergence early without slowing training. |
| `log_interval` | 50 | Lightweight loss logging between evals. Low overhead, useful for spotting trends. |
| `betas` | (0.9, 0.95) | AdamW momentum. `beta2=0.95` (instead of the default 0.999) gives faster adaptation to changing gradient statistics common in LLM training. |

### `DATA_CONFIG`

| Parameter | Value | Motivation |
|-----------|-------|------------|
| `dataset` | `HuggingFaceFW/fineweb-edu` | High-quality educational web text. Filtered and scored for educational value, which produces more coherent training signal than raw web crawls. |
| `dataset_subset` | `sample-10BT` | 10B-token sample. Large enough for meaningful pre-training, small enough to stream and pre-tokenize on a single machine. |
| `block_size` | 256 | Token chunk length for next-token prediction. Matches `max_seq_len`. |
| `buffer_size` | 500000 | Streaming buffer. When not using pre-tokenized data, this many chunks are buffered before shuffling balances randomness vs memory. |
| `val_split` | 0.05 | 5% held out for validation. Standard split for monitoring overfitting. |

---

## Compute-Optimal Scaling

The model size and training budget were not chosen arbitrarily they follow the **Chinchilla scaling laws** (Hoffmann et al., 2022).

The core finding of Chinchilla is that for a fixed compute budget, model size and training tokens should scale roughly equally. The optimal ratio is approximately **20 tokens per parameter**. This model has ~93M total parameters but only ~48M **active** parameters per token (due to MoE top_k=2 out of 8 experts). Chinchilla-optimal should be computed on active parameters: 48M × 20 ≈ ~1B tokens. This project trains on ~1.6B tokens (`130K steps × 90 effective batch × 256 tokens/step`), which is slightly over-trained (~33 tok/param) a common and deliberate choice for small models where extra data is cheap and helps close the gap with larger dense models.

**Why this matters for a single L4 GPU:**
- An L4 has 24GB VRAM and ~30 TFLOPS FP16. This constrains both model size (must fit in memory with activations and optimizer states) and training time (must finish in a reasonable wall-clock window).
- A 93M-parameter MoE model with AdamW (which stores 2 extra copies of parameters) and batch_size=16 with gradient accumulation fits comfortably on the L4.
- Going larger (e.g. 350M parameters) would require LoRA or gradient checkpointing, and without proportionally more tokens (~7B) the model would be undertrained relative to Chinchilla-optimal.
- Going smaller would waste the available compute the L4 can handle more parameters than, say, a 10M model, so a smaller model would be compute-suboptimal.

The configuration balances these constraints: **the largest model that fits comfortably on an L4, trained on enough tokens to be near Chinchilla-optimal, finishing in a reasonable wall-clock window.**

| Metric | Value |
|--------|-------|
| Total parameters | ~93M |
| Active parameters (per token) | ~48M |
| Unique parameters (weight tying) | ~74M |
| Training tokens | ~1.6B |
| Tokens/active-parameter ratio | ~33 (near Chinchilla-optimal ~20, intentionally over-trained) |
| Hardware | 1x NVIDIA L4 (24GB) on Lightning AI |
| Throughput | ~25K tokens/second |

---

## Architecture Deep Dive

### Attention (`model/attention.py`)

#### Rotary Positional Embedding (RoPE)

Instead of learned positional embeddings (GPT-2 style) or sinusoidal fixed embeddings (original Transformer), RoPE encodes position by rotating pairs of dimensions in Q and K vectors. The rotation angle depends on position and dimension index:

```
θ_i = pos / (10000 ^ (2i / d_k))
[q_2i, q_2i+1] → [q_2i·cos(θ) - q_2i+1·sin(θ), q_2i·sin(θ) + q_2i+1·cos(θ)]
```

**Why RoPE over alternatives:**
- **Relative position awareness**: the dot product `q·k` naturally captures the *difference* between positions, not absolute position. This makes the model inherently better at generalizing to different positions.
- **No learned parameters**: unlike learned embeddings, RoPE adds zero trainable parameters. The frequency schedule is deterministic.
- **KV cache compatible**: during generation, new tokens only need their own rotation cached K/V values don't need to be recomputed. Learned embeddings would require re-adding position info at each step.
- **Length extrapolation potential**: the smooth frequency schedule degrades gracefully beyond training length, unlike learned embeddings which are undefined past `max_seq_len`.

The cache (`cos_cached`, `sin_cached`) is pre-computed at init time and sliced at runtime, avoiding redundant trigonometric computation.

#### QK-Norm before RoPE

After projecting Q and K but *before* applying RoPE, each head is normalized with RMSNorm:

```python
q = self.q_norm(q)  # per-head RMSNorm
k = self.k_norm(k)
# then apply RoPE
```

**Why this ordering matters:**
- RoPE is an *orthogonal* transformation  it rotates vectors without changing their magnitude. So if Q/K vectors arrive with inconsistent norms, RoPE preserves that inconsistency.
- The dot product `q·k` scales with the product of norms. Without normalization, a few heads with large norms can dominate attention scores, causing logit spikes.
- Normalizing *before* RoPE ensures that the rotation operates on vectors with controlled geometry. Normalizing *after* would undo part of the positional signal.
- This is the approach used in Gemma models and in some Llama variants, where it was shown to stabilize training at scale.

#### Grouped-Query Attention (GQA)

Standard MHA uses `n_heads` independent Q, K, and V projections. GQA reduces K/V heads to `n_kv_heads` and repeats them to match the number of Q heads:

```python
self.n_rep = n_heads // n_kv_heads  # 6 // 3 = 2: each KV head serves 2 query heads
r_k = torch.repeat_interleave(k, self.n_rep, dim=1)
r_v = torch.repeat_interleave(v, self.n_rep, dim=1)
```

**Why GQA instead of full MHA or MQA:**
- **Memory**: KV cache size scales with `n_kv_heads`, not `n_heads`. With 3 KV heads vs 6, cache is 50% smaller.
- **Bandwidth**: during generation, KV loading from memory is the bottleneck. Fewer KV heads = less data to move.
- **Quality**: unlike Multi-Query Attention (MQA, where `n_kv_heads=1`), GQA preserves multiple KV subspaces, maintaining most of MHA's representational capacity. The original GQA paper (Ainslie et al.) showed that GQA with ratio 2 retains nearly all MHA quality.
- **Implementation**: `repeat_interleave` is a view operation (no data copy), so the overhead is minimal.

#### KV Cache

During autoregressive generation, the model caches K and V tensors from previous tokens:

```python
if use_cache:
    if self.k_cache is not None:
        k = torch.cat([self.k_cache, k], dim=2)
        v = torch.cat([self.v_cache, v], dim=2)
    self.k_cache = k.detach()
    self.v_cache = v.detach()
```

**Why `detach()`**: the cache should not participate in gradient computation during generation (which runs under `@torch.no_grad()` anyway), and detaching breaks any potential graph references.

Without KV cache, generating `N` tokens requires `O(N^2)` attention computations (each token attends to all previous). With it, each new token only computes its own Q against the cached K/V  `O(N)` per step, `O(N^2)` total but with a much smaller constant.

#### Causal Mask vs `is_causal`

During training, a lower-triangular boolean mask is used. During cached generation, `is_causal=True` is passed to `F.scaled_dot_product_attention` instead (since the single new token only needs to attend to everything the mask is trivial). This avoids constructing and transferring mask tensors during generation.

---

### Mixture-of-Experts (`model/moe.py`)

#### SwiGLU Expert Architecture

Each expert is a gated feed-forward network:

```python
def forward(self, x):
    return self.w3(F.silu(self.w1(x)) * self.w2(x))
```

This is the SwiGLU activation (Shazeer, 2020): `SwiGLU(x) = W3(SiLU(W1·x) ⊙ W2·x)`.

**Why SwiGLU over standard FFN (`ReLU(W1·x)·W2`):**
- The multiplicative gating (`w1 * w2`) allows the network to learn which features to pass through and how to scale them — it's a learned gate, not just a threshold (ReLU) or smooth approximation (GELU).
- Empirically, SwiGLU matches or beats GELU-based FFNs at the same parameter count, with roughly 2/3 the hidden dimension needed for equivalent quality (hence the `d_ff = int(4 * d_model * 2/3)` sizing in `gpt.py`).
- The three-matrix design (w1, w2, w3) costs ~50% more parameters per expert than a two-matrix FFN, but the quality improvement per FLOP is worth it this is the standard choice in LLaMA, Mistral, and most modern architectures.

#### Sigmoid Router with Bias-Based Load Balancing

The routing mechanism uses sigmoid instead of softmax, combined with a dynamic bias for load balancing:

```python
scores = torch.sigmoid(router_logits)           # independent [0, 1] per expert
scores_for_selection = scores + self.expert_bias  # bias shifts selection threshold
_, score_index = torch.topk(scores_for_selection, self.top_k, dim=-1)
score_weights = torch.gather(scores, dim=-1, index=score_index)  # use unbiased scores for weighting
router_weights = score_weights / score_weights.sum(dim=-1, keepdim=True)  # renormalize selected
```

**Why sigmoid over softmax routing:**
- **Softmax** creates global competition: all expert scores sum to 1, so increasing one expert's score necessarily decreases others. This couples selection and weighting a token might be routed to an expert not because it's a good match, but because other experts scored lower.
- **Sigmoid** treats each expert independently: a token can have high affinity for multiple experts simultaneously. The top-k selection then picks the best matches, and renormalization determines mixing weights.
- This separation means selection (who is chosen) and weighting (how much each contributes) are decoupled. The practical effect: more stable routing dynamics and less sensitivity to initialization.

**Bias-based load balancing** solves the expert collapse problem (where one expert gets most tokens and others atrophy):

```python
def _update_bias(self, selected_experts):
    expert_counts = torch.bincount(flat_selections, minlength=self.n_experts)
    target_count = total_assignments / self.n_experts
    load_diff = expert_counts - target_count
    self.expert_bias -= self.bias_update_speed * load_diff
```

This is simpler than auxiliary loss-based balancing (which requires tuning a loss coefficient): the bias directly nudges under-utilized experts to be selected more often. The key detail is that `expert_bias` affects *selection* but not *weighting* routing weights come from the raw unbiased sigmoid scores, so the bias can't distort the model's learned preferences, only break ties.

#### Auxiliary Loss for Expert Utilization

On top of the bias mechanism, a soft auxiliary loss encourages uniform usage:

```python
router_probs = F.softmax(router_logits, dim=-1)
expert_usage = router_probs.mean(dim=0)
target_usage = 1.0 / self.n_expert
self.aux_loss = ((expert_usage - target_usage) ** 2).sum()
```

**Why both bias and aux loss:** the bias is a direct online correction (fast, no gradient), while the aux loss shapes the router's learned weights over time (slow, through gradients). They complement each other: bias handles short-term imbalance, aux loss prevents long-term drift.

#### Shared Experts

`ShareExpertMoE` wraps a sparse MoE with additional always-active experts:

```python
sparse_out, sparse_logits = self.moe_model(x)
shared_out = sum(expert(x) for expert in self.shared_experts)
return sparse_out + shared_out, sparse_logits
```

**Why shared experts (DeepSeekMoE-style):**
- Sparse routing means some tokens might get routed to suboptimal experts, especially early in training when the router is poorly calibrated.
- Shared experts provide a guaranteed-capacity floor: every token gets processed by at least the shared experts, regardless of routing decisions.
- This decomposition lets the sparse experts specialize on niche patterns while shared experts handle common, universal features.
- The output is additive (`sparse + shared`), not gated, which keeps gradient flow clean.

---

### Transformer Block (`model/transformer.py`)

```python
def forward(self, x, mask=None, use_cache=False):
    attn_out = self.mha(self.norm1(x), mask, use_cache)
    x = x + attn_out                  # first residual
    ffn_output, _ = self.moe(self.norm2(x))
    x = x + ffn_output                # second residual
    return x
```

**Pre-Norm (normalize-before) design:**
- The original Transformer (Vaswani et al.) applies LayerNorm *after* the residual connection (Post-Norm). Pre-Norm applies it *before* the sublayer.
- **Why Pre-Norm:** it ensures the residual path carries un-normalized activations, which preserves gradient magnitude across layers. Post-Norm can cause gradient vanishing in deep stacks because the normalization attenuates the gradient signal at each layer.
- **RMSNorm over LayerNorm:** RMSNorm omits mean-centering (`x = x / rms(x) * γ` vs LayerNorm's `x = (x - mean) / std * γ + β`). Fewer operations, fewer parameters, and empirically equivalent quality. This is the standard in LLaMA and follow-up architectures.

**Two residual connections per block** (attention + FFN) is the standard transformer layout. Each sublayer can learn to contribute a delta to the residual stream, and the residual connection ensures that the gradient can flow directly from output to input without passing through the sublayer's nonlinearities.

---

### GPT Model (`model/gpt.py`)

#### Feed-Forward Dimension Sizing

```python
if d_ff is None:
    d_ff = int(4 * d_model * 2 / 3)
    d_ff = ((d_ff + 255) // 256) * 256
```

**Why `4 * d_model * 2/3`:** standard transformers use `d_ff = 4 * d_model`. SwiGLU has three weight matrices instead of two, so the parameter budget per expert is ~50% larger at the same `d_ff`. Scaling down by `2/3` keeps total parameters comparable to a standard FFN. The rounding to a multiple of 256 ensures tensor dimensions align with GPU warp sizes and memory transaction boundaries, improving hardware utilization.

#### Weight Initialization Strategy

```python
def _init_weights(self, module):
    if isinstance(module, nn.Linear):
        if module.weight.shape[0] > module.weight.shape[1]:
            nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
        else:
            nn.init.xavier_uniform_(module.weight)
```

**Why different init for different shapes:**
- Matrices where `output_dim > input_dim` (up-projections, vocabulary projections) benefit from Kaiming init, which accounts for the non-linearity (SiLU) and prevents signal collapse.
- Matrices where `output_dim <= input_dim` (down-projections, attention projections) use Xavier, which maintains variance for linear layers.
- This asymmetric strategy is a practical heuristic: it ensures that neither up-projections nor down-projections dominate the signal flow at initialization.

#### Residual Scaling

```python
def _init_residual_scaling(self):
    scale = (2 * self.num_layers) ** -0.5
    for block in self.blocks:
        nn.init.normal_(block.mha.out_proj.weight, mean=0.0, std=0.02 * scale)
        for expert in block.moe.moe_model.experts:
            nn.init.normal_(expert.w3.weight, mean=0.0, std=0.02 * scale)
```

**Why scale by `(2N)^{-0.5}`:** each block contributes two residual additions (attention + FFN). After `N` blocks, the variance of the residual stream grows as `~2N * σ^2` if all contributions have the same scale. Scaling output projections by `(2N)^{-0.5}` keeps the total variance approximately constant regardless of depth. This is the GPT-2/GPT-3 initialization scheme.

#### Weight Tying

```python
self.lm_head.weight = self.token_embedding.weight
```

**Why tie input and output embeddings:**
- At vocab_size=50257 and d_model=384, the embedding matrix has ~19.3M parameters. Without tying, the lm_head would add another ~19.3M — nearly doubling the model size for a single linear layer.
- Tying forces the input and output embedding spaces to be identical: a token's input representation *is* its output scoring vector. This acts as implicit regularization and improves sample efficiency.
- Widely used in GPT-2, T5, and most models where `d_model < vocab_size`.

#### Composite Loss Function

```python
loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
z_loss = 1e-4 * (torch.logsumexp(logits, dim=-1) ** 2).mean()
loss = loss + z_loss
aux_loss = sum(block.moe.aux_loss for block in self.blocks)
loss = loss + 0.01 * aux_loss
```

Three components:

1. **Cross-entropy**: the standard next-token prediction objective. Optimizes relative differences between logits.

2. **Z-loss** (`1e-4 * mean(logsumexp(logits)^2)`): cross-entropy doesn't penalize absolute logit scale a model can make correct predictions with logits at scale 100 just as well as scale 10. But large logits cause:
   - Numerical instability in `exp()` during softmax (especially in float16)
   - Overly peaked distributions that resist exploration
   - Gradient instability (large logits → small softmax gradients for non-top tokens)
   
   Z-loss penalizes `logsumexp(logits)`, which is a smooth proxy for `max(logits)`. The `1e-4` coefficient keeps it small enough to not interfere with the primary CE objective.

3. **MoE auxiliary loss** (`0.01 * aux_loss`): encourages uniform expert utilization. The `0.01` coefficient is intentionally small it should nudge, not force. Too-large aux loss forces equal routing regardless of input content, destroying specialization.

#### Top-p (Nucleus) Sampling

```python
def _sample(self, logits, temperature, top_p):
    logits = logits / temperature
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
    sorted_logits[sorted_mask] = torch.finfo(sorted_logits.dtype).min
    probs = F.softmax(sorted_logits, dim=-1)
    sampled_index = torch.multinomial(probs, num_samples=1)
    return torch.gather(sorted_indices, -1, sampled_index)
```

**Why top-p over top-k or pure temperature:**
- **Top-k** (keep the k most likely tokens) uses a fixed cutoff regardless of distribution shape. If the model is confident (one token has 95% probability), top-k=50 still keeps 50 tokens, adding noise. If the model is uncertain (flat distribution), top-k=50 might cut off viable continuations.
- **Top-p** (keep the smallest set of tokens whose cumulative probability exceeds p) adapts to the distribution: confident predictions → few tokens kept; uncertain predictions → many tokens kept.
- **Temperature** alone scales logits but doesn't truncate even at low temperature, very unlikely tokens remain possible. Top-p provides a clean cutoff.

The subtraction `cumulative_probs - softmax(sorted_logits)` ensures the token that *crosses* the threshold is included (we want the set that sums to *at least* p, not *less than* p).

---

## Data Pipeline

### Pre-tokenization (`pretokenize.py`)

```python
tokens = []
for sample in dataset:
    tokens.extend(tokenizer.encode(sample["text"]))
    tokens.append(tokenizer.eos_token_id)
```

**Why pre-tokenize to disk:**
- Tokenization is CPU-bound and slow. On FineWeb-Edu, encoding 128M tokens takes minutes. Doing this at every training start would waste significant time.
- The output is a flat NumPy array (`uint16` sufficient for vocab_size=50257, max value 65535) saved with `np.save`. At 128M tokens, this is ~256MB on disk.
- Memory-mapped loading (`mmap_mode='r'`) means the OS handles paging, and the full dataset never needs to fit in RAM.

**Why `eos_token_id` between documents:** without it, the model would learn to predict the first token of document N+1 from the last token of document N, creating spurious cross-document patterns. EOS provides a clean boundary signal.

### Dataset Classes (`data.py`)

Two paths:

1. **`PreTokenizedDataset`**: loads the pre-tokenized `.npy` file with memory mapping. Each `__getitem__` slices a contiguous chunk of `block_size + 1` tokens, returning `(x, y)` where `y = x` shifted by one position. This is the fast path.

2. **`StreamingDataset`**: fallback when pre-tokenized data doesn't exist. Streams from HuggingFace, tokenizes on-the-fly, and buffers chunks in memory. Slower but requires no preparation step.

**Why `random_split` for validation:** the pre-tokenized data is a single flat array. Rather than splitting documents (which would require tracking boundaries), random splitting of chunks is simpler and, given the data volume, provides a reasonable approximation of i.i.d. splits.

---

## Training Loop (`train.py`)

### Learning Rate Schedule

```python
def get_lr(step, warmup_steps, max_steps, max_lr):
    if step < warmup_steps:
        return max_lr * (step / warmup_steps)
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    return max_lr * 0.5 * (1 + math.cos(math.pi * decay_ratio))
```

**Linear warmup → cosine decay:**
- **Warmup**: at step 0, all weights are random and gradients are noisy. A large learning rate would cause destructive updates. Linear warmup from 0 to `max_lr` over 2000 steps lets the optimizer's second-moment estimates (AdamW's `v` term) calibrate before taking large steps.
- **Cosine decay**: smoother than step-based decay, avoids the sharp loss spikes that can occur at step-decay boundaries. The cosine reaches zero at `max_steps`, which is intentional the final learning rate should be very small, not zero, but the difference is negligible.
- **Why not constant LR:** empirically, constant LR causes the model to oscillate around the loss minimum rather than settling into it. Decay forces refinement.

### Automatic Mixed Precision (AMP)

```python
USE_AMP = DEVICE.type == "cuda"
with torch.amp.autocast('cuda', dtype=torch.float16, enabled=USE_AMP):
    logits, loss = model(x, y)
scaler.scale(loss / grad_accum_steps).backward()
```

**Why AMP only on CUDA:** MPS (Apple Silicon) has limited float16 support and different numerical behavior. CPU doesn't benefit from float16 (no tensor cores). AMP on CUDA uses float16 for forward/backward (2x less memory, ~2x faster on tensor core ops) and float32 for the optimizer step (preserving precision for weight updates).

**GradScaler** prevents float16 underflow: small gradients that would round to zero in float16 are scaled up before backward, then scaled down before the optimizer step.

### Monitoring

The training loop logs:
- **Loss gap** (`train_loss - val_loss`): positive = overfitting, negative = underfitting (common early). Watching this over time reveals when to stop or adjust regularization.
- **MoE expert bias stats**: standard deviation and range of router biases per layer. High std means one expert is strongly favored; increasing range over time suggests expert collapse.
- **Gradient norm**: tracks gradient magnitude before clipping. Spikes indicate instability; sustained high values suggest the learning rate is too high.
- **Tokens/second**: throughput monitoring for profiling data pipeline or GPU bottlenecks.
- **Sample generation**: every eval step generates text from EOS, providing qualitative progress tracking.

---

## Inference

### `generate.py` — CLI

```bash
python generate.py --prompt "The meaning of life is" --max_tokens 100 --temperature 0.8 --top_p 0.9
```

Loads a checkpoint, encodes the prompt, runs KV-cached generation, and decodes the result.

### `main.py` — Smoke Test

Minimal script that loads a checkpoint and runs a single forward pass. Useful for verifying that the model loads correctly on the current device.

---

## Benchmark Results

Evaluated using [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) (zero-shot):

| Benchmark | Random | **This model (48M active)** | GPT-2 small (124M) | GPT-2 medium (355M) |
|-----------|--------|-----------------------------|---------------------|----------------------|
| ARC-Easy (acc) | 25.0% | **46.4%** | 43.8% | 49.0% |
| HellaSwag (acc_norm) | 25.0% | **27.4%** | 28.9% | 33.6% |
| LAMBADA (acc) | 0.0% | **12.5%** | 45.99% | 55.48% |

**Key takeaway**: the model **beats GPT-2 small on ARC-Easy** with less than half the active parameters and trained on 6x fewer tokens (1.6B vs ~10B). HellaSwag is near GPT-2 small. LAMBADA remains the largest gap this benchmark heavily rewards longer context windows (GPT-2 uses 1024 vs our 256) and more training data.

### Architecture comparison with GPT-2

| | GPT-2 small (124M) | This model (93M total, 48M active) |
|--|---------------------|-------------------------------------|
| Layers | 12 | 6 |
| d_model | 768 | 384 |
| Heads | 12 (MHA) | 6 query, 3 KV (GQA) |
| d_ff | 3072 (GELU MLP) | 1024 (SwiGLU) |
| Context | 1024 | 256 |
| Positional encoding | Learned absolute | RoPE |
| Attention | Full MHA | GQA + QK-Norm |
| FFN | Dense MLP | MoE (8 experts, top_k=2) + 2 shared |
| Normalization | LayerNorm (pre-norm) | RMSNorm (pre-norm) |
| Weight tying | Yes | Yes |
| Tokenizer | GPT-2 BPE (50257) | GPT-2 BPE (50257) |
| Training data | WebText (~10B tokens) | FineWeb-Edu (~1.6B tokens) |

The architectural innovations (RoPE, GQA, SwiGLU, MoE, QK-Norm, RMSNorm) — all developed between 2020-2025 allow this model to approach or exceed GPT-2 small performance despite being significantly smaller and trained on much less data.

---

## Evaluation

Run the evaluation script to assess the trained model:

```bash
python evaluate.py --checkpoint best_model.pt
```

This will compute:
- **Validation perplexity** over the full validation set
- **Text generation samples** at multiple temperatures
- **Parameter count breakdown** by component
- **MoE router analysis** (expert utilization statistics)

---

## Runtime Pipeline

1. **(Optional)** Run `python pretokenize.py` to build `data/train_tokens.npy` (~128M tokens, ~256MB).
2. Run `python train.py` to train with periodic validation, checkpointing, and W&B logging.
3. The best checkpoint (`best_model.pt`) is saved automatically when validation loss improves.
4. Run `python evaluate.py --checkpoint best_model.pt` to evaluate the model.
5. Run `python generate.py --prompt "your prompt"` for interactive text generation.

## Practical Notes

- `DEVICE` auto-selects `cuda` → `mps` → `cpu`.
- AMP is enabled only on CUDA (`torch.amp.autocast` + `GradScaler`).
- Training logs MoE router bias stats to W&B for monitoring load imbalance.
- The model uses ~93M total parameters (~48M active per token due to MoE top_k=2).
- Training supports `--resume` to continue from `resume_checkpoint.pt` after interruptions.

---

## License

This project is licensed under the [MIT License](LICENSE).

