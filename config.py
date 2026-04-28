import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

MODEL_CONFIG = {
    "vocab_size": 50257,
    "d_model": 384,
    "num_heads": 6,
    "n_kv_heads": 3,
    "num_layers": 6,
    "n_expert": 8,
    "max_seq_len": 256,
}

TRAIN_CONFIG = {
    "lr": 3e-4,
    "batch_size": 40,
    "grad_accum": 2,
    "max_steps": 130_000,
    "warmup_steps": 2_500,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "eval_interval": 1_000,
    "log_interval": 50,
    "betas": (0.9, 0.95),
}

DATA_CONFIG = {
    "dataset": "HuggingFaceFW/fineweb-edu",
    "dataset_subset": "sample-10BT",
    "block_size": 256,
    "buffer_size": 500000,
    "val_split": 0.05,
}
