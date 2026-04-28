import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from datasets import load_dataset
from transformers import GPT2Tokenizer

from config import DATA_CONFIG


def get_tokenizer():
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


class PreTokenizedDataset(Dataset):
    def __init__(self, path="data/train_tokens.npy", block_size=256):
        self.tokens = np.load(path, mmap_mode='r').astype(np.int64)
        self.block_size = block_size

    def __len__(self):
        return (len(self.tokens) - 1) // self.block_size

    def __getitem__(self, idx):
        start = idx * self.block_size
        chunk = self.tokens[start:start + self.block_size + 1]
        return torch.from_numpy(chunk[:-1].copy()), torch.from_numpy(chunk[1:].copy())


class StreamingDataset(Dataset):
    def __init__(self, dataset, tokenizer, block_size=256, buffer_size=10000):
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.buffer = []
        self.dataset_iter = iter(dataset)
        self._fill_buffer(buffer_size)

    def _fill_buffer(self, size):
        tokens = []
        for sample in self.dataset_iter:
            encoded = self.tokenizer.encode(sample["text"])
            encoded.append(self.tokenizer.eos_token_id)
            tokens.extend(encoded)
            if len(tokens) >= size * self.block_size:
                break
        for i in range(0, len(tokens) - self.block_size, self.block_size):
            self.buffer.append(tokens[i:i + self.block_size + 1])

    def __len__(self):
        return len(self.buffer)

    def __getitem__(self, idx):
        chunk = self.buffer[idx]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


def get_dataloaders(tokenizer, batch_size):
    token_path = "data/train_tokens.npy"

    if os.path.exists(token_path):
        print(f"Loading pre-tokenized data from {token_path}")
        train_dataset = PreTokenizedDataset(token_path, block_size=DATA_CONFIG["block_size"])
    else:
        print("Pre-tokenized data not found, using streaming dataset")
        dataset = load_dataset(
            DATA_CONFIG["dataset"],
            DATA_CONFIG["dataset_subset"],
            split="train",
            streaming=True
        )
        train_dataset = StreamingDataset(
            dataset, tokenizer,
            block_size=DATA_CONFIG["block_size"],
            buffer_size=DATA_CONFIG["buffer_size"]
        )

    val_size = int(DATA_CONFIG["val_split"] * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = random_split(
        train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, train_dataset
