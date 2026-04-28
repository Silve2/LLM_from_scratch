import argparse
import math
import torch
from transformers import GPT2Tokenizer

from config import DEVICE, MODEL_CONFIG, DATA_CONFIG
from data import get_tokenizer, get_dataloaders
from model import GPT


def load_model(checkpoint_path):
    model = GPT(**MODEL_CONFIG).to(DEVICE)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    )
    model.eval()
    return model


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    unique = sum(p.numel() for p in set(model.parameters()))
    embedding = model.token_embedding.weight.numel()

    print("Parameter Breakdown")
    print(f"Total parameters:  {total / 1e6:.2f}M")
    print(f"Unique parameters: {unique / 1e6:.2f}M  (weight tying saves {(total - unique) / 1e6:.2f}M)")
    print(f"Embedding:         {embedding / 1e6:.2f}M  ({embedding / unique * 100:.1f}% of unique)")

    for i, block in enumerate(model.blocks):
        attn_params = sum(p.numel() for p in block.mha.parameters())
        moe_params = sum(p.numel() for p in block.moe.parameters())
        norm_params = sum(p.numel() for p in block.norm1.parameters()) + sum(
            p.numel() for p in block.norm2.parameters()
        )
        print(
            f"  Block {i}: attn={attn_params / 1e3:.1f}K  moe={moe_params / 1e3:.1f}K  norm={norm_params / 1e3:.1f}K"
        )

    print()


@torch.no_grad()
def evaluate_perplexity(model, val_loader):
    total_loss = 0.0
    total_tokens = 0
    n_batches = 0

    for x, y in val_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits, _ = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1)
        )
        batch_tokens = y.numel()
        total_loss += loss.item() * batch_tokens
        total_tokens += batch_tokens
        n_batches += 1

    avg_loss = total_loss / total_tokens
    ppl = math.exp(avg_loss)

    print("Validation Perplexity")
    print(f"Batches evaluated: {n_batches}")
    print(f"Total tokens:      {total_tokens:,}")
    print(f"Avg CE loss:       {avg_loss:.4f}")
    print(f"Perplexity:        {ppl:.2f}")
    print()
    return avg_loss, ppl


@torch.no_grad()
def evaluate_generation(model, tokenizer, prompts, max_tokens=100):

    print("Generation Samples")

    for temp in [0.5, 0.8, 1.0]:
        print(f"\ntemperature={temp}, top_p=0.9")
        for prompt in prompts:
            tokens = tokenizer.encode(prompt)
            idx = torch.tensor([tokens], device=DEVICE)
            generated = model.generate(
                idx,
                max_new_tokens=max_tokens,
                temperature=temp,
                top_p=0.9,
                eos_token_id=tokenizer.eos_token_id,
            )
            text = tokenizer.decode(generated[0].tolist())
            print(f"\n  Prompt: {prompt}")
            print(f"  Output: {text}")
    print()


@torch.no_grad()
def evaluate_moe_routing(model):
    print("MoE Router Analysis")

    for i, block in enumerate(model.blocks):
        router = block.moe.moe_model.router
        bias = router.expert_bias
        print(f"Layer {i}:")
        print(f"Expert biases: {[f'{b:.4f}' for b in bias.tolist()]}")
        print(f"Bias std:      {bias.std().item():.6f}")
        print(f"Bias range:    {(bias.max() - bias.min()).item():.6f}")

    print()


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained GPT model")
    parser.add_argument(
        "--checkpoint", type=str, default="best_model.pt", help="Path to model checkpoint"
    )
    parser.add_argument(
        "--max_tokens", type=int, default=100, help="Max tokens to generate per sample"
    )
    parser.add_argument(
        "--skip_perplexity", action="store_true", help="Skip perplexity evaluation (requires data)"
    )
    args = parser.parse_args()

    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {args.checkpoint}\n")

    model = load_model(args.checkpoint)
    tokenizer = get_tokenizer()

    count_parameters(model)

    if not args.skip_perplexity:
        _, val_loader, _ = get_dataloaders(tokenizer, batch_size=48)
        evaluate_perplexity(model, val_loader)

    prompts = [
        "The meaning of life is",
        "In the beginning",
        "Science has shown that",
        "The most important thing about education is",
        "Once upon a time",
    ]
    evaluate_generation(model, tokenizer, prompts, max_tokens=args.max_tokens)

    evaluate_moe_routing(model)


if __name__ == "__main__":
    main()
