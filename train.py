import argparse
import math
import time
import torch
import wandb

from config import DEVICE, MODEL_CONFIG, TRAIN_CONFIG, DATA_CONFIG
from data import get_tokenizer, get_dataloaders
from model import GPT

USE_AMP = DEVICE.type == "cuda"
RESUME_CKPT = "resume_checkpoint.pt"


def get_lr(step, warmup_steps, max_steps, max_lr):
    if step < warmup_steps:
        return max_lr * (step / warmup_steps)
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    return max_lr * 0.5 * (1 + math.cos(math.pi * decay_ratio))


@torch.no_grad()
def estimate_val_loss(model, val_loader, max_batches=50):
    model.eval()
    total_loss = 0
    n_batches = 0
    for x, y in val_loader:
        if n_batches >= max_batches:
            break
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=USE_AMP):
            _, loss = model(x, y)
        total_loss += loss.item()
        n_batches += 1
    model.train()
    return total_loss / n_batches


@torch.no_grad()
def get_expert_utilization(model):
    stats = {}
    for i, block in enumerate(model.blocks):
        bias = block.moe.moe_model.router.expert_bias
        stats[f"moe/layer_{i}_bias_std"] = bias.std().item()
        stats[f"moe/layer_{i}_bias_max"] = bias.max().item()
        stats[f"moe/layer_{i}_bias_min"] = bias.min().item()
        stats[f"moe/layer_{i}_bias_range"] = (bias.max() - bias.min()).item()
    all_std = [block.moe.moe_model.router.expert_bias.std().item() for block in model.blocks]
    stats["moe/avg_bias_std"] = sum(all_std) / len(all_std)
    return stats


def train(resume=False):
    tokenizer = get_tokenizer()

    print("Loading dataset...")
    train_loader, val_loader, train_dataset = get_dataloaders(
        tokenizer, TRAIN_CONFIG["batch_size"]
    )
    print(f"Dataset size: {len(train_dataset)} samples")
    print(f"Total tokens: {len(train_dataset) * DATA_CONFIG['block_size'] / 1e6:.1f}M")

    model = GPT(**MODEL_CONFIG).to(DEVICE)
    num_params = sum(p.numel() for p in model.parameters())

    batch_size = TRAIN_CONFIG["batch_size"]
    grad_accum_steps = TRAIN_CONFIG["grad_accum"]
    max_steps = TRAIN_CONFIG["max_steps"]
    warmup_steps = TRAIN_CONFIG["warmup_steps"]
    eval_interval = TRAIN_CONFIG["eval_interval"]
    log_interval = TRAIN_CONFIG["log_interval"]
    tokens_per_step = batch_size * grad_accum_steps * DATA_CONFIG["block_size"]

    print(f"Model: {num_params/1e6:.1f}M parameters on {DEVICE}")
    print(f"AMP: {'enabled' if USE_AMP else 'disabled'}")
    print(f"Tokens per step: {tokens_per_step}")
    print(f"Total tokens: {max_steps * tokens_per_step / 1e9:.2f}B")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG["lr"],
        weight_decay=TRAIN_CONFIG["weight_decay"],
        betas=TRAIN_CONFIG["betas"]
    )
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

    start_step = 0
    best_val_loss = float('inf')

    if resume:
        ckpt = torch.load(RESUME_CKPT, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt["step"] + 1
        best_val_loss = ckpt["best_val_loss"]
        print(f"Resumed from step {start_step}, best val loss: {best_val_loss:.4f}")

    wandb.init(
        project="gpt-50M-scratch",
        config={**MODEL_CONFIG, **TRAIN_CONFIG},
        resume="allow" if resume else None,
    )
    wandb.watch(model, log="gradients", log_freq=500)

    train_iter = iter(train_loader)

    step_time_start = time.perf_counter()

    for step in range(start_step, max_steps):
        lr = get_lr(step, warmup_steps, max_steps, TRAIN_CONFIG["lr"])
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        optimizer.zero_grad()
        total_loss = 0

        for _ in range(grad_accum_steps):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x, y = x.to(DEVICE), y.to(DEVICE)

            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=USE_AMP):
                logits, loss = model(x, y)

            total_loss += loss.item()
            scaler.scale(loss / grad_accum_steps).backward()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CONFIG["grad_clip"])
        scaler.step(optimizer)
        scaler.update()

        avg_loss = total_loss / grad_accum_steps

        step_time_end = time.perf_counter()
        step_duration = step_time_end - step_time_start
        tokens_per_sec = tokens_per_step / step_duration
        step_time_start = step_time_end

        if step % eval_interval == 0:
            total_tokens_seen = step * tokens_per_step

            val_loss = estimate_val_loss(model, val_loader)
            try:
                train_ppl = math.exp(avg_loss)
            except OverflowError:
                train_ppl = float('inf')
            try:
                val_ppl = math.exp(val_loss)
            except OverflowError:
                val_ppl = float('inf')

            loss_gap = avg_loss - val_loss

            log_dict = {
                "train/loss": avg_loss,
                "train/perplexity": train_ppl,
                "val/loss": val_loss,
                "val/perplexity": val_ppl,
                "val/loss_gap": loss_gap,
                "train/lr": lr,
                "train/grad_norm": grad_norm.item(),
                "train/step": step,
                "train/tokens_seen": total_tokens_seen,
                "train/tokens_per_second": tokens_per_sec,
                "train/step_time_ms": step_duration * 1000,
            }
            log_dict.update(get_expert_utilization(model))
            wandb.log(log_dict, step=step)

            print(f"Step {step} | Train: {avg_loss:.4f} (PPL {train_ppl:.1f}) | Val: {val_loss:.4f} (PPL {val_ppl:.1f}) | Gap: {loss_gap:+.4f} | LR: {lr:.2e} | {tokens_per_sec:.0f} tok/s")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), "best_model.pt")

            # Save resume checkpoint
            torch.save({
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "best_val_loss": best_val_loss,
            }, RESUME_CKPT)

            with torch.no_grad():
                ctx = torch.tensor([[tokenizer.eos_token_id]], device=DEVICE)
                gen = model.generate(ctx, max_new_tokens=50)[0].tolist()
                sample = tokenizer.decode(gen)
                print(f"  Sample: {sample}\n")
                wandb.log({"samples": wandb.Html(f"<pre>{sample}</pre>")}, step=step)
        else:
            if step % log_interval == 0:
                wandb.log({
                    "train/loss": avg_loss,
                    "train/lr": lr,
                    "train/grad_norm": grad_norm.item(),
                    "train/step": step,
                    "train/tokens_per_second": tokens_per_sec,
                }, step=step)

    wandb.finish()
    print(f"Training complete. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume from resume_checkpoint.pt")
    args = parser.parse_args()
    train(resume=args.resume)
