import argparse
import torch
from transformers import GPT2Tokenizer

from config import DEVICE, MODEL_CONFIG
from model import GPT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="The meaning of life is")
    parser.add_argument("--max_tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--checkpoint", type=str, default="best_model.pt")
    args = parser.parse_args()

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    model = GPT(**MODEL_CONFIG).to(DEVICE)
    model.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE, weights_only=True))
    model.eval()

    tokens = tokenizer.encode(args.prompt)
    idx = torch.tensor([tokens], device=DEVICE)

    generated = model.generate(idx, max_new_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p, eos_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()
