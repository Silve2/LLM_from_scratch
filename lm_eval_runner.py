import argparse
from typing import List, Tuple

import torch
import torch.nn.functional as F
from transformers import GPT2Tokenizer

from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval import simple_evaluate

from config import DEVICE, MODEL_CONFIG
from model import GPT


@register_model("custom_gpt")
class CustomGPTLM(LM):
    def __init__(self, checkpoint: str = "best_model.pt", batch_size: int = 8, max_length: int = 256):
        super().__init__()
        self._batch_size = batch_size
        self._max_length = max_length

        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = GPT(**MODEL_CONFIG).to(DEVICE)
        state = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def max_gen_toks(self):
        return 128

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def device(self):
        return DEVICE

    def tok_encode(self, string: str) -> List[int]:
        return self.tokenizer.encode(string)

    def tok_decode(self, tokens: List[int]) -> str:
        return self.tokenizer.decode(tokens)

    @torch.no_grad()
    def _model_call(self, inps: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(inps)
        return logits

    def _prepare_request(self, context: str, continuation: str):
        if context == "":
            ctx_tokens = [self.eot_token_id]
        else:
            ctx_tokens = self.tok_encode(context)
        cont_tokens = self.tok_encode(continuation)

        full = ctx_tokens + cont_tokens
        if len(full) > self.max_length:
            overflow = len(full) - self.max_length
            full = full[overflow:]
            ctx_len = max(len(ctx_tokens) - overflow, 1)
        else:
            ctx_len = len(ctx_tokens)

        return full, ctx_len

    @torch.no_grad()
    def loglikelihood(self, requests) -> List[Tuple[float, bool]]:
        prepared = []
        for i, req in enumerate(requests):
            context, continuation = req.args
            full, ctx_len = self._prepare_request(context, continuation)
            prepared.append((i, full, ctx_len))

        prepared.sort(key=lambda t: -len(t[1]))

        results: List[Tuple[float, bool]] = [None] * len(prepared)  # type: ignore

        from tqdm import tqdm

        for start in tqdm(range(0, len(prepared), self._batch_size), desc="loglik"):
            chunk = prepared[start : start + self._batch_size]
            max_len = max(len(t[1]) for t in chunk)
            inp_len = max_len - 1

            batch_inp = torch.full(
                (len(chunk), inp_len),
                self.eot_token_id,
                dtype=torch.long,
                device=DEVICE,
            )
            batch_tgt = torch.full(
                (len(chunk), inp_len),
                self.eot_token_id,
                dtype=torch.long,
                device=DEVICE,
            )
            for row, (_, full, _) in enumerate(chunk):
                seq_len = len(full) - 1
                batch_inp[row, :seq_len] = torch.tensor(full[:-1], dtype=torch.long)
                batch_tgt[row, :seq_len] = torch.tensor(full[1:], dtype=torch.long)

            logits = self._model_call(batch_inp)
            log_probs = F.log_softmax(logits, dim=-1)

            for row, (orig_idx, full, ctx_len) in enumerate(chunk):
                seq_len = len(full) - 1
                row_log_probs = log_probs[row, :seq_len]
                row_target = batch_tgt[row, :seq_len]

                cont_log_probs = row_log_probs[ctx_len - 1 :]
                cont_target = row_target[ctx_len - 1 :]

                token_lls = cont_log_probs.gather(-1, cont_target.unsqueeze(-1)).squeeze(-1)
                total_ll = token_lls.sum().item()

                greedy = cont_log_probs.argmax(dim=-1)
                is_greedy = bool((greedy == cont_target).all().item())

                results[orig_idx] = (total_ll, is_greedy)

        return results

    @torch.no_grad()
    def loglikelihood_rolling(self, requests) -> List[float]:
        results = []
        for req in requests:
            (string,) = req.args
            tokens = self.tok_encode(string)
            total_ll = 0.0

            for start in range(0, len(tokens), self.max_length - 1):
                chunk = tokens[start : start + self.max_length]
                if len(chunk) < 2:
                    break
                inp = torch.tensor([chunk[:-1]], device=DEVICE, dtype=torch.long)
                target = torch.tensor(chunk[1:], device=DEVICE, dtype=torch.long)
                logits = self._model_call(inp)[0]
                log_probs = F.log_softmax(logits, dim=-1)
                token_lls = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
                total_ll += token_lls.sum().item()

            results.append(total_ll)
        return results

    @torch.no_grad()
    def generate_until(self, requests) -> List[str]:
        results = []
        for req in requests:
            context, gen_kwargs = req.args
            until = gen_kwargs.get("until", [])
            max_new = gen_kwargs.get("max_gen_toks", self.max_gen_toks)

            ctx_tokens = self.tok_encode(context)
            if len(ctx_tokens) > self.max_length - max_new:
                ctx_tokens = ctx_tokens[-(self.max_length - max_new) :]

            idx = torch.tensor([ctx_tokens], device=DEVICE, dtype=torch.long)
            out = self.model.generate(
                idx,
                max_new_tokens=max_new,
                temperature=1.0,
                top_p=1.0,
                eos_token_id=self.eot_token_id,
            )
            gen = self.tok_decode(out[0].tolist()[len(ctx_tokens) :])

            for stop in until:
                if stop in gen:
                    gen = gen.split(stop)[0]
            results.append(gen)
        return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="best_model.pt")
    parser.add_argument(
        "--tasks",
        type=str,
        default="hellaswag,lambada_openai,arc_easy",
        help="Comma-separated task list",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit #samples per task (for debugging)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--log_samples", action="store_true", help="Print per-sample predictions")
    parser.add_argument("--wandb", action="store_true", help="Log results to W&B")
    parser.add_argument("--wandb_project", type=str, default="gpt-50M-scratch")
    args = parser.parse_args()

    lm = CustomGPTLM(checkpoint=args.checkpoint, batch_size=args.batch_size)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    print(f"Running tasks: {tasks}")
    print(f"Device: {DEVICE}")

    results = simple_evaluate(
        model=lm,
        tasks=tasks,
        limit=args.limit,
        num_fewshot=0,
        log_samples=args.log_samples,
    )

    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)
    for task, metrics in results["results"].items():
        print(f"\n{task}:")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")

    if args.log_samples and "samples" in results:
        print("\n" + "=" * 60)
        print("Per-sample predictions")
        print("=" * 60)
        for task, samples in results["samples"].items():
            print(f"\n--- {task} ---")
            for i, s in enumerate(samples):
                doc = s.get("doc", {})
                question = doc.get("question", doc.get("ctx", str(doc)))[:120]
                choices = doc.get("choices", {})
                if isinstance(choices, dict):
                    choices = choices.get("text", [])
                correct_idx = s.get("target", None)
                # resps is a list of (loglikelihood, is_greedy) per choice
                resps = s.get("resps", [])
                # resps can be [[( ll, is_greedy )]] — unwrap all nesting
                flat_resps = []
                for r in resps:
                    while isinstance(r, (list, tuple)) and len(r) > 0 and isinstance(r[0], (list, tuple)):
                        r = r[0]
                    if isinstance(r, (list, tuple)):
                        flat_resps.append(float(r[0]))
                    else:
                        flat_resps.append(float(r))
                log_liks = flat_resps

                # find model's pick (highest loglikelihood)
                model_idx = log_liks.index(max(log_liks)) if log_liks else None

                print(f"\n[{i+1}] {question}")
                if choices:
                    for j, c in enumerate(choices):
                        is_correct = (j == correct_idx)
                        is_model = (j == model_idx)
                        ll = log_liks[j] if j < len(log_liks) else float("nan")
                        tag = ""
                        if is_correct and is_model:
                            tag = " ✓ [CORRECT + MODEL PICK]"
                        elif is_correct:
                            tag = " ✓ [CORRECT]"
                        elif is_model:
                            tag = " ← [MODEL PICK]"
                        # flatten nested tuples/lists until we get a string
                        val = c
                        while isinstance(val, (list, tuple)):
                            val = val[0] if val else ""
                        c_str = str(val)[:60]
                        print(f"  {j}) {c_str}  loglik={ll:.3f}{tag}")
                print(f"  Model correct: {bool(s.get('acc', 0))}")

    if args.wandb:
        import wandb

        wandb.init(project=args.wandb_project, job_type="eval", name=f"eval-{args.checkpoint}")
        flat = {}
        for task, metrics in results["results"].items():
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    key = k.split(",")[0]
                    flat[f"eval/{task}/{key}"] = v
        wandb.log(flat)

        table = wandb.Table(columns=["task", "metric", "value", "stderr"])
        for task, metrics in results["results"].items():
            seen = {}
            for k, v in metrics.items():
                if not isinstance(v, (int, float)):
                    continue
                base = k.split(",")[0]
                if base.endswith("_stderr"):
                    seen.setdefault(base[:-7], {})["stderr"] = v
                else:
                    seen.setdefault(base, {})["value"] = v
            for metric, vals in seen.items():
                table.add_data(task, metric, vals.get("value"), vals.get("stderr"))
        wandb.log({"eval/results_table": table})
        wandb.finish()
        print("\nResults logged to W&B")


if __name__ == "__main__":
    main()
