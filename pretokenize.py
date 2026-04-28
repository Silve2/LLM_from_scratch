import os
import numpy as np
from datasets import load_dataset
from transformers import GPT2Tokenizer


def pretokenize(
    output_path="data/train_tokens.npy",
    num_tokens=1_800_000_000,
    chunk_size=10_000_000,
):
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu", "sample-10BT",
        split="train", streaming=True
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tmp_path = output_path + ".tmp.bin"
    arr = np.memmap(tmp_path, dtype=np.uint16, mode="w+", shape=(num_tokens,))

    written = 0
    buf = []
    for sample in dataset:
        buf.extend(tokenizer.encode(sample["text"]))
        buf.append(tokenizer.eos_token_id)

        if len(buf) >= chunk_size:
            n = min(len(buf), num_tokens - written)
            arr[written : written + n] = np.asarray(buf[:n], dtype=np.uint16)
            written += n
            buf = buf[n:]
            print(f"  {written/1e6:.1f}M tokens...")
            if written >= num_tokens:
                break

    if written < num_tokens and buf:
        n = min(len(buf), num_tokens - written)
        arr[written : written + n] = np.asarray(buf[:n], dtype=np.uint16)
        written += n

    arr.flush()
    del arr

    final = np.memmap(tmp_path, dtype=np.uint16, mode="r", shape=(written,))
    np.save(output_path, np.asarray(final))
    del final
    os.remove(tmp_path)

    print(
        f"Saved {written/1e6:.1f}M tokens to {output_path} "
        f"({os.path.getsize(output_path)/1e6:.0f} MB)"
    )


if __name__ == "__main__":
    pretokenize()
