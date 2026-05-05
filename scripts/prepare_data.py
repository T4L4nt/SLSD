"""Convert sd_prompt_pairs_200.json → MLX CompletionsDataset JSONL format.

Input:  data/sd_prompt_pairs_200.json  — JSON array of {"messy": ..., "clean": ...}
Output: data/slm_train/{train,valid,test}.jsonl — {"prompt": ..., "completion": ...}
"""
import json
import random
from pathlib import Path

SRC = Path("data/sd_prompt_pairs_200.json")
OUT_DIR = Path("data/slm_train")
SPLITS = {"train": 0.80, "valid": 0.10, "test": 0.10}


def main():
    with open(SRC, encoding="utf-8") as f:
        pairs = json.load(f)

    random.seed(42)
    random.shuffle(pairs)

    n = len(pairs)
    n_train = int(n * SPLITS["train"])
    n_valid = int(n * SPLITS["valid"])

    subsets = {
        "train": pairs[:n_train],
        "valid": pairs[n_train : n_train + n_valid],
        "test": pairs[n_train + n_valid :],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, items in subsets.items():
        path = OUT_DIR / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(
                    json.dumps(
                        {"prompt": item["messy"], "completion": item["clean"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(f"{name}: {len(items)} examples → {path}")


if __name__ == "__main__":
    main()
