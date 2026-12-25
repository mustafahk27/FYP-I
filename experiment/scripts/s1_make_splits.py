"""Step 1. 700 train candidates and 500 dev questions, disjoint, seed 0."""

import argparse

from common import DATA, gold_from_solution, save_rows, shuffled_ids, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-count", type=int, default=700)
    parser.add_argument("--dev-count", type=int, default=500)
    args = parser.parse_args()

    from datasets import load_dataset

    dataset = load_dataset("openai/gsm8k", "main", split="train")
    order = shuffled_ids(len(dataset), seed=0)
    train_ids = order[: args.train_count]
    dev_ids = order[args.train_count : args.train_count + args.dev_count]
    if set(train_ids) & set(dev_ids):
        raise SystemExit("train and dev overlap")

    def pack(indices):
        rows = []
        for qid in indices:
            row = dataset[int(qid)]
            rows.append(
                {
                    "qid": int(qid),
                    "question": row["question"],
                    "gold": gold_from_solution(row["answer"]),
                }
            )
        return rows

    payload = {
        "seed": 0,
        "source": "openai/gsm8k main train",
        "train_size": len(dataset),
        "train_candidates": pack(train_ids),
        "dev": pack(dev_ids),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    write_json(DATA / "splits.json", payload)
    save_rows(DATA / "train_candidates.jsonl", payload["train_candidates"])
    save_rows(DATA / "dev.jsonl", payload["dev"])
    print(f"candidates {len(train_ids)} dev {len(dev_ids)} dataset {len(dataset)}")


if __name__ == "__main__":
    main()
