"""Join the parts of a split test into the score file one whole run would have written.

    python scripts/merge_scores.py --set raw_k10 --seed 0 --split test

Reads outputs/scores/<split>/parts/<set>_seed<seed>_sample{0,1,2}.jsonl (written by
s6_evaluate.py --sample-seeds, possibly on different Modal accounts) and writes
outputs/scores/<split>/<set>_seed<seed>.jsonl. It refuses unless there is one part per
sample seed, every part covers the same questions with the same decoding and training,
and every part was scored with the same student weights (adapter_sha) and the same base
model revision (common.merge_parts).
"""

import argparse

from common import OUTPUTS, SAMPLE_SEEDS, load_rows, merge_parts, save_rows

EXPECTED = {"test": 1319, "dev": 500}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    args = parser.parse_args()
    folder = OUTPUTS / "scores" / args.split
    parts = []
    for sample_seed in SAMPLE_SEEDS:
        path = folder / "parts" / f"{args.set}_seed{args.seed}_sample{sample_seed}.jsonl"
        rows = load_rows(path)
        if len(rows) != EXPECTED[args.split]:
            raise SystemExit(f"{path}: {len(rows)} rows, expected {EXPECTED[args.split]}")
        parts.append(rows)
    try:
        merged = merge_parts(parts)
    except ValueError as error:
        raise SystemExit(f"not merged: {error}")
    out = folder / f"{args.set}_seed{args.seed}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} already exists; move it aside to merge again")
    save_rows(out, merged)
    accuracy = sum(row["correct"] for row in merged) / len(merged)
    shown = sum(row["correct_shown"] for row in merged) / len(merged)
    first = merged[0]
    print(
        f"merged {out}: acc {accuracy:.4f} acc_as_displayed {shown:.4f} "
        f"adapter {first['adapter_sha'][:12]} revision {first['revision']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
