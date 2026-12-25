"""Score one student, or the untuned checkpoint, on the dev split or the GSM8K test set (ACC@3).

--sample-seeds runs only some of the 3 sampling seeds and writes each as a part file, so one
test can be split across Modal accounts; scripts/merge_scores.py joins the parts.
"""

import argparse

import torch

from common import (
    DATA,
    MAX_NEW_TOKENS,
    MODELS,
    OUTPUTS,
    SAMPLE_SEEDS,
    STUDENT,
    TRAINING,
    adapter_is_current,
    adapter_sha,
    decoding_tag,
    gold_from_solution,
    load_rows,
    part_rows,
    prompt_for_student,
    question_rows,
    read_json,
    save_rows,
    scores_are_current,
)
from generate import generate_continuations, load_model

# The BLADE paper's evaluation (Appendix C.1, C.3): temperature 0.6, top-p 0.95,
# accuracy averaged over 3 runs (ACC@3). Sampling seeds 0, 1, 2 are shared by
# every student, so their scores stay paired.
TEMPERATURE = 0.6
TOP_P = 0.95


def questions(split):
    if split == "dev":
        return load_rows(DATA / "dev.jsonl")
    from datasets import load_dataset

    dataset = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for qid, row in enumerate(dataset):
        rows.append(
            {
                "qid": qid,
                "question": row["question"],
                "gold": gold_from_solution(row["answer"]),
            }
        )
    return rows


def part_path(split, set_name, seed, sample_seed):
    """One sample seed's share of a split test (merged by scripts/merge_scores.py)."""
    return OUTPUTS / "scores" / split / "parts" / f"{set_name}_seed{seed}_sample{sample_seed}.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    # 3 is ACC@3, the paper's scoring, used on the dev gate and the test set.
    parser.add_argument("--samples", type=int, choices=(1, 2, 3), default=3)
    # Split testing: write only these sample seeds, each as its own part file, so one
    # student's test can run on several accounts. Parts are joined by merge_scores.py.
    parser.add_argument("--sample-seeds", default="", help="comma-separated subset of 0,1,2")
    args = parser.parse_args()
    split_seeds = [int(value) for value in args.sample_seeds.split(",") if value]
    if any(seed not in SAMPLE_SEEDS for seed in split_seeds):
        raise SystemExit(f"--sample-seeds must be among {SAMPLE_SEEDS}")
    sample_seeds = split_seeds or list(SAMPLE_SEEDS[: args.samples])
    # Parts always belong to a 3-sample (ACC@3) test, and are tagged as such.
    decoding = decoding_tag(3 if split_seeds else args.samples)
    folder = OUTPUTS / "scores" / args.split
    path = folder / f"{args.set}_seed{args.seed}.jsonl"
    rows = questions(args.split)
    adapter = MODELS / f"{args.set}_seed{args.seed}"
    if args.set == "untuned":
        training = "untuned"
    else:
        meta_path = adapter / "train_meta.json"
        if not adapter_is_current(read_json(meta_path) if meta_path.exists() else {}):
            raise SystemExit(f"{adapter} is missing or was not trained as {TRAINING!r}; train it with s5 first")
        training = TRAINING
    weights = adapter_sha(adapter) if args.set != "untuned" else "none"

    if split_seeds:
        pending = []
        for sample_seed in split_seeds:
            done = load_rows(part_path(args.split, args.set, args.seed, sample_seed))
            if len(done) == len(rows) and all(
                row.get("decoding") == decoding and row.get("training") == training and row.get("adapter_sha") == weights
                for row in done
            ):
                print(f"exists part sample {sample_seed} for {args.set} seed {args.seed}", flush=True)
            else:
                pending.append(sample_seed)
        if not pending:
            return
        sample_seeds = pending
    else:
        existing = load_rows(path)
        # Scores from an older decoding rule, or from a student trained another way (such as
        # the earlier 2,048-token cut), are redone.
        if scores_are_current(existing, len(rows), decoding, training):
            correct = sum(row["correct"] for row in existing)
            print(f"exists {path} acc {correct / len(existing):.4f}", flush=True)
            return

    model, tokenizer, revision = load_model(STUDENT)
    if args.set != "untuned":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        model.eval()
    prompts = [prompt_for_student(row["question"]) for row in rows]
    provenance = {"decoding": decoding, "training": training, "adapter_sha": weights, "revision": revision}
    outputs_by_seed = {}
    for sample_seed in sample_seeds:
        # Reseeded before every sample seed, so a sample seed run alone (a split part) draws
        # exactly what it draws inside a whole run.
        torch.manual_seed(sample_seed)
        outputs_by_seed[sample_seed] = generate_continuations(
            model,
            tokenizer,
            prompts,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            batch_size=args.batch_size,
        )
        if split_seeds:
            part = part_rows(rows, sample_seed, outputs_by_seed[sample_seed], provenance, tokenizer.eos_token)
            save_rows(part_path(args.split, args.set, args.seed, sample_seed), part)
            correct = sum(row["sample"]["correct"] for row in part) / len(part)
            print(
                f"part {args.split} {args.set} seed {args.seed} sample {sample_seed} acc {correct:.4f} "
                f"adapter {weights[:12]} revision {revision}",
                flush=True,
            )
    if split_seeds:
        return
    scored = question_rows(rows, outputs_by_seed, provenance, tokenizer.eos_token)
    save_rows(path, scored)
    accuracy = sum(row["correct"] for row in scored) / len(scored)
    accuracy_shown = sum(row["correct_shown"] for row in scored) / len(scored)
    print(
        f"{args.split} {args.set} seed {args.seed} acc {accuracy:.4f} "
        f"acc_as_displayed {accuracy_shown:.4f} revision {revision}",
        flush=True,
    )


if __name__ == "__main__":
    main()
