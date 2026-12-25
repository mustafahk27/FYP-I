"""Step 2. Teacher traces. Keep the first 512 finished, correct ones, in candidate order."""

import argparse

from common import (
    DATA,
    OUTPUTS,
    RESULTS,
    TEACHER,
    append_log,
    escape_text,
    load_rows,
    package_versions,
    read_json,
    same_number,
    save_rows,
    write_json,
)
from blade_r.answer import find_answer
from generate import generate_continuations, load_model


def teacher_prompt(tokenizer, question):
    user = question + "\nPlease reason step by step, and put your final answer within \\boxed{}."
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )


def decide(text, gold):
    if "</think>" not in text:
        return False, "no_think_close", ""
    after = text.split("</think>", 1)[1]
    if "\\boxed{" not in after:
        return False, "no_boxed_after_think", find_answer(text)[0]
    predicted = find_answer(text)[0]
    if not same_number(predicted, gold):
        return False, "wrong_answer", predicted
    return True, "kept", predicted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop-after", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    splits = read_json(DATA / "splits.json")
    candidates = list(splits["train_candidates"])
    dev_ids = {row["qid"] for row in splits["dev"]}
    # If 700 candidates are not enough, continue through the shuffled tail, never the dev slice.
    from datasets import load_dataset

    dataset = load_dataset("openai/gsm8k", "main", split="train")
    from common import gold_from_solution, shuffled_ids

    order = shuffled_ids(len(dataset), seed=0)
    extra_ids = [qid for qid in order[1200:] if qid not in dev_ids]
    known = {row["qid"] for row in candidates}
    for qid in extra_ids:
        if qid in known:
            continue
        row = dataset[int(qid)]
        candidates.append(
            {"qid": int(qid), "question": row["question"], "gold": gold_from_solution(row["answer"])}
        )

    decisions = {row["qid"]: row for row in load_rows(OUTPUTS / "teacher_decisions.jsonl")}
    kept = [row for row in load_rows(DATA / "clean.jsonl")]
    kept_ids = {row["qid"] for row in kept}

    pending = []
    for row in candidates:
        if len(kept) >= args.stop_after:
            break
        if row["qid"] in decisions or row["qid"] in kept_ids:
            if row["qid"] in kept_ids and row["qid"] not in {item["qid"] for item in kept}:
                pass
            continue
        pending.append(row)

    print(f"already kept {len(kept)} pending {len(pending)} stop {args.stop_after}", flush=True)
    if len(kept) >= args.stop_after:
        from generate import cached_revision

        revision = cached_revision(TEACHER)
        extended = any(row["qid"] not in {item["qid"] for item in splits["train_candidates"]} for row in kept)
        _write_report(kept, list(decisions.values()), extended, revision)
        return

    model, tokenizer, revision = load_model(TEACHER)
    append_log(f"teacher {TEACHER} revision {revision} versions {package_versions(['torch', 'transformers'])}")
    sample_prompt = teacher_prompt(tokenizer, pending[0]["question"] if pending else candidates[0]["question"])
    (OUTPUTS / "teacher_prompt_prefix.txt").write_text(sample_prompt[:1500], encoding="utf-8")

    batch = []
    for row in pending:
        if len(kept) >= args.stop_after:
            break
        batch.append(row)
        if len(batch) < args.batch_size and row is not pending[-1]:
            continue
        prompts = [teacher_prompt(tokenizer, item["question"]) for item in batch]
        try:
            traces = generate_continuations(
                model,
                tokenizer,
                prompts,
                max_new_tokens=2048,
                temperature=0.6,
                top_p=0.95,
                batch_size=len(prompts),
            )
        except Exception as exc:
            print(f"batch failed: {exc}", flush=True)
            traces = []
            for item in batch:
                try:
                    traces.extend(
                        generate_continuations(
                            model, tokenizer, [teacher_prompt(tokenizer, item["question"])],
                            2048, 0.6, 0.95, batch_size=1,
                        )
                    )
                except Exception as inner:
                    traces.append("")
                    decisions[item["qid"]] = {
                        "qid": item["qid"], "kept": False, "reason": "generation_error",
                        "detail": str(inner), "gold": item["gold"],
                    }
        for item, text in zip(batch, traces):
            if item["qid"] in decisions and decisions[item["qid"]].get("reason") == "generation_error" and not text:
                continue
            ok, reason, predicted = decide(text, item["gold"])
            record = {
                "qid": item["qid"],
                "kept": ok,
                "reason": reason,
                "gold": item["gold"],
                "predicted": predicted,
                "chars": len(text),
            }
            decisions[item["qid"]] = record
            if ok and len(kept) < args.stop_after:
                kept.append(
                    {
                        "qid": item["qid"],
                        "question": item["question"],
                        "gold": item["gold"],
                        "r_clean": text,
                    }
                )
            print(f"qid {item['qid']} {reason} kept {len(kept)}", flush=True)
        save_rows(DATA / "clean.jsonl", kept)
        save_rows(OUTPUTS / "teacher_decisions.jsonl", list(decisions.values()))
        batch = []
        if len(kept) >= args.stop_after:
            break

    if revision is None:
        from generate import cached_revision

        revision = cached_revision(TEACHER)
    write_json(OUTPUTS / "teacher_revision.json", {"model": TEACHER, "revision": revision})
    append_log(f"teacher {TEACHER} revision {revision} versions {package_versions(['torch', 'transformers'])}")
    extended = any(row["qid"] not in {item["qid"] for item in splits["train_candidates"]} for row in kept)
    _write_report(kept, list(decisions.values()), extended, revision)


def _write_report(kept, decisions, extended, revision=None):
    from collections import Counter

    reasons = Counter(row["reason"] for row in decisions)
    lines = [
        "# M2 STOP",
        "",
        f"Kept {len(kept)} traces in `data/clean.jsonl`.",
        f"Decisions recorded: {len(decisions)}.",
        "",
        "## Drop reasons",
        "",
    ]
    for reason, count in sorted(reasons.items()):
        lines.append(f"- {reason}: {count}")
    if extended:
        lines.append("")
        lines.append("The first 700 candidates did not yield 512 keeps, so generation continued past them. Dev questions were not used.")
    lines.append("")
    lines.append(
        "Decoding: temperature 0.6, top-p 0.95, up to 2,048 new tokens. "
        "r_clean is the decoded continuation with trailing end-of-sequence padding removed."
    )
    lines.append(f"Teacher `{TEACHER}` revision `{revision}`.")
    lines.append(f"Packages: {package_versions(['torch', 'transformers'])}.")
    if kept:
        lines.extend(["", "## First kept trace, escaped", "", "```", escape_text(kept[0]["r_clean"], 500), "```"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "m2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/m2.md", flush=True)


if __name__ == "__main__":
    main()
