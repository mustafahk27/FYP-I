"""Step 5. Auxiliary solutions for conditions A, B, and C."""

import argparse
import re
from collections import Counter

from common import (
    AUXILIARY,
    DATA,
    MAX_NEW_TOKENS,
    OUTPUTS,
    RESULTS,
    SYSTEM_PROMPT,
    escape_text,
    kappa_tag,
    load_rows,
    package_versions,
    read_json,
    read_prediction,
    same_number,
    save_rows,
    user_message,
    write_json,
)
from generate import generate_continuations, load_model

_NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def canon_numbers(text):
    found = set()
    for match in _NUMBER.finditer(text):
        raw = match.group(0).replace(",", "")
        value = float(raw)
        if value.is_integer() and abs(value) < 1e15:
            found.add(str(int(value)))
        else:
            found.add(f"{value:.10g}")
    return found


def lcs_len(left, right):
    if not left or not right:
        return 0
    prev = [0] * (len(right) + 1)
    for token in left:
        curr = [0]
        for index, other in enumerate(right, start=1):
            if token == other:
                curr.append(prev[index - 1] + 1)
            else:
                curr.append(max(prev[index], curr[-1]))
        prev = curr
    return prev[-1]


def rouge_l(hypothesis, reference):
    hyp = hypothesis.split()
    ref = reference.split()
    if not hyp or not ref:
        return 0.0
    match = lcs_len(hyp, ref)
    precision = match / len(hyp)
    recall = match / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def draft_for(condition, row):
    if condition == "A":
        return ""
    if condition == "B":
        return row["r_def"]
    return row["r_clean"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--kappa", type=float, default=None)
    # A and C do not read the protected draft, so they can be written before B.
    parser.add_argument("--conditions", default="A,B,C", help="comma-separated subset of A,B,C")
    args = parser.parse_args()
    conditions = [name for name in ("A", "B", "C") if name in args.conditions.split(",")]
    if args.kappa is None:
        chosen = read_json(OUTPUTS / "chosen_kappa.json")
        if not chosen.get("kappa"):
            raise SystemExit("no kappa was chosen; pass --kappa")
        kappa = chosen["kappa"]
    else:
        kappa = args.kappa
    tag = kappa_tag(kappa)
    rows = load_rows(DATA / f"protected_k{tag}.jsonl")
    model, tokenizer, revision = load_model(AUXILIARY)
    print(f"auxiliary {AUXILIARY} revision {revision}", flush=True)

    for condition in conditions:
        path = DATA / f"aux_{condition}.jsonl"
        done = {row["qid"]: row for row in load_rows(path)}
        pending = [row for row in rows if row["qid"] not in done]
        batch = []
        for row in pending:
            batch.append(row)
            if len(batch) < args.batch_size and row is not pending[-1]:
                continue
            prompts = []
            messages = []
            for item in batch:
                message = user_message(item["question"], item["gold"], draft_for(condition, item))
                messages.append(message)
                prompts.append(
                    tokenizer.apply_chat_template(
                        [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": message},
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            texts = generate_continuations(
                model, tokenizer, prompts, max_new_tokens=MAX_NEW_TOKENS, batch_size=len(prompts)
            )
            for item, message, text in zip(batch, messages, texts):
                if text.endswith(tokenizer.eos_token or ""):
                    text = text[: -len(tokenizer.eos_token)]
                done[item["qid"]] = {
                    "qid": item["qid"],
                    "condition": condition,
                    "user_message": message,
                    "output": text,
                    "final_answer": read_prediction(text),
                    "gold": item["gold"],
                }
            ordered = [done[item["qid"]] for item in rows if item["qid"] in done]
            save_rows(path, ordered)
            print(f"{condition} saved {len(ordered)}/{len(rows)}", flush=True)
            batch = []
        if not pending:
            print(f"{condition} already complete", flush=True)

    _diagnostics(rows, revision, kappa)


def _diagnostics(rows, revision, kappa):
    by_qid = {row["qid"]: row for row in rows}
    summary = {"model": AUXILIARY, "revision": revision, "packages": package_versions(["transformers", "torch"])}
    lines = [
        "# M5 STOP",
        "",
        f"Auxiliary `{AUXILIARY}` revision `{revision}`.",
        f"Kappa {kappa:.0%}.",
        "",
    ]
    for condition in ("A", "B", "C"):
        outputs = load_rows(DATA / f"aux_{condition}.jsonl")
        if not outputs:
            lines.append(f"- {condition}: not written yet")
            continue
        agree = 0
        recalls = []
        rouges = []
        for item in outputs:
            source = by_qid[item["qid"]]
            if same_number(item["final_answer"], item["gold"]):
                agree += 1
            needed = canon_numbers(source["r_clean"]) - canon_numbers(source["question"])
            if needed:
                got = canon_numbers(item["output"])
                recalls.append(len(needed & got) / len(needed))
            rouges.append(rouge_l(item["output"], source["r_clean"]))
        summary[condition] = {
            "n": len(outputs),
            "answer_agreement": agree / len(outputs) if outputs else 0.0,
            "draft_use_recall": sum(recalls) / len(recalls) if recalls else 0.0,
            "rouge_l": sum(rouges) / len(rouges) if rouges else 0.0,
        }
        block = summary[condition]
        lines.append(
            f"- {condition}: n={block['n']} answer agreement {block['answer_agreement']:.3f} "
            f"draft-use recall {block['draft_use_recall']:.3f} ROUGE-L {block['rouge_l']:.3f}"
        )
    lines.append("")
    lines.append("Draft-use recall is the share of numbers that appear in r_clean but not in the question.")
    lines.append("ROUGE-L is the F1 of the longest common word subsequence against r_clean.")
    if "A" in summary and "B" in summary:
        if summary["B"]["draft_use_recall"] > summary["A"]["draft_use_recall"]:
            lines.append("B keeps more intermediate numbers than A.")
        else:
            lines.append("B does not keep more intermediate numbers than A.")
    write_json(OUTPUTS / "aux_diagnostics.json", summary)
    (RESULTS / "m5.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/m5.md", flush=True)


if __name__ == "__main__":
    main()
