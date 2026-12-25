"""Steps 7-8 results: the mentor's three comparisons first, then the "can BLADE-R be undone?" table.

[mentor] B - A is the primary comparison; B - raw and C - A are read beside it. The
hypothesis is supported when B - A is positive in every seed (`common.consistent_gain`).
[team] Bootstrap intervals, the extra students and the undo table are reported, never
used in that verdict. Nothing here is a pass/fail gate.
"""

import numpy as np

from common import OUTPUTS, RESULTS, consistent_gain, load_rows, read_json, write_json

SETS = ("untuned", "clean", "raw", "strip", "render", "A", "B", "C")

# [mentor] The verdict (B - A) needs A and B. His plan also asks for C, Raw and the untuned
# model; one Raw or untuned test costs more than an account's free credit (docs/modal.md),
# so a report without them names them as not run. [team] Clean, Strip and Render are
# optional. Rows that need a missing student are left out, never filled in.
REQUIRED = ("A", "B")
MENTOR_SETS = ("untuned", "raw", "C")


def not_run(present):
    """The students in the mentor's plan that have no test scores."""
    return [label for label in MENTOR_SETS if label not in present]

# [mentor] The three readings in the mentor's plan, in its order.
MENTOR = (("B", "A", "primary"), ("B", "raw", "benefit of cleanup"), ("C", "A", "sensitivity"))

# [team] Secondary: "can BLADE-R be undone?" Each repair against Raw (did it help?) and
# Clean (did it recover everything?).
UNDO = (("render", "raw"), ("strip", "raw"), ("B", "clean"), ("render", "clean"), ("raw", "clean"))


def unicode_line(audit, tag):
    """[mentor] "Preserve the raw Unicode". The audit file is written where BLADE-R ran
    (s3_protect.py); without it, say so rather than report a failure."""
    label = "- [mentor] Raw Unicode preserved through saving, loading and tokenizing"
    for item in audit:
        if str(item.get("tag")) == tag:
            return f"{label}: {item['before'] == item['after_load'] == item['after_tokenizer']}"
    return (
        f"{label}: not checked here (no outputs/unicode_audit.json on this machine). "
        "results/m3.md records it as passed at every kappa, and a re-check with the student's "
        "tokenizer on 2026-12-05 changed 0 of 512 rows at 10%"
    )


def comparisons(table, present):
    """The rows of `table` whose two students both have scores."""
    return [item for item in table if item[0] in present and item[1] in present]


def seeds_present(set_name, split="test"):
    """The training seeds a student has test scores for. The untuned model is scored once
    and stands for every seed. A student scored at some seeds only is reported at those
    seeds."""
    folder = OUTPUTS / "scores" / split
    if set_name == "untuned":
        return [0, 1, 2] if (folder / "untuned_seed0.jsonl").exists() else []
    return [seed for seed in (0, 1, 2) if (folder / f"{set_name}_seed{seed}.jsonl").exists()]


def shared_seeds(left, right):
    return sorted(set(left) & set(right))


def load_correct(set_name, seed, split="test"):
    path = OUTPUTS / "scores" / split / f"{set_name}_seed{seed}.jsonl"
    rows = load_rows(path)
    rows.sort(key=lambda row: row["qid"])
    return np.array([float(row["correct"]) for row in rows])


def mean_acc(set_name):
    """{seed: accuracy}, {seed: per-question correctness} at the seeds the student has."""
    if set_name == "untuned":
        vector = load_correct("untuned", 0)
        return {seed: float(vector.mean()) for seed in (0, 1, 2)}, {seed: vector for seed in (0, 1, 2)}
    vectors = {seed: load_correct(set_name, seed) for seed in seeds_present(set_name)}
    return {seed: float(vector.mean()) for seed, vector in vectors.items()}, vectors


def bootstrap(left_vectors, right_vectors, draws=10000, seed=0):
    rng = np.random.default_rng(seed)
    count = len(left_vectors[0])
    stats = np.empty(draws)
    for draw in range(draws):
        index = rng.integers(0, count, size=count)
        diffs = [left[index].mean() - right[index].mean() for left, right in zip(left_vectors, right_vectors)]
        stats[draw] = float(np.mean(diffs))
    low, high = np.percentile(stats, [2.5, 97.5])
    return float(stats.mean()), float(low), float(high)


def points(value):
    return 100.0 * value


def main():
    chosen = read_json(OUTPUTS / "chosen_kappa.json")
    kappa = chosen["kappa"]
    names = {
        "untuned": "untuned",
        "clean": "clean",
        "raw": f"raw_k{int(round(kappa * 100))}",
        "strip": f"strip_k{int(round(kappa * 100))}",
        "render": f"render_k{int(round(kappa * 100))}",
        "A": "A",
        "B": "B",
        "C": "C",
    }
    present = {label for label, set_name in names.items() if seeds_present(set_name)}
    missing = [names[label] for label in REQUIRED if seeds_present(names[label]) != [0, 1, 2]]
    if missing:
        raise SystemExit(f"missing test scores for {', '.join(missing)}: the verdict (B - A) needs them")
    skipped = not_run(present)
    store = {}
    for label, set_name in names.items():
        if label not in present:
            continue
        means, vectors = mean_acc(set_name)
        store[label] = {"means": means, "vectors": vectors, "set": set_name}

    def paired(left, right):
        seeds = shared_seeds(store[left]["means"], store[right]["means"])
        per_seed = [store[left]["means"][seed] - store[right]["means"][seed] for seed in seeds]
        _boot, low, high = bootstrap(
            [store[left]["vectors"][seed] for seed in seeds], [store[right]["vectors"][seed] for seed in seeds]
        )
        return {"seeds": seeds, "per_seed": per_seed, "mean": float(np.mean(per_seed)), "low": low, "high": high}

    def row(left, right, note):
        diff = paired(left, right)
        per_seed = ", ".join(f"{points(d):+.2f}" for d in diff["per_seed"])
        if diff["seeds"] != [0, 1, 2]:
            note = f"{note} (seed {', '.join(str(seed) for seed in diff['seeds'])} only)"
        line = (
            f"| {left} - {right} | {note} | {per_seed} | {points(diff['mean']):+.2f} | "
            f"[{points(diff['low']):+.2f}, {points(diff['high']):+.2f}] |"
        )
        return diff, line

    table_head = ["| Comparison | Reads as | Per seed (points) | Mean | 95% CI |", "| --- | --- | --- | --- | --- |"]
    mentor, mentor_lines = {}, list(table_head)
    for left, right, note in comparisons(MENTOR, present):
        mentor[f"{left}-{right}"], line = row(left, right, note)
        mentor_lines.append(line)
    undo, undo_lines = {}, list(table_head)
    for left, right in comparisons(UNDO, present):
        undo[f"{left}-{right}"], line = row(left, right, "")
        undo_lines.append(line)

    b_minus_a = mentor["B-A"]["per_seed"]
    supported = consistent_gain(b_minus_a)

    # Checks reported beside the result. None of them changes the verdict.
    aux = read_json(OUTPUTS / "aux_diagnostics.json") if (OUTPUTS / "aux_diagnostics.json").exists() else {}
    audit = read_json(OUTPUTS / "unicode_audit.json") if (OUTPUTS / "unicode_audit.json").exists() else []
    tag = str(int(round(kappa * 100)))
    unicode_check = unicode_line(audit, tag)
    unicode_ok = unicode_check.endswith(": True") if audit else None
    recall_a = aux.get("A", {}).get("draft_use_recall")
    recall_b = aux.get("B", {}).get("draft_use_recall")
    check_lines = [
        unicode_check,
        f"- [team] Draft-use recall (share of r_clean's own numbers that reappear): A {recall_a}, B {recall_b}",
    ]

    header = "| Student | Seed 0 | Seed 1 | Seed 2 | Mean |"
    sep = "| --- | --- | --- | --- | --- |"
    body = [header, sep]
    for label in [label for label in SETS if label in present]:
        means = store[label]["means"]
        cells = " | ".join(f"{points(means[seed]):.2f}" if seed in means else "not run" for seed in (0, 1, 2))
        body.append(f"| {label} | {cells} | {points(float(np.mean(list(means.values())))):.2f} |")
    verdict = (
        "supported: B - A is positive in every seed"
        if supported
        else "not supported: B - A is not positive in every seed"
    )
    text = "\n".join(
        [
            "# Results",
            "",
            f"BLADE-R kappa {kappa:.0%}. Test decoding follows the paper: temperature 0.6, top-p 0.95, accuracy averaged over 3 samples (ACC@3).",
            *(["The untuned checkpoint is scored once and copied into all three seed columns."] if "untuned" in present else []),
            "Differences are percentage points on the 1,319-question GSM8K test set. The interval resamples those questions 10,000 times.",
            "",
            *body,
            "",
            "## The mentor's comparisons",
            "",
            *mentor_lines,
            "",
            f"Hypothesis (protected trace adds supervision beyond the auxiliary alone): {verdict}.",
            "",
            *(
                [f"Not run: {', '.join(skipped)} (each test costs more than one Modal account's free credit; see docs/modal.md). Comparisons that need them are left out.", ""]
                if skipped
                else []
            ),
            "## Can BLADE-R be undone? (secondary)",
            "",
            "A repair helps if it beats Raw; it undoes BLADE-R if it is close to Clean."
            + (" B - raw is in the table above." if "raw" in present else ""),
            "",
            *(undo_lines if len(undo_lines) > 2 else ["Not reported: the optional Clean, Strip and Render students were not trained."]),
            "",
            "## Checks (reported, not part of the verdict)",
            "",
            *check_lines,
            "",
        ]
    )
    (RESULTS / "RESULTS.md").write_text(text, encoding="utf-8")
    (RESULTS / "m6.md").write_text("# M6 STOP\n\n" + text, encoding="utf-8")
    write_json(
        OUTPUTS / "analysis.json",
        {
            "kappa": kappa,
            "hypothesis_supported": supported,
            "mentor": mentor,
            "not_run": skipped,
            "undo": undo,
            "unicode_preserved": unicode_ok,
            "draft_use_recall": {"A": recall_a, "B": recall_b},
        },
    )
    print(text, flush=True)


if __name__ == "__main__":
    main()
