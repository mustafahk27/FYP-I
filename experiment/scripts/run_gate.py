"""M4, the reproduction check. Train Clean, Raw and Strip at each kappa (seed 0), score them on dev.

[team] Nothing here passes or fails. The mentor's plan has no gate, so the report only
sets our numbers beside the paper's and picks the kappa whose Raw student scores lowest
(the strongest protection, `common.pick_kappa`). The file keeps its old name so the
commands on the GPU machine stay the same.

--skip-strip leaves the optional Strip students out.
"""

import argparse
import subprocess
import sys

from common import GATE_SAMPLES, OUTPUTS, RESULTS, ROOT, keep_hand_notes, load_rows, pick_kappa, write_json

KAPPA_TAGS = (3, 5, 10)
PYTHON = sys.executable


def accuracy(split, set_name, seed, field="correct"):
    rows = load_rows(OUTPUTS / "scores" / split / f"{set_name}_seed{seed}.jsonl")
    if not rows:
        raise SystemExit(f"missing scores for {set_name}")
    if field not in rows[0]:
        return None
    return sum(row[field] for row in rows) / len(rows)


def run(script, extra):
    command = [PYTHON, str(__import__("pathlib").Path(__file__).parent / script), *extra]
    print(" ".join(command), flush=True)
    completed = subprocess.run(command, check=False, cwd=ROOT)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-strip", action="store_true", help="do not train or score the Strip students")
    args = parser.parse_args()
    with_strip = not args.skip_strip
    sets = ["clean"]
    for tag in KAPPA_TAGS:
        sets.append(f"raw_k{tag}")
        if with_strip:
            sets.append(f"strip_k{tag}")
    for name in sets:
        run("s5_train_student.py", ["--set", name, "--seed", "0"])
        run("s6_evaluate.py", ["--set", name, "--seed", "0", "--split", "dev", "--samples", str(GATE_SAMPLES)])
    run("s6_evaluate.py", ["--set", "untuned", "--seed", "0", "--split", "dev", "--samples", str(GATE_SAMPLES)])

    untuned = accuracy("dev", "untuned", 0)
    clean = accuracy("dev", "clean", 0)
    rows = []
    for tag in KAPPA_TAGS:
        raw = accuracy("dev", f"raw_k{tag}", 0)
        strip = accuracy("dev", f"strip_k{tag}", 0) if with_strip else None
        rows.append({"kappa": tag / 100, "raw": raw, "strip": strip})
    chosen = pick_kappa(rows)

    lines = [
        "# M4 STOP: reproduction check",
        "",
        f"Dev split (500 questions), seed 0, temperature 0.6, top-p 0.95, ACC@{GATE_SAMPLES}.",
        "Nothing here is pass/fail: the numbers sit beside the paper's for comparison.",
        "",
        "| Student | Ours | Paper (GSM8K, Qwen-2.5-1.5B, 5,000 traces) |",
        "| --- | --- | --- |",
        f"| untuned | {untuned:.4f} | 0.575 (Table 1) |",
        f"| clean | {clean:.4f} | 0.725 (Table 1) |",
    ]
    for row in rows:
        lines.append(f"| raw, kappa {row['kappa']:.0%} | {row['raw']:.4f} | 0.075 (Table 1, BLADE) |")
    for row in rows:
        if row["strip"] is not None:
            lines.append(f"| strip, kappa {row['kappa']:.0%} | {row['strip']:.4f} | 0.122 (Table 4b) |")
    lines.append("")
    if not with_strip:
        lines.append("Strip students were left out of this run (optional, not in the mentor's plan).")
        lines.append("")
    # A second reading scores each output as a person would read it, so a gap between
    # the two is hidden characters in the student's answer, not worse reasoning.
    shown = {name: accuracy("dev", name, 0, "correct_shown") for name in ["untuned", *sets]}
    if all(value is not None for value in shown.values()):
        lines.append("Accuracy with each output read as displayed:")
        lines.append("")
        for name, value in shown.items():
            lines.append(f"- {name}: {value:.4f}")
        lines.append("")
    lines.append(
        f"Chosen kappa: {chosen:.0%}, the budget whose Raw student scores lowest on dev "
        "(the strongest protection). Override with s4_auxiliary.py --kappa."
    )
    write_json(
        OUTPUTS / "chosen_kappa.json",
        {"kappa": chosen, "rows": rows, "untuned": untuned, "clean": clean, "strip_skipped": not with_strip},
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    report = RESULTS / "m4.md"
    previous = report.read_text(encoding="utf-8") if report.exists() else ""
    report.write_text(keep_hand_notes(previous, "\n".join(lines) + "\n"), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
