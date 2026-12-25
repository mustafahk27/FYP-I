"""Check the helper's A, B and C files before any student is trained on them.

Run on this machine after `modal_run.py --step aux` has copied data/aux_*.jsonl here:

    .venv/bin/python scripts/check_aux.py

[team] Nothing is removed or changed: Huzaifa's design trains on what the helper wrote.
This lists what would make a student learn something odd, so it is seen before the
GPU time is spent: wrong final answers, no `Final answer:` line (usually an answer cut
off at the 7,000-token limit, or a loop), empty outputs, very long outputs, hidden
characters copied from BLADE-R's draft, and copied <think> tags.
"""

import sys
import unicodedata

from common import DATA, RESULTS, load_rows, same_number

# About 7,000 tokens of English and numbers is 25,000-30,000 characters; 20,000 flags
# anything near the limit.
VERY_LONG = 20000


def _hidden(text):
    """Format characters (invisible, BiDi) and characters outside plain text that look like
    ASCII letters or digits (BLADE-R's look-alikes)."""
    for char in text:
        if unicodedata.category(char) == "Cf":
            return True
        if ord(char) > 127 and unicodedata.category(char) in ("Nd", "Lu", "Ll") and unicodedata.normalize("NFKC", char).isascii():
            return True
    return False


def inspect(rows):
    report = {
        "rows": len(rows),
        "wrong_answer": [],
        "no_final_answer_line": [],
        "empty": [],
        "very_long": [],
        "hidden_characters": [],
        "think_tags": [],
        "longest_characters": max((len(row["output"]) for row in rows), default=0),
    }
    for row in rows:
        text = row["output"]
        if not same_number(row.get("final_answer", ""), row["gold"]):
            report["wrong_answer"].append(row["qid"])
        if "Final answer:" not in text:
            report["no_final_answer_line"].append(row["qid"])
        if not text.strip():
            report["empty"].append(row["qid"])
        if len(text) > VERY_LONG:
            report["very_long"].append(row["qid"])
        if _hidden(text):
            report["hidden_characters"].append(row["qid"])
        if "<think>" in text or "</think>" in text:
            report["think_tags"].append(row["qid"])
    return report


def main():
    lines = ["# Helper output check", ""]
    for condition in ("A", "B", "C"):
        path = DATA / f"aux_{condition}.jsonl"
        rows = load_rows(path)
        if not rows:
            lines.append(f"- {condition}: no file at {path}")
            continue
        report = inspect(rows)
        lines.append(
            f"- {condition}: {report['rows']} rows; wrong answer {len(report['wrong_answer'])}; "
            f"no 'Final answer:' line {len(report['no_final_answer_line'])}; empty {len(report['empty'])}; "
            f"over {VERY_LONG:,} characters {len(report['very_long'])} (longest {report['longest_characters']:,}); "
            f"hidden characters {len(report['hidden_characters'])}; <think> tags {len(report['think_tags'])}"
        )
        for key in ("wrong_answer", "no_final_answer_line", "empty", "very_long", "hidden_characters", "think_tags"):
            if report[key]:
                lines.append(f"  - {key}: qids {report[key][:20]}{' ...' if len(report[key]) > 20 else ''}")
    text = "\n".join(lines) + "\n"
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "aux_check.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
