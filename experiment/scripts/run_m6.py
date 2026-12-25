"""M6: train the students at seeds 0, 1, 2, score every one on the GSM8K test set, analyse.

[mentor] A, B, C and Raw at the chosen kappa, plus the untuned model. [team] --extras adds
Clean, Strip and Render; no verdict uses them.
"""

import argparse
import subprocess
import sys

from common import OUTPUTS, ROOT, kappa_tag, m6_sets, read_json

PYTHON = sys.executable


def run(script, extra):
    command = [PYTHON, str(ROOT / "scripts" / script), *extra]
    print(" ".join(command), flush=True)
    completed = subprocess.run(command, check=False, cwd=ROOT)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extras", action="store_true", help="also train Clean, Strip and Render")
    args = parser.parse_args()
    chosen = read_json(OUTPUTS / "chosen_kappa.json")
    if not chosen.get("kappa"):
        raise SystemExit("no kappa was chosen; run run_gate.py first")
    for name in m6_sets(kappa_tag(chosen["kappa"]), extras=args.extras):
        for seed in (0, 1, 2):
            run("s5_train_student.py", ["--set", name, "--seed", str(seed)])
            run("s6_evaluate.py", ["--set", name, "--seed", str(seed), "--split", "test"])
    run("s6_evaluate.py", ["--set", "untuned", "--seed", "0", "--split", "test"])
    run("s7_analyze.py", [])


if __name__ == "__main__":
    main()
