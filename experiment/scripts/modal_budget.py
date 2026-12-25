"""Keep every Modal account inside its free monthly credit.

Each account (profile in ~/.modal.toml) gets $30 of credit a month. The accounts have
cards on file, so anything past the credit is charged. This script reads what each
account has used (`modal billing summary --json`), says how much credit is left, and
switches to the account with the most left before a job starts.

    python scripts/modal_budget.py status            # credit left on every account
    python scripts/modal_budget.py pick --need 20    # activate the best account for a $20 job

`modal_run.py` calls `check_before` before it starts work and `watch` while it runs:
it refuses a job that would leave less than MARGIN, and stops the run when the active
account drops below MARGIN. Estimates are deliberately high (about 1.5x what was
measured), since Modal's billing figures may lag the work by some minutes.

Hard stop, set by hand once per account: Modal dashboard, Settings, Usage and Billing,
spend limit $0. Modal then stops workloads itself before charging the card.
"""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

MONTHLY_CREDIT = 30.0
# Credit kept untouched on every account: a job may not start if it would leave less,
# and a running job is stopped when the account drops below it.
MARGIN = 5.0

# Dollars per job on an A100 40 GB ($2.19 an hour), about 1.5x the measured cost where
# one was measured (docs/modal.md), and a cautious guess where none was.
ESTIMATES = {
    "check": 0.5,
    "train": 1.0,  # measured about $0.46 (13 min)
    "score_dev": 3.0,  # measured about $1.8 for Clean (500 questions)
    "score_test": 6.0,  # about $3.5 expected (1,319 questions, a trained student)
    "score_test_untuned": 20.0,  # about $14 expected: it never stops, every answer runs to 7,000 tokens
    "aux": 20.0,  # not measured: 3 x 512 greedy solutions from the 7B helper
    "protect": 6.0,
    "score_part": 13.0,  # one sample seed of a window-3 Raw test: measured 7.5 min per batch of 32, about $12.3
    "score_part_untuned": 6.0,  # one sample seed of the untuned test: measured 3 min per batch, about $5
    "analyze": 0.1,
}

CONFIG = Path(os.environ.get("MODAL_CONFIG_PATH", Path.home() / ".modal.toml"))


def estimate(job):
    return ESTIMATES[job]


def _money(value):
    return float(value or 0)


def credit_left(summary):
    """Free credit left this month, from `modal billing summary --json`. Negative means
    the card has been charged. Free storage and free egress do not use the credit."""
    adjustments = summary.get("adjustments", {})
    used = _money(summary.get("metered_cost"))
    for free in ("free_storage", "network_egress_allowance", "reservation_adjustment"):
        used += _money(adjustments.get(free))  # these are negative
    return MONTHLY_CREDIT - used


def choose(left, need):
    """The account with the most credit left, if it keeps MARGIN after a job of `need`."""
    if not left:
        return None
    best = max(left, key=lambda name: left[name])
    return best if left[best] - need >= MARGIN else None


def profiles():
    return list(tomllib.loads(CONFIG.read_text(encoding="utf-8")))


def active_profile():
    if os.environ.get("MODAL_PROFILE"):
        return os.environ["MODAL_PROFILE"]
    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    for name, section in config.items():
        if section.get("active"):
            return name
    return next(iter(config))


def summary(profile):
    env = {**os.environ, "MODAL_PROFILE": profile}
    done = subprocess.run(
        ["modal", "billing", "summary", "--json"], capture_output=True, text=True, env=env, timeout=120
    )
    if done.returncode != 0:
        raise RuntimeError(f"billing summary failed for {profile}: {done.stderr.strip()[-300:]}")
    return json.loads(done.stdout)


def left_now(profile):
    return credit_left(summary(profile))


def all_left():
    return {name: left_now(name) for name in profiles()}


def activate(profile):
    subprocess.run(["modal", "profile", "activate", profile], check=True, capture_output=True)


def check_before(need, profile=None):
    """Refuse to start a job of `need` dollars unless the account keeps MARGIN after it."""
    profile = profile or active_profile()
    left = left_now(profile)
    print(f"budget: {profile} has ${left:.2f} of free credit left; this job may use up to ${need:.2f}", flush=True)
    if left - need < MARGIN:
        raise SystemExit(
            f"budget: not starting. {profile} would drop below the ${MARGIN:.0f} margin. "
            f"Run `python scripts/modal_budget.py pick --need {need:.0f}` to switch accounts, "
            "or split the job (--sets, --seeds)."
        )
    return profile


def _print_table(left):
    print(f"{'profile':<18} {'credit left':>12}")
    for name, value in sorted(left.items(), key=lambda item: -item[1]):
        flag = "  CHARGED" if value < 0 else ("  below margin" if value < MARGIN else "")
        print(f"{name:<18} {value:>11.2f}${flag}")
    print(f"{'total':<18} {sum(max(v, 0) for v in left.values()):>11.2f}$ (margin ${MARGIN:.0f} kept on each)")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    pick = sub.add_parser("pick")
    pick.add_argument("--need", type=float, required=True, help="dollars the next job may use")
    args = parser.parse_args()
    left = all_left()
    _print_table(left)
    print(f"active: {active_profile()}")
    if args.command == "pick":
        best = choose(left, args.need)
        if best is None:
            raise SystemExit(f"no account keeps the ${MARGIN:.0f} margin after a ${args.need:.2f} job")
        activate(best)
        print(f"activated {best} (${left[best]:.2f} left)")


if __name__ == "__main__":
    sys.exit(main())
