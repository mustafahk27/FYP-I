"""Tests for scripts/modal_budget.py: how much free credit an account has left, and
which account a job may run on. No Modal calls; the billing JSON is Modal's own format
(`modal billing summary --json`)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from modal_budget import MARGIN, MONTHLY_CREDIT, choose, credit_left, estimate  # noqa: E402

# Last month on a real account: $40.07 used, $30 credit, $3.79 charged to the card.
OVER = {
    "metered_cost": "40.06736159",
    "billed_cost": "3.79000000",
    "adjustments": {
        "credits": "-30.00000000",
        "free_storage": "-6.26293668",
        "reservation_adjustment": "-0E-8",
        "network_egress_allowance": "-0.01442491",
        "plan_cost": "0E-8",
    },
}
# A fresh month: storage only, all of it free.
FRESH = {
    "metered_cost": "0.01038385",
    "billed_cost": "0E-8",
    "adjustments": {"free_storage": "-0.01038385", "credits": "-0E-8", "network_egress_allowance": "0E-8"},
}


def test_credit_left_is_thirty_dollars_less_what_the_free_allowances_do_not_cover():
    assert MONTHLY_CREDIT == 30.0
    assert credit_left(FRESH) == pytest.approx(30.0)
    # 40.07 - 6.26 free storage - 0.01 free egress = 33.79 against the credit: 3.79 over.
    assert credit_left(OVER) == pytest.approx(-3.79, abs=0.01)


def test_a_job_goes_to_the_account_with_the_most_credit_that_still_keeps_the_margin():
    left = {"a": 29.0, "b": 12.0, "c": 30.0}
    assert choose(left, need=20.0) == "c"
    assert choose(left, need=30.0 - MARGIN + 0.01) is None  # nobody keeps the margin
    assert choose({"a": 9.0, "b": 8.0}, need=3.0) == "a"
    assert choose({"a": 8.0}, need=3.0 + 0.01) is None


def test_estimates_cover_every_kind_of_job_and_are_never_zero():
    for job in ("train", "score_test", "score_test_untuned", "score_dev", "aux", "protect", "check", "analyze"):
        assert estimate(job) > 0
    # The untuned model never stops, so testing it costs most.
    assert estimate("score_test_untuned") > estimate("score_test") > estimate("train")
    with pytest.raises(KeyError):
        estimate("unknown job")
