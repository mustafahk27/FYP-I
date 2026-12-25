"""Tests for the streaming edit bandit. Written before blade_r/bandit.py."""

from collections import Counter

import numpy as np

from blade_r.bandit import EditBandit

ACTIONS = [
    ("invisible", "\u200b", True),
    ("invisible", "\u200c", False),
    ("bidi",),
]


def test_same_seed_makes_the_same_choices():
    first = EditBandit(np.random.default_rng(1))
    second = EditBandit(np.random.default_rng(1))
    a = [first.choose("a", ACTIONS) for _ in range(20)]
    b = [second.choose("a", ACTIONS) for _ in range(20)]
    assert a == b


def test_high_reward_action_is_chosen_most_often():
    bandit = EditBandit(np.random.default_rng(2), beta=1.0, tau=0.2)
    good = ACTIONS[0]
    for _ in range(40):
        for action in ACTIONS:
            bandit.update("x", action, 1.0 if action == good else 0.0)
    counts = Counter(bandit.choose("x", ACTIONS) for _ in range(300))
    assert counts[good] == max(counts.values())
    assert counts[good] > 200


# The paper's A(c) "contains the three transformation families" (Appendix B.1).
# BLADE-R makes each family one bandit arm, so the reward decides between
# families, and draws the exact variant inside a family at random.
from blade_r.bandit import family_arms  # noqa: E402

MANY = [("invisible", code, before) for code in "​‌‍⁠" for before in (True, False)]
MANY += [("homoglyph", "С"), ("homoglyph", "Ϲ"), ("bidi",)]


def test_family_arms_are_one_per_family_in_a_fixed_order():
    assert family_arms(MANY) == [("invisible",), ("homoglyph",), ("bidi",)]
    assert family_arms([("bidi",), ("invisible", "​", True)]) == [("invisible",), ("bidi",)]


def test_variant_count_does_not_tilt_the_family_odds():
    bandit = EditBandit(np.random.default_rng(3))
    arms = family_arms(MANY)
    counts = Counter(bandit.choose("C", arms) for _ in range(3000))
    for arm in arms:
        assert 850 < counts[arm] < 1150, counts


def test_reward_steers_the_family_choice():
    bandit = EditBandit(np.random.default_rng(5), beta=1.0, tau=0.2)
    arms = family_arms(MANY)
    for _ in range(40):
        for arm in arms:
            bandit.update("C", arm, 0.9 if arm == ("bidi",) else 0.1)
    counts = Counter(bandit.choose("C", arms) for _ in range(300))
    assert counts[("bidi",)] > 250


def test_family_arm_statistics_survive_a_json_round_trip():
    import json

    bandit = EditBandit(np.random.default_rng(0))
    bandit.update("C", ("bidi",), 0.5)
    payload = json.loads(json.dumps(bandit.state_dict()))
    assert payload["rows"][0]["name"] == "family:bidi"
    restored = EditBandit(np.random.default_rng(0))
    restored.load_state(payload)
    assert restored.N[("C", ("bidi",))] == 1
    assert restored.Q[("C", ("bidi",))] == 0.5


def test_default_exploration_is_the_recorded_assumption():
    # beta and tau are not in the paper. docs/02 records these values and why
    # they were not tuned to the paper's Figure 16 trace.
    from blade_r.bandit import BETA, TAU

    assert (BETA, TAU) == (1.0, 0.2)
    bandit = EditBandit(np.random.default_rng(0))
    assert (bandit.beta, bandit.tau) == (BETA, TAU)
