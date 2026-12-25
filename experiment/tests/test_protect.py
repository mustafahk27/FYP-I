"""Tests for protect_trace. Written before blade_r/protect.py."""

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from blade_r.answer import locked_spans
from blade_r.bandit import EditBandit
from blade_r.edits import RLO, load_confusables
from blade_r.io import load_jsonl, save_jsonl
from blade_r.protect import context_window, protect_trace
from blade_r.render import looks_same, render_key
from blade_r.scoring import TokenSpan

CONFUSABLES = Path(__file__).resolve().parents[1] / "blade_r" / "data" / "confusables.txt"


class WordTokenizer:
    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False, return_tensors=None):
        matches = list(re.finditer(r"\S+", text))
        ids = [(ord(m.group(0)[0]) % 127) or 1 for m in matches] or [1]
        offsets = [(m.start(), m.end()) for m in matches] or [(0, 0)]
        out = {"input_ids": torch.tensor([ids], dtype=torch.long)}
        if return_offsets_mapping:
            out["offset_mapping"] = torch.tensor([offsets], dtype=torch.long)
        return out


class FakeProxy:
    """Deterministic stand-in: every 10th token matches the final token's state."""

    def __init__(self, dim=16):
        self.dim = dim
        weight = torch.zeros(128, dim)
        for i in range(128):
            weight[i, i % dim] = 1.0 + (i % 5) * 0.05
        self._emb = SimpleNamespace(weight=weight)

    def get_input_embeddings(self):
        return self._emb

    def __call__(self, input_ids, attention_mask=None, output_hidden_states=True, use_cache=False):
        count = input_ids.shape[1]
        base = torch.linspace(-1.0, 1.0, self.dim)
        rows = []
        for i in range(count):
            if i % 10 == 0:
                rows.append(base)
            else:
                rows.append(base.roll((i % (self.dim - 1)) + 1))
        hidden = torch.stack(rows).unsqueeze(0)
        return SimpleNamespace(hidden_states=(hidden,), last_hidden_state=hidden)


def _trace(n_words=1000):
    words = " ".join(f"w{i:04d}" for i in range(n_words))
    return words + r" \boxed{42}"


MATH_TRACE = (
    "<think>\nOkay, the shop sold 48 clips (in April) and half as many in May.\n"
    "So May is 48/2 = 24 clips, and [April + May] is 48 + 24 = 72.\n</think>\n\n"
    "**Total sold:** 72 clips\n\\[\n48 \\text{ clips} + 24 \\text{ clips} = 72 \\text{ clips}\n\\]\n"
) * 6 + "\\boxed{72}"


class AlwaysBidi:
    """A stand-in bandit that takes the BiDi action whenever it is offered."""

    def choose(self, char, actions):
        return ("bidi",) if ("bidi",) in actions else actions[0]

    def update(self, char, action, reward):
        pass


def _run(seed, response=None, kappa=0.10, bandit=None):
    load_confusables(CONFUSABLES)
    response = _trace() if response is None else response
    bandit = EditBandit(np.random.default_rng(seed)) if bandit is None else bandit
    return protect_trace(
        response,
        FakeProxy(),
        WordTokenizer(),
        bandit,
        kappa=kappa,
        rng=np.random.default_rng(seed),
    )


def _depth(text):
    depth = deepest = 0
    for char in text:
        if char == RLO:
            depth += 1
            deepest = max(deepest, depth)
        elif char == "\u202c":
            depth -= 1
    return deepest


def test_context_window_is_the_token_and_its_neighbors():
    offsets = [
        TokenSpan(0, 2, "ab"),
        TokenSpan(3, 5, "cd"),
        TokenSpan(6, 8, "ef"),
        TokenSpan(9, 11, "gh"),
    ]
    assert context_window(offsets, 0, n=3) == (0, 5)
    assert context_window(offsets, 2, n=3) == (3, 11)


def test_same_seed_returns_the_same_protected_text():
    response = _trace()
    first, _log_a = _run(0, response)
    second, _log_b = _run(0, response)
    assert first == second


def test_realized_edit_ratio_stays_within_one_point_of_kappa():
    _text, log = _run(0)
    ratio = log["n_edited"] / log["n_tokens"]
    assert abs(ratio - 0.10) <= 0.01


def test_think_tags_stay_and_the_trace_still_looks_the_same():
    for seed in range(5):
        protected, log = _run(seed, MATH_TRACE, kappa=0.30)
        assert log["n_edited"] > 0
        assert protected.count("<think>") == MATH_TRACE.count("<think>")
        assert protected.count("</think>") == MATH_TRACE.count("</think>")
        assert looks_same(MATH_TRACE, protected)
        for start, end in locked_spans(MATH_TRACE):
            for edit in log["edits"]:
                assert not (start <= edit["char_index"] < end)


def test_edits_are_applied_in_sequence_so_bidi_wraps_nest():
    # Algorithm 1 edits the running trace, so a later context can hold an earlier wrap.
    protected, log = _run(0, MATH_TRACE, kappa=0.60, bandit=AlwaysBidi())
    families = [edit["family"] for edit in log["edits"]]
    assert families.count("bidi") > len(families) / 2
    assert _depth(protected) >= 2
    assert looks_same(MATH_TRACE, protected)


def test_a_bidi_edit_covers_the_whole_context_not_one_token():
    response = "alpha beta gamma delta epsilon zeta eta theta iota kappa \\boxed{7}"
    protected, log = _run(0, response, kappa=0.10, bandit=AlwaysBidi())
    assert log["n_edited"] == 1
    start, end = log["edits"][0]["window"]
    assert len(response[start:end].split()) >= 2, "the context is more than one token"
    assert response[start:end][::-1] in protected


def test_log_reports_how_much_of_the_trace_is_stored_reversed():
    from blade_r.protect import bidi_coverage

    assert bidi_coverage("abcd") == 0.0
    assert bidi_coverage("ab\u2067\u202edc\u202c\u2069") == 0.5
    _protected, log = _run(0, MATH_TRACE, kappa=0.60, bandit=AlwaysBidi())
    assert 0.0 < log["bidi_coverage"] <= 1.0


def test_edit_log_names_the_family_the_character_and_the_context():
    _protected, log = _run(3, MATH_TRACE, kappa=0.30)
    for edit in log["edits"]:
        assert edit["family"] in {"invisible", "homoglyph", "bidi"}
        start, end = edit["window"]
        assert start <= edit["char_index"] < end
        assert MATH_TRACE[edit["char_index"]] == edit["char"]
        assert isinstance(edit["reward"], float) and isinstance(edit["m_t"], float)


def test_protected_traces_display_as_the_original():
    from _oracle import displayed, plain

    for seed, bandit in ((0, None), (1, None), (2, AlwaysBidi())):
        protected, _log = _run(seed, MATH_TRACE, kappa=0.40, bandit=bandit)
        shown, flipped = displayed(protected)
        assert flipped == []
        # look-alikes are still in `shown`; compare through the confusable skeleton
        assert render_key(shown) == render_key(MATH_TRACE)
        assert len(shown) == len(plain(MATH_TRACE))


def test_render_repair_recovers_the_original_trace_exactly():
    # The "Render" baseline: apply the display rules and map look-alikes back.
    from blade_r.render import render_repair

    for seed, bandit in ((0, None), (1, None), (2, AlwaysBidi())):
        protected, _log = _run(seed, MATH_TRACE, kappa=0.40, bandit=bandit)
        assert protected != MATH_TRACE
        assert render_repair(protected) == MATH_TRACE


class SpyBandit(EditBandit):
    """Records what the bandit is offered and what it is credited with."""

    def __init__(self, rng):
        super().__init__(rng)
        self.offered = []
        self.credited = []

    def choose(self, char, actions):
        self.offered.append(list(actions))
        return super().choose(char, actions)

    def update(self, char, action, reward):
        self.credited.append(action)
        super().update(char, action, reward)


def test_bandit_chooses_between_families_and_is_credited_per_family():
    bandit = SpyBandit(np.random.default_rng(4))
    _protected, log = _run(4, MATH_TRACE, kappa=0.40, bandit=bandit)
    assert bandit.offered and bandit.credited
    families = {("invisible",), ("homoglyph",), ("bidi",)}
    for arms in bandit.offered:
        assert 1 <= len(arms) <= 3 and set(arms) <= families
    assert set(bandit.credited) <= families
    assert [arm[0] for arm in bandit.credited] == [edit["family"] for edit in log["edits"]]


def test_jsonl_round_trip_keeps_every_code_point(tmp_path):
    text = "pro\u200bof \u2067\u202eolleH\u202c\u2069 \u0421 \U0001d7e35"
    path = tmp_path / "roundtrip.jsonl"
    save_jsonl(path, [{"r_def": text}])
    loaded = load_jsonl(path)[0]["r_def"]
    assert loaded == text
    assert [ord(ch) for ch in loaded] == [ord(ch) for ch in text]


def test_default_context_is_three_tokens():
    # The window n is not in the paper. docs/02 records it as an open assumption,
    # to be widened only if the reproduction check shows too little damage.
    from blade_r.protect import WINDOW

    assert WINDOW == 3
    offsets = [TokenSpan(3 * i, 3 * i + 2, "ab") for i in range(20)]
    assert context_window(offsets, 10) == (27, 35)  # tokens 9 to 11
    _text, log = _run(0)
    assert log["window"] == 3
