"""Tests for pooling, HSIC, and target selection. Written before blade_r/scoring.py."""

import torch

from blade_r.scoring import TokenSpan, hsic_score, pick_targets, pool_answer_state


def test_pool_answer_state_uses_only_overlapping_tokens():
    H = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    offsets = [
        TokenSpan(0, 2, "ab"),
        TokenSpan(2, 5, "cde"),
        TokenSpan(5, 9, "fghi"),
    ]
    # Span [2, 6) overlaps token 1 fully and token 2 at the first character.
    pooled = pool_answer_state(H, offsets, 2, 6)
    expected = H[[1, 2]].mean(dim=0)
    assert torch.allclose(pooled, expected)


def test_hsic_identical_state_beats_a_shuffled_copy():
    base = torch.linspace(-1.0, 1.0, 16)
    shuffled = base.roll(5)
    H = torch.stack([base, shuffled])
    scores = hsic_score(H, base)
    assert scores[0] > scores[1]


def test_pick_targets_rounds_kappa_and_skips_locked():
    # 10 candidate tokens (indices 1..10). Index 0 is locked. Index 11 is whitespace.
    offsets = [TokenSpan(0, 1, "Z")]
    for i in range(1, 11):
        offsets.append(TokenSpan(i, i + 1, "a"))
    offsets.append(TokenSpan(11, 12, " "))
    scores = torch.zeros(12)
    scores[1] = 1
    scores[4] = 5
    scores[7] = 4
    scores[9] = 3
    scores[10] = 2
    chosen = pick_targets(scores, offsets, locked=[(0, 1)], kappa=0.3)
    assert len(chosen) == round(0.3 * 10)
    assert chosen == [4, 7, 9]
    assert 0 not in chosen
    assert 11 not in chosen
