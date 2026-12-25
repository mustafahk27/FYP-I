"""Rendering checked against an independent UAX #9 implementation."""

import random
from pathlib import Path

from _oracle import displayed

from blade_r.edits import PDF, RLO, atom_span, bidi_wrap, insert_invisible, load_confusables, swap_homoglyph
from blade_r.render import render_key

CONFUSABLES = Path(__file__).resolve().parents[1] / "blade_r" / "data" / "confusables.txt"

SAMPLES = (
    "Hello",
    r"6 \text{ glasses} \times 5 \text{ ounces/glass} = 30 \text{ ounces}",
    "So 48 + 24 = 72 clips (in total).",
    "line one\nline two [x] <y>",
    "a - b = 3.5, then 40% of $1,200",
)


def test_the_oracle_flags_a_flipped_bracket():
    shown, flipped = displayed(f"{RLO})a({PDF}")
    assert shown == "(a)"          # the order is right ...
    assert flipped == [")", "("]   # ... but a renderer flips both brackets


def test_bidi_wrap_displays_as_the_original():
    for sample in SAMPLES:
        wrapped, _ = bidi_wrap(sample, line_end=True)
        shown, flipped = displayed(wrapped)
        assert shown == sample
        assert flipped == []


def test_space_stored_last_on_a_line_is_moved_and_the_check_rejects_it():
    wrapped, _ = bidi_wrap(" is 72.")          # not told that it closes the line
    shown, _flipped = displayed("x" + wrapped + "\nnext")
    assert shown == "xis 72. \nnext"           # the space moved to the line end
    assert render_key("x" + wrapped + "\nnext") is None
    safe, _ = bidi_wrap(" is 72.", line_end=True)
    shown, _flipped = displayed("x" + safe + "\nnext")
    assert shown == "x is 72.\nnext"
    assert render_key("x" + safe + "\nnext") == render_key("x is 72.\nnext")


def test_nested_wraps_display_as_the_original():
    rng = random.Random(0)
    for sample in SAMPLES:
        text = sample
        wrapped_any = False
        for _ in range(6):
            # wrap a random stretch, widened to cover whole earlier wraps
            start = rng.randrange(0, len(text))
            end = rng.randrange(start, len(text)) + 1
            result = _wrap_span(text, start, end)
            if result is None:
                continue
            if render_key(result) is None:
                continue            # BLADE-R would reject this candidate
            text = result
            shown, flipped = displayed(text)
            assert shown == sample, (sample, text)
            assert flipped == []
            # BLADE-R's own model of the display agrees with the oracle
            assert render_key(text) == render_key(sample)
            wrapped_any = True
        assert wrapped_any


def _wrap_span(text, start, end):
    start, end = atom_span(text, start, end)
    rest = text[end:].split("\n", 1)[0]
    result = bidi_wrap(text[start:end], line_end=not rest.strip())
    if result is None:
        return None
    return text[:start] + result[0] + text[end:]


def test_every_lookalike_keeps_the_display_order():
    lookalikes, _skeleton = load_confusables(CONFUSABLES)
    for base, group in lookalikes.items():
        for char in group:
            original = f"so {base}2 + 3{base} = 5"
            assert original[3] == base and original[9] == base
            edited = swap_homoglyph(swap_homoglyph(original, 3, char), 9, char)
            shown, flipped = displayed(edited)
            assert shown == edited, (base, f"U+{ord(char):04X}")
            assert flipped == []


def test_invisible_inserts_keep_the_display_order():
    for char in ("\u200b", "\u200c", "\u200d", "\u2060"):
        edited = insert_invisible("48 + 24 = 72", 4, char, before=True)
        shown, flipped = displayed(edited)
        assert shown == "48 + 24 = 72"
        assert flipped == []


def test_displayed_text_moves_space_stored_last_on_a_line_as_a_renderer_does():
    from blade_r.render import displayed_text

    for body in (" is 72.", "  two spaces", r" \text{ ounces}"):
        wrapped, _ = bidi_wrap(body)               # not told that it closes the line
        stored = "x" + wrapped + "\nnext" + wrapped
        shown, flipped = displayed(stored)
        assert flipped == []
        assert displayed_text(stored) == shown
    assert displayed_text("x" + bidi_wrap(" is 72.")[0] + "\nnext") == "xis 72. \nnext"
