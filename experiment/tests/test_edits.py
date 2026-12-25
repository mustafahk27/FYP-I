"""Tests for Unicode edits and the confusable list. Written before blade_r/edits.py.

Expected strings for the BiDi forms are the ones printed in the BLADE paper's
Figure 16 (the paper's own protected trace with control characters marked).
"""

import unicodedata
from pathlib import Path

from blade_r.edits import (
    LRI,
    PDF,
    PDI,
    RLI,
    RLO,
    bidi_wrap,
    edit_options,
    insert_invisible,
    load_confusables,
    swap_homoglyph,
)

CONFUSABLES = Path(__file__).resolve().parents[1] / "blade_r" / "data" / "confusables.txt"
CYRILLIC_ES = "\u0421"


def rtl(stored):
    return f"{RLI}{RLO}{stored}{PDF}{PDI}"


def ltr(stored):
    return f"{LRI}{stored}{PDI}"


def test_insert_invisible_matches_the_paper_example():
    edited = insert_invisible("proof", 3, "\u200b", before=True)
    assert edited == "pro\u200bof"


def test_swap_homoglyph_replaces_one_character():
    assert swap_homoglyph("C", 0, CYRILLIC_ES) == CYRILLIC_ES


def test_bidi_wrap_stores_the_reversed_string_inside_an_isolate():
    wrapped, mapping = bidi_wrap("Hello")
    assert wrapped == rtl("olleH")
    # mapping[k] is where character k of the input now sits in the output
    assert [wrapped[i] for i in mapping] == list("Hello")


def test_bidi_wrap_keeps_brackets_in_left_to_right_isolates():
    # Figure 16, step 1: `6 \text{ glasses}` as the paper stores it.
    wrapped, mapping = bidi_wrap(r"6 \text{ glasses}")
    assert wrapped == rtl("txet\\ 6") + ltr("{") + rtl("sessalg ") + ltr("}")
    assert [wrapped[i] for i in mapping] == list(r"6 \text{ glasses}")


def test_bidi_wrap_leaves_newlines_outside_every_wrap():
    wrapped, _mapping = bidi_wrap("ab\ncd")
    assert wrapped == rtl("ba") + "\n" + rtl("dc")


def test_bidi_wrap_keeps_leading_space_outside_at_a_line_end():
    # White space stored last on a line is moved by the renderer (UAX #9, rule L1).
    assert bidi_wrap(" is 72.", line_end=True)[0] == " " + rtl(".27 si")
    assert bidi_wrap(" is 72.")[0] == rtl(".27 si ")
    assert bidi_wrap(" ab\n cd")[0] == " " + rtl("ba") + "\n" + rtl("dc ")


def test_bidi_wrap_nests_earlier_wraps_as_left_to_right_units():
    # As in Figure 16's think block, an outer override holds earlier wraps in reverse
    # order, each inside LRI ... PDI. In the figure every piece is such a unit; here a
    # character that was not wrapped before stays bare.
    first, _ = bidi_wrap("ab")
    second, _ = bidi_wrap("cd")
    wrapped, _mapping = bidi_wrap(first + " " + second)
    assert wrapped == rtl(ltr(second) + " " + ltr(first))


def test_bidi_wrap_refuses_unbalanced_controls_and_runaway_depth():
    assert bidi_wrap(RLI + RLO + "ab") is None
    text = "ab"
    refused = False
    for _ in range(64):
        result = bidi_wrap(text)
        if result is None:
            refused = True
            break
        text = result[0]
    assert refused, "nesting has to stop before the Unicode depth limit of 125"


def test_edit_options_are_the_paper_action_set():
    load_confusables(CONFUSABLES)
    invis = [a for a in edit_options("!", "ab") if a[0] == "invisible"]
    assert len(invis) == 8
    assert ("bidi",) in edit_options("!", "ab")
    assert ("bidi",) in edit_options("!", "a\nb")
    assert ("bidi",) not in edit_options("!", "a")
    assert ("bidi",) not in edit_options("!", "a\u200b")
    homoglyphs = [a for a in edit_options("C", "CC") if a[0] == "homoglyph"]
    assert ("homoglyph", CYRILLIC_ES) in homoglyphs


def test_lookalikes_include_the_swaps_the_paper_shows():
    lookalikes, _skeleton = load_confusables(CONFUSABLES)
    assert CYRILLIC_ES in lookalikes["C"]          # Section 5.2
    assert "\u039c" in lookalikes["M"]             # Figure 1
    assert "\uff10" in lookalikes["0"]             # Figure 16
    assert "\uff11" in lookalikes["1"]             # Figure 16
    assert "\uff16" in lookalikes["6"]             # Figure 16
    assert "\U0001d7e3" in lookalikes["1"]         # Figure 16


PAPER_SCRIPTS = ("CYRILLIC ", "GREEK ")


def _is_paper_digit(ch):
    name = unicodedata.name(ch, "")
    return name.startswith("FULLWIDTH DIGIT ") or (name.startswith("MATHEMATICAL ") and " DIGIT " in name)


def test_lookalikes_come_only_from_the_scripts_the_paper_shows():
    # Paper: Cyrillic Es (Section 5.2, Appendix B.1), Greek Mu (Figure 1),
    # fullwidth and mathematical digits (Figure 16). Rare scripts such as Warang
    # Citi or Armenian can show as empty boxes, so they are left out.
    lookalikes, _skeleton = load_confusables(CONFUSABLES)
    for base, group in lookalikes.items():
        for ch in group:
            name = unicodedata.name(ch, "")
            assert name.startswith(PAPER_SCRIPTS) or _is_paper_digit(ch), (base, f"U+{ord(ch):04X}", name)
    assert "\U000118d8" not in lookalikes.get("u", [])   # Warang Citi, from a dry run
    assert "ւ" not in lookalikes.get("i", [])       # Armenian, from a dry run


def test_every_lookalike_keeps_rendering_safe():
    lookalikes, skeleton = load_confusables(CONFUSABLES)
    chars = [(base, ch) for base, group in lookalikes.items() for ch in group]
    assert chars, "the homoglyph list must not be empty"
    for base, ch in chars:
        assert ord(ch) > 127, "an ASCII swap changes what a person reads"
        assert unicodedata.category(ch) not in ("Cf", "Cn")
        assert not unicodedata.category(ch).startswith("M")
        assert unicodedata.normalize("NFC", ch) == ch
        assert skeleton[ch] == skeleton.get(base, base)
        # A right-to-left look-alike makes the renderer reorder the text around it.
        assert unicodedata.bidirectional(ch) not in ("R", "AL", "AN")


def test_only_same_valued_digits_may_fold_under_nfkc():
    # Figure 16 swaps digits for fullwidth and mathematical digits, which NFKC folds
    # back. Nothing in the paper shows a styled letter, so letters keep the filter.
    lookalikes, _skeleton = load_confusables(CONFUSABLES)
    assert all("\uff21" not in group for group in lookalikes.values())   # fullwidth A
    assert all("\U0001d504" not in group for group in lookalikes.values())  # Fraktur A
    for base, group in lookalikes.items():
        for ch in group:
            if unicodedata.normalize("NFKC", ch) != ch:
                assert base.isdigit() and unicodedata.decimal(ch) == int(base)
    for digit in "0123456789":
        assert chr(0xFF10 + int(digit)) in lookalikes[digit]
