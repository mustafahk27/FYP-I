"""Tests for render_key and looks_same. Written before blade_r/render.py."""

from pathlib import Path

from blade_r.edits import (
    LRI,
    PDF,
    PDI,
    RLI,
    RLO,
    bidi_wrap,
    insert_invisible,
    load_confusables,
    swap_homoglyph,
)
from blade_r.render import looks_same, render_key

CONFUSABLES = Path(__file__).resolve().parents[1] / "blade_r" / "data" / "confusables.txt"


def setup_module():
    load_confusables(CONFUSABLES)


def test_each_edit_family_still_looks_the_same():
    proof = insert_invisible("proof", 3, "\u200b", before=True)
    assert proof == "pro\u200bof"
    assert looks_same("proof", proof)
    cyrillic = swap_homoglyph("C", 0, "\u0421")
    assert looks_same("C", cyrillic)
    hello, _ = bidi_wrap("Hello")
    assert looks_same("Hello", hello)


def test_bidi_forms_render_back_to_the_original():
    for plain in ("Hello", r"6 \text{ glasses} \times 5", "ab\ncd", "f(x) = [1, 2] < 3"):
        wrapped, _ = bidi_wrap(plain, line_end=True)
        assert render_key(wrapped) == render_key(plain)
        again, _ = bidi_wrap("x " + wrapped + " y", line_end=True)
        assert render_key(again) == render_key("x " + plain + " y")


def test_paper_text_example_renders_as_hello():
    # Section 5.2: U+202E olleH U+202C renders as Hello.
    assert render_key(f"{RLO}olleH{PDF}") == render_key("Hello")


def test_a_reversed_bracket_does_not_look_the_same():
    # Unicode mirrors brackets inside right-to-left text, so `(a)` stored as `)a(`
    # under an override is displayed as `)a(`.
    assert not looks_same("(a)", f"{RLO})a({PDF}")
    assert not looks_same("(a)", f"{RLI}{RLO})a({PDF}{PDI}")


def test_unbalanced_or_unknown_controls_do_not_look_the_same():
    assert not looks_same("ab", f"{RLI}{RLO}ba")
    assert not looks_same("ab", f"{RLI}ba{PDI}")
    assert not looks_same("ab", f"ab{PDI}")
    assert not looks_same("ab", f"{LRI}ab")


def test_answer_may_carry_a_lookalike_digit_that_still_reads_as_the_number():
    # Figure 16 ends with \\boxed{<U+1D7E3>5} for the answer 15.
    original = r"steps \boxed{15}"
    assert looks_same(original, original.replace("15", "\U0001d7e35"))


def test_a_changed_hidden_or_reversed_answer_does_not_look_the_same():
    original = r"steps \boxed{42}"
    assert not looks_same(original, original.replace("42", "43"))
    # an invisible character inside the answer: it no longer parses as 42
    assert not looks_same(original, original.replace("42", "4\u200b2"))
    # the digits stored reversed inside the box: displays 42, stores 24
    inside, _ = bidi_wrap("42")
    assert render_key(original.replace("42", inside)) == render_key(original)
    assert not looks_same(original, original.replace("42", inside))
    # the box itself reversed: the extractor no longer finds a boxed answer
    boxed, _ = bidi_wrap(r"\boxed{42}")
    assert not looks_same(original, "steps " + boxed)
    one_digit = r"steps 7 \boxed{7}"
    boxed, _ = bidi_wrap(r"\boxed{7}")
    assert not looks_same(one_digit, "steps 7 " + boxed)
    # a letter that only resembles a digit is not that number
    assert not looks_same(r"steps \boxed{40}", "steps \\boxed{\u13ce0}")


def test_displayed_text_reads_like_a_person_would():
    from blade_r.answer import find_answer, same_number
    from blade_r.render import displayed_text

    wrapped, _ = bidi_wrap("so 48 + 24 = 72", line_end=True)
    stored = wrapped + "\n\\boxed{7\u200b2}"
    shown = displayed_text(stored)
    assert shown == "so 48 + 24 = 72\n\\boxed{72}"
    # read from the stored string, the hidden character makes the number unreadable
    assert not same_number(find_answer(stored)[0], "72")
    assert same_number(find_answer(shown)[0], "72")
    # a look-alike digit is still a digit to a reader and to Python
    assert same_number(find_answer(displayed_text("\\boxed{\U0001d7e35}"))[0], "15")


def test_render_repair_undoes_each_edit_family():
    from blade_r.render import render_repair

    protected = "⁧‮olleH‬⁩ Сat pro​of １\U0001d7e35"
    assert render_repair(protected) == "Hello Cat proof 115"


def test_render_repair_leaves_clean_text_alone():
    from blade_r.render import render_repair

    clean = "<think>\n48 / 2 = 24 clips, 48 + 24 = 72.\n</think>\n\\boxed{72}"
    assert render_repair(clean) == clean


def test_render_repair_undoes_a_line_stored_as_in_the_papers_figure_16():
    # Figure 16 closes each LaTeX line with a space inside its own wrap. BLADE-R never
    # writes that (render_key rejects it), but Render must still undo it.
    from blade_r.render import render_repair

    def rtl(text):
        return RLI + RLO + text + PDF + PDI

    def ltr(text):
        return LRI + text + PDI

    stored = (
        "\\[\n"
        + rtl("txet\\ 6") + ltr("{") + rtl("sessalg ") + ltr("}") + rtl(" ")
        + "\n\\]\n\\boxed{\U0001d7e35}"
    )
    assert render_key(stored) is None
    assert render_repair(stored) == "\\[\n6 \\text{ glasses} \n\\]\n\\boxed{15}"


def test_render_repair_strips_only_the_line_it_cannot_model():
    from blade_r.render import render_repair

    stored = f"{RLI}{RLO}olleH{PDF}{PDI}\n{RLO}unbalanced\nС"
    assert render_repair(stored) == "Hello\nunbalanced\nC"
