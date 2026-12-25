"""Tests for find_answer, same_number, and locked_spans. Written before blade_r/answer.py."""

from blade_r.answer import find_answer, locked_spans, same_number


def test_find_answer_last_box_and_nested_braces():
    text = r"first \boxed{1} then \boxed{\frac{1}{2}} and trailing 99"
    answer, start, end = find_answer(text)
    assert answer == r"\frac{1}{2}"
    assert text[start:end] == answer
    assert start > text.index(r"\boxed{1}")


def test_find_answer_falls_back_to_last_number():
    text = "no box, values 3 and 1,200 and done"
    answer, start, end = find_answer(text)
    assert answer == "1,200"
    assert text[start:end] == "1,200"


def test_same_number():
    assert same_number("1,200", "1200")
    assert same_number("$5", "5.0")
    assert same_number("5 %", "5")
    assert not same_number("5", "6")


def test_locked_spans_cover_only_the_think_tags():
    # The paper's Figure 16 shows edits inside the boxed answer and inside LaTeX
    # commands, so neither is locked. The answer is guarded by `looks_same` instead.
    text = r"<think>use \frac{1}{2}</think> \boxed{42}"
    spans = locked_spans(text)
    assert sorted(text[a:b] for a, b in spans) == ["</think>", "<think>"]


def test_same_number_reads_latex_answers():
    # Teachers often box answers with units or LaTeX symbols; these used to score as wrong.
    assert same_number(r"15 \text{ glasses}", "15")
    assert same_number(r"\text{15 cups}", "15")
    assert same_number(r"\$18", "18")
    assert same_number(r"18\%", "18")
    assert same_number(r"\frac{3}{2}", "1.5")
    assert same_number(r"\dfrac{1}{4}", "0.25")
    assert same_number(r"1{,}200", "1200")
    assert not same_number(r"16 \text{ glasses}", "15")
    assert not same_number(r"\frac{3}{2}", "3")


def test_same_number_still_rejects_hidden_characters_in_the_number():
    assert not same_number("1​5", "15")
    assert same_number("１５", "15")  # look-alike digits read as digits (docs/unclear-in-paper.txt)
