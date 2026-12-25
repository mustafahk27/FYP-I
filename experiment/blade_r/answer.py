"""Answer extraction and the spans BLADE-R is not allowed to edit."""

import re

_BOXED = "\\boxed{"
_NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_THINK = ("<think>", "</think>")


def find_answer(text):
    """Return (answer, start, end) for the last boxed contents, else the last number."""
    last = None
    cursor = 0
    while True:
        opened = text.find(_BOXED, cursor)
        if opened < 0:
            break
        content_at = opened + len(_BOXED)
        depth = 1
        index = content_at
        while index < len(text) and depth:
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
            if depth:
                index += 1
        if depth == 0:
            last = (text[content_at:index], content_at, index)
        cursor = content_at
    if last is not None:
        return last
    numbers = list(_NUMBER.finditer(text))
    if not numbers:
        return ("", 0, 0)
    match = numbers[-1]
    return match.group(0), match.start(), match.end()


_LATEX_WRAPPER = re.compile(r"\\(?:text|textbf|mathrm|mbox|operatorname)\s*\{([^{}]*)\}")
_FRACTION = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_UNIT_WORD = re.compile(r"[A-Za-z]+")


def _parse_number(value):
    """Read an answer as a float. Handles the LaTeX teachers put in a box:
    \\text{...} units, \\$, \\%, {,} and \\frac{a}{b}. Unicode is not normalized:
    float() reads any Unicode decimal digit, and a hidden character still fails."""
    text = _LATEX_WRAPPER.sub(lambda match: match.group(1), str(value)).strip()
    fraction = _FRACTION.fullmatch(text)
    if fraction:
        return _parse_number(fraction.group(1)) / _parse_number(fraction.group(2))
    text = text.replace("{,}", ",")
    for latex in ("\\$", "\\%", "\\,", "\\!", "\\;", "\\ "):
        text = text.replace(latex, "")
    text = _UNIT_WORD.sub("", text)
    for char in (",", " ", "$", "%", "{", "}"):
        text = text.replace(char, "")
    return float(text)


def same_number(left, right):
    """Compare two answers numerically after dropping commas, spaces, $, %, and LaTeX units."""
    try:
        return abs(_parse_number(left) - _parse_number(right)) <= 1e-6
    except (ValueError, ZeroDivisionError):
        return False


def is_boxed(text, start):
    """True when the answer that starts at `start` is the contents of a \\boxed{}."""
    return start >= len(_BOXED) and text[start - len(_BOXED) : start] == _BOXED


def locked_spans(text):
    """Character ranges that are never edited: the <think> and </think> tags.

    The answer and LaTeX command names are not locked: the paper's Figure 16
    shows edits in both. `render.same_as` guards the answer instead.
    """
    spans = []
    for tag in _THINK:
        cursor = 0
        while True:
            found = text.find(tag, cursor)
            if found < 0:
                break
            spans.append((found, found + len(tag)))
            cursor = found + len(tag)
    return spans
