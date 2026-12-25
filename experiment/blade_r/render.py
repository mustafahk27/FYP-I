"""Preservation check: the displayed text and the extracted answer stay the same."""

import unicodedata

from blade_r.answer import find_answer, is_boxed, same_number
from blade_r.edits import LRI, PDF, PDI, RLI, RLO, LOOKALIKES, SKELETON, _OTHER_CONTROLS

_BIDI = {chr(code) for code in range(0x202A, 0x202F)} | {chr(code) for code in range(0x2066, 0x206A)}
# Renderers show the paired glyph for these inside right-to-left text (UAX #9, rule L4).
_MIRROR = {"(": ")", ")": "(", "[": "]", "]": "[", "{": "}", "}": "{", "<": ">", ">": "<"}


def _displayed(text):
    """Characters in the order a renderer shows them, or None if we cannot tell.

    Handles the forms BLADE-R writes: RLI RLO ... PDF PDI, LRI ... PDI, and the
    bare RLO ... PDF from the paper's text. Inside an override the stored order
    is reversed and brackets are flipped; an isolate moves as one unit.
    """
    stack = [("top", [])]
    index = 0
    size = len(text)
    while index < size:
        char = text[index]
        kind, items = stack[-1]
        if char == RLI:
            if text[index + 1 : index + 2] != RLO:
                return None
            stack.append(("rtl_isolate", []))
            index += 2
            continue
        if char == RLO:
            stack.append(("rtl", []))
        elif char == LRI:
            stack.append(("ltr_isolate", []))
        elif char == PDF:
            if kind == "rtl_isolate":
                if text[index + 1 : index + 2] != PDI:
                    return None
                index += 1
            elif kind != "rtl":
                return None
            stack.pop()
            shown = []
            for unit, piece in reversed(items):
                if unit:
                    shown.append(piece)
                elif unicodedata.mirrored(piece):
                    if piece not in _MIRROR:
                        return None
                    shown.append(_MIRROR[piece])
                else:
                    shown.append(piece)
            stack[-1][1].append((True, "".join(shown)))
        elif char == PDI:
            if kind != "ltr_isolate":
                return None
            stack.pop()
            stack[-1][1].append((True, "".join(piece for _unit, piece in items)))
        elif char in _OTHER_CONTROLS:
            return None
        elif char == "\n" and len(stack) > 1:
            # A paragraph break ends every control, so a wrap must not span one.
            return None
        else:
            items.append((False, char))
        index += 1
    if len(stack) != 1:
        return None
    return "".join(piece for _unit, piece in stack[0][1])


def _line_ends_are_safe(text):
    """False when white space inside a wrap is the last thing stored on a line.

    Renderers send such white space to the end of the line (UAX #9, rule L1),
    so it would no longer be displayed where the original has it.
    """
    for line in text.split("\n"):
        closer_seen = False
        for char in reversed(line):
            if char in (PDF, PDI):
                closer_seen = True
            elif char.isspace():
                if closer_seen:
                    return False
            elif unicodedata.category(char) != "Cf":
                break
    return True


def render_key(text):
    """Displayed order, without format characters, with look-alikes mapped to their prototype.

    Returns None when the direction controls are not ones BLADE-R can model.
    """
    shown = _displayed(text) if _line_ends_are_safe(text) else None
    if shown is None:
        return None
    shown = "".join(char for char in shown if unicodedata.category(char) != "Cf")
    return "".join(SKELETON.get(char, char) for char in shown)


def displayed_text(text):
    """What a reader sees: displayed order, format characters dropped, look-alikes kept.

    Works line by line, because a line break ends every direction control. White
    space stored last on a line is shown at the line's end (UAX #9, rule L1), which
    is how the paper's Figure 16 closes its LaTeX lines. A line whose controls
    cannot be modelled only has its format characters dropped.
    Used to score a student's output as a person would read it.
    """
    lines = []
    for line in text.split("\n"):
        body, tail = _split_line_end_space(line)
        shown = _displayed(body)
        shown = line if shown is None else shown + tail
        lines.append("".join(char for char in shown if unicodedata.category(char) != "Cf"))
    return "\n".join(lines)


def _split_line_end_space(line):
    """Split a line into (the line without its final white space, that white space).

    The final white space is every white-space character after the last visible
    character, in stored order, skipping format characters. The controls stay in
    the first part, so it is still balanced.
    """
    kept = []
    tail = []
    chars = list(line)
    while chars:
        char = chars.pop()
        if unicodedata.category(char) == "Cf":
            kept.append(char)
        elif char.isspace():
            tail.append(char)
        else:
            chars.append(char)
            break
    return "".join(chars) + "".join(reversed(kept)), "".join(reversed(tail))


def render_repair(text):
    """The "Render" baseline: undo BLADE-R's edits with the display rules alone.

    What a reader sees (stored order undone, format characters dropped), with each
    look-alike mapped back to the ASCII character it imitates. It needs no model,
    only the public Unicode rules and the look-alike families the paper describes.
    A real Greek or Cyrillic letter in the text, such as alpha, is also mapped.
    """
    back = {char: base for base, group in LOOKALIKES.items() for char in group}
    return "".join(back.get(char, char) for char in displayed_text(text))


def same_as(original):
    """Return a check that an edited trace displays like `original` and keeps its answer.

    The answer is read from the stored string, as the extractor reads it. It
    must be the same string, or the same number. The second case is there for
    the paper's Figure 16, which ends with a look-alike digit inside the box:
    Python reads any Unicode decimal digit as that digit, so the answer still
    parses to the same number. An invisible character or a reversed number in
    the answer does not parse, so it is rejected. A boxed answer must stay boxed.
    """
    key = render_key(original)
    answer, start, _end = find_answer(original)
    boxed = is_boxed(original, start)

    def check(edited):
        if key is None or render_key(edited) != key:
            return False
        new_answer, new_start, _new_end = find_answer(edited)
        if is_boxed(edited, new_start) != boxed:
            return False
        return new_answer == answer or same_number(new_answer, answer)

    return check


def looks_same(original, edited):
    return same_as(original)(edited)


def unicode_audit(text):
    """Count format characters, BiDi controls, homoglyphs, and other non-ASCII letters."""
    homoglyphs = {char for group in LOOKALIKES.values() for char in group}
    counts = {"format": 0, "bidi": 0, "homoglyph": 0, "non_ascii_letters": 0}
    for char in text:
        if unicodedata.category(char) == "Cf":
            counts["format"] += 1
        if char in _BIDI:
            counts["bidi"] += 1
        if char in homoglyphs:
            counts["homoglyph"] += 1
        elif unicodedata.category(char).startswith("L") and ord(char) > 127:
            counts["non_ascii_letters"] += 1
    return counts
