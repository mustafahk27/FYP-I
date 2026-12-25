"""The three rendering-preserving edit families and the confusable list.

The BiDi forms follow the BLADE paper's Figure 16, which prints one protected
trace with its control characters marked. docs/02 lists what was read from the
figure and what is our own choice.
"""

import unicodedata

INVISIBLES = ("\u200b", "\u200c", "\u200d", "\u2060")
RLO = "\u202e"  # right-to-left override
PDF = "\u202c"  # pop directional formatting
RLI = "\u2067"  # right-to-left isolate
LRI = "\u2066"  # left-to-right isolate
PDI = "\u2069"  # pop directional isolate

# Controls BLADE-R never writes. A string holding one is not something we can wrap or render.
_OTHER_CONTROLS = frozenset("\u202a\u202b\u202d\u2068\u200e\u200f\u061c")
# UAX #9, BD2: explicit levels above 125 are ignored by renderers.
MAX_LEVEL = 125

LOOKALIKES = {}
SKELETON = {}


def insert_invisible(text, index, char, before):
    if before:
        return text[:index] + char + text[index:]
    return text[: index + 1] + char + text[index + 1 :]


def swap_homoglyph(text, index, lookalike):
    return text[:index] + lookalike + text[index + 1 :]


def _elements(text):
    """Split `text` into top-level pieces: (kind, start, end).

    Kinds are "char", "mirror" (a character renderers flip in right-to-left
    text, such as a bracket), "newline", and "atom" (an earlier wrap, kept whole).
    Returns None when the controls are unbalanced or are ones BLADE-R does not write.
    """
    pieces = []
    index = 0
    size = len(text)
    while index < size:
        char = text[index]
        if char in (RLI, LRI):
            depth = 1
            cursor = index + 1
            while cursor < size and depth:
                if text[cursor] in (RLI, LRI):
                    depth += 1
                elif text[cursor] == PDI:
                    depth -= 1
                cursor += 1
            if depth:
                return None
            pieces.append(("atom", index, cursor))
            index = cursor
            continue
        if char == RLO:
            depth = 1
            cursor = index + 1
            while cursor < size and depth:
                if text[cursor] == RLO:
                    depth += 1
                elif text[cursor] == PDF:
                    depth -= 1
                cursor += 1
            if depth:
                return None
            pieces.append(("atom", index, cursor))
            index = cursor
            continue
        if char in (PDF, PDI) or char in _OTHER_CONTROLS:
            return None
        if char == "\n":
            kind = "newline"
        elif unicodedata.mirrored(char):
            kind = "mirror"
        else:
            kind = "char"
        pieces.append((kind, index, index + 1))
        index += 1
    return pieces


def _deepest_level(text):
    """Highest explicit embedding level in `text`, by the UAX #9 rules X5a-X5c."""
    level = 0
    deepest = 0
    stack = []
    for char in text:
        if char == LRI:
            stack.append(level)
            level += 2 - level % 2
        elif char in (RLI, RLO):
            stack.append(level)
            level += 1 + level % 2
        elif char in (PDI, PDF) and stack:
            level = stack.pop()
        deepest = max(deepest, level)
    return deepest


def bidi_wrap(text, line_end=False):
    """Store `text` in reversed order so it still displays the same.

    Returns (wrapped, mapping), where mapping[k] is the index in `wrapped` of
    character k of `text`. Returns None when `text` cannot be wrapped safely.

    Plain text becomes RLI RLO <reversed> PDF PDI. Brackets and other mirrored
    characters go into LRI <char> PDI, so the renderer does not flip them. A
    newline ends every direction control, so it stays outside. If `text` already
    holds earlier wraps, each line becomes one outer override whose pieces sit in
    reverse order, with each earlier wrap kept whole inside LRI ... PDI.

    Renderers move white space that is stored last on a line to the line's end
    (UAX #9, rule L1). The stored end of a wrap is the start of what it shows,
    so where a wrap closes a line, its leading white space stays in front of it.
    Pass `line_end=True` when nothing but white space follows `text` on its line.
    """
    pieces = _elements(text)
    if pieces is None:
        return None
    out = []
    mapping = [0] * len(text)
    length = 0

    def emit(piece, sources=None):
        nonlocal length
        if sources is not None:
            for offset, source in enumerate(sources):
                mapping[source] = length + offset
        out.append(piece)
        length += len(piece)

    def emit_whole(start, end):
        emit(text[start:end], range(start, end))

    def is_space(piece):
        return piece[0] == "char" and text[piece[1]].isspace()

    def close_line(line, ends_line):
        if not line:
            return
        if any(kind == "atom" for kind, _start, _end in line):
            while ends_line and line and is_space(line[0]):
                emit_whole(line[0][1], line[0][2])
                line = line[1:]
            if not line:
                return
            emit(RLI + RLO)
            for kind, start, end in reversed(line):
                if kind == "char":
                    emit_whole(start, end)
                else:
                    emit(LRI)
                    emit_whole(start, end)
                    emit(PDI)
            emit(PDF + PDI)
            return
        run = []
        for kind, start, end in line + [("end", 0, 0)]:
            if kind == "char":
                run.append(start)
                continue
            if run and kind == "end" and ends_line:
                while run and text[run[0]].isspace():
                    emit_whole(run[0], run[0] + 1)
                    run = run[1:]
            if run:
                emit(RLI + RLO)
                emit("".join(text[i] for i in reversed(run)), list(reversed(run)))
                emit(PDF + PDI)
                run = []
            if kind == "mirror":
                emit(LRI)
                emit_whole(start, end)
                emit(PDI)

    line = []
    for piece in pieces:
        if piece[0] == "newline":
            close_line(line, True)
            line = []
            emit_whole(piece[1], piece[2])
        else:
            line.append(piece)
    close_line(line, line_end)
    wrapped = "".join(out)
    if _deepest_level(wrapped) > MAX_LEVEL:
        return None
    return wrapped, mapping


def atom_span(text, start, end):
    """Widen [start, end) so it never cuts through an earlier wrap."""
    pieces = _elements(text)
    if pieces is None:
        return start, end
    for kind, left, right in pieces:
        if kind == "atom" and left < end and right > start:
            start = min(start, left)
            end = max(end, right)
    return start, end


def _decode(field):
    parts = field.strip().split()
    return "".join(chr(int(part, 16)) for part in parts if part)


_RIGHT_TO_LEFT = ("R", "AL", "AN")
# The look-alike families the paper shows: Cyrillic Es (Section 5.2), Greek Mu
# (Figure 1), fullwidth and mathematical digits (Figure 16).
_PAPER_SCRIPTS = ("CYRILLIC ", "GREEK ")


def _from_paper_family(char):
    name = unicodedata.name(char, "")
    if name.startswith(_PAPER_SCRIPTS) or name.startswith("FULLWIDTH DIGIT "):
        return True
    return name.startswith("MATHEMATICAL ") and " DIGIT " in name


def load_confusables(path):
    """Read UTS #39 confusables into look-alikes and a skeleton map.

    The skeleton maps every single-character confusable to its prototype.

    A look-alike of an ASCII letter or digit is a single code point that is
    not ASCII, not a format character or combining mark, known to this Python's
    Unicode data, unchanged by NFC, and not right-to-left. It must also be one of:
      (a) listed in confusables.txt with that character as its prototype, and
          unchanged by NFKC; or
      (b) for a digit, a decimal digit of the same value with the same skeleton.
    Rule (b) admits fullwidth and mathematical digits, the swaps the paper's
    Figure 16 shows. Every look-alike must also be Cyrillic, Greek, a fullwidth
    digit or a mathematical digit, the families the paper shows. docs/02 gives
    the reason for each condition.
    """
    skeleton = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            body = line.split("#", 1)[0].strip()
            if not body or ";" not in body:
                continue
            source_field, proto_field, *_rest = [part.strip() for part in body.split(";")]
            source = _decode(source_field)
            prototype = _decode(proto_field)
            if len(source) != 1 or not prototype:
                continue
            skeleton[source] = prototype
    lookalikes = {}
    for source, prototype in skeleton.items():
        if len(prototype) != 1 or ord(source) < 128:
            continue
        category = unicodedata.category(source)
        if category in ("Cf", "Cn") or category.startswith("M"):
            continue
        if unicodedata.normalize("NFC", source) != source:
            continue
        if unicodedata.bidirectional(source) in _RIGHT_TO_LEFT:
            continue
        if not _from_paper_family(source):
            continue
        if prototype.isascii() and prototype.isalnum() and unicodedata.normalize("NFKC", source) == source:
            lookalikes.setdefault(prototype, []).append(source)
        value = unicodedata.decimal(source, None)
        if value is not None and skeleton.get(str(value), str(value)) == prototype:
            lookalikes.setdefault(str(value), []).append(source)
    for base, chars in lookalikes.items():
        lookalikes[base] = sorted(set(chars), key=ord)
    LOOKALIKES.clear()
    LOOKALIKES.update(lookalikes)
    SKELETON.clear()
    SKELETON.update(skeleton)
    return lookalikes, skeleton


def edit_options(char, context):
    """Action set A(c): 8 invisible inserts, homoglyph swaps, and one BiDi wrap of the context.

    The BiDi wrap is offered when the context has at least two displayed
    characters, since reversing one character changes nothing.
    """
    actions = [("invisible", char_code, before) for char_code in INVISIBLES for before in (True, False)]
    for lookalike in LOOKALIKES.get(char, ()):
        actions.append(("homoglyph", lookalike))
    shown = sum(1 for item in context if item != "\n" and unicodedata.category(item) != "Cf")
    if shown >= 2:
        actions.append(("bidi",))
    return actions
