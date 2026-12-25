"""An independent check of rendering, using python-bidi (the Rust unicode-bidi crate).

BLADE-R's own `render_key` models only the control forms BLADE-R writes. This
module asks a full implementation of the Unicode Bidirectional Algorithm
(UAX #9) what a renderer would display, so the model is not checking itself.

unicode-bidi reorders characters but leaves glyph mirroring (UAX #9 rule L4) to
the renderer. `displayed` therefore also reports whether any mirrored character,
such as a bracket, sits at a right-to-left level, where a renderer would flip it.
"""

import re
import unicodedata

import pytest

bidi = pytest.importorskip("bidi", reason="python-bidi is the independent rendering oracle")

_LEVEL = re.compile(r"Level\(\s*(\d+),?\s*\)")


def _levels(text):
    """Resolved embedding level of every character."""
    debug = bidi.get_display(text, base_dir="L", debug=True)
    section = debug.split("levels: [", 1)[1].split("paragraphs: [", 1)[0]
    per_byte = [int(value) for value in _LEVEL.findall(section)]
    levels = []
    cursor = 0
    for char in text:
        levels.append(per_byte[cursor])
        cursor += len(char.encode("utf-8"))
    assert cursor == len(per_byte), "level list does not line up with the text"
    return levels


def displayed(text):
    """Return (what a renderer shows, with format characters dropped; flipped brackets)."""
    visual = bidi.get_display(text, base_dir="L")
    shown = "".join(char for char in visual if unicodedata.category(char) != "Cf")
    flipped = [
        char
        for char, level in zip(text, _levels(text))
        if level % 2 == 1 and unicodedata.mirrored(char)
    ]
    return shown, flipped


def plain(text):
    return "".join(char for char in text if unicodedata.category(char) != "Cf")
