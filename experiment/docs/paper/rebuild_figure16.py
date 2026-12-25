"""Rebuild the BLADE paper's Figure 16 trace from pdftotext output and try to undo it.

Usage: python fig16.py <page21.txt> <page20.txt> <repo root> <out dir>
"""
import re
import sys
import unicodedata
from pathlib import Path

p21, p20, repo, out = (Path(a) for a in sys.argv[1:5])
sys.path.insert(0, str(repo))

WRAP = "⌋"          # the figure's "line continues" marker
TAG = re.compile(r"<U\+([0-9A-F]{4,6})>")


def figure_lines(path, first, last_caption):
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == first)
    end = next(i for i, l in enumerate(lines) if l.strip().startswith(last_caption))
    body = lines[start:end]
    while body and not body[-1].strip():
        body.pop()
    return body


def rebuild(formula_end):
    """formula_end: what sits inside the last override of each LaTeX line (' ' or '\n')."""
    raw = figure_lines(p21, "<think>", "Figure 16:")
    base = min(len(l) - len(l.lstrip()) for l in raw if l.strip() and not l.rstrip().endswith(WRAP))
    out_lines, cur, depth = [], None, 0
    notes = []
    for line in raw:
        hard = line.rstrip().endswith(WRAP)
        text = line.rstrip()
        if hard:
            text = text[:-1].rstrip()
        if cur is None:
            cur = text[base:] if text[:base].strip() == "" else text.lstrip()
        else:
            cur += text.lstrip()
        depth = cur.count("<U+202E>") - cur.count("<U+202C>")
        if hard:
            continue                              # tag split mid-way: glue the next line on
        if depth > 0:                             # an override is still open: the figure wrapped at a space
            only_close = cur.endswith("<U+202E>")
            if only_close and formula_end == "\n" and "\\text" in cur or (only_close and formula_end == "\n" and "txet" in cur):
                cur += "\n"
                notes.append("newline-in-override")
            else:
                cur += " "
            continue
        if cur.rstrip().endswith("} ="):          # plain-text wrap inside formula 4
            cur += " "
            continue
        out_lines.append(cur)
        cur = None
    if cur is not None:
        out_lines.append(cur)
    text = "\n".join(out_lines)
    return TAG.sub(lambda m: chr(int(m.group(1), 16)), text)


def clean_reference():
    raw = figure_lines(p20, "<think>", "Figure 15:")
    return "\n".join(l.rstrip() for l in raw)


def squash(text):
    """Compare ignoring layout: pdftotext's spacing and blank lines are approximate."""
    return re.sub(r"\s+", " ", text).strip()


def strip_cf(text):
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


def oracle_display(text):
    import bidi
    return "\n".join(bidi.get_display(line, base_dir="L") for line in text.split("\n"))


def fold_digits(text):
    return "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" and not c.isascii() else c for c in text)


def diff_lines(a, b):
    la, lb = [squash(x) for x in a.split("\n") if x.strip()], [squash(x) for x in b.split("\n") if x.strip()]
    bad = [(i, x, y) for i, (x, y) in enumerate(zip(la, lb)) if x != y]
    return len(la), len(lb), bad


clean = clean_reference()
out.mkdir(parents=True, exist_ok=True)
(out / "figure15_clean.txt").write_text(clean, encoding="utf-8", newline="\n")

from blade_r import render  # noqa: E402

for label, fe in (("space", " "), ("newline", "\n")):
    stored = rebuild(fe)
    (out / f"figure16_stored_{label}.txt").write_text(stored, encoding="utf-8", newline="\n")
    cats = {}
    for c in stored:
        if unicodedata.category(c) == "Cf" or not c.isascii():
            cats[f"U+{ord(c):04X}"] = cats.get(f"U+{ord(c):04X}", 0) + 1
    print(f"\n===== reading: formula line ends with {label!r} =====")
    print("chars", len(stored), "| special:", dict(sorted(cats.items())))
    bal = {k: stored.count(k) for k in "⁧⁦⁩‮‬"}
    print("balance RLI+LRI vs PDI:", bal["⁧"] + bal["⁦"], bal["⁩"], "| RLO vs PDF:", bal["‮"], bal["‬"])

    # 1. the three cheap cleanups the paper tried, for contrast
    stripped = strip_cf(stored)
    n = diff_lines(stripped, clean)
    print(f"strip format chars only -> lines differing from clean: {len(n[2])} of {n[0]}")

    # 2. independent full undo: Unicode bidi algorithm, drop format chars, fold look-alike digits
    shown = fold_digits(strip_cf(oracle_display(stored)))
    (out / f"figure16_undone_oracle_{label}.txt").write_text(shown, encoding="utf-8", newline="\n")
    na, nb, bad = diff_lines(shown, clean)
    print(f"python-bidi undo -> lines {na} vs clean {nb}; differing: {len(bad)}")
    for i, x, y in bad:
        print(f"   line {i}\n     undone: {x}\n     clean : {y}")
    print("   whole text equal ignoring layout:", squash(shown) == squash(clean))

    # 3. our own Render baseline
    try:
        repaired = render.render_repair(stored)
    except Exception as exc:  # report, do not hide
        repaired = None
        print("render_repair raised:", type(exc).__name__, exc)
    if repaired is None:
        print("render_repair -> None (BLADE-R's renderer does not model this trace)")
    else:
        (out / f"figure16_undone_render_{label}.txt").write_text(repaired, encoding="utf-8", newline="\n")
        na, nb, bad = diff_lines(repaired, clean)
        print(f"render_repair -> lines {na} vs clean {nb}; differing: {len(bad)}")
        for i, x, y in bad:
            print(f"   line {i}\n     undone: {x}\n     clean : {y}")
        print("   whole text equal ignoring layout:", squash(repaired) == squash(clean))
        print("   render_repair == python-bidi undo:", squash(repaired) == squash(shown))
