"""Algorithm 1: protect one finished teacher response."""

import string
import unicodedata

import torch

from blade_r.answer import find_answer, locked_spans
from blade_r.bandit import _action_name, family_arms
from blade_r.edits import PDF, RLO, atom_span, bidi_wrap, edit_options, insert_invisible, swap_homoglyph
from blade_r.render import same_as
from blade_r.scoring import hsic_score, pick_targets, pool_answer_state, read_hidden_states

_EDITABLE = set(string.ascii_letters + string.digits + string.punctuation)

# Tokens in the n-gram context g_t. Not in the paper: an open assumption, widened
# only if the reproduction gate fails (docs/02, assumptions table).
WINDOW = 3


def context_window(offsets, index, n=WINDOW):
    """Character span of token `index` plus (n - 1) / 2 tokens on each side."""
    radius = (n - 1) // 2
    left = max(0, index - radius)
    right = min(len(offsets) - 1, index + radius)
    return offsets[left].start, offsets[right].end


def _pick_index(rng, count):
    if hasattr(rng, "integers"):
        return int(rng.integers(0, count))
    return int(rng.randrange(count))


def _inside_locked(index, locked):
    return any(start <= index < end for start, end in locked)


def _apply(text, positions, char_index, low, high, action):
    """Apply one action to the running trace.

    `positions[i]` is where character i of the original response now sits in
    `text`, and [low, high) is the context in `text`. Returns the new text, the
    new positions, and the edited context, or None when the action cannot apply.
    """
    kind = action[0]
    at = positions[char_index]
    if kind == "invisible":
        cut = at if action[2] else at + 1
        edited = insert_invisible(text, at, action[1], action[2])
        moved = [spot + 1 if spot >= cut else spot for spot in positions]
        return edited, moved, edited[low : high + 1]
    if kind == "homoglyph":
        edited = swap_homoglyph(text, at, action[1])
        return edited, positions, edited[low:high]
    newline = text.find("\n", high)
    rest_of_line = text[high:] if newline < 0 else text[high:newline]
    closes_line = all(item.isspace() or unicodedata.category(item) == "Cf" for item in rest_of_line)
    wrapped = bidi_wrap(text[low:high], line_end=closes_line)
    if wrapped is None:
        return None
    piece, mapping = wrapped
    shift = len(piece) - (high - low)
    moved = []
    for spot in positions:
        if spot < low:
            moved.append(spot)
        elif spot < high:
            moved.append(low + mapping[spot - low])
        else:
            moved.append(spot + shift)
    return text[:low] + piece + text[high:], moved, piece


def bidi_coverage(text):
    """Share of displayed characters that are stored inside a right-to-left override."""
    depth = 0
    inside = 0
    total = 0
    for char in text:
        if char == RLO:
            depth += 1
        elif char == PDF:
            depth -= 1
        elif unicodedata.category(char) != "Cf" and not char.isspace():
            total += 1
            inside += depth > 0
    return inside / total if total else 0.0


def embedding_drift(context, edited_context, proxy, tokenizer):
    """Eq. 19: one minus the cosine of the mean input embeddings."""
    table = proxy.get_input_embeddings().weight

    def embed(piece):
        encoded = tokenizer(piece, add_special_tokens=False, return_tensors="pt")
        ids = encoded["input_ids"][0].to(table.device)
        if ids.numel() == 0:
            return torch.zeros(table.shape[-1], device=table.device, dtype=table.dtype)
        return table[ids].mean(dim=0)

    left = embed(context)
    right = embed(edited_context)
    if float(left.norm()) == 0.0 or float(right.norm()) == 0.0:
        return 0.0
    cosine = torch.nn.functional.cosine_similarity(left.unsqueeze(0), right.unsqueeze(0)).item()
    return 1.0 - cosine


def prepare_trace(response, proxy, tokenizer):
    """Proxy pass and HSIC scores. Shared across kappa values for one response."""
    _answer, answer_start, answer_end = find_answer(response)
    locked = locked_spans(response)
    offsets, hidden = read_hidden_states(response, proxy, tokenizer)
    answer_state = pool_answer_state(hidden, offsets, answer_start, answer_end)
    scores = hsic_score(hidden, answer_state)
    return {"locked": locked, "offsets": offsets, "scores": scores}


def protect_trace(response, proxy, tokenizer, bandit, kappa, rng, prepared=None, window=WINDOW):
    """Protect one teacher response. The edit log is private and is not for the auxiliary.

    Follows Algorithm 1: the trace is edited in place, one selected token at a
    time, so a later context can already hold an earlier edit. An invisible
    insert or a homoglyph swap changes the sampled character. A BiDi action
    wraps the whole n-gram context.
    """
    if prepared is None:
        prepared = prepare_trace(response, proxy, tokenizer)
    locked = prepared["locked"]
    offsets = prepared["offsets"]
    scores = prepared["scores"]
    targets = pick_targets(scores, offsets, locked, kappa)
    preserved = same_as(response)
    text = response
    positions = list(range(len(response)))
    edits = []
    for target in targets:
        window_start, window_end = context_window(offsets, target, n=window)
        window_end = min(window_end, len(response))
        candidates = [
            index
            for index in range(window_start, window_end)
            if response[index] in _EDITABLE
            and not _inside_locked(index, locked)
            and text[positions[index]] == response[index]
        ]
        if not candidates:
            continue
        char_index = candidates[_pick_index(rng, len(candidates))]
        char = response[char_index]
        spots = positions[window_start:window_end]
        low, high = atom_span(text, min(spots), max(spots) + 1)
        context = text[low:high]
        options = edit_options(char, context)
        if any(start < window_end and end > window_start for start, end in locked):
            options = [option for option in options if option[0] != "bidi"]
        if not options:
            continue
        arms = family_arms(options)
        for _try in range(3):
            arm = bandit.choose(char, arms)
            variants = [option for option in options if option[0] == arm[0]]
            action = variants[_pick_index(rng, len(variants))]
            applied = _apply(text, positions, char_index, low, high, action)
            if applied is None or not preserved(applied[0]):
                continue
            edited, moved, edited_context = applied
            reward = embedding_drift(context, edited_context, proxy, tokenizer)
            bandit.update(char, arm, reward)
            text, positions = edited, moved
            edits.append(
                {
                    "family": action[0],
                    "action": _action_name(action),
                    "char_index": char_index,
                    "char": char,
                    "window": [window_start, window_end],
                    "m_t": float(scores[target]),
                    "reward": float(reward),
                }
            )
            break
    log = {
        "kappa": kappa,
        "window": window,
        "n_tokens": len(offsets),
        "n_selected": len(targets),
        "n_edited": len(edits),
        "realized_ratio": (len(edits) / len(offsets)) if offsets else 0.0,
        "bidi_coverage": bidi_coverage(text),
        "edits": edits,
    }
    return text, log
