"""Proxy hidden states and the HSIC target scores from the paper's Eq. 13."""

from dataclasses import dataclass

import torch


@dataclass
class TokenSpan:
    start: int
    end: int
    text: str
    special: bool = False


def _device(proxy):
    return proxy.get_input_embeddings().weight.device


def read_hidden_states(text, proxy, tokenizer):
    """One forward pass. Returns token spans and the last-layer states, shape (T, d)."""
    encoded = tokenizer(
        text,
        return_offsets_mapping=True,
        add_special_tokens=False,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"]
    offset_rows = encoded["offset_mapping"][0].tolist()
    ids = input_ids[0].tolist()
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    offsets = []
    for (start, end), token_id in zip(offset_rows, ids):
        special = token_id in special_ids or start == end
        offsets.append(TokenSpan(start, end, text[start:end], special))
    device = _device(proxy)
    kwargs = {
        "input_ids": input_ids.to(device),
        "output_hidden_states": True,
        "use_cache": False,
    }
    if encoded.get("attention_mask") is not None:
        kwargs["attention_mask"] = encoded["attention_mask"].to(device)
    with torch.no_grad():
        output = proxy(**kwargs)
    hidden = output.hidden_states[-1] if output.hidden_states is not None else output.last_hidden_state
    return offsets, hidden[0]


def pool_answer_state(hidden, offsets, start, end):
    """Mean of the token states that overlap the answer span."""
    chosen = [
        index
        for index, token in enumerate(offsets)
        if token.start < end and token.end > start
    ]
    if not chosen:
        return torch.zeros(hidden.shape[-1], device=hidden.device, dtype=hidden.dtype)
    return hidden[chosen].mean(dim=0)


def _grams(states):
    """Gaussian gram matrices, median bandwidth, one matrix per row of `states`."""
    width = states.shape[-1]
    diff = states[:, :, None] - states[:, None, :]
    upper = torch.triu_indices(width, width, offset=1, device=states.device)
    sigma = diff[:, upper[0], upper[1]].abs().median(dim=-1).values.clamp_min(1e-6)
    return torch.exp(-(diff ** 2) / (2 * sigma[:, None, None] ** 2))


def hsic_score(hidden, answer_state):
    """Eq. 13. One score per token. Identical states score above a shuffled copy."""
    width = answer_state.shape[0]
    if hidden.numel() == 0 or width < 2:
        return torch.zeros(hidden.shape[0], device=hidden.device, dtype=hidden.dtype)
    center = torch.eye(width, device=hidden.device, dtype=hidden.dtype) - 1.0 / width
    answer_gram = _grams(answer_state.reshape(1, -1))[0]
    centered = center @ answer_gram @ center
    scores = []
    batch = 8
    for start in range(0, hidden.shape[0], batch):
        grams = _grams(hidden[start : start + batch])
        scores.append((grams * centered).sum(dim=(-1, -2)) / (width - 1) ** 2)
    return torch.cat(scores)


def _overlaps(start, end, locked):
    return any(start < stop and end > begin for begin, stop in locked)


def pick_targets(scores, offsets, locked, kappa):
    """Top round(kappa x candidates) tokens, skipping locked, special, and whitespace."""
    candidates = []
    for index, token in enumerate(offsets):
        if token.special or not token.text.strip():
            continue
        if _overlaps(token.start, token.end, locked):
            continue
        candidates.append(index)
    if not candidates:
        return []
    keep = int(round(kappa * len(candidates)))
    keep = max(0, min(len(candidates), keep))
    ranked = sorted(candidates, key=lambda index: (-float(scores[index]), index))
    return sorted(ranked[:keep])
