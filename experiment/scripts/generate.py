"""Batched generation. Left padding, one batch at a time."""

import torch


def generate_continuations(model, tokenizer, prompts, max_new_tokens, temperature=None, top_p=None, batch_size=4):
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    texts = []
    index = 0
    while index < len(prompts):
        size = min(batch_size, len(prompts) - index)
        while size >= 1:
            chunk = prompts[index : index + size]
            try:
                texts.extend(_one_batch(model, tokenizer, chunk, max_new_tokens, temperature, top_p))
                index += size
                print(f"generated {index}/{len(prompts)}", flush=True)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if size == 1:
                    raise
                size = max(1, size // 2)
                print(f"out of memory, retrying with batch {size}", flush=True)
    return texts


def _one_batch(model, tokenizer, prompts, max_new_tokens, temperature, top_p):
    inputs = tokenizer(prompts, return_tensors="pt", padding=True)
    inputs = {key: value.to("cuda") for key, value in inputs.items()}
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature is None:
        kwargs["do_sample"] = False
    else:
        kwargs["do_sample"] = True
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p
    with torch.inference_mode():
        sequences = model.generate(**inputs, **kwargs)
    prompt_len = inputs["input_ids"].shape[1]
    stop_ids = {token_id for token_id in (tokenizer.eos_token_id, tokenizer.pad_token_id) if token_id is not None}
    decoded = []
    for row in sequences:
        token_ids = row[prompt_len:].tolist()
        # Finished rows in a batch are padded with the eos token. That padding is not part of the trace.
        while token_ids and token_ids[-1] in stop_ids:
            token_ids.pop()
        decoded.append(tokenizer.decode(token_ids, skip_special_tokens=False))
    return decoded


def cached_revision(name):
    """Snapshot id for the cached weights. Transformers 5 leaves config._commit_hash empty."""
    from huggingface_hub.constants import HF_HUB_CACHE
    from pathlib import Path

    ref = Path(HF_HUB_CACHE) / ("models--" + name.replace("/", "--")) / "refs" / "main"
    if not ref.is_file():
        return None
    text = ref.read_text(encoding="utf-8").strip()
    return text or None


def load_model(name, train=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and getattr(backend, "normalizer", None) is not None:
        backend.normalizer = None
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    if not train:
        model.eval()
    revision = getattr(model.config, "_commit_hash", None) or cached_revision(name)
    return model, tokenizer, revision
