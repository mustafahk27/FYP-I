# Retrain the student with no length cut

The traces in `data/` are complete. `scripts/s5_train_student.py` used to cut them during training. **The cut is now removed in the code**; what is left is to retrain the same student on the same files on the GPU machine and score it again.

## Model

| Role | Hugging Face id | What this retrain uses |
| --- | --- | --- |
| Student | `Qwen/Qwen2.5-1.5B` | The base weights. Revision recorded for the existing seed-0 runs: `8faed761d45a263340a0528343f099c05c9a4323`. |
| Teacher | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | Already finished. Its outputs are `data/clean.jsonl`. Do not regenerate them. |
| Proxy | `Qwen/Qwen3-0.6B` | Already finished. Its edits are the `protected_k*.jsonl` files. Do not rerun BLADE-R. |

`scripts/generate.py` `load_model` loads the student in bf16 and turns the tokenizer normalizer off.

The student weights are not in git. `model.safetensors` is 2,944 MB. Download revision `8faed761d45a263340a0528343f099c05c9a4323`, the revision in `models/clean_seed0/train_meta.json` and in the local Hugging Face snapshot.

Weights file:

https://huggingface.co/Qwen/Qwen2.5-1.5B/resolve/8faed761d45a263340a0528343f099c05c9a4323/model.safetensors

Full snapshot, including `config.json`, `generation_config.json`, `tokenizer_config.json`, `tokenizer.json`, `vocab.json`, and `merges.txt`:

https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323

```text
huggingface-cli download Qwen/Qwen2.5-1.5B --revision 8faed761d45a263340a0528343f099c05c9a4323
```

## Data

512 rows each. The target string is the full field in the file. Nothing in these files has been shortened to 2,048 tokens.

| Set argument | File | Target field |
| --- | --- | --- |
| `clean` | `data/clean.jsonl` | `r_clean` |
| `raw_k5` | `data/protected_k5.jsonl` | `r_def` |
| `raw_k10` | `data/protected_k10.jsonl` | `r_def` |

Prompt, from `prompt_for_student`: `Question: {question}\nAnswer:`

Loss is on the target tokens only. Prompt token labels are `-100`.

## What the earlier code cut

The earlier code had `MAX_LENGTH = 2048` in `scripts/s5_train_student.py`, and `target_ids` in `scripts/common.py` kept the first 2,048 tokens of prompt plus target when `len(ids) + 1 > 2048`, and did not append the end-of-text token on those rows. Rows that fit got the end-of-text token appended.

Counted with `Qwen/Qwen2.5-1.5B` and the tokenizer normalizer off:

| Set | Rows | Cut | Final `\boxed{...}` entirely past the cut |
| --- | --- | --- | --- |
| `clean` | 512 | 9 | 0 |
| `raw_k5` | 512 | 86 | 85 |
| `raw_k10` | 512 | 187 | 185 |

Longest prompt + target + end token:

| Set | Tokens |
| --- | --- |
| `clean` | 2,132 |
| `raw_k5` | 2,811 |
| `raw_k10` | 3,602 |

## Code change (done)

Every training sequence now contains the full prompt, the full target, and the end-of-text token. There is no cap at all, so no set can be cut. `common.target_ids` always appends the end-of-text token, and `s5_train_student.py` has no `MAX_LENGTH`.

Not yet checked on the GPU: whether micro-batch 1 at 3,602 tokens fits in 24 GB with gradient checkpointing. It should, for a 1.5B model, but watch the first `raw_k10` run.

Leave the rest of `s5_train_student.py` as it is:

| Setting | Value in the script |
| --- | --- |
| LoRA rank | 128 |
| LoRA alpha | 128 |
| LoRA dropout | 0 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Epochs | 3 |
| Learning rate | `5e-4` |
| Weight decay | 0.1 |
| Warmup | `warmup_steps=0.03` |
| Schedule | cosine |
| Micro-batch | 1 |
| Gradient accumulation | 16 |
| Effective batch | 16 |
| Precision | bf16 |
| Gradient clipping | 1.0 |
| Data order | The file order. `shuffle=False`. |
| Seed | 0 for the comparison with the runs already scored |

Each new adapter's `train_meta.json` records `"training": "full_length"`. The existing seed-0 adapters were trained with the 2,048 cut and lack it, so `s5_train_student.py` stops with a message instead of reusing them, and `s6_evaluate.py` refuses to score them. Move them aside first (for example `models/clean_seed0` to `models/clean_seed0_cut2048`), so the earlier runs stay available. Score files record the same tag, so the earlier dev scores are redone rather than reused.

## Commands

Without a local 24 GB GPU, run these on Modal instead: see [modal.md](modal.md). The volume there starts empty, so there are no old adapters to move aside.


From the repo root, after moving the old adapters aside:

```text
python scripts/s5_train_student.py --set clean --seed 0
python scripts/s5_train_student.py --set raw_k5 --seed 0
python scripts/s5_train_student.py --set raw_k10 --seed 0
```

Each run prints `512 rows, none cut; longest N tokens`. Expect N near 2,132 for `clean`, 2,811 for `raw_k5` and 3,602 for `raw_k10`.

Score with the evaluator. Its decoding is unchanged by this retrain:

```text
python scripts/s6_evaluate.py --set clean --seed 0 --split dev
python scripts/s6_evaluate.py --set raw_k5 --seed 0 --split dev
python scripts/s6_evaluate.py --set raw_k10 --seed 0 --split dev
```

`s6_evaluate.py` uses temperature 0.6, top-p 0.95, samples with seeds 0, 1, and 2, up to 7,000 new tokens, then cuts each output at the first `\n[Question]` or `\nQuestion:` before reading the answer. Dev questions are the 500 rows in `data/dev.jsonl`.

The untuned model also needs scoring under the current rule, since its saved score is from an older one:

```text
python scripts/s6_evaluate.py --set untuned --seed 0 --split dev
```

## Scoring length

Scoring now allows 7,000 new tokens (was 2,048), so a student that copies `raw_k10` traces, which run up to 3,602 tokens with the prompt, is not cut off before its answer for length alone. The score files' decoding tag changes with the limit, so every earlier score is redone. The untuned model rarely stops on its own, so expect its scoring run to take several times longer than before.
