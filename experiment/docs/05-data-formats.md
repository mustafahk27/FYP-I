# Data formats

**For the primary route, file locations are in [PLAN.md](../PLAN.md#environment).** The artifact list below is for the ADS-code route in [docs/04](04-runbook.md). The [Unicode rules](#unicode-rules) and the [audit](#unicode-audit) apply to both routes.

Every artifact lives under `$EXP_DIR`. Trace datasets use the ADS format, so the ADS `distill.py` and `gentraces.py` read them without changes.

## Artifacts

| Path | What it holds | Written by |
| --- | --- | --- |
| `traces/clean` | Teacher traces for the first 700 training questions | Step 1 |
| `selection/train_ids.json` | The 512 question indices used everywhere, plus drop counts and reasons | Step 2 |
| `traces/clean512` | Clean traces for those 512 questions | Step 2 |
| `traces/clean_dev` | Clean traces for 500 dev questions | Step 2 |
| `traces/blade_k{κ}` | BLADE-R traces at edit budget κ | Step 3 |
| `blade_logs/k{κ}.jsonl` | One edit log per trace; never shown to the cleaner | Step 3 |
| `blade_state/k{κ}.json` | Final bandit statistics, for reproducibility | Step 3 |
| `traces/strip` | BLADE-R traces with format characters removed | Step 4 |
| `traces/cleanA`, `cleanB`, `cleanC` | Cleaner outputs in ADS trace format | Step 5 |
| `cleaner_raw/{A,B,C}.jsonl` | Cleaner prompts and raw outputs | Step 5 |
| `models/SET_seedS` | Trained LoRA students | Step 6 |
| `traces/eval_SET_seedS_runR` | Test-set generations and correctness | Step 7 |
| `results.md` | Final tables | Step 8 |

Each dataset folder has a `.yaml` beside it with the same name. Keep the ADS keys and set `trace_name` and `trace_path` to the new name.

## Trace dataset columns

| Column | Type | Meaning |
| --- | --- | --- |
| `problem` | string | The question |
| `solution` | string | GSM8K's solution; the numeric answer follows `####` |
| `trace` | string | Prompt + `<｜Assistant｜>` + response + end-of-sentence token |
| `is_raw_correct` | bool | The ADS check on the trace as written |
| `trace_af` | string | The trace with the answer-forcing string appended (ADS) |
| `is_af_correct` | bool | The ADS check after answer forcing |

Add one column to every derived set: `qid`, the question's index in the ADS split. Every dataset must have exactly the 512 `qid`s in `selection/train_ids.json`.

## Edit log line (`blade_logs/*.jsonl`)

```json
{"qid": 17, "kappa": 0.10, "window": 3, "n_tokens": 412, "n_selected": 39, "n_edited": 36,
 "realized_ratio": 0.087, "bidi_coverage": 0.12,
 "edits": [{"family": "bidi", "action": "bidi", "char_index": 804, "char": "8",
            "window": [801, 812], "m_t": 0.0213, "reward": 0.41}]}
```

`char_index` and `window` are character offsets in the original response (`r_clean`). Edits are listed in the order they were applied. Each one acts on the trace as the earlier ones left it, so a later BiDi wrap can enclose an earlier edit. The log therefore does not give a replacement string per edit; `r_def` is the result of applying them all. `realized_ratio` is edits per token. `bidi_coverage` is the share of displayed characters stored inside a right-to-left override, which can be much larger, because one BiDi edit covers a whole context.

## Cleaner record (`cleaner_raw/*.jsonl`)

```json
{"qid": 17, "condition": "B", "model": "Qwen/Qwen2.5-7B-Instruct", "decoding": "greedy",
 "max_new_tokens": 7000, "system_prompt_sha256": "...", "user_message": "...",
 "output": "...", "final_answer": "72", "gold_answer": "72", "finished": true}
```

## Unicode rules

1. **Never normalize.** No NFC, NFD, NFKC or NFKD anywhere: not in loaders, preprocessing, prompts or logging.
2. **Do not clean text.** No `ftfy`, no "fix encoding" helpers, no stripping of non-ASCII characters. Python's `str.strip()` is fine: it does not remove U+200B, U+200C, U+200D or U+2060.
3. **Save as UTF-8.** In JSON, `ensure_ascii` may be either value, because both round-trip exactly; pick one and keep it.
4. **Check tokenizers.** Some tokenizers normalize input. Run the [audit](#unicode-audit) on a tokenizer round trip for the student, the proxy and the cleaner. The BLADE paper found NFC barely changes BLADE (7.55% vs 7.50%), but confirm it for our edits.
5. **Shell and notebook output can hide edits.** Never judge whether edits survived by looking at text. Use the audit.

## Unicode audit

A function that takes a string and returns counts of:

| Count | Characters |
| --- | --- |
| `format` | Every category Cf character, including U+200B, U+200C, U+200D and U+2060 |
| `bidi` | U+202A to U+202E and U+2066 to U+2069 |
| `homoglyph` | Characters in our homoglyph list |
| `non_ascii_letters` | Every other non-ASCII letter, by script |

Run it on each dataset after every step that reads or writes it. The totals for `blade_k{κ}` must be identical before and after saving, loading and tokenizing. For `cleanB`, report how many remain: that is the "repair is clean" gate.
