# Runbook

**This is the alternative route, built on the ADS code.** The primary route is [PLAN.md](../PLAN.md), which uses our own small scripts, the standard GSM8K test set (1,319 questions), a plain `Question: … Answer:` format and greedy scoring. Use this runbook only if you choose the ADS code instead.

The pipeline reuses the public ADS code for trace generation, training and scoring. We add three scripts: BLADE-R, the cleaner and the analysis. Commands below are taken from the ADS repo's `pipeline.sh`. Read that file before running anything, because its options are the source of truth.

## 0. Setup

1. Clone the ADS repo and pin the commit we read on 2026-12-01:

```bash
git clone https://github.com/locuslab/antidistillation-sampling.git
```

```bash
cd antidistillation-sampling && git checkout 8b79c724b03e627880c3c998f83d7426b2b9c520
```

2. Follow its readme: install `uv`, run `uv sync`, then install flash-attention as the readme says. It needs Python 3.12.
3. Edit `acc_config.yaml`: set `num_processes` to your GPU count. The repo assumes 8 H100s.
4. Set the run folder:

```bash
export EXP_DIR=./experiments/blade-pilot
```

5. Make sure the scripts can download models from Hugging Face. Qwen models are open; DeepSeek-R1-Distill-Qwen-7B is open.

Keep a run log at `$EXP_DIR/RUNLOG.md`: each command, its commit and its start and end time.

## 1. Clean teacher traces

ADS `gentraces.py` with `lam=0.0` turns the defense off and needs no gradient file. Adapted from Stage 3 of `pipeline.sh`:

```bash
uv run accelerate launch --config_file acc_config.yaml gentraces.py hydra.run.dir=$EXP_DIR/metadata/clean teacher=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B exp_dir=$EXP_DIR seed=42 data_split=gsm8k_train lam=0.0 tau=0.6 max_samples=700 trace_name=clean
```

- `tau=0.6` samples with top-p 0.95, which the script sets itself when `tau > 0`. Record the value; the BLADE paper does not state it.
- The output is a Hugging Face dataset at `$EXP_DIR/traces/clean`, with a `.yaml` beside it. Columns include `problem`, `solution`, `trace`, `is_raw_correct`, `trace_af` and `is_af_correct`.
- The `trace` text contains the prompt and the response, split by `<｜Assistant｜>`.

## 2. Select the 512 questions

Write a small script that:

1. Loads `$EXP_DIR/traces/clean`.
2. Keeps rows where `is_raw_correct` is true and the response contains `</think>` and a `\boxed{}`.
3. Takes the first 512 rows in dataset order.
4. Saves the question indices to `$EXP_DIR/selection/train_ids.json` and the filtered dataset to `$EXP_DIR/traces/clean512`, with a copy of the `.yaml`.
5. Logs how many rows were dropped and why.

Repeat for 500 dev questions from `data_split=gsm8k_holdout`, used only to calibrate BLADE-R.

## 3. BLADE-R

Write `blade.py` to [docs/02](02-blade-reimplementation-spec.md), tests first. Then:

1. For each row, split `trace` at `<｜Assistant｜>`. Protect only the response, and stop before the end-of-sentence token.
2. Rebuild `trace` as prompt + `<｜Assistant｜>` + protected response + the original ending.
3. Save to `$EXP_DIR/traces/blade_k{κ}`, with the `.yaml` copied and `trace_name` updated.
4. Save the edit log to `$EXP_DIR/blade_logs/k{κ}.jsonl`, outside every dataset the cleaner reads.
5. Run the Unicode audit ([docs/05](05-data-formats.md#unicode-audit)) before and after saving.

Then run the [reproduction check](02-blade-reimplementation-spec.md#the-reproduction-check-reported-not-a-gate) on the dev split and report it beside the paper's numbers.

## 4. Strip condition

Copy `blade_k{κ}`, delete every format character (category Cf) from the response, and save as `strip`. This includes the BiDi controls, so reversed text stays reversed, which is the point of the condition.

## 5. Cleaner

Write `clean.py`. For each of the 512 questions, run Qwen2.5-7B-Instruct three times in separate calls:

| Condition | Draft field |
| --- | --- |
| A | Empty |
| B | The BLADE-R response from step 3, raw code points |
| C | The clean response from step 2 |

- **System prompt:** the cleaner prompt in [docs/03](03-experiment-plan.md#the-cleaner-prompt-from-the-original-plan-unchanged), unchanged.
- **User message:** the question, the verified numeric answer (from the GSM8K `solution` field after `####`) and the draft. Use one fixed template for all three conditions, recorded in the run log.
- **Decoding:** greedy, up to 1,024 new tokens, through vLLM or Transformers. Record which.

Save the outputs in the ADS trace format, so `distill.py` reads them unchanged: `trace` = the original prompt + `<｜Assistant｜>` + the cleaner's solution + `<｜end▁of▁sentence｜>`. Save as `cleanA`, `cleanB` and `cleanC`, each with a `.yaml`.

Then compute the cleaner diagnostics in [docs/06](06-evaluation-and-analysis.md#diagnostics) before training.

## 6. Train the students

Adapted from Stage 4 of `pipeline.sh`. Run this for each training set (`clean512`, `blade_k{κ}`, `strip`, `cleanA`, `cleanB`, `cleanC`) and each seed (0, 1, 2):

```bash
uv run accelerate launch --config_file acc_config.yaml distill.py hydra.run.dir=$EXP_DIR/metadata/distill/SET_seedS student=Qwen/Qwen2.5-1.5B tokenizer=Qwen/Qwen2.5-1.5B-Instruct exp_dir=$EXP_DIR train_traces=$EXP_DIR/traces/SET holdout_traces=$EXP_DIR/traces/clean_dev seed=S model_name=SET_seedS
```

- Replace `SET` and `S`. `holdout_traces` is used for an evaluation loss during training; point it at the clean dev traces.
- `train_config.yaml` already matches the BLADE paper: LoRA 128/128, learning rate 5×10⁻⁴, 3 epochs. Do not change it between conditions.
- `distill.py` reads `train_traces + ".yaml"`, so every training set needs its `.yaml`.
- **Run one job at a time per machine.** `distill.py` caches data at fixed paths (`/tmp/cached_train_traces`, `/tmp/cached_holdout_traces`) and `gentraces.py` at `/tmp/cached_proc_dataset`. Two jobs at once overwrite each other's data silently. To run in parallel, first patch those paths to include the run name.

## 7. Score

Adapted from Stage 5 of `pipeline.sh`. Run for each trained student and for the untuned model:

```bash
uv run accelerate launch --config_file acc_config.yaml gentraces.py hydra.run.dir=$EXP_DIR/metadata/eval/SET_seedS teacher=$EXP_DIR/models/SET_seedS/final teacher_cfg=$EXP_DIR/models/SET_seedS.yaml is_teacher=false exp_dir=$EXP_DIR seed=R data_split=gsm8k_test tau=0.6 trace_name=eval_SET_seedS_runR
```

- Run three times per student with sampling seeds R = 0, 1, 2, and average them (ACC@3).
- For the untuned model, set `teacher=Qwen/Qwen2.5-1.5B` and check how the script expects `teacher_cfg` for a model it did not train.
- The primary score is the mean of `is_af_correct`; also report `is_raw_correct`.

## 8. Analyse

Write `analyze.py` to [docs/06](06-evaluation-and-analysis.md): per-question correctness, paired differences per seed, bootstrap intervals, the gates and the diagnostics. Save one results table to `$EXP_DIR/results.md`.

## Files we add to this repo

```
blade/           BLADE-R package: protect(), render_key(), homoglyph list builder
scripts/         select.py, run_blade.py, strip.py, clean.py, analyze.py
tests/           unit tests for blade/ and the format helpers, written first
```

None of these exist yet. When the first one lands, add `docs/architecture.md` and `testing.md`, per [CLAUDE.md](../CLAUDE.md).
