# Architecture

What is in the tree after the BLADE-R library landed. Experiment scripts are not here yet.

## Modules

`blade_r/` is our reimplementation. It protects one finished teacher response. It does not see the gold answer or the question.

| Module | Role |
| --- | --- |
| `answer.py` | `find_answer` (last `\boxed{}`, else the last number), `is_boxed`, and `locked_spans` (the `<think>` and `</think>` tags only). `same_number` is the numeric comparison used everywhere else. |
| `scoring.py` | One proxy forward pass (`read_hidden_states`), mean-pool the answer tokens, HSIC scores (Eq. 13), and `pick_targets` (top κ% of editable tokens). |
| `edits.py` | Invisible inserts, homoglyph swaps, `bidi_wrap`, `atom_span`, and `load_confusables` from `blade_r/data/confusables.txt` (Unicode 18.0.0). |
| `render.py` | `render_key`, `same_as` and `looks_same`. `displayed_text` is what a reader sees, worked out line by line: white space stored last on a line is shown at the line's end (Unicode rule L1), and a line it cannot model only loses its format characters. `render_repair` is the Render baseline: the displayed text with look-alikes mapped back. It also undoes the paper's Figure 16 trace (`docs/paper/`), which `render_key` rejects. `unicode_audit` counts format characters, BiDi controls, homoglyphs, and other non-ASCII letters. |
| `bandit.py` | `EditBandit` keeps per-character counts and mean rewards across traces, one arm per edit family (`family_arms`). `embedding_drift` lives in `protect.py`. |
| `protect.py` | `context_window` and `protect_trace` (Algorithm 1). Edits are applied to the running trace one at a time, so they can nest. |
| `io.py` | JSONL read and write with UTF-8 and no Unicode normalization. |

## Data flow inside one call

```
response
  -> find_answer / locked_spans
  -> proxy last-layer states
  -> HSIC against the pooled answer state
  -> top κ% tokens, in token order
  -> for each token, on the trace as edited so far:
       take its n-gram context, widened to hold any earlier wrap whole
       pick a random editable character in it
       the bandit picks a family, then a random variant in it (up to 3 tries)
       keep it only if the display and the extracted answer are unchanged
       reward the bandit with the context's embedding drift
  -> r_def and a private edit log
```

The edit log is not an input to the auxiliary model. Callers write it under `outputs/edit_logs/`, which is git-ignored.

## The three edits

| Edit | What it writes |
| --- | --- |
| Invisible insert | One of U+200B, U+200C, U+200D, U+2060 before or after the sampled character |
| Homoglyph swap | A non-ASCII, left-to-right character that confusables.txt lists for the sampled character, or for a digit a fullwidth or mathematical digit of the same value |
| BiDi wrap | The whole context, stored reversed: `RLI RLO <reversed> PDF PDI` |

`bidi_wrap` has four rules beyond plain reversal. Each one keeps the display unchanged:

1. A bracket or other mirrored character goes into `LRI <char> PDI`. Renderers flip brackets inside right-to-left text.
2. A newline stays outside every wrap. A paragraph break ends all direction controls.
3. An earlier wrap inside the context is kept whole. The line becomes one outer override whose pieces are in reverse order, with each earlier wrap inside `LRI ... PDI`.
4. Where a wrap closes a line, its leading white space stays in front of it. Renderers move white space that is stored last on a line to the line's end.

Rules 1 and 3 are the forms the paper prints in Figure 16. Rules 2 and 4 come from the Unicode Bidirectional Algorithm.

## How the display is checked

`render_key` works out the displayed order for the control forms above, drops format characters, and maps look-alikes to their prototype. It returns `None` for anything it cannot model, and `same_as` then rejects the edit. `same_as` also reads the answer from the stored string. It has to be the same string or the same number, and a boxed answer has to stay boxed. `same_number` also reads LaTeX answers such as `15 \text{ glasses}`, `\$18` and `\frac{3}{2}`. A look-alike digit passes, because it still parses as that digit; an invisible character or reversed digits inside the answer do not.

`render_key` is our own model, so the tests also check the display against `python-bidi`. See [testing.md](../testing.md).

## Scripts

`scripts/` runs PLAN.md. `data/`, `models/`, and `outputs/` are git-ignored. `results/` is committed.

| Script | PLAN step |
| --- | --- |
| `s1_make_splits.py` | 700 train candidates and 500 dev questions, seed 0 |
| `s2_teacher_traces.py` | DeepSeek-R1-Distill-Qwen-7B traces; first 512 correct ones |
| `s3_protect.py` | BLADE-R at 3%, 5%, 10% (`--kappas` picks some). Scores each trace once and reuses them. `--window` sets the context size in tokens (default 3). Resumes from `data/protected_k*.jsonl`, but refuses rows made with another window or without their edit log (`resume_problem`) |
| `run_gate.py` | The reproduction check: seed-0 Clean, Raw, and Strip students, scored on dev and set beside the paper's numbers. Nothing passes or fails. It picks the κ whose Raw student scores lowest (`common.pick_kappa`). `--skip-strip` leaves the optional Strip students out. Rewriting `results/m4.md` keeps anything added by hand below its `---` line (`common.keep_hand_notes`) |
| `s4_auxiliary.py` | Conditions A, B, and C from Qwen2.5-7B-Instruct (`--conditions` picks some; A and C do not read the protected draft). `--kappa` overrides the reproduction check's choice |
| `s5_train_student.py` | Qwen2.5-1.5B LoRA. Effective batch 16. Each row is trained whole, never cut, and ends with the end-of-text token (`common.target_ids`). `train_meta.json` records `training: full_length` (`common.TRAINING`); an existing adapter without it stops the script instead of being reused (`common.adapter_is_current`). Sets: A, B, C, clean, raw_k, strip_k, render_k (`render_repair`). The seed is set (`transformers.set_seed`) before the LoRA adapter is created, since PEFT draws LoRA's starting weights then; without it a seed did not reproduce its student |
| `s6_evaluate.py` | ACC@k on dev or on the 1,319 test questions: temperature 0.6, top-p 0.95, `--samples` k samples with shared seeds 0, 1, 2 (default 3, the paper's ACC@3; `run_gate.py` passes `common.GATE_SAMPLES`, also 3), the count in each row's decoding tag (`common.decoding_tag`), up to 7,000 new tokens each (`common.MAX_NEW_TOKENS`, which `s4_auxiliary.py` also uses). Each output is cut at the first `\n[Question]` or `\nQuestion:` (`common.cut_at_next_question`) before the answer is read. Score files made with other decoding, or from a student trained another way, are redone (`common.scores_are_current`); it refuses to score an adapter not trained as `full_length`. Also scores each output as displayed (`correct_shown`), which no verdict uses. Batch 32, and the generator halves the batch if the GPU runs out of memory. `--sample-seeds` runs only some tries and writes each as a part file under `outputs/scores/<split>/parts/`, recording the student's weights (`common.adapter_sha`) and the base model revision; rows for whole runs and parts are built by the same functions (`common.sample_record`, `question_rows`, `part_rows`) |
| `merge_scores.py` | Joins the three parts of a split test into the score file a whole run writes (`common.merge_parts`); refuses parts with a missing or repeated try, different questions, decoding, training, student weights or model revision |
| `s7_analyze.py` | Huzaifa's comparisons first (B − A primary, B − Raw, C − A), per seed with bootstrap intervals, and the verdict: B − A positive in every seed (`common.consistent_gain`). Needs A and B at all three seeds (`REQUIRED`); C, Raw and the untuned model are reported when scored and otherwise listed as not run (`not_run`). A student scored at some seeds only is reported at those (`seeds_present`), and each comparison uses the seeds both sides have (`shared_seeds`), marked in the table. Then the secondary "can BLADE-R be undone?" table and the checks (Unicode preserved, draft use), which do not change the verdict |
| `run_m6.py` | M6 on one machine: trains the students at seeds 0, 1, 2 (`common.m6_sets`: Huzaifa's A, B, C and Raw at the chosen κ; `--extras` adds Clean, Strip and Render), scores each and the untuned model on the 1,319 test questions, then runs `s7_analyze.py` |
| `check_aux.py` | Run locally after the helper: lists, for A, B and C, wrong final answers, outputs with no `Final answer:` line (cut off or looping), empty and very long outputs, hidden characters copied from BLADE-R's draft, and copied `<think>` tags. Writes `results/aux_check.md`. Changes nothing |
| `modal_budget.py` | Keeps each Modal account inside its $30 monthly free credit: reads `modal billing summary --json` per profile in `~/.modal.toml` (`credit_left`), estimates each job (`ESTIMATES`), refuses a job that would leave less than `MARGIN` ($5) (`check_before`), and switches to the account with the most credit left (`pick --need`, `choose`). `status` prints every account |
| `modal_run.py` | Runs the experiment on Modal A100 40 GB GPUs with the scripts unchanged: a copy of the repo per step, with `models/`, `outputs/`, the helper's `data/aux_*.jsonl` and the Hugging Face cache on the account's volume `blade-r`. Steps: `check`; `protect` (`s3_protect.py --window --kappas`, protected files linked into the volume without being replaced from the image, then copied here); `aux` (`s4_auxiliary.py --kappa --batch-size 16 --conditions`, then the A/B/C files copied here); `m6` (`common.m6_plan`: one train-then-score chain per student and seed on test, plus untuned; `--sets`, `--seeds`, `--no-untuned` pick a part; students already scored here are skipped; each score file is copied here when done); `train`/`score` with `--seed` and `--split`; `--step train` copies the trained student here (`_download_student`, into the existing `models/` folder) and `--step score --sample-seeds k` uploads it to the scoring account first (`_upload_student`), runs one chain per try and copies each part file here; `gate`/`report` for the M4 check. Before a step it calls `modal_budget.check_before` with the step's estimated cost, and while it runs `watch` stops the run if the account's credit falls below the margin. The analysis runs locally. See `docs/modal.md` |

Generation uses transformers. Every tokenizer normalizer is turned off before use. The recorded model revision is `config._commit_hash` when transformers sets it, and otherwise the Hugging Face cache snapshot in `refs/main`. The student loss is masked so it falls on the solution text only, and the training order is the question order. Warmup is 3% of optimizer steps. Transformers 5 takes that fraction as `warmup_steps=0.03`.
