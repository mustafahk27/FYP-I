# Testing

From the repo root, with the virtualenv created by `uv`:

```
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m pytest tests -q
```

`torch` is pinned to the CUDA 12.4 wheel. `requirements.txt` names that index. The unit tests do not need a GPU: they use a fake proxy and a fake tokenizer.

On macOS or Linux the same steps are:

```
python3 -m venv .venv
.venv/bin/pip install torch numpy pytest python-bidi
.venv/bin/python -m pytest tests -q
```

The tests cover answer extraction, locked spans, HSIC, target selection, each edit family, the confusable filter, the bandit, `protect_trace` (same seed, edit ratio, `<think>` tags, nested BiDi wraps, the edit log), a JSONL code-point round trip, LaTeX answers in `same_number`, `render_repair` recovering a protected trace exactly, and `render_repair` undoing a line stored the way the paper's Figure 16 stores it (a space inside its own wrap at the line's end). `tests/test_script_helpers.py` covers the script helpers in `scripts/common.py`: the end-of-text token on training targets and that no target is cut, that adapters and score files from the earlier 2,048-token cut are not reused, the cut at the next `Question:` or `[Question]` before scoring, the κ choice (`pick_kappa`: lowest Raw on dev, ties to the smaller budget), the B − A verdict (`consistent_gain`: positive in every seed), the M6 student list (`m6_sets`: Huzaifa's four sets unless extras are asked for), an analysis that reports only comparisons whose students exist, needs only A and B, and lists Huzaifa's other students that were not run (`not_run`), reports a student at the seeds it was scored at (`seeds_present`, `shared_seeds`), the M4 report keeping its hand-added notes (`keep_hand_notes`), split testing (three parts merged equal one run with all three tries; `merge_parts` refuses a missing or repeated try, other questions, other weights or another revision; the runner uploads and fetches students safely), the M6 plan (`m6_plan`: one chain per student and seed, split by set and seed, finished students skipped), the Modal runner's `aux` (16 questions a batch) and `m6` steps, the training seed set before LoRA's weights are made, the helper-output check (`check_aux.inspect`), the report's Unicode line saying "not checked here" when the audit file is missing, BLADE-R refusing to resume from rows made with another window or without their edit log (`s3_protect.resume_problem`), `--kappas` and `--conditions`, the runner's `protect` step and its per-set helper-file check, its helper files kept on the volume and its credit checks, the samples per question in the score tag (three, ACC@3, on the dev check and the test set), and the 7,000-token generation limit for scoring and the auxiliary (the teacher's 2,048 stays as the traces were made). It also checks that every script imports `common` before `blade_r`, since `common` is what puts the repo root on the path. `tests/test_modal_budget.py` covers `scripts/modal_budget.py`: the credit left from Modal's billing JSON (checked against a real month that went $3.79 over), the choice of account that keeps the $5 margin, and the job estimates. `tests/test_bandit.py` and `tests/test_protect.py` pin the default bandit values and context window that the assumptions table records.

## The independent rendering check

`render_key` is BLADE-R's own model of what a reader sees, so it cannot be the only judge of whether an edit keeps the display. `tests/_oracle.py` asks `python-bidi` (the Rust `unicode-bidi` crate, a full implementation of the Unicode Bidirectional Algorithm) for the displayed order instead. `tests/test_oracle.py` and one test in `tests/test_protect.py` use it. They are skipped if `python-bidi` is not installed, so install it.

`unicode-bidi` reorders characters but leaves bracket mirroring to the renderer. The oracle therefore also reports any bracket that sits at a right-to-left level, where a renderer would flip it. A passing test needs the right order and no flipped bracket.

The expected strings for the BiDi forms in `tests/test_edits.py` are copied from the BLADE paper's Figure 16.

Do not judge whether an edit survived by looking at printed text. Use `blade_r.render.unicode_audit`.

Apart from those two helpers, the experiment scripts under `scripts/` are not part of this unit run. They need the GPU and write under `data/`, `models/`, and `outputs/`.
