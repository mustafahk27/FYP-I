# Running the experiment on Modal

There is no 24 GB GPU here, and an RTX 3070 (8 GB) is too small for training at the plan's settings. `scripts/modal_run.py` runs the same scripts, unchanged, on Modal A100 40 GB GPUs (`--gpu` picks another). The Clean student was trained on an A10G before the switch; the other students train on an A100.

## Setup, once

```text
pip install modal
python -m modal setup
```

Set a spending limit in the Modal dashboard as well; the runner itself does not stop on cost.

## Prices and budget

Modal's pricing page (read 2026-12-04): A10 $0.99 an hour, L4 $0.74, A100 40 GB $2.19, A100 80 GB $2.69, H100 $4.29. CPU and memory are billed on top but are small next to the GPU. The Starter plan includes $30 of compute a month. Volumes: 1 TiB a month free.

The M4 reproduction check is 4 training runs and 5 scoring runs on the 500 dev questions (Clean, Raw at 3%, 5%, 10%, then untuned), three samples per question (ACC@3), 48 batches of 32 per model.

Measured 2026-12-04:

| Step | GPU | Time | Cost |
| --- | --- | --- | --- |
| Train Clean | A10G | 11.8 min | $0.19 |
| Train Raw 3%, 5%, 10% | A100 40 GB | 12.3, 12.5, 13.2 min | about $0.46 each |
| Score Clean, per batch of 32 | A100 40 GB | about 2.3 min | about $4 for 48 batches |
| Score untuned, per batch of 32 | A100 40 GB | about 9 min (every batch runs to 7,000 tokens) | about $16 for 48 batches |

Training is no faster on the A100 than on the A10G (about 7.5 s per step), so train on the A10G (`--gpu A10G --price-per-hour 0.99`). A batch ends only when its longest answer ends, so a model that rarely stops costs the most to score.

## Commands

From the repo root. Every step checks the active account's free credit first (see below).

```text
python scripts/modal_budget.py status                 # credit left on every account
python scripts/modal_budget.py pick --need 20         # switch to the account with the most
python -m modal run scripts/modal_run.py --step check
python -m modal run scripts/modal_run.py --step aux   # the helper writes A, B, C
python -m modal run scripts/modal_run.py --step m6 --sets A --no-untuned
python -m modal run scripts/modal_run.py --step m6 --sets raw_k10 --seeds 0,1,2
.venv/bin/python scripts/check_aux.py                 # read the helper's output before training on it
.venv/bin/python scripts/s7_analyze.py                # on this machine, no GPU
```

Long steps need this machine awake and online the whole time: start them as `caffeinate -i python -m modal run --detach scripts/modal_run.py ...`. `caffeinate` keeps the Mac from sleeping; `--detach` keeps the GPU work running if the connection drops (the copies back to this machine and the credit watch then stop, so copy the files with `modal volume get` and rely on the spend limit).

- `check`: tests and a GPU check. Nothing is trained.
- `protect`: BLADE-R (`s3_protect.py --window <n> --kappas <list>`, default window 3, κ 0.10) on the 512 teacher traces, using the 0.6B proxy on the GPU. `data/protected_k*.jsonl` are linked into the volume like the helper's files, but a copy in the image only seeds an empty volume and never replaces the volume's own file. `s3_protect.py` refuses to resume from rows made with another window, or rows without their edit log. When the step ends, the protected file, its edit log, the bandit state and `outputs/unicode_audit.json` are copied here, and `results/m3.md` is brought back. Not yet timed.
- `aux --conditions A,C`: only the conditions named. A and C do not read the protected draft, so they can be written while the window is still open.
- `aux`: `s4_auxiliary.py --kappa 0.1 --batch-size 16` (`--aux-batch`): Qwen2.5-7B-Instruct writes A, B and C for the 512 questions. The three files (`data/aux_A.jsonl`, `aux_B.jsonl`, `aux_C.jsonl`) are linked into the volume, so they survive the container, and the helper saves after every batch, so a stopped run continues where it stopped. When the step ends they are copied to this machine's `data/`, with `outputs/aux_diagnostics.json`; `results/m5.md` is brought back too.
- `m6`: one chain per student and seed (train, then score on the 1,319 test questions), plus the untuned model on test, at most `--parallel` (default 5) at a time. Without options: Huzaifa's A, B, C and Raw at κ 10% (`--kappa`), seeds 0, 1, 2, and the untuned model. `--sets A,B`, `--seeds 0,1` and `--no-untuned` pick a part, to split the work across accounts; `--extras` adds Clean, Strip and Render. Each finished score file is copied to this machine's `outputs/scores/test/` straight away, and students already scored here are skipped. A, B and C need the helper's files in this machine's `data/` (the step refuses otherwise); they reach a new account's volume through the image.
- `train` / `score`: one set, ACC@3. `--seed` (default 0) and, for `score`, `--split dev|test` (default dev).
- `gate` and `report`: the M4 reproduction check, already done (`results/m4.md`).
- The analysis needs no GPU: run `s7_analyze.py` here, once every test score is in `outputs/scores/test/`.

`--gpu` picks another GPU type, for example `--gpu A10G --price-per-hour 0.99`.

## Accounts and credit

Every Modal account (a profile in `~/.modal.toml`) gets $30 of free credit a month, and every account has a card on file, so **anything past the credit is charged**. `scripts/modal_budget.py` reads each account's usage (`modal billing summary --json`) and works out the credit left: $30 less what the free storage and egress allowances do not cover.

- **Before a step:** `modal_run.py` adds up the step's estimated cost (`modal_budget.ESTIMATES`, about 1.5 times what was measured, or a cautious guess) and refuses to start unless the active account keeps a $5 margin (`MARGIN`) after it. Then switch with `modal_budget.py pick --need <dollars>`, or run a smaller part (`--sets`, `--seeds`).
- **While it runs:** every 3 minutes it reads the credit again and stops the whole run if the account is below the margin.
- **Hard stop, set by hand once per account:** Modal dashboard, Settings, Usage and Billing, spend limit $0. Modal then stops work itself before charging the card. The checks above depend on Modal's billing figures, which may lag; the spend limit does not.

Estimated costs per step (dollars, the guard's figures): train a student 1, score a student on test 6, score the untuned model on test 20 (it never stops, so every answer runs to 7,000 tokens), helper A/B/C 20 (not yet measured), score on dev 3.

## Split tests: one test on three accounts

A Raw test (about $28) or the untuned test (about $41) costs more than one account's usable credit ($25). The test's 3 tries (sampling seeds 0, 1, 2) are independent, so each runs on its own account and the parts are joined afterwards.

```text
# 1. Train once, on one account; the student (about 600 MB) is copied to this machine.
MODAL_PROFILE=<A> python -m modal run scripts/modal_run.py --step train --set raw_k10 --seed 0
# 2. One try per account; the student is uploaded from this machine before scoring.
MODAL_PROFILE=<A> python -m modal run scripts/modal_run.py --step score --set raw_k10 --seed 0 --split test --sample-seeds 0
MODAL_PROFILE=<B> python -m modal run scripts/modal_run.py --step score --set raw_k10 --seed 0 --split test --sample-seeds 1
MODAL_PROFILE=<C> python -m modal run scripts/modal_run.py --step score --set raw_k10 --seed 0 --split test --sample-seeds 2
# 3. Join, on this machine.
.venv/bin/python scripts/merge_scores.py --set raw_k10 --seed 0 --split test
```

The untuned model has no student to copy: run step 2 with `--set untuned`.

Why the joined file equals a whole run:

- `s6_evaluate.py` reseeds the generator (`torch.manual_seed`) before each try, so a try run alone draws what it draws inside a whole run (same model, prompts, batch size and order).
- The whole run and every part build their rows with the same functions (`common.sample_record`, `question_rows`, `part_rows`); a test checks that three parts merged equal one run with all three tries.
- The student is trained once and the same weights are uploaded to every scoring account. Each part records the weights' sha256 (`adapter_sha`) and the base model revision. `merge_scores.py` (`common.merge_parts`) refuses to join parts with a missing or repeated try, different questions, decoding, training, weights or revision.
- Retraining with the same seed on another account would give nearly but not exactly the same weights (GPU arithmetic is not bit-exact), which is why the student is copied instead.

As in any run, if the GPU runs out of memory the generator halves the batch, which changes how questions are grouped and so the random draws; the result stays a valid ACC@3 but not an identical one.

**One run per account at a time.** Each run checks its own estimate against the account's credit, not the other runs', so two runs on one account could together pass the margin. Different accounts are independent; the Starter plan allows 10 GPUs at once per account.

Each account has its own volume, so models are downloaded once per account and adapters stay on the account that trained them. Score files and the helper's files are copied to this machine, so nothing needed later is left behind on an account. To continue the helper on another account after a stop, first copy its partial files here: `MODAL_PROFILE=<old account> modal volume get --force blade-r data/aux_A.jsonl data/aux_A.jsonl` (and B, C).

## Where things are kept

The Modal volume `blade-r` holds `models/`, `outputs/` and the Hugging Face cache (`hf/`). The models download once and stay there. To fetch a score file:

```text
python -m modal volume get blade-r outputs/scores/dev/clean_seed0.jsonl outputs/scores/dev/
```
