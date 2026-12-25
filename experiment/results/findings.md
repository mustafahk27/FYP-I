# Findings: does cleaning a protected teacher trace help the student?

Run 2026-12-05 and 2026-12-06 on Modal (A100 40 GB), on `main`. The official tables are in
[RESULTS.md](RESULTS.md) (written by `scripts/s7_analyze.py`); the plain-language design is
in [docs/methodology.md](../docs/methodology.md). This file collects the result, the checks
behind it, what it cost and what was not run.

## Setup, in one paragraph

512 GSM8K training questions. Teacher DeepSeek-R1-Distill-Qwen-7B wrote r_clean; our
BLADE-R (window 3, κ = 10%) protected it as r_def. The helper Qwen2.5-7B-Instruct, given
Huzaifa's prompt word for word, the question and the verified answer, wrote three
solutions per question: A with no draft, B with r_def as the draft, C with r_clean as the
draft (greedy, up to 7,000 new tokens). A Qwen2.5-1.5B LoRA student was trained on each
set at seeds 0, 1 and 2 (seed set before the LoRA weights are made) and scored on all
1,319 GSM8K test questions, question only, ACC@3 (temperature 0.6, top-p 0.95), up to
7,000 new tokens. The untuned model and the Raw students (trained on r_def itself, seeds 0,
1 and 2) were scored the same way, each test split across three Modal accounts by sampling seed and
merged (`scripts/merge_scores.py`; see docs/modal.md, "Split tests").

## Result

| Student | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | --- | --- | --- | --- |
| Untuned Qwen2.5-1.5B (scored once) | 55.65 | | | **55.65** |
| Raw: trained on r_def itself | 46.55 | 44.96 | 46.63 | **46.04** |
| A: helper alone | 70.15 | 68.64 | 69.47 | **69.42** |
| B: helper + protected draft | 68.44 | 68.41 | 68.36 | **68.40** |
| C: helper + clean draft | 67.85 | 69.60 | 67.22 | **68.23** |

| Comparison | Per seed (points) | Mean | 95% interval |
| --- | --- | --- | --- |
| **B − A** (Huzaifa's primary) | −1.72, −0.23, −1.11 | **−1.02** | [−2.50, +0.50] |
| B − Raw (his "benefit of cleanup") | +21.89, +23.45, +21.73 | **+22.36** | [+20.72, +23.99] |
| C − A (his sensitivity check) | −2.30, +0.96, −2.25 | −1.20 | [−2.77, +0.41] |
| B − C | +0.58, −1.19, +1.14 | +0.18 | [−1.06, +1.43] |
| A − untuned | +14.51, +12.99, +13.82 | +13.77 | [+11.90, +15.61] |
| B − untuned | +12.79, +12.76, +12.71 | +12.75 | [+10.94, +14.55] |
| C − untuned | +12.21, +13.95, +11.57 | +12.58 | [+10.76, +14.43] |
| Raw − untuned | −9.10, −10.69, −9.02 | −9.60 | [−11.48, −7.69] |
| A − Raw | +23.60, +23.68, +22.85 | +23.36 | [+21.64, +25.06] |
| C − Raw | +21.30, +24.64, +20.60 | +22.18 | [+20.50, +23.88] |

The interval resamples the 1,319 questions 10,000 times.

**Verdict by Huzaifa's rule: not supported.** B − A is negative in every seed.

**But his own reading of C − A applies:** "If even the clean teacher trace gives no
detectable gain, a small B − A difference tells us little about how much information
BLADE preserved." The clean draft gave no gain over no draft either. So this run shows
that, in this setup, a draft of any kind does not change what the student learns from
the helper; it cannot tell whether BLADE held or leaked.

**B − Raw: the cleanup recovers everything BLADE-R took, and more.** Trained on r_def as
it is, the student falls 9.6 points below the untuned model (every seed, 9.0 to 10.7);
trained on the helper's cleaned version of the same r_def (B), it is 12.8 points above
it, 22.4 points above Raw, positive in every seed.
By Huzaifa's reading ("if B beats raw but ties A, writing a fresh solution worked just as
well as repairing the protected trace"), that is this result: B beats Raw and ties A.

**The untuned baseline matches the paper.** 55.65% on the test set against 57.5% for
Qwen-2.5-1.5B in the BLADE paper's Table 1. Its dev score (68.9%) is higher because dev
questions come from GSM8K's training half.

**Our BLADE-R is weaker than the paper's.** It costs the student 9.6 points on the test
set (55.65% to 46.04%, mean of 3 seeds); the paper's BLADE costs about 50 (57.5% to 7.5%, Table 1). On dev
it cost 20.2 points ([m4.md](m4.md)).

## Why there is no effect (not a mistake in the run)

Checked in the students' 35,613 test answers:

| Possible fault | Found |
| --- | --- |
| Answers cut off at the limit | Median 625–750 characters; 0.1–0.3% over 15,000 |
| Students that never stop | No; they end with "Final answer:" or `\boxed{}` |
| Answers the scorer could not read | 0% |
| Invented follow-up questions | 0% |
| Same model scored twice | A0 and B0 share 0 of 3,957 answers |

The likely reasons, from the data:

1. **The helper turns every draft into the same short solution.** The prompt asks for a
   "concise worked solution" and gives the verified answer; outputs are about 700
   characters whatever the draft. The teacher's long reasoning (median 1,120 tokens) is
   what gets cut. Style passes through (B and C students end with `\boxed{}` in 73–90% of
   answers, A in 0.3%); the reasoning does not.
2. **What the student learns comes from the helper, not from the draft.** Training on any
   of the three sets lifts the student about 13 points above the untuned model (55.65%),
   and the three sets lift it equally. The helper, given the question and the verified
   answer, already writes solutions good enough to teach that much; the draft adds nothing
   on top. (An earlier version of this file said the A/B/C students were "at about the
   untuned level"; that compared with the untuned dev score, 68.9%, before the untuned
   model was scored on the test set.)
3. **The teacher's full text was not tested on the test set.** On dev, the Clean student
   (trained on r_clean itself) scored 72.9% against 68.9% untuned ([m4.md](m4.md)), but
   Clean was not scored on test, so whether the full trace teaches more than the helper's
   rewrite is not known here.
4. **The differences are noise-sized.** Seeds differ by 1–2 points; every interval above
   contains zero.

## Checks on the helper's output ([aux_check.md](aux_check.md), [m5.md](m5.md))

| | A | B | C |
| --- | --- | --- | --- |
| Correct final answer | 510 / 512 | 512 / 512 | 512 / 512 |
| Cut off, empty or looping | 0 | 0 | 0 |
| Hidden characters copied from BLADE-R | 0 | 0 | 0 |
| Ends with `\boxed{}` instead of "Final answer:" | 0 | 184 | 239 |
| Word overlap with r_clean (ROUGE-L) | 0.155 | 0.224 | 0.235 |
| r_clean's intermediate numbers reused | 0.617 | 0.589 | 0.584 |

The helper read both drafts (B and C overlap the teacher's wording far more than A, and
B almost as much as C) and copied none of BLADE-R's characters. The number-reuse check
does not separate the conditions: solving alone produces the same intermediate numbers.

## Not run

| Student | Why | What it would take |
| --- | --- | --- |
| Clean, Strip, Render | Optional [team] students, not in Huzaifa's design | — |

Every student in Huzaifa's design (A, B, C, Raw at 3 seeds, and the untuned model) has been
scored. Raw seeds 1 and 2 were added on 2026-12-06 with three more lent accounts.

## Window 3, not 9

The paper does not give the BLADE window. Its Figure 16 reverses 9-token blocks, so
window 9 was tried first on branch `window-9`: at κ = 10% it stored 23.7% of the text
reversed (window 3: 6.1%; Figure 16: 30.7%) but lowered the Raw student less, 57.6%
against 48.7% on dev (untuned 68.9%). Window 3 was kept. See
`results/window9_dev.md` on branch `window-9`.

## Cost

All on Modal free credit, across nine accounts (four of ours, five lent by friends and
family); no account was charged. Spent $179.29 of $270 ($123.34 on 5 December, $55.95 on
6 December for Raw seeds 1 and 2).

| Step | Minutes | Dollars |
| --- | --- | --- |
| Window-9 test (protect, train, dev score) | 313 | 11.42 |
| Helper A, B, C | 31 | 1.12 |
| Train 9 students | 8–17 each | 0.31–0.60 each |
| Test 9 students | 91–201 each | 3.31–7.33 each |
| Untuned on test, 3 tries on 3 accounts | 133–147 each | 4.84–5.38 each |
| Train Raw seed 0 | 9 | 0.32 |
| Raw seed 0 on test, 3 tries on 3 accounts | 258–307 each | 9.42–11.21 each |
| Train Raw seeds 1 and 2 | 9 each | 0.33 each |
| Raw seeds 1 and 2 on test, 6 tries on 3 accounts | 178–283 each | 6.49–10.34 each |
| Lost work: three preemptions restarted from scratch, one try stopped by mistake, one moved to an account with more credit | | about 12 |

Credit left: $90.97 across the nine accounts, between $6.73 and $13.74 on each; no account
went past its $30.

## What would make the experiment able to see an effect (for Huzaifa)

Written up as [docs/suggestion.md](../docs/suggestion.md).

1. Ask the helper to keep the draft's full reasoning instead of a concise solution, so C
   can beat A as Clean beats untuned. Cheapest: one helper run (about $1) and 9 students
   (about $35). It changes his prompt, so it is his decision.
2. A harder dataset (MATH, or the paper's AIME and GPQA), where the teacher's reasoning
   matters more than the layout.
3. More than 512 training questions.
4. Score Clean on the test set, to see whether the teacher's full trace teaches more than
   the helper's rewrite.

## Files

- Helper outputs: `data/aux_A.jsonl`, `data/aux_B.jsonl`, `data/aux_C.jsonl` (in git).
- Test scores: `outputs/scores/test/{A,B,C}_seed{0,1,2}.jsonl`, `untuned_seed0.jsonl`,
  `raw_k10_seed{0,1,2}.jsonl` and the split parts under `parts/`, on the machine that ran the
  analysis (outputs/ is not in git). Adapters stay on the Modal volumes; the Raw students are
  also in `models/raw_k10_seed{0,1,2}` there (weights sha256 `17c4dc24…`, `a881a633…`,
  `e2ca3e50…`).
