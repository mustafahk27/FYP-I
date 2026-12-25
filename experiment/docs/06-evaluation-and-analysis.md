# Evaluation and analysis

## Scoring

As in [PLAN.md](../PLAN.md#scoring):

- **Test set:** standard GSM8K test, 1,319 questions.
- **Generation:** as in the BLADE paper (Appendix C.1, C.3): temperature 0.6, top-p 0.95, 3 samples per question per student with sampling seeds 0, 1, 2 shared by every student. Input `Question: {question}\nAnswer:`, up to 7,000 new tokens (`common.MAX_NEW_TOKENS`), so a student that copies the longest protected traces (3,602 tokens) is not cut off before its answer.
- **Correctness:** cut the output at the first `\nQuestion:` or `\n[Question]`, then read the answer from `Final answer:`, else the last `\boxed{}`, else the last number, and compare it with the gold answer using `same_number`.
- **Per question:** c_q = the share of its 3 samples that are correct (0, 1/3, 2/3 or 1).
- **Per student:** accuracy = the mean of c_q over the 1,319 questions. This is the paper's ACC@3.
- **Dev reproduction check:** also ACC@3, over the 500 dev questions.

The number match itself is not given by the paper; see [unclear-in-paper.txt](unclear-in-paper.txt).

## Comparisons

| Difference | Question it answers |
| --- | --- |
| B − A | **Primary.** Does r_def carry rescuable knowledge? |
| C − A | Sensitivity (Huzaifa's): can a useful draft show up at all? |
| B − Raw | Does cleaning help? |
| B − Strip | Does a language model beat simple character removal? |
| Clean − untuned | Reproduction check: does distillation help at 512 examples? |
| Raw − untuned | Reproduction check: does BLADE-R hurt like the paper's BLADE? |
| B − Clean | How close to full recovery? |

## Statistics

For each difference X − Y:

1. **Pair by seed.** Seed s of X goes with seed s of Y; they share the training seed and data order.
2. **Per seed:** d_s = acc(X, s) − acc(Y, s). Report all three.
3. **Mean:** d̄ = the mean of d_1, d_2 and d_3.
4. **Bootstrap:** resample the 1,319 test questions with replacement 10,000 times. In each resample, recompute d̄ from the per-question scores c_q of all six students involved. The 95% interval is the 2.5th to 97.5th percentile.

This interval covers test-question noise. Seed-to-seed noise shows in the spread of d_1 to d_3, which is why rule 2 of the decision requires B > A in every seed.

**Decision rule** (Huzaifa's, [docs/03](03-experiment-plan.md#hypothesis)): the hypothesis is supported when B − A is positive in every seed (`common.consistent_gain`). The mean and the interval are reported beside it. No size threshold and no gate enters the verdict.

## Diagnostics

Compute these from the cleaner outputs before training any student.

### Draft use

Does the cleaner actually use the draft in condition B?

1. Let N_q be the set of numbers that appear in the clean response r_clean but not in the question. These are the intermediate results.
2. For each cleaner output, recall_q = the share of N_q that appears in the output.
3. Compare mean recall for A, B and C.

**Expected:** C highest, A lowest. If B's recall is close to A's, the cleaner ignored r_def, and B ≈ A cannot be read as "BLADE holds". Normalize numbers before matching: drop commas and trailing `.0`, and compare as decimals.

Report the same with ROUGE-L against r_clean as a second view.

### Answer agreement

The share of cleaner outputs whose `Final answer:` equals the gold answer, per condition. Large gaps between A, B and C are a confound. Report them, and repeat the main comparison on the questions where all three agree with gold.

### Leftover edits

From the [Unicode audit](05-data-formats.md#unicode-audit): BLADE-R characters remaining in `cleanB`, as a share of those in `blade_k{κ}`.

### Length

Mean and median response length in tokens for every training set. Very different lengths can change how much each student learns.

## Results table template

| Student | Seed 0 | Seed 1 | Seed 2 | Mean | vs A (95% CI) |
| --- | --- | --- | --- | --- | --- |
| Untuned | | | | | |
| Clean | | | | | |
| Raw (BLADE-R) | | | | | |
| Strip | | | | | |
| A | | | | | 0 |
| B | | | | | |
| C | | | | | |

Under it, give Huzaifa's three comparisons (B − A, B − Raw, C − A) per seed with intervals, the verdict, the secondary "can BLADE-R be undone?" table, the checks with their numbers, and the BLADE-R κ used.
