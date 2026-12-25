# Results

BLADE-R kappa 10%. Test decoding follows the paper: temperature 0.6, top-p 0.95, accuracy averaged over 3 samples (ACC@3).
The untuned checkpoint is scored once and copied into all three seed columns.
Differences are percentage points on the 1,319-question GSM8K test set. The interval resamples those questions 10,000 times.

| Student | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | --- | --- | --- | --- |
| untuned | 55.65 | 55.65 | 55.65 | 55.65 |
| raw | 46.55 | 44.96 | 46.63 | 46.04 |
| A | 70.15 | 68.64 | 69.47 | 69.42 |
| B | 68.44 | 68.41 | 68.36 | 68.40 |
| C | 67.85 | 69.60 | 67.22 | 68.23 |

## The mentor's comparisons

| Comparison | Reads as | Per seed (points) | Mean | 95% CI |
| --- | --- | --- | --- | --- |
| B - A | primary | -1.72, -0.23, -1.11 | -1.02 | [-2.50, +0.50] |
| B - raw | benefit of cleanup | +21.89, +23.45, +21.73 | +22.36 | [+20.72, +23.99] |
| C - A | sensitivity | -2.30, +0.96, -2.25 | -1.20 | [-2.77, +0.41] |

Hypothesis (protected trace adds supervision beyond the auxiliary alone): not supported: B - A is not positive in every seed.

## Can BLADE-R be undone? (secondary)

A repair helps if it beats Raw; it undoes BLADE-R if it is close to Clean. B - raw is in the table above.

Not reported: the optional Clean, Strip and Render students were not trained.

## Checks (reported, not part of the verdict)

- [mentor] Raw Unicode preserved through saving, loading and tokenizing: not checked here (no outputs/unicode_audit.json on this machine). results/m3.md records it as passed at every kappa, and a re-check with the student's tokenizer on 2026-12-05 changed 0 of 512 rows at 10%
- [team] Draft-use recall (share of r_clean's own numbers that reappear): A 0.6173879294077315, B 0.5891174673329392
