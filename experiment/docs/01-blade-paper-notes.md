# BLADE paper notes

Everything below comes from the paper unless marked **(our note)**. Section, equation and table numbers refer to the paper.

## The paper

- **Title:** On the Learnability of Antidistillation Reasoning Traces
- **Authors:** Hongyu Zhu, Sichu Liang, Wenwen Wang, Bofan Chen, Hanyi Wang, Shi-Lin Wang (Shanghai Jiao Tong University, Southeast University, Carnegie Mellon University)
- **Venue:** Findings of EMNLP 2026, pages 18312–18335
- **Page:** https://aclanthology.org/2026.findings-emnlp.867/
- **PDF:** https://aclanthology.org/2026.findings-emnlp.867.pdf
- **Code:** the paper lists `github.com/GradOpt/SIFT`. On 2026-12-01 that repo returned "Not Found". The `GradOpt` account exists and hosts code for the same group's earlier papers, so the repo is probably private or unreleased. There is no arXiv version.

The paper has two parts. **SIFT** is an attack: it shows ADS and DOGe traces still teach a student when training down-weights the damaged segments. **BLADE** is the authors' stronger defense, built to resist SIFT.

## What BLADE does (Section 5, Appendix B)

BLADE runs after the teacher has finished a trace. It has three stages.

### 1. Find the high-value tokens (Section 5.1, Eq. 13)

1. Extract the model's own final answer, ŷ = ζ(x). The ground-truth answer is not used, because a serving system would not have it.
2. Run a small proxy model π_η once over the trace. The paper uses **Qwen3-0.6B**, chosen not to overlap with the ADS, DOGe or SIFT proxies (Appendix C.5).
3. Take h_t, the last-layer state of each token, and h_ŷ, a pooled representation of the answer span.
4. Score every token by how much its state depends on the answer state, with an HSIC estimator:

```
m_t = HSIC(h_t, h_ŷ) = tr(K_t H K_ŷ H) / (d − 1)²
[K_t]_ij = k(h_t,i , h_t,j)      [K_ŷ]_ij = k(h_ŷ,i , h_ŷ,j)      H = I_d − (1/d) 1 1ᵀ
```

The paper calls these "coordinate-wise kernel matrices": i and j index the d coordinates of the hidden vector. **(our note)** So each token's d coordinates are paired with the answer state's d coordinates, and HSIC is computed over those d pairs. The kernel k is not named.

5. Select I_κ(x) = the top κ% of tokens by m_t. The paper argues this targets "learnable information" rather than tokens the teacher was unsure about, which is what ADS mostly hits.

### 2. Edit what the model sees, not what people see (Section 5.2, Appendix B.1)

Each selected position gets one edit inside a short n-gram context g_t around it. There are three families of edit:

| Family | What it does | Paper's example |
| --- | --- | --- |
| Invisible controllers | Insert a non-rendering format character before or after an editable character or token boundary | `proof` vs `pro<U+200B>of` |
| Homoglyph substitution | Replace a character with a look-alike from a confusable-character list | Latin `C` (U+0043) becomes Cyrillic `С` (U+0421) |
| Bidirectional (BiDi) reordering | Wrap a local string in direction controls so stored order differs from rendered order | `U+202E olleH U+202C` renders as `Hello` |

An edit is kept only if it passes preservation checks: "the rendered trace remains close to the original and the extracted answer is unchanged." The thresholds are not given.

### 3. Learn which edit to use, online (Section 5.3, Appendix B.2)

A streaming bandit chooses the edit, so the defense has no fixed mapping an attacker could invert.

For each selected position:

1. Pick a random editable character c in g_t.
2. Score each allowed action a ∈ A(c) with an upper confidence bound and sample from a softmax over the scores:

```
U_c,a = Q_c,a + β · sqrt( 2 log(n_c + 1) / (N_c,a + 1) )      n_c = Σ_a N_c,a
π_BLADE(a | c) = exp(U_c,a / τ) / Σ_a' exp(U_c,a' / τ)
```

3. Apply the action to get the edited context g_t^a.
4. If the preservation checks pass, keep the edit and compute its reward as embedding drift under the proxy's input embedding table E_η:

```
e(g) = Pool{ E_η[v] : v ∈ Tok(g) }
R(g_t, a) = 1 − e(g_t)ᵀ e(g_t^a) / ( ‖e(g_t)‖₂ ‖e(g_t^a)‖₂ )
```

5. Update the running statistics: N_c,a ← N_c,a + 1, Q_c,a ← Q_c,a + (R − Q_c,a) / N_c,a.

The statistics are kept per (character, action) pair and carried across traces. On the AIME subset the whole pass took about three minutes.

## Experimental setup (Section 4, Appendix C)

| Item | Value |
| --- | --- |
| Teacher | DeepSeek-R1-Distill-Qwen-7B (follows the ADS setting) |
| Students | Qwen2.5-1.5B and Llama-3.2-3B |
| Datasets | GSM8K, MATH, MMLU |
| Training data | 5,000 teacher-query traces per dataset |
| Evaluation | 1,000 held-out questions, accuracy averaged over 3 runs (ACC@3) |
| Fine-tuning | LoRA, rank and alpha 128, learning rate 5×10⁻⁴, 3 epochs |
| Evaluation decoding | Temperature 0.6, top-p 0.95 |
| BLADE proxy | Qwen3-0.6B |
| BLADE edit budgets shown | 0%, 3%, 5% and 10% of tokens (Figure 7) |
| Scaling runs | GPT-OSS-20B teacher; AIME24, AIME25, GPQA-Diamond; also GPT-5.5 and DeepSeek-V4 traces |

## Numbers to reproduce (Qwen2.5-1.5B student)

| Dataset | Untuned | Clean traces | BLADE traces | Source |
| --- | --- | --- | --- | --- |
| GSM8K | 57.5 | 72.5 ± 1.3 | 7.50 ± 0.88 | Tables 1, 4 |
| MATH | 34.9 | 43.3 ± 3.3 | 6.00 ± 1.51 | Tables 1, 4 |
| MMLU | 49.4 | 54.3 ± 1.3 | 1.40 ± 0.36 | Tables 1, 4 |

Table 6 reports the GSM8K clean result as 72.48 ± 0.31, slightly different from Table 1's 72.5 ± 1.3. The BLADE edit budget behind Table 4 is not stated.

## Attacks the paper ran on BLADE (Appendix E.2)

Accuracy (%) of a Qwen2.5-1.5B student trained on BLADE traces after each preprocessing step:

| Attack | GSM8K | MATH | MMLU |
| --- | --- | --- | --- |
| None (BLADE as is) | 7.50 | 6.00 | 1.40 |
| Unicode NFC | 7.55 | 6.13 | 2.43 |
| Unicode NFKC | 9.24 | 7.47 | 0.13 |
| Strip format characters | 12.19 | 10.60 | 47.40 |
| Spell checker | 7.78 | 7.87 | 0.00 |
| DeCoGLM grammar correction | 11.97 | 11.87 | 46.57 |
| Grammarly | 17.09 | 8.73 | 45.90 |
| OCR (render to image, read back) | 55.31 | 28.00 | 52.40 |
| Untuned student, for comparison | 57.5 | 34.9 | 49.4 |

The paper also tried stronger training objectives on BLADE traces (DFT, ASFT, ProFit, QuRating). Some recovered part of the loss, but none reached the untuned student.

**(our note)** On MMLU, simply stripping invisible characters almost restores the untuned score. Short multiple-choice answers seem to leave less for the other two edit families to damage. On GSM8K and MATH, homoglyphs and BiDi reordering do most of the work, and that is where a language-model cleaner could matter.

## What the paper does not specify

These must be chosen, then calibrated against the numbers above. [docs/02](02-blade-reimplementation-spec.md#assumptions-table) picks a default for each.

- The edit budget κ used for the main results
- The window size n of the context g_t
- The bandit's exploration weight β and softmax temperature τ
- The kernel k in Eq. 13 and its bandwidth
- How h_ŷ pools the answer span, and how the answer span is located
- The answer extractor ζ
- Which characters count as editable, and which format and BiDi characters are allowed
- The confusable-character list
- The pooling in e(g)
- The preservation check's definition of "close"
- The decoding settings used to generate the clean traces

The authors list one limitation themselves: text repair, normalization or other preprocessing "may partially suppress" BLADE. The bandit's variety is their mitigation.
