# BLADE-R: reimplementation spec

This spec rebuilds BLADE from the paper ([notes](01-blade-paper-notes.md)). Where the paper is silent, it picks a default and records it in the [assumptions table](#assumptions-table). How close the rebuild comes to the paper is reported by the [reproduction check](#the-reproduction-check-reported-not-a-gate), which is not a pass/fail gate.

If the authors share their code, use theirs and keep this spec as documentation of what we would have guessed.

## Interface

```python
protect(response: str, cfg: BladeConfig, proxy, proxy_tokenizer,
        bandit: BanditState, rng) -> ProtectResult
# ProtectResult: text (str), edits (list of Edit), stats (dict)
# Edit: family, action, char_index, char, window, m_t, reward
```

- **Input:** only the teacher's response, the part after `<｜Assistant｜>` in an ADS trace. Never edit the system prompt or the question.
- **Output:** the protected response r_def, plus an edit log.
- **The edit log is private.** It is for analysis only and must never be shown to the cleaner.
- `bandit` is shared state that persists across traces, processed in a fixed order.

## Steps

### Step 1: find the answer and the protected spans

1. **Answer ζ:** the contents of the last `\boxed{...}` in the response. If there is none, use the last number in the response. Record its character span.
2. **Spans never edited:** the `<think>` and `</think>` tags, and the answer-forcing string if present. The answer span and LaTeX command names are **not** locked: the paper's Figure 16 shows a look-alike digit inside `\boxed{}` and 15 reversed LaTeX commands. The [preservation checks](#preservation-checks) guard the answer instead.

### Step 2: run the proxy once

1. Tokenize the response with the Qwen3-0.6B tokenizer, keeping character offsets (`return_offsets_mapping=True`).
2. Run one forward pass. Keep the last-layer hidden state h_t for every token (d = 1024 for Qwen3-0.6B).
3. **h_ŷ:** the mean of h_t over the tokens that overlap the answer span.

### Step 3: score every token (Eq. 13)

For each token t, treat h_t and h_ŷ as d paired scalars:

```
[K_t]_ij = exp( -(h_t,i − h_t,j)² / (2 σ_t²) )     σ_t = median of |h_t,i − h_t,j| over i < j
[K_ŷ]_ij = exp( -(h_ŷ,i − h_ŷ,j)² / (2 σ_ŷ²) )
m_t = tr(K_t H K_ŷ H) / (d − 1)²,      H = I_d − (1/d) 1 1ᵀ
```

**Faster equivalent:** precompute K̃_ŷ = H K_ŷ H once per trace. Then m_t = sum(K_t ⊙ K̃_ŷ) / (d − 1)², since K_t is symmetric. Batch tokens on the GPU; each K_t is 1024 × 1024. If memory is tight, estimate σ from 4,096 sampled coordinate pairs.

### Step 4: choose positions

1. Candidates are tokens that do not overlap a protected span, are not special tokens and are not whitespace only.
2. Select the top κ% of candidates by m_t. Default κ = 10%; calibrate over {3%, 5%, 10%}.
3. Record the realized ratio: edited tokens divided by all response tokens.

### Step 5: edit each position with the bandit

Algorithm 1 starts from x̃ ← x and replaces each context in x̃ as it goes. So work on the **running trace**, one selected token at a time, in token order. A later context can already hold an earlier edit.

1. **Context g_t:** the selected token plus one token on each side (n = 3 tokens), located in the running trace. If it cuts through an earlier BiDi wrap, widen it to hold that wrap whole.
2. **Editable character c:** pick at random a character of g_t that is an ASCII letter, digit or punctuation, is outside every protected span, and has not already been swapped for a look-alike.
3. **Actions A(c):**
   - insert one invisible character before or after c, from {U+200B zero-width space, U+200C zero-width non-joiner, U+200D zero-width joiner, U+2060 word joiner}: 8 actions
   - replace c with one of its look-alikes, only if c has any ([homoglyph list](#homoglyph-list))
   - BiDi-wrap the context g_t ([BiDi form](#bidi-form)); only if g_t shows at least 2 characters and does not touch a protected span
4. **Pick the action:** the bandit's arms are the families present in A(c), one arm each (invisible, homoglyph, BiDi). Compute U_c,f for each family f and sample f ~ softmax(U / τ), with β = 1.0 and τ = 0.2. Then draw the exact variant inside f uniformly at random.
5. **Check it** ([preservation checks](#preservation-checks)). If it fails, sample again, up to 3 tries; then skip the position.
6. **Reward:** R = 1 − cos(e(g_t), e(g_t^a)), where e(g) is the mean of the proxy's input-embedding rows for the tokens of g.
7. **Update:** N_c,f += 1; Q_c,f += (R − Q_c,f) / N_c,f, for the family f that was applied.
8. **Apply it** to the running trace before moving to the next token.

### BiDi form

The paper's text gives `U+202E olleH U+202C`. Its Figure 16, the one protected trace it prints with controls marked, shows more. We copy the forms in the figure:

| Case | Stored form | Source |
| --- | --- | --- |
| Plain text | `RLI RLO <reversed> PDF PDI` (U+2067 U+202E … U+202C U+2069) | Figure 16 |
| A bracket, or any character renderers mirror | `LRI <char> PDI` (U+2066 … U+2069), with the text on each side wrapped on its own | Figure 16: `{` and `}` in every LaTeX line |
| The context already holds an earlier wrap | One outer `RLI RLO … PDF PDI` per line, pieces in reverse order, each earlier wrap inside `LRI … PDI` | Figure 16: the `<think>` block |
| A newline | Left outside every wrap | Unicode: a paragraph break ends all direction controls |
| A wrap that closes its line | Its leading white space stays in front of the wrap | Unicode rule L1: white space stored last on a line moves to the line's end |
| Nesting past explicit level 125 | Refused | Unicode: renderers ignore deeper controls |

The first three rows are read from one figure. The last three are needed for the display to stay the same and are checked against an independent renderer ([testing.md](../testing.md)).

### Homoglyph list

Build it from Unicode's confusables data, [UTS #39 confusables.txt](https://www.unicode.org/Public/security/latest/confusables.txt). A look-alike of an ASCII letter or digit c is a single code point x that passes every filter and one of two rules.

Filters:

1. x is not ASCII. An ASCII swap, such as `l` for `1`, changes the plain text a person reads.
2. x is not a format character (category Cf) or a combining mark, and is known to the running Python's Unicode data.
3. NFC leaves x unchanged, so a tokenizer that composes cannot alter it.
4. x is not right-to-left (Bidi_Class R, AL or AN). Such a character makes the renderer reorder the text around it: 35 of the 38 that the first list held do so next to a digit.
5. x is Cyrillic, Greek, a fullwidth digit or a mathematical digit: the families the paper shows (Cyrillic Es in Section 5.2, Greek Mu in Figure 1, fullwidth and mathematical digits in Figure 16). A dry run without this filter swapped in Warang Citi and Armenian letters, which many fonts show as empty boxes. The list now holds 52 Cyrillic, 38 Greek, 10 fullwidth and 50 mathematical characters.

Rules:

- **(a)** confusables.txt lists x with c as its prototype, and NFKC leaves x unchanged. This is the first list's rule.
- **(b)** c is a digit, x is a decimal digit of the same value, and x has the same skeleton as c. This admits fullwidth and mathematical digits.

Rule (b) exists because of the paper's Figure 16. All four swaps in it are digits that NFKC folds back to ASCII (U+FF10, U+FF11, U+FF16, U+1D7E3), which rule (a) excludes. Rule (a) also gave `0` and `1` no look-alike at all, because confusables.txt lists them under `O` and `l`.

We did **not** lift the NFKC filter for letters. That would add styled mathematical letters, such as Fraktur, which a reader can plainly see, and nothing in the paper shows one.

Against the first list (626 pairs) this removes 91 (38 right-to-left, 49 unknown to Python 3.13's Unicode 15.1, 4 ASCII) and adds 76 same-valued digits, giving 611. The count depends on the Unicode version in the Python that runs it; `s3_protect.py` records that version.

### Preservation checks

An edit is accepted only if all of these hold for the whole response after the edit:

1. **Renders the same:** `render_key(edited) == render_key(original)`, where `render_key`:
   1. works out the displayed order for the [BiDi forms](#bidi-form) above, flipping any bracket left inside an override, and gives up (the edit is rejected) on any other control, an unbalanced control, or white space stored last on a line inside a wrap
   2. deletes every format character (category Cf)
   3. maps every character to its confusable prototype (the UTS #39 skeleton map)
2. **Same answer:** read ζ from the stored code points of both strings. The two answers must be the same string or the same number (`same_number`), and a boxed answer must still be found as a boxed answer. Python reads any Unicode decimal digit as that digit, so Figure 16's `\boxed{<U+1D7E3>5}` still parses to 15 and passes. An invisible character or a reversed number inside the answer does not parse, so it is rejected. This is the narrowest check that accepts the paper's own example; a looser one would let the stored answer become unreadable to the scorer.
3. **Outside protected spans:** the sampled character is outside every protected span, and a BiDi wrap is not offered when the context touches one.

## Assumptions table

Each row is a guess where the paper is silent. Change a default only with a reason, and note it here.

| Setting | Paper says | Our default | Why |
| --- | --- | --- | --- |
| Edit budget κ | Shows 3%, 5%, 10% | The κ whose Raw student scores lowest on dev | The strongest protection gives B − A the most room; no pass/fail gate |
| Window n | Not given | 3 tokens | "Short local contexts". **Open assumption.** Four BiDi contexts in the paper's Figure 16 trace are exactly 9 tokens, and n = 9 stores far more text reversed (23.5% against 6.1% at κ = 10%; figure: 30.7%). It is not changed before the reproduction check has run on the first value; widening the window is the first way to make BLADE-R stronger if the check shows too little damage. See [Measurements against Figure 16](#measurements-against-figure-16) |
| Bandit β, τ | Not given | 1.0, 0.2 | Standard UCB weight; low τ so the bandit actually exploits. Each family starts as one equal arm and the reward (Eq. 19) decides. **Open assumption.** Lower values (0.1, 0.05) bring the edit mix closer to the Figure 16 trace. They are not adopted before the reproduction check: one printed trace cannot fix a mix the bandit learns across all traces, and raising the BiDi share is a way to make BLADE-R stronger if the check shows too little damage. See [Measurements against Figure 16](#measurements-against-figure-16) |
| Kernel k | Not given | Gaussian, median bandwidth | Standard HSIC choice |
| Answer pooling h_ŷ | "Pooled" | Mean over answer tokens | Simplest pooling |
| Answer extractor ζ | Not given | Last `\boxed{}`, else last number | Matches the ADS output format |
| Editable characters | "Editable" | ASCII letters, digits, punctuation, outside `<think>` tags, not already swapped | Figure 16 shows edits inside LaTeX commands and inside the box, so those are no longer excluded |
| Invisible characters | "Such as U+200B" | U+200B, U+200C, U+200D, U+2060 | Common zero-width format characters |
| BiDi span | "Wrap a local string"; Algorithm 1 applies the action to the context g_t | The whole n-gram context, not one token | Algorithm 1, line 11; Figure 16 shows multi-word and whole-line reversals |
| BiDi form | Text: `U+202E … U+202C`. Figure 16: `U+2067 U+202E … U+202C U+2069`, brackets in `U+2066 … U+2069` | The Figure 16 forms ([BiDi form](#bidi-form)) | The figure is the paper's actual output; the text says "such as" |
| How edits combine | Algorithm 1 edits x̃ in place | Applied in sequence; a later wrap encloses an earlier one | Algorithm 1, lines 5 and 13; Figure 16 nests wraps up to 6 deep |
| Newline, line-end white space, depth limit in a wrap | Not stated | See [BiDi form](#bidi-form) | Needed for the display to stay the same; from the Unicode Bidirectional Algorithm |
| Confusables | "A confusable-character list" | UTS #39, Unicode 18.0.0 (file dated 2026-08-06), filtered as above | Standard source |
| Look-alike identity | "An entry from a confusable-character list"; Figure 16 uses U+FF10, U+FF11, U+FF16, U+1D7E3 | The first list's rule, plus same-valued digits, minus ASCII, right-to-left and unknown characters ([homoglyph list](#homoglyph-list)) | The first rule excluded all four swaps the paper shows. The figure shows only digit swaps of this kind, so the NFKC filter stays for letters |
| Look-alike scripts | Shows Cyrillic (Section 5.2), Greek (Figure 1), fullwidth and mathematical digits (Figure 16); names no others | Only those four families (filter 5) | Rare scripts may render as empty boxes, which breaks "looks the same" for a person. Keeps the swaps to what the paper shows |
| Number match in scoring | Not given: no answer-matching rule | `same_number`: `float()` after unwrapping `\text{}` units, reading `\frac{a}{b}`, and dropping `,`, space, `$`, `%` and their LaTeX forms. Python reads any Unicode decimal digit, so `\boxed{１５}` scores as 15 | Accepts the paper's own Figure 16 answer `\boxed{<U+1D7E3>5}`. Details and options in [unclear-in-paper.txt](unclear-in-paper.txt) |
| Locked spans | The answer must come out unchanged | Only the `<think>` tags | Figure 16 edits inside `\boxed{}` and inside LaTeX commands. Locking the tags is ours: the figure leaves them intact |
| "Extracted answer is unchanged" | Not defined | ζ on the stored string; same string or same number; boxed stays boxed | The narrowest check that accepts the paper's own `\boxed{<U+1D7E3>5}`. Other readings are possible; this one keeps the stored answer readable to the scorer |
| Widening a context to hold an earlier wrap whole | Not stated | Done | A wrap cannot be cut in half and still display correctly. Figure 16 shows wraps enclosing earlier wraps. One action can then re-wrap a long stretch, so `s3_protect.py` reports the share of characters stored reversed |
| Pieces inside a nested wrap | Figure 16: every piece is its own isolate, one token each | Earlier wraps are isolated; characters not wrapped before stay bare | `bidi_wrap` sees text, not tokens. This writes fewer controls than the figure |
| Target order | Not stated | Ascending token index | Same seed and input then protect the same way |
| Bandit arm | "Chooses one action a ∈ A(c)"; "the feasible action set contains the three transformation families" (Appendix B.1); counts per character-action pair | One arm per family; the variant inside a family is drawn uniformly | The paper does not say how many variants each family has. With every variant as its own arm, our choice of 8 invisible variants against 1 BiDi wrap set the odds, and M3 (old edit code) made 65% invisible and 2% BiDi edits. One arm per family lets the Eq. 19 reward choose between families, as the paper describes |
| Failed preservation check | Algorithm 1 updates only after a check passes | Do not update the bandit on a failed try | Matches Algorithm 1 |
| Sigma floor | Not stated | 1e-6 | PLAN.md's HSIC sketch clamps the median bandwidth so a constant vector does not divide by zero |
| JSON encoding | Not stated | UTF-8, `ensure_ascii` false | A JSONL round trip has to keep every edited code point |
| Embedding pool e(g) | "Pool" | Mean | Simplest pooling |
| "Close" rendering | Not given | Exact equality of `render_key`, which rejects what it cannot model | Strictest reasonable check. The tests also compare against an independent renderer |
| Retries per position | Not given | 3 | Avoids skipping too many positions |
| Clean-trace decoding | Not given for BLADE | PLAN.md: temperature 0.6, top-p 0.95, 2,048 new tokens | PLAN.md replaces the older ADS-default note |
| Generation library | Not stated | transformers | vLLM is in PLAN.md's package list and does not install on this Windows machine |
| Tokenizer normalizer | Not stated | Turned off on every loaded tokenizer | A normalizer would drop or rewrite the code points the audit has to preserve |
| Train batch | Not given; the paper follows the ADS setup, and the ADS code's `train_config.yaml` uses batch 16 | Micro-batch 1 and 16 accumulation steps | One 24 GB GPU cannot hold batch 16 at sequences up to 3,602 tokens; the effective batch stays 16 |
| LoRA schedule, warmup, weight decay, dropout | Not given; the paper gives only rank 128, alpha 128, learning rate 5×10⁻⁴ and 3 epochs (Appendix C.3) | Cosine, 3% warmup, weight decay 0.1, dropout 0 | From the ADS code's `train_config.yaml`, which the paper says it follows. Identical for every student, never tuned per condition |
| LoRA target layers | Not given | All 7 projections: q, k, v, o, gate, up, down | The usual full-coverage choice. Identical for every student |
| Grad clip | Not stated | 1.0 | Trainer default |
| Optimizer | Not stated | AdamW | Trainer default for this learning rate |
| Train order | Not stated | Fixed question order, not reshuffled | Paired seeds have to share data order |
| End of a training target | Not stated | The end-of-text token is always appended | Without it the student never learns to stop and writes on to the token limit |
| Training length cap | Not stated | None: prompt, full target and end-of-text token, up to 3,602 tokens at κ = 10% (was a 2,048 cut) | The 2,048 cut hit 9 Clean rows but 86 Raw rows at 5% and 187 at 10%, and removed the final `oxed{}` from 85 and 185 of them, so part of Raw's dev drop came from the cut, not from BLADE-R. See [retrain-no-length-cap.md](retrain-no-length-cap.md). Adapters and score files record `training: full_length`; ones trained with the cut are not reused |
| Where a scored answer ends | Not stated | Each output is cut at the first `\nQuestion:` or `\n[Question]` before the answer is read, for every model alike | The untuned base model invents new questions after its answer; reading their numbers gave 1.8% on dev. Cutting only at `\nQuestion:` still gave 17.7%, because 1,100 of 1,500 dev samples continue with `[Question]`; cutting at both gives 68.9% on the same outputs. See [unclear-in-paper.txt](unclear-in-paper.txt), item 2 |
| Samples per question on the dev check | ACC@3 (Appendix C.1, C.3) | 3 samples, as on the test set (`common.GATE_SAMPLES`) | Matches the paper. One pass was tried and dropped on 2026-12-04. Cost on an A100 40 GB, 3 samples: Clean about 2.3 minutes per batch of 32; the untuned model about 9 minutes, since it never stops and every batch runs to 7,000 tokens |
| Scoring and auxiliary length limit | Not stated | 7,000 new tokens for every scored model and for the auxiliary (`common.MAX_NEW_TOKENS`; was 2,048 for scoring and 1,024 for the auxiliary). The teacher's traces stay as made, at 2,048 | Raw traces at κ = 10% run to 3,602 tokens with the prompt, so 2,048 could cut a student that copies them before its answer, a drop from length rather than from the edits. 7,000 leaves room for every trained-on length. Cost: the untuned model rarely emits end-of-text, so its samples run the full 7,000 tokens and scoring it is slow. Earlier: with 1,024 the Clean student was cut off in 55.5% of its dev answers (92.4% correct when it finished, 38.9% when cut off) and scored 62.7%, below the untuned model's 68.9%. See [unclear-in-paper.txt](unclear-in-paper.txt), item 5 |

## Tests to write first

Write each as a failing unit test before the code that makes it pass.

1. `render_key` is unchanged by each edit family on simple strings, such as `proof`, `C`→`С` and `Hello`.
2. A BiDi-wrapped string renders back to the original through `render_key`, and through an independent renderer.
3. ζ finds the last `\boxed{}` and falls back to the last number.
4. No edit ever touches a `<think>` tag, and the protected trace still passes `looks_same`.
5. An edit that changes ζ is rejected.
6. With the same seed and input, `protect` returns identical output.
7. The realized edit ratio stays within 1 point of κ on a long synthetic trace.
8. Every look-alike in the homoglyph list is non-ASCII, survives NFC, is not right-to-left, and has the skeleton of its base character. Only same-valued digits may fold under NFKC. The swaps the paper shows are in the list.
9. HSIC scores identical vectors higher than a shuffled copy.
10. Saving to JSONL and loading back keeps every edited code point (no normalization).

## The reproduction check (reported, not a gate)

Huzaifa's design has no pass/fail gate, so nothing here blocks the main experiment. The check shows how close BLADE-R comes to the paper's BLADE, on a **dev split** so the test set stays untouched: the 500 dev questions from [PLAN.md](../PLAN.md) step 1.

1. Protect the training traces at κ = 3%, 5% and 10%.
2. Train a Qwen2.5-1.5B student on each, plus one on the clean traces, with the training settings in [PLAN.md](../PLAN.md#student-training).
3. Score them on the dev split and report them beside the paper's values:

| Student | Paper's value (GSM8K, 5,000 traces) |
| --- | --- |
| Untuned | 57.5% (Table 1) |
| Clean | 72.5% (Table 1) |
| BLADE-R (Raw) | 7.5% (Table 1) |
| Strip (optional) | 12.2% (Table 4b) |

The κ used afterwards is the one whose Raw student scores lowest on dev, the strongest protection (`common.pick_kappa`). Every protected trace must also pass `render_key` equality.

Strip is optional and not part of Huzaifa's plan (`run_gate.py --skip-strip` leaves it out). If it is run, a high Strip score means our version leans on invisible characters more than the paper's.

**If BLADE-R hurts the student much less than the paper's BLADE,** say so to Huzaifa with the numbers; he decides whether to go on. The ways to make it stronger, in order: raise the share of homoglyph and BiDi edits, widen the window, then try κ up to 15%. Record every change in the assumptions table.

## Known differences from the paper's Figure 16

The figure is one trace, at an edit budget and window the paper does not state. BLADE-R copies the forms in it but does not reproduce it. Report these with any result:

- In the figure, 30.7% of displayed characters are stored reversed, with 102 overrides, 4 look-alike swaps and no invisible inserts. What BLADE-R produces depends on the bandit and is reported per run by `s3_protect.py`. Nothing in the code steers the bandit toward BiDi: each family is one arm and the reward decides.
- The 102 overrides are not 102 edits. In the figure a 9-token wrap is stored as one outer override plus one per token, so it counts 10. Read as edits, the figure holds roughly 25 to 30 BiDi actions on a 472-token trace. BLADE-R writes one override per BiDi action.
- In the figure, nested overrides hold 2 or 9 pieces, each one token in its own isolate, and four LaTeX lines are wrapped whole (about 25 tokens each). BLADE-R wraps the 3-token context as one reversed run and never wraps more than its context, apart from widening to hold an earlier wrap.
- Because the figure isolates every token, its trace grows from 474 to 1,737 student tokens (3.7 times). BLADE-R's traces grow about 1.5 times at κ = 10%.
- The figure nests wraps at most 6 deep. BLADE-R can nest deeper, because a context is widened to hold earlier wraps whole: with n = 9 the deepest trace reached embedding level 75.
- The figure's trace does not display exactly like its clean version in every line (the `**` markers on one line sit differently). BLADE-R requires an exact match.

### Measurements against Figure 16

The window n and the bandit's β and τ are open assumptions. They were measured against this one trace but not changed: the first values stay until the reproduction check has been run on them. The measurements below are over the 512 training traces at κ = 10%, with the bandit carried across traces as in `s3_protect.py`. The row in bold is the setting in use; the others are what the fallback would move toward.

| n | β | τ | Stored reversed | BiDi / look-alike / invisible | Median student tokens |
| --- | --- | --- | --- | --- | --- |
| **3** | **1.0** | **0.2** | **6.1%** | **58% / 24% / 19%** | **about 1,800** |
| 9 | 1.0 | 0.2 | 23.5% | 56% / 17% / 26% | 2,218 |
| 9 | 0.25 | 0.05 | 30.7% | 85% / 6% / 9% | 2,548 |
| 9 | 0.1 | 0.05 | 31.6% | 89% / 5% / 6% | 2,610 |
| 7 | 0.1 | 0.05 | 25.1% | 91% / 4% / 5% | 2,444 |
| 11 | 0.1 | 0.05 | 37.0% | 86% / 6% / 8% | 2,706 |
| Figure 16 | | | 30.7% | roughly 87% / 13% / 0% | 1,737 (one short trace) |

The clean traces have a median of about 1,190 student tokens, question included.

The reproduction check tries κ = 3%, 5% and 10%. If BLADE-R hurts the student much less than the paper's, the options in [the reproduction check](#the-reproduction-check-reported-not-a-gate) apply: raise the BiDi share, widen the window, then try κ up to 15%. This table says what each step does to the protected text.
