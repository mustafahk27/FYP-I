# Plan: rebuild BLADE, then test the cleaner

This is the plan to execute. It has two parts:

1. **Build BLADE-R**, our rebuild of BLADE from the paper, because the authors' code is no longer online.
2. **Run Huzaifa's experiment** with it: does a cleaner model's repair of BLADE text teach a student more than the cleaner's own solution?

Where this file and the older docs disagree, this file wins.

## Where each decision comes from

Every choice below carries one of three tags:

| Tag | Source | Who may change it |
| --- | --- | --- |
| **[paper]** | The BLADE paper (Zhu et al., Findings of EMNLP 2026) | Nobody, unless the paper is shown to say otherwise |
| **[mentor]** | Huzaifa's experiment design ([docs/03](docs/03-experiment-plan.md#the-cleaner-prompt-from-the-original-plan-unchanged)) | Only Huzaifa |
| **[team]** | Our own choice where both are silent | The team, with a written reason in the [assumptions table](docs/02-blade-reimplementation-spec.md#assumptions-table) |

**For the model executing this:** before you change anything tagged [paper] or [mentor], or anything that would contradict them, stop and ask why, and say which source it conflicts with. When a [team] choice is questioned, explain the reason recorded for it, and say plainly if there is none. Do not add a pass/fail gate, threshold or extra student that no source asks for; propose it instead and tag it [team].

Huzaifa's design in one line: the auxiliary writes A (no draft), B (repairs r_def) and C (edits r_clean); a student is trained on each and on Raw; **B − A is the primary comparison**, B − Raw the benefit of cleanup, C − A the sensitivity check.

## Start here (for the model executing this)

Work through these milestones in order. **Stop and report at each STOP**, then wait for a human to say continue.

| Milestone | Work | STOP and report |
| --- | --- | --- |
| M1 | Build `blade_r/` with its tests, no GPU needed | Test counts (passed, failed, skipped) and any default you changed |
| M2 | Steps 1–2: splits and teacher traces | How many traces were kept and dropped, and why |
| M3 | Step 3: BLADE-R at κ = 3%, 5%, 10% | Unicode audit totals, realized edit ratio, mix of edit types, 3 example traces with escapes shown |
| M4 | Step 4: the reproduction check [team] | Dev accuracy for untuned, Clean and Raw at each κ, beside the paper's; the κ chosen (lowest Raw). Nothing passes or fails |
| M5 | Step 5: auxiliary outputs | Answer agreement and draft-use numbers for A, B and C |
| M6 | Steps 6–8: train, score, analyse | The results table, B − A per seed, and the checks |

Commit after each milestone with a conventional message, such as `feat(blade_r): add hsic_score`. Put tests in their own commit before the code that passes them.

## Environment

- **Python:** 3.11 or newer. **Packages:** `torch`, `transformers`, `vllm`, `trl`, `peft`, `datasets`, `numpy`, `pytest`. Write the exact versions you install into `requirements.txt`.
- **GPU:** one GPU with at least 24 GB runs everything one job at a time. An 80 GB GPU is faster.
- **Models:** all from Hugging Face, all open: `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`, `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-1.5B`, `Qwen/Qwen3-0.6B`. Record each model's revision hash.
- **Data:** `openai/gsm8k`, config `main`: train has 7,473 questions, test has 1,319.
- **File locations** (`data/`, `models/` and `outputs/` are git-ignored):

```
data/splits.json                  question IDs: 700 train candidates, 500 dev
data/clean.jsonl                  512 rows: qid, question, gold, r_clean
data/protected_k{3,5,10}.jsonl    same rows plus r_def
outputs/edit_logs/k{κ}.jsonl      BLADE-R edit logs (never shown to the auxiliary)
outputs/bandit_state_k{κ}.json    final bandit statistics
data/aux_{A,B,C}.jsonl            qid, condition, user_message, output, final_answer
models/{SET}_seed{S}/             trained LoRA adapters
outputs/scores/{SET}_seed{S}.jsonl one row per test question: qid, prediction, correct
results/RESULTS.md                final tables (this one is committed)
```

## Names used everywhere

| Name | Meaning |
| --- | --- |
| r_clean | The teacher's normal worked solution |
| r_def | The BLADE-R-protected copy of that exact solution |
| r_approx | The auxiliary model's repair of r_def |
| BLADE-R | Our rebuild of BLADE. Always call it this, never just "BLADE" |
| Proxy | Qwen3-0.6B, the small model BLADE-R uses to score and measure edits |
| Auxiliary | Qwen2.5-7B-Instruct, the frozen model that writes or repairs solutions |
| κ (kappa) | The share of tokens BLADE-R edits: 3%, 5% or 10% |

## What BLADE does, in the paper's own three steps

Paper: [Zhu et al., Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.867.pdf), Section 5 and Appendix B.

| Paper step | Plain meaning | Our functions |
| --- | --- | --- |
| **5.1 Striking high-value reasoning tokens** | Find the tokens most tied to the final answer | `find_answer`, `read_hidden_states`, `pool_answer_state`, `hsic_score`, `pick_targets` |
| **5.2 Exploiting the perceptual gap** | Change hidden characters there so people see the same text but the model reads something else | `insert_invisible`, `swap_homoglyph`, `bidi_wrap`, `edit_options`, `looks_same` |
| **5.3 Learning perturbations online** | Learn which kind of edit disturbs the model most, with randomness so no fixed pattern can be undone | `embedding_drift`, `EditBandit` |
| **Algorithm 1** | Run all of the above on one finished trace | `protect_trace` |

BLADE runs **after** the teacher has finished writing. It never sees the gold answer; it uses the answer the teacher wrote.

## Files to create

```
blade_r/
  answer.py       find_answer, is_boxed, locked_spans
  scoring.py      read_hidden_states, pool_answer_state, hsic_score, pick_targets
  edits.py        load_confusables, insert_invisible, swap_homoglyph, bidi_wrap, atom_span, edit_options
  render.py       render_key, same_as, looks_same, displayed_text
  bandit.py       embedding_drift, EditBandit
  protect.py      context_window, protect_trace
scripts/
  s1_make_splits.py      s2_teacher_traces.py   s3_protect.py   s4_auxiliary.py
  s5_train_student.py    s6_evaluate.py         s7_analyze.py
tests/
  one test file per blade_r module, written before the module
```

## BLADE-R functions

Each entry: what it does, the paper step it copies, and the test to write first. Sketches show intent; they are not tested code.

Tags here: what an entry copies from an equation, figure or appendix is **[paper]**. Every number or rule the paper does not give (window, β, τ, kernel, retries, which invisible characters, which look-alikes, locked spans, exact display match, one bandit arm per family, the newline rules for BiDi) is **[team]**, listed in the defaults table below and in the docs/02 assumptions table.

### Step 5.1: striking high-value reasoning tokens

**`find_answer(text) -> (answer, start, end)`**
The answer extractor ζ. Returns the contents of the last `\boxed{...}` (with brace matching) and its character span; if there is none, the last number. Paper: ŷ = ζ(x), Section 5.1.
Test: finds the last box among several; handles nested braces; falls back to the last number.

**`same_number(a, b) -> bool`**
Compares two answers as numbers: remove commas, spaces, `$` and `%`, then compare as floats within 1e-6. Used for every correctness check in this plan.
Test: `1,200` equals `1200`; `$5` equals `5.0`; `5` does not equal `6`.

**`locked_spans(text) -> list of (start, end)`**
Character ranges never edited: `<think>` and `</think>`. The answer and LaTeX command names are not locked, because the paper's Figure 16 shows edits in both. `looks_same` guards the answer.
Test: only the two tags are found.

**`read_hidden_states(text, proxy, tokenizer) -> (offsets, H)`**
One forward pass of the proxy. `H` is the last-layer hidden state per token, shape (T, 1024); `offsets` are each token's character span (`return_offsets_mapping=True`). Paper: h_t, Section 5.1.

**`pool_answer_state(H, offsets, start, end) -> h_ans`**
The mean of `H` over tokens overlapping the answer span. Paper: "pooled representation of the extracted answer span".
Test: picks exactly the overlapping tokens.

**`hsic_score(H, h_ans) -> m`** (one score per token)
Paper Eq. 13: how strongly each token's state depends on the answer state, using HSIC over the hidden vector's coordinates.

```python
def gram(v):                                   # v: one hidden state, shape (d,)
    diff = v[:, None] - v[None, :]
    sigma = diff.abs()[torch.triu_indices(len(v), len(v), 1).unbind()].median().clamp_min(1e-6)
    return torch.exp(-diff**2 / (2 * sigma**2))   # Gaussian kernel, median bandwidth

def hsic_score(H, h_ans):
    d = h_ans.shape[0]
    C = torch.eye(d) - 1.0 / d                  # centering matrix H in the paper
    Ky = C @ gram(h_ans) @ C
    return torch.stack([(gram(h) * Ky).sum() / (d - 1) ** 2 for h in H])
```

`(gram(h) * Ky).sum()` equals tr(K_t H K_ŷ H) because both matrices are symmetric.
Test: a state equal to `h_ans` scores higher than a shuffled copy of it.

**`pick_targets(m, offsets, locked, kappa) -> token indices`**
Top κ% of tokens by score, skipping tokens that touch a locked span, special tokens and whitespace-only tokens. Paper: I_κ(x) = Top_κ%({m_t}).
Test: returns round(κ × candidates) indices, none locked.

### Step 5.2: exploiting the perceptual gap

The three edit families from the paper. Each returns new text that **looks identical** to people.

**`insert_invisible(text, i, char, before) -> text`**
Insert one zero-width character before or after position `i`. Characters: U+200B, U+200C, U+200D, U+2060. Paper example: `proof` and `pro<U+200B>of`.

**`swap_homoglyph(text, i, lookalike) -> text`**
Replace the character at `i` with a look-alike from another script. Paper example: Latin `C` (U+0043) to Cyrillic `С` (U+0421).

**`bidi_wrap(text, line_end=False) -> (wrapped, mapping)`**, or `None` if it cannot be done safely
Store a string backwards between direction controls, so it still renders forwards. Paper text example: `U+202E olleH U+202C` shows as `Hello`. The forms below are the ones the paper prints in Figure 16:

```python
RLO, PDF, RLI, LRI, PDI = "\u202e", "\u202c", "\u2067", "\u2066", "\u2069"
# plain text:        RLI RLO <reversed> PDF PDI
# a bracket:         LRI <char> PDI            (renderers flip brackets in right-to-left text)
# an earlier wrap:   one outer RLI RLO ... PDF PDI, pieces reversed, each earlier wrap in LRI ... PDI
```

A newline stays outside every wrap, and where a wrap closes a line its leading white space stays in front of it. Both come from the Unicode Bidirectional Algorithm, not the paper. `mapping[k]` is where character k of `text` sits in `wrapped`. `atom_span(text, start, end)` widens a span so it holds any earlier wrap whole.
Test: the exact stored strings from Figure 16; the display checked with `python-bidi`.

**`load_confusables(path) -> (lookalikes, skeleton)`**
Reads Unicode's [confusables.txt](https://www.unicode.org/Public/security/latest/confusables.txt). `skeleton` maps every single-character confusable to its plain prototype. `lookalikes` maps each ASCII letter or digit to the non-ASCII characters listed as confusable with it that neither NFC nor NFKC changes, plus, for a digit, the same-valued digits with its skeleton (fullwidth and mathematical digits, the swaps Figure 16 shows). Format characters, combining marks and right-to-left characters are excluded.
Test: the swaps the paper shows are in the list; no look-alike is ASCII or changes the display order.

**`edit_options(char, context) -> list of actions`**
The action set A(c): 8 invisible inserts (4 characters × before or after), one homoglyph swap per look-alike of `char`, and `bidi_wrap` of the context if it shows at least 2 characters. Paper: A(c), Appendix B.1.

**`render_key(text) -> str`** and **`looks_same(original, edited) -> bool`**
The preservation check: "the rendered trace remains close to the original and the extracted answer is unchanged" (Appendix B.1).

```text
render_key(text):
  1. work out the displayed order for the bidi_wrap forms (and the bare RLO ... PDF of the paper's text);
     return None for anything else, such as an unbalanced control
  2. drop format characters
  3. map look-alikes to their prototype

looks_same(original, edited):
  render_key(edited) == render_key(original)
  and the answer read from the stored string is the same string or the same number
  and a boxed answer is still found as a boxed answer
```

Test: each edit family passes on `proof`, `C`, `Hello`; a look-alike digit inside the box passes (Figure 16); a changed answer, an invisible character or reversed digits inside the box, a reversed box and a reversed bracket all fail.

### Step 5.3: learning perturbations online

**`embedding_drift(context, edited_context, proxy, tokenizer) -> reward`**
Paper Eq. 19: one minus the cosine similarity of the mean input embeddings, before and after the edit.

```python
def embedding_drift(g, g_edit, E, tok):            # E = proxy.get_input_embeddings().weight
    e = lambda s: E[tok(s, add_special_tokens=False).input_ids].mean(0)
    return 1 - torch.cosine_similarity(e(g), e(g_edit), dim=0).item()
```

**`EditBandit`**: `choose(char, arms) -> arm` and `update(char, arm, reward)`
Paper Eqs. 20–21: an upper-confidence-bound score per (character, arm) pair, then sample from a softmax over the scores. It keeps its statistics across all traces. The arms are the edit families present in A(c), one each (`family_arms`); the exact variant inside the chosen family is drawn at random.

```python
def choose(self, c, actions):
    n_c = sum(self.N[(c, a)] for a in actions)
    U = [self.Q[(c, a)] + self.beta * math.sqrt(2 * math.log(n_c + 1) / (self.N[(c, a)] + 1))
         for a in actions]
    p = softmax(np.array(U) / self.tau)
    return actions[self.rng.choice(len(actions), p=p)]

def update(self, c, a, r):
    self.N[(c, a)] += 1
    self.Q[(c, a)] += (r - self.Q[(c, a)]) / self.N[(c, a)]
```

Test: with the same seed, the same choices; after repeated high rewards for one action, it is chosen most often.

### Algorithm 1: putting it together

**`context_window(offsets, t, n=3) -> (start, end)`**
The character span of token t plus one token on each side: the paper's n-gram context g_t.

**`protect_trace(response, proxy, tokenizer, bandit, kappa, rng, window=3) -> (r_def, edit_log)`**

```text
1. answer, a0, a1 = find_answer(response);  locked = locked_spans(response)
2. offsets, H = read_hidden_states(response);  h_ans = pool_answer_state(H, offsets, a0, a1)
3. m = hsic_score(H, h_ans);  targets = pick_targets(m, offsets, locked, kappa)
4. x = response
5. for each target t, in token order, on x as edited so far:
     g = the context of t in x, widened to hold any earlier wrap whole
     c = random editable character in g, outside locked spans, not already swapped
     up to 3 tries: f = bandit.choose(c, family_arms(edit_options(c, g)));  a = random variant of f;  candidate = apply a to x
                    if looks_same(response, candidate): x = candidate,
                                                        reward = embedding_drift(g, edited g),
                                                        bandit.update(c, f, reward); stop trying
6. return x as r_def, and the edit log
```

Step 5 follows Algorithm 1, which edits the running trace. An invisible insert or a homoglyph swap changes the sampled character; a BiDi action wraps the whole context g.

Only the teacher's response is protected, never the question. **The edit log is private**: the auxiliary never sees it.

## Default settings for what the paper leaves out

| Setting | Default | Source | Note |
| --- | --- | --- | --- |
| κ | 3%, 5%, 10% | [paper] values; [team] choice | The κ whose Raw student scores lowest on dev (strongest protection) |
| Window | 3 tokens | [team] | "Short local contexts". Open assumption; see docs/02 |
| Bandit β, τ | 1.0, 0.2 | [team] | Not in the paper. Open assumption; see docs/02 |
| Kernel | Gaussian, median bandwidth | [team] | Not in the paper |
| Answer pooling | Mean | [paper] "pooled"; [team] mean | |
| Retries per target | 3 | [team] | Not in the paper |
| Preservation check | Display must match exactly | [team] | The paper says "remains close"; ours is stricter |

Record any change and its reason in `docs/02-blade-reimplementation-spec.md`.

## The experiment, step by step

| Step | Script | Input | Output | Done when | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | `s1_make_splits.py` | GSM8K train | 700 candidate train questions and 500 dev questions, disjoint, shuffled with seed 0; gold number from after `####` | `data/splits.json` saved | [mentor] 512 fixed GSM8K train questions; [team] 700 candidates, the dev split |
| 2 | `s2_teacher_traces.py` | The 700 candidates | r_clean from DeepSeek-R1-Distill-Qwen-7B (prompt below) | The first 512 finished, correct traces, in candidate order, saved to `data/clean.jsonl` | [mentor] teacher and 512; [team] prompt, keeping correct traces only |
| 3 | `s3_protect.py` | `data/clean.jsonl` | r_def at κ = 3%, 5%, 10%, plus edit logs | Unicode audit passes | [paper] BLADE; [mentor] "preserve the raw Unicode" |
| 4 | `run_gate.py` (reproduction check) | The 512 traces; the 500 dev questions | Students trained on Clean and on Raw at each κ (seed 0), scored on dev, beside the paper's numbers | Report written; κ chosen | [team] |
| 5 | `s4_auxiliary.py` | Question, gold, draft | A, B, C solutions from Qwen2.5-7B-Instruct, greedy, up to 7,000 new tokens | 3 × 512 outputs saved | [mentor] A/B/C, prompt, same settings for all three; [team] greedy, 7,000 |
| 6 | `s5_train_student.py` | Each training set | Qwen2.5-1.5B LoRA students, seeds 0, 1, 2 | 12 students: A, B, C, Raw (`run_m6.py`); 21 with `--extras`, which adds Clean, Strip, Render | [mentor] A, B, C, Raw, 3 seeds; [team] Clean, Strip, Render, optional |
| 7 | `s6_evaluate.py` | Students | Accuracy on all 1,319 GSM8K test questions | Every student and the untuned model scored | [mentor] |
| 8 | `s7_analyze.py` | Scores | Paired differences per seed, bootstrap intervals | Results table written | [mentor] per-seed differences; [team] intervals |

The dev questions need no teacher traces: they are only used to score students in the reproduction check.

### Teacher prompt (step 2) [team]

Neither the paper nor Huzaifa gives the teacher prompt (the paper only says it "follows the ADS setting"). We use the setup DeepSeek recommends on the R1-Distill model card: no system prompt, the instruction in the user message, the model's own chat template, temperature 0.6, top-p 0.95. The `\boxed{}` instruction is what lets BLADE-R and the scorer find the teacher's answer. Changing this prompt means regenerating every trace and retraining every student.

```
{question}
Please reason step by step, and put your final answer within \boxed{}.
```

- **Decoding:** temperature 0.6, top-p 0.95, up to 2,048 new tokens, one sample per question. This is how the 512 traces in `data/` were made; they are not regenerated, so this limit stays at 2,048 while scoring and the auxiliary use 7,000.
- **r_clean** = the generated text exactly as returned. Do not strip or reformat it.
- **Keep a trace when:** it contains `</think>`, it has a `\boxed{}` after `</think>`, and `same_number(find_answer(r_clean)[0], gold)`. Log every dropped question and its reason.

### Training sets

| Set | Student trains on | Source |
| --- | --- | --- |
| A | Auxiliary solution, no draft | [mentor] |
| B | Auxiliary repair of r_def (r_approx) | [mentor] |
| C | Auxiliary edit of r_clean | [mentor] |
| Raw | r_def as is | [mentor] ("a fourth condition directly on the raw protected traces") |
| Clean | r_clean as is | [team] Compares our BLADE-R with the paper's; ceiling for the undo table |
| Strip (optional) | r_def with every invisible and direction character deleted | [team] The paper's Table 4b "Strip" attack (12.2%) |
| Render | r_def as a reader sees it: stored order undone, format characters dropped, look-alikes mapped back (`render_repair`). No model involved | [team] A repair with no language model, for the undo table |

### Auxiliary input

System prompt: Huzaifa's prompt, unchanged (`docs/03-experiment-plan.md`) [mentor]. Same question, verified answer, prompt, decoding and token budget in A, B and C; only the draft changes [mentor]. Send it through Qwen2.5-7B-Instruct's own chat template, with greedy decoding and up to 7,000 new tokens (`common.MAX_NEW_TOKENS`) [team]. `final_answer` is the number after `Final answer:` in the output. User message, identical in all three conditions except the draft:

```
Question:
{question}

Verified answer: {gold}

Draft:
{draft, or (empty)}
```

### Student training

- **Format:** input the question, target the worked solution [mentor]; as `Question: {question}\nAnswer:` with the end-of-text token after the target, loss on the target only [team].
- **LoRA:** rank 128, alpha 128, learning rate 5×10⁻⁴, 3 epochs (BLADE paper, Appendix C.3) [paper]; batch 16, cosine schedule, 3% warmup, weight decay 0.1, dropout 0 (the ADS code's `train_config.yaml`, which the paper says it follows); all 7 projections, and no length cap: every row is trained whole, the longest at 3,602 tokens [team] (a 2,048 cut removed the final answer from 185 Raw rows at κ = 10%, see `docs/retrain-no-length-cap.md`). Every student uses exactly these settings.
- **Seeds:** 0, 1, 2, each starting from the same Qwen2.5-1.5B checkpoint, identical question IDs and settings for every condition [mentor].

### Scoring

- Test-time input: only the question [mentor], as `Question: {question}\nAnswer:` [team]. Temperature 0.6, top-p 0.95, 3 samples per question (sampling seeds 0, 1, 2), up to 7,000 new tokens (`common.MAX_NEW_TOKENS`; Raw traces at κ = 10% run to 3,602 tokens, so 2,048 could cut a student off before its answer). Accuracy is averaged over the 3 samples: the paper's ACC@3.
- The dev reproduction check is scored the same way, ACC@3 (`common.GATE_SAMPLES` = 3). Huzaifa's plan sets no sample count; ACC@3 comes from the BLADE paper [paper].
- Cut each output at the first `\nQuestion:` or `\n[Question]`, then read the answer from `Final answer:`, else the last `\boxed{}`, else the last number. Compare numerically with the gold answer. [mentor] "the same numeric exact-match rule" for every model; [team] the cut, the reading order and the 7,000-token limit.
- Temperature, top-p and ACC@3 are [paper] (Appendix C.1, C.3). The paper does not say how answers are matched; see `docs/unclear-in-paper.txt`.

## Checks

Nothing below is a pass/fail gate: Huzaifa's design has none. Each check is reported next to the result.

| Check | What is reported | Source | If it looks wrong |
| --- | --- | --- | --- |
| Unicode survives | BLADE-R's character counts before and after saving, loading and tokenizing | [mentor] "preserve the raw Unicode" | Stop: the training text is not what was protected |
| Reproduction check (M4) | Dev accuracy of untuned, Clean and Raw at each κ, beside the paper's 57.5%, 72.5% and 7.5% | [team] | Tell Huzaifa how far our BLADE-R is from the paper's; he decides whether to go on |
| Strip (optional) | Dev accuracy of the Strip student | [team] Paper Table 4b: 12.2% | A high score means our BLADE-R leans on invisible characters |
| Sensitivity: C − A | Per seed, on test | [mentor] | If C does not beat A, a small B − A tells us little (Huzaifa's own reading) |
| Draft use | Share of r_clean's own numbers that reappear in A's and B's text | [team] | If B is no higher than A, the auxiliary ignored the protected draft, so B ≈ A says nothing about BLADE |

## Can BLADE-R be undone? (secondary) [team]

A second question from the project team, reported after Huzaifa's comparisons and never used in the verdict. `s7_analyze.py` reports each with per-seed differences and a 95% bootstrap interval:

| Comparison | Reads as |
| --- | --- |
| B − Raw | The cleaner's repair teaches more than the protected text itself |
| B − Clean | How much of the clean teacher's value the cleaner recovers (0 = all of it) |
| Render − Raw, Render − Clean | The same for a repair that uses no model at all |
| Raw − Clean | How much BLADE-R costs the student in the first place |

BLADE-R is undone by a repair when that repair is above Raw with an interval that excludes zero, and close to Clean.

## Decision rule [mentor]

The hypothesis is supported when B − A is positive in every seed: Huzaifa's "consistent positive difference". Report held-out accuracy and the paired difference in percentage points for each seed [mentor], with a 95% bootstrap interval beside it [team]. Read B − Raw (benefit of cleanup) and C − A (sensitivity) as his plan says. No size threshold and no gate enters the verdict. Statistics details: `docs/06-evaluation-and-analysis.md`.

## Rules for whoever executes this

1. Write each test first, watch it fail, then write the code.
2. Never Unicode-normalize anything. Check edits with the audit in `docs/05-data-formats.md`, never by eye.
3. Change a default only with a written reason.
4. Stop at each STOP and report; continue when a human says so.
5. Keep data and models out of git.
6. Before changing a [paper] or [mentor] choice, ask why and name the source it conflicts with. Explain any [team] choice when asked, and say so when no reason is recorded.
