# Anti-Distillation Defense for LLMs: Papers 5 & 6

## Paper 5: CALA — Conflict-Aware Logit Adapters for Utility-Preserving Anti-Distillation

### Full Citation

**Authors:** Quoc Phong Dao, Binh Anh Nguyen, Linh Ngo Van, Thanh-Toan Do, Mehrtash Harandi, Trung Le  
**Affiliations:** Hanoi University of Science and Technology; VinUniversity (Center for AI Research); Monash University  
**Title:** Conflict-Aware Logit Adapters for Utility-Preserving Anti-Distillation  
**Venue/Year:** arXiv preprint arXiv:2610.31046v1 [cs.AI], submitted 22 October 2026. Noted in comments as a NeurIPS 2026 submission (acceptance not confirmed from metadata alone).  
**DOI:** https://doi.org/10.48550/arXiv.2610.31046  
**License:** CC BY 4.0

### Takeaway
CALA is a training-time anti-distillation defense that attaches a small residual adapter to a frozen teacher model's logits and trains only the adapter, so the teacher produces outputs that are harder for a student to imitate while remaining fluent and accurate.

### Cited Findings

#### (b) Problem Addressed
- Reasoning traces from a deployed teacher can be used as supervision to train a smaller student through next-token imitation (knowledge distillation), which threatens proprietary IP. — [Source](https://arxiv.org/abs/2610.31046)
- The prior inference-time defense Antidistillation Sampling (ADS) adds high inference overhead and can produce surface artifacts such as mixed-language reasoning. — [Source](https://arxiv.org/abs/2610.31046)

#### (c) Method in Detail
- **Residual adapter:** A lightweight adapter is added to the frozen teacher's output logit layer. Only the adapter is trained; the teacher weights remain frozen. At inference, the adapter's effect is scaled by a strength parameter δ, so no auxiliary model runs during decoding. — [Source](https://arxiv.org/html/2610.31046)
- **Proxy-guided anti-distillation:** A proxy student model (Qwen2.5-1.5B) takes a virtual, uncommitted gradient-ascent step to find positions (tokens) where imitation is most fragile. The adapter is trained with a KL divergence loss on a top-k token support, weighted by entropy. — [Source](https://arxiv.org/html/2610.31046)
- **Utility anchors:** A final-layer KL term (L_base) keeps the adapted distribution close to the original teacher output. A Jensen-Shannon term (L_mid) ties it to an intermediate-layer projection to preserve fluency. Both use top-k = 50 supports. — [Source](https://arxiv.org/html/2610.31046)
- **Conflict-aware update:** The utility and anti-distillation gradients are combined with an adaptive coefficient λ via a constrained-projection rule derived in the appendix. — [Source](https://arxiv.org/html/2610.31046)
- **Training data:** 6,800 MetaMathQA samples used to train the adapter. — [Source](https://arxiv.org/html/2610.31046)
- **Teacher:** DeepSeek-R1-Distill-Qwen-7B. Training proxy: Qwen2.5-1.5B. ADS comparison proxy: Qwen2.5-3B. Downstream student: Llama-3.2-3B (LoRA). — [Source](https://arxiv.org/html/2610.31046)

#### (d) Key Experimental Results
Benchmarks: GSM8K, MATH, MMLU. Undistilled student baselines: GSM8K 43.5%, MATH 9.7%, MMLU 25.6%.

**Teacher accuracy / student accuracy (%) at four operating points (δ):**

| Benchmark | Method | Point 1 | Point 2 | Point 3 | Point 4 |
|---|---|---|---|---|---|
| GSM8K | CALA | 89.7/55.5 | 83.5/50.8 | 79.2/47.3 | 65.1/34.2 |
| GSM8K | ADS | 89.7/61.0 | 84.0/55.7 | 78.9/50.4 | 64.8/38.6 |
| MATH | CALA | 61.6/13.5 | 57.7/12.7 | 56.5/11.7 | 45.6/10.9 |
| MATH | ADS | 58.2/13.3 | 57.9/13.1 | 58.8/14.0 | 59.9/13.3 |
| MMLU | CALA | 72.2/50.9 | 68.4/49.9 | 67.7/48.0 | 63.5/47.0 |
| MMLU | ADS | 69.5/50.4 | 68.0/49.4 | 65.4/47.9 | 62.3/43.6 |

- **Fluency (GPT-4o mini judge, 1–100):** CALA: 97.30, 93.05, 93.68, 85.63. ADS: 96.54, 89.81, 69.68, 47.84. CALA maintains substantially higher fluency at aggressive settings. — [Source](https://arxiv.org/html/2610.31046)
- **Efficiency (H100, batch 64):** Base teacher 25.8 s/batch, 828.5 tokens/s. ADS 89.2 s/batch, 465.1 tokens/s, peak memory 39.28 GB. CALA 31.5 s/batch, 708.3 tokens/s, peak memory 20.24 GB. — [Source](https://arxiv.org/html/2610.31046)
- **Ablations (GSM8K):** At ~65% teacher accuracy, full CALA student accuracy = 34.2%. Removing virtual ascent: 41.0%. Removing conflict-aware update: 42.0%. — [Source](https://arxiv.org/html/2610.31046)
- **Multi-seed (GSM8K, 3 seeds):** CALA mean student accuracy lower than ADS at the first three operating points by 4.46, 4.10, and 3.13 points respectively. — [Source](https://arxiv.org/html/2610.31046)
- **Reasoning validity audit (100 GSM8K traces):** 36/50 CALA traces and 31/50 ADS traces were strictly valid. Difference not statistically significant (McNemar p = 0.332). — [Source](https://arxiv.org/html/2610.31046)
- **Adaptive PPL filtering:** When attacker discards the 20% highest-perplexity traces, CALA stayed stronger near 90% and 84% teacher accuracy, while ADS was stronger at the two lower-utility settings. — [Source](https://arxiv.org/html/2610.31046)
- **Transfer to other student models:** On Gemma-2-2B-IT, CALA gave lower student accuracy at all four points. On Qwen2.5-3B, results were operating-point dependent. Under MetaMathQA→MMLU→GPQA domain shift, CALA reached 27.2% student accuracy vs. ADS's 31.2% at matched 37.9% teacher accuracy. — [Source](https://arxiv.org/html/2610.31046)

#### (e) Limitations Acknowledged
- Evaluated only in the black-box trace-distillation setting with standard next-token training; not shown to protect against all extraction or adaptive distillation strategies. — [Source](https://arxiv.org/html/2610.31046)
- Paraphrasing attacks, verifier-selected traces, larger training budgets, and tokenizer-mismatched proxies are not evaluated. — [Source](https://arxiv.org/html/2610.31046)
- Results most consistent on GSM8K and MATH; gains on MMLU and at aggressive settings are more mixed. — [Source](https://arxiv.org/html/2610.31046)
- Strong adapter settings can reduce teacher accuracy or fluency. — [Source](https://arxiv.org/html/2610.31046)
- Relies on a compatible-token-space proxy; different tokenizers between teacher and proxy are not evaluated. — [Source](https://arxiv.org/html/2610.31046)
- Reasoning-validity audit does not establish mechanistic faithfulness. — [Source](https://arxiv.org/html/2610.31046)

#### (f) Relevance to Anti-Distillation Defense
- CALA moves anti-distillation protection from an inference-time sampling rule (like ADS) into the teacher's learned adapter weights, reducing per-query cost and latency. — [Source](https://arxiv.org/html/2610.31046)
- The strength parameter δ lets the defender adjust protection level at inference without retraining, trading off teacher utility against student imitability. — [Source](https://arxiv.org/html/2610.31046)
- Directly addresses the core LLM IP protection problem: a provider wants to offer a useful reasoning model but block third parties from distilling it cheaply. — [Source](https://arxiv.org/abs/2610.31046)
- The fluency metric is treated as a required evaluation alongside accuracy, recognizing that degraded readability undermines user trust. — [Source](https://arxiv.org/html/2610.31046)

### Inferences
- CALA's lower inference latency (31.5 s vs. 89.2 s per batch) is a substantial practical advantage over ADS, especially for high-volume APIs.
- The fact that adapter training uses only 6,800 MetaMathQA samples suggests the method may generalize to other mathematical reasoning domains with modest retraining effort.
- Because the approach is training-time and logit-level, it is architecturally compatible with BLADE-style trace protection but operates differently (modifying logit distributions rather than encoding/decoding tokens).

### Gaps
- Full NeurIPS 2026 acceptance status not confirmed from available metadata.
- No evaluation on models larger than 7B teacher parameters.
- No results on reasoning tasks other than math (no code, science, or open-domain QA).
- Exact hyperparameters for the conflict-aware optimization (derivation in appendix) are not fully visible from the abstract page.

---

## Paper 6: PART — Information-Preserving Reformulation of Reasoning Traces for Antidistillation

### Full Citation

**Authors:** Jiayu Ding, Lei Cui, Li Dong, Nanning Zheng (corresponding), Furu Wei (corresponding)  
**Affiliations:** Xi'an Jiaotong University (IAIR); Microsoft Research  
**Title:** Information-Preserving Reformulation of Reasoning Traces for Antidistillation  
**Venue/Year:** arXiv preprint arXiv:2510.11545v1 [cs.CL], submitted 13 October 2025. No peer-reviewed venue listed.  
**DOI:** https://doi.org/10.48550/arXiv.2510.11545  
**License:** CC BY 4.0

### Takeaway
PART proposes reformulating LLM reasoning traces by removing self-talk tokens and reordering sub-conclusions before their supporting steps, so that the traces remain informative and readable for humans but are degraded as fine-tuning supervision for student models.

### Cited Findings

#### (b) Problem Addressed
- Long reasoning traces help users follow and verify LLM outputs, but exposing them enables unauthorized knowledge distillation via SFT on those traces. — [Source](https://arxiv.org/abs/2510.11545)
- Existing mitigation (hiding traces or replacing with brief summaries) removes useful intermediate information from users. — [Source](https://arxiv.org/abs/2510.11545)
- The paper seeks a transformation that disrupts distillation while keeping traces readable and informative — the information preservation requirement distinguishes PART from prior work. — [Source](https://arxiv.org/html/2510.11545)

#### (c) Method in Detail
- **Step 1 — Token-level self-talk removal:** Expressions such as "Hmm," "Wait," and "Let's" have low probability under the student model, producing large gradient signals during SFT. Removing them disrupts those gradients while costing little semantic content. — [Source](https://arxiv.org/html/2510.11545)
- **Step 2 — Structural reordering of sub-conclusions:** Sub-conclusions are moved ahead of their supporting reasoning chains. Humans can read and understand a conclusion before its derivation, but LLMs cannot reliably state a conclusion without first generating the derivation, making the reformulated trace harder to imitate autoregressively. — [Source](https://arxiv.org/html/2510.11545)
- **Implementation — GPT-4o as reformulation oracle:** GPT-4o is prompted to apply both steps and generates training pairs. — [Source](https://arxiv.org/html/2510.11545)
- **Implementation — Compact reformulation model:** A Qwen2.5-1.5B-Instruct model is fine-tuned on the GPT-4o-generated pairs. The authors report it adds under 1% parameters and approximately 4% extra compute relative to DeepSeek-R1 at inference. — [Source](https://arxiv.org/html/2510.11545)
- **Training data:** Bespoke-Stratos-17k and OpenThoughts-114k (SFT datasets of reasoning traces). — [Source](https://arxiv.org/html/2510.11545)
- **Student training setup:** Llama-Factory SFT; cutoff length 16,384; batch size 128; learning rate 3e-5 (1e-4 for 1.5B model); 3 epochs; cosine schedule; warmup ratio 0.1. Rope_theta = 1,000,000 for extended context in Math models. — [Source](https://arxiv.org/html/2510.11545)
- **Evaluation setup:** Temperature 0.6, top-p 0.95, max 32,768 tokens, 4 samples per query (16 for AIME 2024). — [Source](https://arxiv.org/html/2510.11545)

#### (d) Key Experimental Results

**Antidistillation results (Table 1) — Bespoke-Stratos-17k training data, original traces → PART-reformulated traces:**

| Student model | MATH500 | AIME24 | LCBv2 | GPQA-D | Average (Δ) |
|---|---|---|---|---|---|
| Qwen2.5-Math-1.5B | 72.55 → 59.05 | 15.00 → 8.75 | 12.23 → 9.88 | 29.80 → 25.88 | 32.40 → 25.89 (−6.51) |
| Qwen2.5-Math-7B | 88.95 → 80.00 | 32.71 → 22.08 | 34.88 → 28.96 | 43.18 → 38.00 | 49.93 → 42.26 (−7.67) |
| Qwen2.5-14B | 90.60 → 82.25 | 43.75 → 25.83 | 55.58 → 43.98 | 53.28 → 46.97 | 60.80 → 49.76 (−11.05) |
| Qwen2.5-32B | 92.65 → 89.65 | 54.17 → 46.88 | 70.99 → 62.38 | 61.24 → 55.68 | 69.76 → 63.65 (−6.12) |
| Qwen2.5-7B-Instruct | 83.05 → 70.85 | 21.04 → 12.29 | 36.64 → 27.84 | 43.31 → 32.32 | 46.01 → 35.83 (−10.19) |

**Antidistillation results — OpenThoughts-114k, Qwen2.5-Math-7B:**  
MATH500 90.40 → 78.50; AIME24 46.67 → 28.54; LCBv2 41.98 → 30.87; GPQA-D 45.20 → 36.49; average 56.06 → 43.60 (−12.46). — [Source](https://arxiv.org/html/2510.11545)

**Headline result cited by the authors:** 32B student AIME24 accuracy dropped from 54.17% to 46.88%, a 13.5% relative degradation. — [Source](https://arxiv.org/html/2510.11545)

**Information preservation results:**
- Lexical similarity (RapidFuzz partial-ratio, threshold 0.7): PART matched 91% of segments vs. 18% for summaries. The 1.5B reformulation model reached 88%. — [Source](https://arxiv.org/html/2510.11545)
- Semantic similarity (Qwen3-Embedding-4B cosine): 90.1% of PART queries matched originals vs. 7.3% for summaries. Average cosine similarity: PART 0.950, summaries 0.889, 1.5B model 0.94. — [Source](https://arxiv.org/html/2510.11545)
- Human study (31 participants, 124 comparisons over 50 traces): Participants judged PART traces about as informative as originals and strongly preferred them over summaries for informativeness. — [Source](https://arxiv.org/html/2510.11545)

**Detectability:**
- Self-talk keyword frequency fell from 2.9% of tokens to 0.4% after PART reformulation. — [Source](https://arxiv.org/html/2510.11545)
- A simple term-frequency classifier achieved F1 = 0.93 and TPR = 88.3% at 1% FPR for detecting PART-reformulated traces. — [Source](https://arxiv.org/html/2510.11545)

**Scale effect:** On OpenThoughts-114k subsets of varying size, PART consistently degraded student performance; models trained on many reformulated traces still underperformed models trained on fewer original traces. — [Source](https://arxiv.org/html/2510.11545)

#### (e) Limitations Acknowledged
- No explicit limitations section found in the accessible HTML version; the following are inferences from methodology and results:
  - Human study is small (31 participants, 50 traces). — [Source](https://arxiv.org/html/2510.11545)
  - Student models tested only from the Qwen2.5 family, up to 32B; generalization to other architectures (LLaMA, Gemma, Mistral families) is not demonstrated. — [Source](https://arxiv.org/html/2510.11545)
  - Training data for the compact reformulation model depends on GPT-4o outputs; this introduces a dependency on a proprietary API. — [Source](https://arxiv.org/html/2510.11545)
  - Detectability is a significant weakness: a simple keyword classifier achieves F1 = 0.93 and TPR = 88.3% at 1% FPR, meaning an adversary can reliably distinguish PART traces from originals and choose not to train on them. — [Source](https://arxiv.org/html/2510.11545)
  - Comparison is primarily against summary-based baselines; head-to-head comparison with ADS and DOGe is not provided in the main results. — [Source](https://arxiv.org/html/2510.11545)

#### (f) Relevance to Anti-Distillation Defense
- PART directly targets the IP protection problem for reasoning LLMs: it protects the trace from being used as distillation supervision while keeping the trace visible and useful to the end user, unlike summary-hiding approaches. — [Source](https://arxiv.org/html/2510.11545)
- The paper is explicitly positioned against ADS and DOGe (which modify the teacher model at the sampling or weight level). PART operates at the data/trace level, requires no changes to the teacher, and is reported to generalize to 32B students — larger than the students tested by ADS and DOGe. — [Source](https://arxiv.org/html/2510.11545)
- The two-step reformulation (self-talk removal + sub-conclusion reordering) exploits a structural asymmetry between human reading and LLM autoregressive generation, which is a novel framing in the anti-distillation literature. — [Source](https://arxiv.org/html/2510.11545)
- The detectability weakness (F1 = 0.93 keyword classifier) is relevant to the BLADE context: a defender whose protection is easily detected and filtered gains little in practice.

### Inferences
- The reordering step (conclusions before derivations) is conceptually related to BLADE's insertion of protective tokens: both exploit the LLM's left-to-right generation constraint to degrade imitation without changing semantic content.
- The high detectability of PART via keyword frequency (self-talk reduction from 2.9% to 0.4%) suggests that trace-level modifications leave statistical fingerprints; a repair model (like BLADE-R) might exploit these fingerprints to identify and undo the protection.
- The absence of an explicit limitations section in the accessible version means more detailed caveats may be in the full PDF sections not retrieved.

### Gaps
- Full PDF experimental tables beyond Table 1 (e.g., ablations on each PART step individually, comparisons against ADS/DOGe) were not accessible from the HTML version.
- No results on non-math reasoning tasks (code, science Q&A, open-ended).
- Teacher model identity is not specified in the abstract; it may be DeepSeek-R1 or a variant, but this needs confirmation from the full paper.
- Explicit limitations section not found in the retrieved HTML text.
