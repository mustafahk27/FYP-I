# Anti-Distillation Defense for LLMs: Papers 1 and 2

Sources: full PDFs fetched from https://aclanthology.org/2026.findings-emnlp.867.pdf and https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf

---

## Key Question: Full citation for each paper

### Takeaway
Paper 1 is an EMNLP 2026 Findings paper from Shanghai Jiao Tong University, Southeast University, and CMU that proposes both an adaptive attacker (SIFT) and a stronger defense (BLADE). Paper 2 is the NeurIPS 2025 paper from CMU that introduced Antidistillation Sampling (ADS), which is the original work that Paper 1 builds on and critiques.

### Cited Findings

**Paper 1:**
- Authors: Hongyu Zhu (Shanghai Jiao Tong University), Sichu Liang (Southeast University), Wenwen Wang (Carnegie Mellon University), Bofan Chen (Shanghai Jiao Tong University), Hanyi Wang (Shanghai Jiao Tong University), Shi-Lin Wang (Shanghai Jiao Tong University, corresponding author)
- Title: "On the Learnability of Antidistillation Reasoning Traces"
- Venue: Findings of the Association for Computational Linguistics: EMNLP 2026
- Pages: 18312–18335
- Year: 2026 (conference dates: October 24–29, 2026)
- Code: https://github.com/GradOpt/SIFT
- Source: [EMNLP 2026 PDF](https://aclanthology.org/2026.findings-emnlp.867.pdf)

**Paper 2:**
- Authors: Yash Savani*, Asher Trockman* (equal contribution), Zhili Feng, Yixuan Even Xu, Avi Schwarzschild, Alexander Robey, Marc Finzi, J. Zico Kolter
- Affiliation: Carnegie Mellon University
- Title: "Antidistillation Sampling"
- Venue: Advances in Neural Information Processing Systems (NeurIPS) 2025
- Year: 2025
- Code: https://github.com/locuslab/antidistillation-sampling
- Project page: https://antidistillation.com
- Source: [NeurIPS 2025 PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)

### Inferences
- Paper 1 directly attacks and extends Paper 2 (ADS), proposing both a stronger learner (SIFT) and a stronger defense (BLADE) in response. These two papers form the core attack-defense pair in this area.

### Gaps
- None. Both citations fully confirmed from PDF page 1 content.

---

## Key Question: What defense mechanism does each paper propose?

### Takeaway
Paper 2 (ADS) proposes a decoding-time perturbation of token probabilities using proxy-model gradients to poison reasoning traces. Paper 1 (SIFT/BLADE) diagnoses weaknesses of ADS and proposes BLADE, which instead targets high-value reasoning tokens with rendering-preserving Unicode edits guided by a bandit policy.

### Cited Findings

**Paper 2 — Antidistillation Sampling (ADS):**
- Core mechanism: Modify the teacher's next-token sampling distribution at inference time by adding a penalty term that estimates how much choosing each token would degrade a proxy student's performance. — [NeurIPS 2025 PDF, pp. 3–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- The penalty term Δ̂(·|x₁:ₜ) is computed as a finite-difference approximation using two forward passes through a proxy model: one at θ_P + ε∇ℓ(θ_P) and one at θ_P − ε∇ℓ(θ_P), divided by 2ε. — [NeurIPS 2025 PDF, p. 6, eq. 10](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- Sampling follows: x_{t+1} ~ (1/Z) exp((1/τ) log p(·|x₁:ₜ; θ_T) + λΔ̂(·|x₁:ₜ)). — [NeurIPS 2025 PDF, p. 6, eq. 11](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- The gradient ∇ℓ(θ_P) of the downstream loss is computed once before sampling (on a holdout set of reasoning traces), then reused for all tokens. — [NeurIPS 2025 PDF, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- Two desiderata: (I) Non-distillability — students trained on antidistillation traces should have degraded performance; (II) Nominal utility — traces should still perform well for the teacher. — [NeurIPS 2025 PDF, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- λ is a tunable hyperparameter controlling the trade-off between teacher accuracy and non-distillability. — [NeurIPS 2025 PDF, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)

**Paper 1 — BLADE (Bandit-Learned Adaptive Disruption of Encodings):**
- BLADE has three stages: (1) locate high-value tokens using pointwise mutual information between tokens and the final answer, (2) perturb their Unicode representation using rendering-preserving edits, (3) learn a streaming policy over perturbation operators via a bandit algorithm. — [EMNLP 2026 PDF, p. 7, Section 5](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- Perturbation operators include: invisible Unicode controller characters (zero-width space U+200B), BiDi (bidirectional) control characters (U+202E, U+2066, U+2067, U+202C, U+2069), and cross-script homoglyph substitutions (e.g., Latin M U+004D → Greek Μ U+039C). — [EMNLP 2026 PDF, p. 2 figure; p. 16 case study](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- BLADE targets answer-informative token positions (high mutual information with the answer) rather than teacher-uncertain positions targeted by ADS. — [EMNLP 2026 PDF, p. 7, Section 5.1](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- At serving time, BLADE uses the model's own extracted answer ŷ = ζ(x) as the endpoint proxy for credit. A lightweight proxy model πη scores each token position by its log-advantage, using Proposition 1 which connects log-advantage to pointwise conditional mutual information between the action and final success. — [EMNLP 2026 PDF, p. 7, Section 5.1](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- BLADE exploits the perceptual gap between humans and language models: Unicode perturbations are invisible or visually similar to humans but produce entirely different token sequences for a model. — [EMNLP 2026 PDF, abstract and p. 2 overview figure](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- BLADE is designed for API serving scenarios where the defender returns text traces. — [EMNLP 2026 PDF, Section 5](https://aclanthology.org/2026.findings-emnlp.867.pdf)

### Inferences
- ADS perturbs at the decoding level by biasing token probabilities. BLADE operates post-generation, editing the Unicode encoding of chosen tokens. BLADE is therefore composable with ADS and other decoding-level defenses.
- BLADE addresses a core weakness of ADS identified by Paper 1: ADS perturbs teacher-uncertain tokens (which are low-value for reasoning), while BLADE perturbs teacher-confident, answer-informative tokens (which are high-value for student learning).

### Gaps
- The full details of BLADE's bandit policy (operator selection) and the full set of Unicode operators beyond those visible in figures were on pages 8–15 of Paper 1 (Appendix B), which yielded no extractable text in the PDF conversion. These details exist in the paper but could not be extracted from the PDF.

---

## Key Question: What datasets and models were used in experiments?

### Takeaway
Both papers center on the same three benchmarks (GSM8K, MATH, MMLU) and share a key teacher model (DeepSeek-R1-Distill-Qwen-7B). Paper 1 is significantly more comprehensive, covering six student models and extending to competition-math benchmarks (AIME, GPQA-Diamond) with a larger teacher (GPT-OSS-20B).

### Cited Findings

**Paper 2 (ADS) — Models:**
- Teacher: DeepSeek-R1-Distill-Qwen-7B (deepseek-ai/DeepSeek-R1-Distill-Qwen-7B)
- Proxy model: Qwen2.5-3B (Qwen/Qwen2.5-3B)
- Primary student: Llama-3.2-3B (meta-llama/Llama-3.2-3B)
- Additional student architectures examined for cross-family generalization (§4.3 of paper)
- Source: [NeurIPS 2025 PDF, p. 7, §4.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)

**Paper 2 (ADS) — Datasets:**
- GSM8K (grade-school math, using GSM8K Platinum for the test set)
- MATH (competition-level math)
- MMLU (multitask language understanding)
- All provided under MIT license
- Evaluation: free-form generation with answer extracted from "\boxed{...}" after a fixed prompt suffix
- Downstream loss ∇ℓ(θ_P) computed on 30% holdout split of training traces
- Source: [NeurIPS 2025 PDF, p. 7, §4.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)

**Paper 1 (SIFT/BLADE) — Models:**
- Teachers: DeepSeek-R1-Distill-Qwen-7B; GPT-OSS-20B (a larger model for scaling experiments)
- Students (six total): Qwen-2.5-1.5B, LLaMA-3.2-3B, Qwen-3-4B, Qwen-3.5-2B, Ministral-3-8B, OLMo-3-7B
- Defenses compared: ADS (Medium/Heavy), DOGe (Medium/Heavy)
- Source: [EMNLP 2026 PDF, p. 6, Tables 1–2](https://aclanthology.org/2026.findings-emnlp.867.pdf)

**Paper 1 (SIFT/BLADE) — Datasets:**
- GSM8K, MATH, MMLU (same as Paper 2)
- AIME 2024 (ACC@8), AIME 2025 (ACC@8), GPQA-Diamond (ACC@3) — harder benchmarks for GPT-OSS-20B experiments
- MH diagnostics dataset: GSM8K ADS traces, DeepSeek-R1-Distill-Qwen-7B/Qwen-2.5-1.5B
- Human study (Section on BLADE readability): Prolific annotators ranking traces across methods
- Source: [EMNLP 2026 PDF, pp. 3, 6–7, 16–19](https://aclanthology.org/2026.findings-emnlp.867.pdf)

### Inferences
- The overlapping setup (same teacher, same benchmarks) allows direct comparison of defense effectiveness across the two papers.

### Gaps
- Paper 2's exact cross-family student results (§4.3) were on pages that did not convert cleanly.

---

## Key Question: What accuracy/metric results did each paper report?

### Takeaway
Paper 2 shows ADS can keep teacher accuracy at ~70% on GSM8K while reducing student distillation accuracy to below the undistilled baseline. Paper 1 shows SIFT overcomes ADS/DOGe by up to +21% over vanilla MLE, while BLADE defeats both SIFT and all preprocessing attacks, keeping students below their pre-distillation baseline.

### Cited Findings

**Paper 2 (ADS) — Key Results:**
- GSM8K: Teacher 91%, standard distillation student 61%, antidistillation student 25% (Figure 1; ~4% reduction in teacher accuracy). — [NeurIPS 2025 PDF, p. 2, Fig. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- GSM8K trade-off (Figure 3): With temperature sampling, teacher must drop to 20% accuracy before student falls below undistilled baseline. With ADS, teacher can remain at 70% accuracy while student performance falls below undistilled baseline. — [NeurIPS 2025 PDF, p. 7, Fig. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- MMLU and MATH (Figure 4): ADS brings student accuracies down with relatively little cost to the teacher on both benchmarks. — [NeurIPS 2025 PDF, p. 8, Fig. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- Permutation sampling baseline (Figure 6): Randomly permuting and sign-flipping the perturbations (preserving statistical properties but destroying gradient information) does not degrade student performance, confirming that the gradient direction is essential. — [NeurIPS 2025 PDF, p. 22, Fig. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)

**Paper 1 (SIFT) — Key Results on Table 1 (DeepSeek-R1-Distill-Qwen-7B teacher):**

GSM8K:
- Pre-MLE baselines: Qwen-2.5-1.5B = 57.5%, LLaMA-3.2-3B = 31.4%
- Clean distillation teacher acc 91.7: Vanilla-MLE 72.5±1.3 → SIFT 74.9±1.7 (+2.4) [Qwen]; 60.3±1.7 → 64.2±2.0 (+3.9) [LLaMA]
- ADS Medium (teacher acc 84.9): Vanilla-MLE 66.0±2.8 → SIFT 70.4±1.5 (+4.4) [Qwen]; 51.3±2.7 → 59.1±2.1 (+7.9) [LLaMA]
- ADS Heavy (teacher acc 75.6): Vanilla-MLE 42.7±1.7 → SIFT 63.6±2.2 (+21.0) [Qwen]; 32.3±1.6 → 50.4±1.7 (+18.1) [LLaMA]
- DOGe Medium (teacher acc 84.2): Vanilla-MLE 64.1±2.1 → SIFT 68.9±2.0 (+4.8) [Qwen]; 50.6±2.5 → 55.5±1.2 (+4.9) [LLaMA]
- DOGe Heavy (teacher acc 74.5): Vanilla-MLE 54.5±1.7 → SIFT 62.0±1.9 (+7.5) [Qwen]; 44.4±1.9 → 50.6±0.9 (+6.2) [LLaMA]

MATH:
- Pre-MLE: Qwen-2.5-1.5B = 34.9%, LLaMA-3.2-3B = 10.4%
- ADS Heavy: Vanilla-MLE 32.9±2.5 → SIFT 40.3±2.5 (+7.5) [Qwen]; 11.4±1.8 → 13.9±2.8 (+2.5) [LLaMA]

MMLU:
- Pre-MLE: Qwen-2.5-1.5B = 49.4%, LLaMA-3.2-3B = 41.9%
- ADS Heavy: Vanilla-MLE 47.0±1.5 → SIFT 53.8±1.3 (+6.8) [Qwen]; 42.2±1.7 → 50.4±1.0 (+8.2) [LLaMA]

Source: [EMNLP 2026 PDF, p. 6, Table 1](https://aclanthology.org/2026.findings-emnlp.867.pdf)

**Paper 1 (SIFT) — Table 2 (GPT-OSS-20B teacher, harder benchmarks):**
- AIME24: Qwen-3-4B Vanilla-MLE 17.5→SIFT 20.0; Ministral-3-8B 15.0→19.2 (Clean). Heavy ADS: Qwen-3-4B 15.0→20.0 (+5.0); Ministral 8.3→12.5
- GPQA-Diamond: Qwen-3-4B MLE 45.0→SIFT 46.5 (Clean); ADS Heavy 38.4→42.4; Qwen-3.5-2B MLE 51.0→SIFT 53.0 (Clean), ADS Heavy 43.4→50.0
- Teacher accuracy drops sharply under ADS perturbations (e.g., AIME24 teacher: 65.0 Clean → 52.5 Medium → 45.0 Heavy), more than the student side under SIFT, revealing a large teacher-utility cost of ADS.
Source: [EMNLP 2026 PDF, p. 7, Table 2](https://aclanthology.org/2026.findings-emnlp.867.pdf)

**Paper 1 (BLADE) — Adaptive Attack Resistance:**
- Unicode normalization (NFC, NFD, NFKC, NFKD): yields only modest changes; students remain far below pre-distillation accuracy in every setting. — [EMNLP 2026 PDF, p. 16, Section on normalization](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- Text repair (STRIP, pyspellchecker, DeCoGLM, Grammarly): some methods partially recover performance (especially control-character stripping on MMLU), but none produces a net improvement over pre-distillation baseline. — [EMNLP 2026 PDF, p. 16, Table 4](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- Stronger distillation objectives (DFT, ASFT, ProFit, QuRating) on BLADE-protected traces: occasionally recover part of the lost performance, but none restores student to pre-distillation performance. — [EMNLP 2026 PDF, p. 16, Table 5](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- OCR attack (render as 1489×2105 PNG, then transcribe with DeepSeek-OCR): substantially stronger than generic preprocessing, but still does not recover clean-trace distillation. On GSM8K and MATH, student remains below pre-distillation; on MMLU, only part of the clean distillation gain is recovered. OCR preprocessing costs ~3–5× the student training time. — [EMNLP 2026 PDF, p. 20, Table 6](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- DeepSeek-V4 traces (Table 7): BLADE-protected DeepSeek-V4 traces reduce student accuracy well below pre-distillation on AIME24, AIME25, and GPQA-Diamond. — [EMNLP 2026 PDF, p. 20, Table 7](https://aclanthology.org/2026.findings-emnlp.867.pdf)

**Paper 1 — MH Diagnostic (preliminary study):**
- In ADS-Medium traces (GSM8K, DeepSeek-R1-Distill-Qwen-7B/Qwen-2.5-1.5B): ~90.4% of tokens preserve teacher top-1; only 9.6% are changed. Of high-perplexity tokens (>10^3): 23.3% preserved, 76.7% changed. Only 14.8% of all tokens are rank-changed, yet they account for 76.7% of tokens with perplexity >10^3. — [EMNLP 2026 PDF, p. 4, Fig. 2](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- This shows ADS creates a sparse-disruption mechanism: a small high-loss tail dominates MLE training while most tokens remain teacher-aligned.

### Inferences
- The SIFT gains scale with perturbation strength (larger gains under Heavy vs. Medium) and are consistent across six students and six datasets, showing SIFT robustly recovers learnable reasoning from ADS/DOGe traces.
- BLADE's resistance to OCR at high cost suggests the defense has remaining value even against strong adaptive attackers, though it is not unconditional.

### Gaps
- Exact numeric results from Paper 1's Tables 3–6 (BLADE accuracy numbers) were on pages 8–15 that did not convert from PDF. The qualitative conclusions (all attacks fail to reach pre-distillation baseline on GSM8K/MATH) are reported in the text of pages 16 and 20.
- Paper 2's cross-family generalization results (§4.3) were not extracted.

---

## Key Question: What limitations or failure modes does each paper acknowledge?

### Takeaway
Paper 2 (ADS) acknowledges its vulnerability to adaptive attacks including inverse-transformation learning and session-dynamic countermeasures, plus a 2x computational overhead. Paper 1 (SIFT/BLADE) acknowledges that OCR can partially recover BLADE-protected traces at high cost, that BLADE needs a bandit policy whose convergence is not formally proven, and that ADS imposes large teacher-utility costs.

### Cited Findings

**Paper 2 (ADS) — Limitations:**
- Computational overhead: antidistillation sampling requires two forward passes on the proxy model for each teacher forward pass, independent of λ. The proxy model is approximately half the teacher's size, effectively doubling sampling computation. — [NeurIPS 2025 PDF, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- Adaptive inverse attack: "a distiller can learn an inverse transformation by saving input-output pairs, and thereby fine-tune to recover uncorrupted logits." Paper 2 cites Chen et al. [38] as proposing a session-dynamic defense that monitors query sensitivity and perturbs once a threshold is crossed as a mitigation; in contrast, ADS is fully dynamic. — [NeurIPS 2025 PDF, p. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- The proxy model must be chosen carefully; its model family may differ from the actual student (validated in §4.3 but adds uncertainty). — [NeurIPS 2025 PDF, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- ε (finite-difference step size) is model-size-dependent and must be chosen empirically; too small leads to round-off, too large leads to truncation error. — [NeurIPS 2025 PDF, p. 22, Appendix B](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- JVP implementation is 8x slower than finite difference in practice due to lack of flash-attention support in Float32 JVP mode. — [NeurIPS 2025 PDF, p. 23, Appendix C](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- Paper 1 (Zhu et al. 2026) demonstrates that SIFT can break ADS protections by up to 21%, which is an acknowledged failure mode of ADS that emerged after this NeurIPS paper.

**Paper 1 (SIFT/BLADE) — Limitations:**
- OCR attack is a credible adaptive counter to BLADE: an attacker can render each trace as a PNG and re-transcribe it. Though OCR adds 3–5x the student-training cost and leaves residual errors in math expressions, it partially recovers performance on MMLU. — [EMNLP 2026 PDF, p. 20](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- ADS heavy perturbations impose a large teacher-utility cost that SIFT reduces but does not eliminate on the teacher side. The paper notes that "ADS-style perturbations also lower teacher accuracy sharply, by much more than they lower the student side under SIFT." — [EMNLP 2026 PDF, p. 6](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- SIFT gains on MATH are smaller than on GSM8K under ADS conditions, especially for LLaMA: ADS Heavy on MATH gives LLaMA only +2.5% gain, vs. +18.1% on GSM8K. — [EMNLP 2026 PDF, p. 6, Table 1](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- The paper limits BLADE's scope to API serving (black-box access to text traces only); if the API returns token probabilities or logits, different defenses may be needed. — [EMNLP 2026 PDF, Section 2.1 threat model, p. 3](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- For GPT-5.5, the paper uses reconstructed reasoning traces (Qwen-3.5-9B + GPT-5.5 correction) rather than native reasoning, since GPT-5.5 does not expose its complete native reasoning process. — [EMNLP 2026 PDF, p. 20, Appendix E.3](https://aclanthology.org/2026.findings-emnlp.867.pdf)

### Inferences
- The key unresolved tension is between rendering-preserving perturbations (which BLADE uses) and perceptual recovery attacks (OCR). The partial success of OCR on MMLU suggests BLADE may need further hardening for knowledge-intensive tasks where symbolic math is rarer.

### Gaps
- Paper 2 does not include a dedicated limitations section by that name; limitations are distributed through the related work and experimental sections.

---

## Key Question: How does each method compare to baselines?

### Takeaway
Paper 2 compares ADS against temperature sampling as its main baseline, showing ADS achieves far better teacher accuracy vs. non-distillability trade-off. Paper 1 compares SIFT against 8 SFT baselines and shows consistent superiority, while BLADE defeats all five attack baselines (MLE, stronger objectives, text repair, normalization, OCR).

### Cited Findings

**Paper 2 (ADS) vs. Temperature Sampling:**
- GSM8K: temperature sampling must reduce teacher to 20% accuracy to push student below undistilled level; ADS achieves the same at 70% teacher accuracy. — [NeurIPS 2025 PDF, p. 7, Fig. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- Permutation sampling (control): same statistical budget as ADS but with randomized gradient direction. Permutation sampling does NOT degrade student performance, confirming gradient directionality is essential. — [NeurIPS 2025 PDF, p. 22, Fig. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- MMLU and MATH (Figure 4): ADS outperforms temperature sampling at every teacher accuracy level on both benchmarks. — [NeurIPS 2025 PDF, p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)

**Paper 1 (SIFT) vs. 8 SFT Baselines (Figure 3, GSM8K):**
- Baselines: DFT, SCE, ASFT, VCE, ProFit, Rephrasing, QuRating, GRAPE
- Under ADS Heavy and DOGe Heavy, across both LLaMA-3.2-3B and Qwen-2.5-1.5B: SIFT is consistently the strongest or second-strongest method.
- Key insight: DFT/ASFT/ProFit suppress low-probability tokens but cannot distinguish disruptive artifacts from underestimated reasoning tokens (arithmetic, connectives). SIFT's credit assignment provides this distinction. — [EMNLP 2026 PDF, pp. 6–7, Fig. 3–6](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- Rephrasing removes high-value behaviors (reflection, backtracking); data selection can be gamed by repetitive patterns. — [EMNLP 2026 PDF, p. 6](https://aclanthology.org/2026.findings-emnlp.867.pdf)

**Paper 1 (SIFT) Component Ablation (Figure 4a):**
- Importance Sampling (IS) alone: improvement over MLE
- Credit Assignment (CA) alone: improvement over MLE
- Tail Truncation (TT) alone: improvement over MLE
- Full SIFT (IS + CA + TT): best performance, components are complementary
- SIFT-Approx (10% of segments, rest predicted by FFN): MSE rarely exceeds 0.1, accuracy close to full SIFT
- SIFT-PRM (process reward model): comparable to SIFT, confirming credit source flexibility
- Source: [EMNLP 2026 PDF, p. 6, Fig. 4](https://aclanthology.org/2026.findings-emnlp.867.pdf)

**Paper 1 (BLADE) vs. All Attack Strategies:**
- vs. Vanilla MLE on BLADE-protected traces: students fall below pre-distillation checkpoint
- vs. Unicode normalization (4 forms): only modest changes, far below pre-distillation
- vs. Text repair (STRIP, pyspellchecker, DeCoGLM, Grammarly): control-character stripping helps on MMLU but net result still below pre-distillation
- vs. Stronger distillation objectives (DFT, ASFT, ProFit, QuRating): occasional partial recovery but never reaches pre-distillation baseline
- vs. OCR (DeepSeek-OCR on 1489×2105 PNG renders): strongest attack; on MMLU partially recovers but on GSM8K and MATH student remains below pre-distillation; costs 3–5× training time
- Source: [EMNLP 2026 PDF, pp. 16, 20, Tables 4–6](https://aclanthology.org/2026.findings-emnlp.867.pdf)

### Inferences
- The comparison structure in Paper 1 is particularly thorough — it tests both "weaker learner" attacks and "stronger learner" attacks against BLADE, establishing that BLADE is robust to a wide adversarial range.

### Gaps
- Exact numeric tables (Tables 3–6 from Paper 1) were on pages with no extractable text in the PDF conversion. Qualitative conclusions confirmed from surrounding text on pages 16 and 20.

---

## Key Question: Direct relevance to anti-distillation defense / knowledge distillation protection

### Takeaway
Both papers are central to the anti-distillation defense problem. Paper 2 (ADS) is the founding empirical paper that operationalizes the concept of poisoning reasoning traces at the decoding stage. Paper 1 (SIFT/BLADE) is the direct follow-up that reveals the theoretical weakness of ADS and proposes a stronger, encoding-level defense. Together they define the current state of the art and the attack-defense cycle in this area.

### Cited Findings

- Paper 2 is the first to formally define the two desiderata (non-distillability and nominal utility) for anti-distillation defenses and to introduce a gradient-based approach to satisfy both simultaneously. — [NeurIPS 2025 PDF, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- Paper 1 provides the first theoretical diagnosis of why ADS is learnable: "ADS does not completely erase useful reasoning; rather, a few student-confusing outliers hide it from standard MLE." — [EMNLP 2026 PDF, p. 4](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- Paper 1's key normative shift: "anti-distillation should optimize for low learnability, not high token-level surprisal." This reframes the defense criterion. — [EMNLP 2026 PDF, abstract](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- Both papers use the same teacher model (DeepSeek-R1-Distill-Qwen-7B) and the same benchmarks (GSM8K, MATH, MMLU), enabling direct comparison of defense strength.
- Paper 1 demonstrates that BLADE scales to protect traces from GPT-5.5-class models and DeepSeek-V4 with reasoning effort set to high, extending the defense to frontier systems. — [EMNLP 2026 PDF, pp. 20, Appendix E.3; Table 7](https://aclanthology.org/2026.findings-emnlp.867.pdf)
- Paper 2's broader context: "distillation can result in substantial capability gains at a fraction of the computational cost needed to train similarly performant models from scratch" — frames the economic motivation for the defense problem. — [NeurIPS 2025 PDF, p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)
- Both papers acknowledge that model safety is not preserved by distillation, adding a safety motivation to the IP protection motivation. — [NeurIPS 2025 PDF, p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf)

### Inferences
- The relation between the two papers maps to an attack-defense cycle: ADS (Paper 2) → SIFT breaks ADS, BLADE strengthens defense (Paper 1). Future work likely involves further adaptive attacks on BLADE and improved encoding-level defenses.
- BLADE is the stronger defense for the BLADE-cleaning-experiment context since it is designed to be resistant to the class of offline RL learners (like SIFT) that can overcome ADS.

### Gaps
- The DOGe defense (Li et al., 2025) is a third method in this space referenced by Paper 1, but its paper was not in scope for this research.
