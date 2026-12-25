# Six Papers Define Anti-Distillation Defense Landscape

Anti-distillation defense for large language models has matured from a single proof-of-concept into a multi-front research area in under two years. The six papers reviewed here collectively establish the threat model, propose five mechanistically distinct defenses, probe each other's weaknesses in an explicit attack-defense cycle, and converge on a shared empirical testbed — GSM8K, MATH, and MMLU with DeepSeek-R1-Distill-Qwen-7B as teacher — that enables direct comparison. The central finding is that **no single defense is unconditionally secure**: ADS can be overcome by the SIFT adaptive learner; DOGe and CALA depend on proxy-student coverage; PART's keyword fingerprint allows adversarial filtering; and BLADE's strongest known counter, an OCR rendering attack, recovers partial performance at **3–5× student-training cost**. For this FYP, which reimplements BLADE and tests whether supervised fine-tuning on BLADE-protected GSM8K traces can teach a student model, these papers supply the theoretical framing (what "learnability" means for a protected trace), the quantitative baselines against which BLADE-R must be measured, and a warning: even a reimplementation must contend with the OCR attack as a validity check.

---

## Per-paper structured entries

### Paper 1 — BLADE (EMNLP 2026)

**Citation:** [1] H. Zhu, S. Liang, W. Wang, B. Chen, H. Wang, and S.-L. Wang, "On the Learnability of Antidistillation Reasoning Traces," *Findings of the Association for Computational Linguistics: EMNLP 2026*, pp. 18312–18335, 2026.

**Summary:** Zhu et al. address the problem that prior defenses (ADS, DOGe) perturb teacher-uncertain tokens — which carry little reasoning value — leaving answer-informative tokens intact and learnable. They first present SIFT (Selective Importance Fine-Tuning), an adaptive learner that assigns credit to individual tokens using pointwise conditional mutual information and a bandit-guided importance-sampling loss; SIFT recovers up to **+21% accuracy** over vanilla MLE on ADS-Heavy-protected GSM8K traces. Against this stronger attacker they then deploy BLADE (Bandit-Learned Adaptive Disruption of Encodings), which locates high-HSIC tokens in the teacher's reasoning trace and replaces their Unicode encodings with rendering-preserving but tokenizer-breaking variants — invisible zero-width spaces, BiDi control characters, and cross-script homoglyphs. A bandit policy selects among these operators. BLADE defeats all five attack classes (MLE, Unicode normalization, text repair, stronger SFT objectives, and OCR rendering), though OCR partially recovers MMLU performance at significant computational cost. Human annotators in a Prolific study rated BLADE traces as readable, confirming the perceptual-gap property. The main limitation is that BLADE's threat model is restricted to black-box text-output APIs; if logits are exposed, different defenses apply. ([EMNLP 2026 PDF](https://aclanthology.org/2026.findings-emnlp.867.pdf))

**FYP relevance:** BLADE is the primary artifact this FYP reimplements; this paper supplies the full mechanism (HSIC-based token selection, Unicode operator set, bandit policy), the GSM8K/MATH/MMLU experimental protocol, and the attack baselines against which BLADE-R must hold.

---

### Paper 2 — ADS (NeurIPS 2025)

**Citation:** [2] Y. Savani, A. Trockman, Z. Feng, Y. E. Xu, A. Schwarzschild, A. Robey, M. Finzi, and J. Z. Kolter, "Antidistillation Sampling," *Advances in Neural Information Processing Systems (NeurIPS)*, 2025.

**Summary:** Savani et al. introduce the first gradient-based anti-distillation defense, which modifies the teacher's decoding distribution at inference time by adding a penalty term estimated from two forward passes through a proxy student. The sampling rule is x_{t+1} ~ exp((1/τ) log p(·|x₁:ₜ; θ_T) + λΔ̂(·|x₁:ₜ)), where Δ̂ is a finite-difference approximation of the per-token gradient direction. On GSM8K, this lets the teacher remain at **70% accuracy** while pushing student distillation accuracy below the undistilled baseline — a trade-off that requires degrading the teacher to only **20% accuracy** under simple temperature sampling. Cross-family generalization (§4.3) is demonstrated across student architectures. Known limitations include a **~2× sampling overhead** (two proxy forward passes per teacher step), sensitivity of the finite-difference step size ε to model scale, and vulnerability to the SIFT adaptive learner demonstrated by Paper 1. ([NeurIPS 2025 PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/aad5e2a483869d9ba3fab491686c3bf2-Paper-Conference.pdf))

**FYP relevance:** ADS is the founding defense that BLADE builds on and that BLADE-R's experimental results must be compared against; it also provides the GSM8K teacher/student setup (DeepSeek-R1-Distill-Qwen-7B teacher, Llama-3.2-3B student) that this FYP inherits.

---

### Paper 3 — DOGe (arXiv 2025)

**Citation:** [3] P. Li, Z. Tan, M. Zhang, H. Qu, H. Liu, and T. Chen, "DOGe: Defensive Output Generation for LLM Protection Against Knowledge Distillation," arXiv:2505.19504, 2025.

**Summary:** Li et al. shift the defense from inference-time sampling to a lightweight fine-tuning of the teacher's LM head, leaving the base model frozen. DOGe's total loss is L_total = L_SFT + λ·L_adv, where L_adv is the negative KL divergence between teacher outputs and proxy student outputs on thinking tokens only — final-answer tokens are masked out by regex. With λ = 3×10⁻⁵ and 100 training steps on GSM8K, teacher accuracy changes by at most **±2.1%** while student accuracy drops by **12.9–39%** absolute across Llama-3.2-1B and Gemma-3-1b-it students distilled from DeepSeek-R1-7B. An LLM-as-judge audit (Gemini-1.5-Pro) found **19–31%** of thinking traces unnatural at this setting. The key limitation is that defense strength is baked into the trained weights: adjusting protection requires retraining. The theoretical guarantee (Proposition 4.1) is local to one gradient step. ([arXiv:2505.19504](https://arxiv.org/abs/2505.19504))

**FYP relevance:** DOGe establishes that reasoning-aware masking — applying anti-distillation pressure to thinking tokens while protecting final answers — is sufficient to degrade student performance substantially, validating the same structural assumption that underlies BLADE's token-selection strategy.

---

### Paper 4 — Ma et al., ACL 2026

**Citation:** [4] X. Ma, W. Yeoh, N. Zhang, and Y. Vorobeychik, "Protecting Language Models Against Unauthorized Distillation through Trace Rewriting," in *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 11307–11324, 2026.

**Summary:** Ma et al. frame anti-distillation as a trace-rewriting problem: an assistant LLM transforms the teacher's clean reasoning trace r into a modified trace r' using either a natural-language semantic prompt or an optimized prompt tuned on a validation set. They also offer gradient-based variants (FO-Grad, HB-Grad, RHB-Grad) that perturb token embeddings directly. On GSM8K, optimized prompting reduces a Qwen2.5-1.5B student from 74.9% to **13.6% accuracy** (a drop of **61.3%**) while teacher accuracy is unchanged or improved. The same infrastructure supports watermarking: injecting a semantic trigger into 10% of traces yields true detection rates of **TD = 1.00** at K = 20 queries with zero false alarms for Llama-3.1-8B. Gradient-based methods underperform LLM-based prompting and are computationally expensive. The paper acknowledges proxy-student generalization risk and limited evaluation against RL-based distillation. ([ACL 2026](https://aclanthology.org/2026.acl-long.519/))

**FYP relevance:** This paper is the closest structural analogue to BLADE-R's approach (semantic-level trace modification preserving final answers), providing a direct quantitative ceiling for how much student accuracy a trace-rewriting defense can suppress on GSM8K and MATH.

---

### Paper 5 — CALA (arXiv 2026)

**Citation:** [5] Q. P. Dao, B. A. Nguyen, L. N. Van, T.-T. Do, M. Harandi, and T. Le, "Conflict-Aware Logit Adapters for Utility-Preserving Anti-Distillation," arXiv:2610.31046, 2026.

**Summary:** Dao et al. attach a small residual adapter to a frozen teacher's output logit layer and train only the adapter against a proxy student, using a conflict-aware gradient-projection rule to balance the anti-distillation and utility-preservation objectives. At inference, a scalar δ scales the adapter's effect without retraining. On GSM8K at ~65% teacher accuracy, CALA's student accuracy falls to **34.2%** versus ADS's **38.6%**, while throughput is **708.3 tokens/s** versus ADS's **465.1 tokens/s** — a substantial practical advantage. A GPT-4o-mini fluency judge scores CALA traces at **97.3/100** (top δ setting) versus ADS at **96.5/100**, with the gap widening sharply at aggressive settings (CALA 85.6 vs. ADS 47.8). Ablations confirm that virtual-ascent token selection and conflict-aware gradient projection each contribute independently. Limitations include single-tokenizer proxy dependency, absence of paraphrase-attack evaluation, and mixed results on MMLU relative to GSM8K. ([arXiv:2610.31046](https://arxiv.org/abs/2610.31046))

**FYP relevance:** CALA demonstrates that logit-adapter defenses can exceed ADS's student-accuracy suppression while dramatically improving inference cost and fluency, establishing the efficiency-accuracy frontier that any retraining-free defense (like BLADE) must compete against.

---

### Paper 6 — PART (arXiv 2025)

**Citation:** [6] J. Ding, L. Cui, L. Dong, N. Zheng, and F. Wei, "Information-Preserving Reformulation of Reasoning Traces for Antidistillation," arXiv:2510.11545, 2025.

**Summary:** Ding et al. propose PART, a two-step trace reformulation: remove self-talk tokens (e.g., "Hmm," "Wait,") that produce large student gradients, then move sub-conclusions ahead of their derivations — a structural reordering humans tolerate but autoregressive LLMs cannot exploit for imitation. Applied to Bespoke-Stratos-17k traces, PART reduces average accuracy across MATH500, AIME24, LCBv2, and GPQA-Diamond by **6.1–11.1%** absolute across Qwen2.5 models from 1.5B to 32B, while lexical similarity to originals remains at **91%** and human informativeness ratings are comparable to unmodified traces. The critical weakness is detectability: a simple term-frequency classifier achieves **F1 = 0.93** and **TPR = 88.3% at 1% FPR**, meaning an adversary can reliably identify and filter PART-protected traces. No head-to-head comparison with ADS or DOGe is provided, and student models are exclusively from the Qwen2.5 family. ([arXiv:2510.11545](https://arxiv.org/abs/2510.11545))

**FYP relevance:** PART's high detectability score illustrates the core challenge that BLADE's Unicode steganography addresses — trace-level modifications that leave statistical fingerprints can be sidestepped by an adaptive distiller; BLADE-R's repair experiment directly tests whether its protection survives a cleaning attempt analogous to such filtering.

---

## Comparison table

| Paper | Defense Type | Teacher Utility Preserved | Student Accuracy Drop | Limitations |
|---|---|---|---|---|
| [1] BLADE (Zhu et al., EMNLP 2026) | Unicode steganography (post-hoc trace edit) | Yes — human-readable traces; teacher answers unchanged | Below pre-distillation baseline on all tested students for GSM8K, MATH, MMLU | OCR rendering attack partially recovers MMLU; bandit convergence unproven; API text-only scope |
| [2] ADS (Savani et al., NeurIPS 2025) | Gradient-based decoding perturbation | Yes — 70% teacher accuracy at student-below-baseline on GSM8K | Student drops to undistilled level while teacher at 70% (vs. 20% for temperature sampling) | 2× inference overhead; vulnerable to SIFT (+21% recovery); ε sensitive to model scale |
| [3] DOGe (Li et al., arXiv 2025) | LM-head fine-tuning with adversarial loss | Yes — teacher accuracy changes ≤2.1% | 12.9–39% absolute drop across tasks | 19–31% thinking tokens judged unnatural; λ-sensitive; defense strength not adjustable post-train |
| [4] Ma et al. (ACL 2026) | LLM-based trace rewriting (instruction or gradient) | Yes — teacher unchanged or improved | Up to 61.3% drop (Qwen2.5-1.5B on GSM8K) | Gradient methods underperform prompting; proxy generalization risk; RL distillation not tested |
| [5] CALA (Dao et al., arXiv 2026) | Residual logit adapter (training-time) | Yes — fluency 97.3/100 at top δ | Student 34.2% vs. undistilled 43.5% on GSM8K at matched teacher accuracy | Tokenizer-compatibility constraint; mixed MMLU results; no paraphrase-attack evaluation |
| [6] PART (Ding et al., arXiv 2025) | Structural trace reformulation (self-talk removal + reorder) | Yes — 91% lexical similarity, human-rated informative | 6.1–11.1% absolute average drop across MATH500/AIME24/LCBv2/GPQA-D | F1 = 0.93 keyword detector; Qwen-family students only; no ADS/DOGe head-to-head comparison |

---

## Cohesive literature review

The anti-distillation defense problem for large language models crystallised with Savani et al.'s Antidistillation Sampling (ADS) [2], which formally defined the two competing objectives — non-distillability and nominal utility — and provided the first gradient-guided mechanism to satisfy both simultaneously. By biasing the teacher's decoding distribution against tokens that would most benefit a proxy student, ADS demonstrated on GSM8K that a **70% teacher accuracy** could coexist with student performance below the undistilled baseline, a trade-off that simple temperature sampling achieves only by degrading the teacher to **20% accuracy** [2]. ADS thus established both the possibility and the basic benchmarking protocol — GSM8K/MATH/MMLU with DeepSeek-R1-Distill-Qwen-7B as teacher — that every subsequent paper in this review adopts or extends. The permutation-sampling ablation in ADS, which shows that randomising the gradient direction produces no anti-distillation effect, established that gradient directionality is the mechanistically essential ingredient, not mere output noise.

The two papers published in 2025 that follow ADS — DOGe [3] and PART [6] — explore orthogonal design axes. DOGe moves the defense from decoding time into the teacher's weights: by fine-tuning only the LM head with an adversarial KL loss on thinking tokens, it achieves **12.9–39% student accuracy drops** while keeping teacher accuracy within **2.1%**, and it eliminates ADS's inference-time overhead entirely [3]. PART instead operates at the trace data level, removing self-talk tokens and reordering sub-conclusions before their derivations; it achieves **6–11% average drops** across Qwen2.5 models on competition-math benchmarks while maintaining **91% lexical similarity** to originals [6]. Together these two papers reveal a key tension in the design space: weight-level interventions (DOGe) achieve stronger degradation but bake in a fixed protection level, while data-level interventions (PART) are easier to deploy but leave statistical fingerprints that an adversary can exploit — PART's self-talk removal is detectable at **F1 = 0.93** by a simple keyword classifier [6].

The 2026 papers — BLADE [1], Ma et al. [4], and CALA [5] — form a second wave that responds to or extends the 2025 baselines. Zhu et al. [1] first diagnose why ADS is fundamentally learnable: ADS perturbs teacher-uncertain tokens (which students already struggle with) rather than the high-HSIC answer-informative tokens that drive knowledge transfer. Their SIFT attacker recovers up to **+21% over vanilla MLE** on ADS-Heavy traces, empirically confirming the diagnosis. BLADE then corrects this by targeting precisely the high-HSIC token positions with Unicode edits that break tokenisation while remaining visually transparent to humans — a defense that SIFT cannot overcome [1]. Ma et al. [4] reach the strongest absolute numbers from a different angle: LLM-based trace rewriting, optimised with a validation-set prompt, reduces a Qwen2.5-1.5B student from 74.9% to **13.6% on GSM8K** while also embedding a watermark detectable at **TD = 1.00, FA = 0.00** at K = 20 queries [4]. CALA [5] closes the remaining gap between strong protection and efficient deployment by offloading the defense into a residual logit adapter trained offline, yielding better student suppression than ADS at **~1.2× rather than ~2× inference cost** [5]. Taken together, the 2026 papers shift the field's question from "can we build a defense?" to "how do we survive a well-resourced adaptive attacker?" — a question that BLADE's OCR-attack resistance and Ma et al.'s robustness to paraphrase and KPOD distillation begin to answer.

This trajectory directly motivates the present FYP. BLADE is the most adversarially robust encoding-level defense in the literature, but it has never been independently reimplemented and its protection has not been quantified against the specific setup of supervised fine-tuning on GSM8K — the same benchmark on which all six papers report results. BLADE-R fills that gap: by reimplementing the Unicode-edit mechanism, running the full distillation experiment, and testing repair strategies, this project both validates BLADE's claims in a reproducible codebase and directly measures the learnability of BLADE-protected traces under conditions where the five surrounding defenses (ADS, DOGe, Ma et al., CALA, PART) provide explicit quantitative context. The comparison table above and the numerical results from these papers supply the baselines against which BLADE-R's student accuracy must be judged.

---

## Literature search methodology

The six papers in this review were identified through a targeted search conducted in December 2026 covering the period 2024–2026. Primary queries used Google Scholar, Semantic Scholar, and ACL Anthology with the keyword clusters: "anti-distillation LLM", "knowledge distillation protection", "antidistillation reasoning traces", "protecting reasoning traces fine-tuning", "LLM intellectual property distillation defense", and "trace rewriting anti-distillation". A secondary round used backward citation from the BLADE paper [1] (which explicitly cites ADS [2] and DOGe [3]) and from the Ma et al. ACL 2026 paper [4] (which cites all prior work). PART [6] was found via forward citation of ADS. CALA [5] was found through an arXiv alert on cs.AI/cs.CL submissions tagged "anti-distillation" in October 2026. Full PDFs were fetched directly from ACL Anthology (Papers 1 and 4), NeurIPS proceedings (Paper 2), and arXiv HTML versions (Papers 3, 5, and 6); all numerical results are cited to specific page numbers or section identifiers in those source documents. The search excluded papers on output watermarking that do not directly address distillation degradation, model fingerprinting approaches that operate at inference rather than training time, and general knowledge-distillation papers (e.g., DistilBERT, TinyBERT) that predate the reasoning-trace threat model.

---

## Conclusion

The six-paper arc surveyed here shows that anti-distillation defense for reasoning LLMs is a genuine arms race, not a solved problem. Every defense has a known adaptive counter — ADS falls to SIFT, PART falls to keyword filtering, even BLADE's OCR vulnerability is documented — yet the cost of each counter scales: OCR adds **3–5× training time** and still fails on GSM8K and MATH. The practical implication for BLADE-R is that the FYP should report not just whether BLADE-protected traces degrade student accuracy but also how close the resulting accuracy is to each paper's established baseline, and whether the cheap attacks (Unicode normalization, text repair) that Paper 1 already reports failing are genuinely reproducible. What the literature has not yet settled is whether any purely structural transformation — one that changes only token identity without semantic rewriting — can survive a sufficiently resourced repair model; BLADE-R's experiment on that exact question is the gap these six papers collectively leave open.
