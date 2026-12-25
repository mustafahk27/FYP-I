# Anti-Distillation Defense for LLMs — Papers 3 & 4

---

## Paper 3: DOGe (arXiv:2505.19504)

### Full Citation

### Takeaway
DOGe fine-tunes only the teacher LLM's final linear (LM head) layer with an adversarial loss to make its outputs harder to distill, without hurting the teacher's own accuracy; students trained on the defended outputs lose 9–39% absolute accuracy on reasoning and commonsense benchmarks.

### Cited Findings

**Citation:**
- Pingzhi Li, Zhen Tan, Mohan Zhang, Huaizhi Qu, Huan Liu, and Tianlong Chen. "DOGe: Defensive Output Generation for LLM Protection Against Knowledge Distillation." arXiv preprint arXiv:2505.19504v2, 2025 (submitted May 26, 2025; revised October 19, 2025). Subjects: cs.LG, cs.AI, cs.CL. No formal venue stated. Code: github.com/unites-lab/doge. — [Source](https://arxiv.org/abs/2505.19504)

**Problem addressed:**
- LLMs are costly to build, and competitors can distill their capabilities by observing publicly accessible API outputs. Existing watermark/fingerprint defenses only detect imitation after the fact. Logit-based defenses fail when the student only learns from output text (not internal logits). — [Source](https://arxiv.org/html/2505.19504)
- Threat model: sequence-level knowledge distillation, where a student is trained on (input, teacher-output) pairs without access to teacher logits. — [Source](https://arxiv.org/html/2505.19504)

**Approach/Method:**
- **DOGe total loss:** L_total = L_SFT + λ·L_adv. L_SFT is standard cross-entropy on ground-truth labels (preserves teacher accuracy). L_adv is the negative average KL divergence between the teacher's temperature-scaled output distribution and those of fixed proxy student models (penalizes outputs that are "easy" for students to learn from). — [Source](https://arxiv.org/html/2505.19504)
- **Reasoning-aware masking:** The adversarial term is applied only to intermediate "thinking" tokens; final-answer tokens are excluded (identified via special tokens or regex patterns such as "Answer:"). This protects answer correctness while degrading the reasoning trace. — [Source](https://arxiv.org/html/2505.19504)
- **LM head tuning only:** The base model is frozen; only the LM head (final linear layer) is updated. This reduces training cost and allows operators to swap between standard and defensive weights without retraining the full model. — [Source](https://arxiv.org/html/2505.19504)
- **Proxy students:** Must share the teacher's tokenizer. The paper uses multiple proxy students; proxy and target students are always different models to avoid overfitting to the proxy. — [Source](https://arxiv.org/html/2505.19504)

**Experimental Setup:**
- **Teacher models:** DeepSeek-R1-7B, Qwen3-8B. — [Source](https://arxiv.org/html/2505.19504)
- **Proxy students (used during defensive training):** Qwen2.5-1.5B and Qwen2.5-3B (for DeepSeek); Qwen3-1.7B and Qwen3-4B (for Qwen3). — [Source](https://arxiv.org/html/2505.19504)
- **Target students (evaluated at test time):** Qwen2.5-0.5B, Qwen3-0.6B, Gemma-3-1b-it, Llama-3.2-1B, Llama-3.1-8B. — [Source](https://arxiv.org/html/2505.19504)
- **Defensive training data:** GSM8K or Tulu. — [Source](https://arxiv.org/html/2505.19504)
- **Evaluation benchmarks:** GSM8K and MATH (math reasoning), ARC-Challenge and CommonsenseQA (commonsense reasoning), zero-shot accuracy. — [Source](https://arxiv.org/html/2505.19504)
- **Training details:** 100 steps, batch size 128, learning rate 5×10⁻⁵, default λ = 3×10⁻⁵, temperature 2, seed 233. — [Source](https://arxiv.org/html/2505.19504)

**Key Experimental Results (numerical):**
- **Defensive teacher performance change (GSM8K-trained, vs. original teacher):**
  - DeepSeek-R1-7B: +1.5% GSM8K, +0.8% MATH, −2.4% ARC-Challenge, −0.1% CommonsenseQA. Teacher accuracy is largely preserved. — [Source](https://arxiv.org/html/2505.19504)
  - Qwen3-8B: +2.1% GSM8K, +1.3% MATH. — [Source](https://arxiv.org/html/2505.19504)
- **Misled student accuracy drops (vs. student distilled from original teacher):**
  - Llama-3.2-1B from DeepSeek-R1-7B: −12.9% GSM8K, −20.8% MATH, −18.9% ARC-Challenge, −9.0% CommonsenseQA. — [Source](https://arxiv.org/html/2505.19504)
  - Gemma-3-1b-it from DeepSeek-R1-7B: −22.7% GSM8K, −20.4% MATH, −31.7% ARC-Challenge, −39.0% CommonsenseQA (approximately 5× worse than original student on CommonsenseQA). — [Source](https://arxiv.org/html/2505.19504)
  - Llama-3.2-1B from Qwen3-8B: −8.4% to −17.8% across tasks. — [Source](https://arxiv.org/html/2505.19504)
  - Gemma-3-1b-it from Qwen3-8B: −15.2% to −23.1% across tasks. — [Source](https://arxiv.org/html/2505.19504)
  - Llama-3.1-8B (larger student) from Qwen3-8B: drops of 20–50%, versus 8–18% for the 1B student. — [Source](https://arxiv.org/html/2505.19504)
- **Ablation — λ trade-off:** λ = 1×10⁻⁵ gives modest protection; λ = 3×10⁻⁵ is the optimal setting; λ = 1×10⁻⁴ degrades both teacher and student to near-zero performance. — [Source](https://arxiv.org/html/2505.19504)
- **Ablation — training data:** Tulu produces stronger student degradation (−6.4% to −21.3%) but is less domain-specific; GSM8K preserves teacher in-domain math better. — [Source](https://arxiv.org/html/2505.19504)
- **Ablation — proxy count:** One vs. two proxies differ by less than 1% in student degradation; one proxy is sufficient. — [Source](https://arxiv.org/html/2505.19504)
- **Output naturalness (LLM-as-judge, Gemini-1.5-Pro, 30 samples per dataset):** Share of thinking-trace outputs judged unnatural: 22% (GSM8K), 31% (MATH), 19% (ARC-Challenge), 28% (CommonsenseQA). — [Source](https://arxiv.org/html/2505.19504)

**Limitations acknowledged:**
- Defensive training adds computational overhead and extends the deployment pipeline. — [Source](https://arxiv.org/html/2505.19504)
- λ is sensitive and requires hyperparameter search over multiple runs. — [Source](https://arxiv.org/html/2505.19504)
- Maximizing forward KL can be unstable; mitigated by SFT regularization and λ tuning but not formally proven stable. — [Source](https://arxiv.org/html/2505.19504)
- Theoretical guarantee (Proposition 4.1) is local (one gradient step) and relies on bounded-gradient / smoothness assumptions; does not assert global optimality. — [Source](https://arxiv.org/html/2505.19504)
- Experiments cover only shared-tokenizer proxy students and a limited set of benchmarks. — [Source](https://arxiv.org/html/2505.19504)
- As a post-training approach, the model is either defensive or not; defense strength cannot be adjusted without retraining. (This limitation is noted in the Ma et al. ACL 2026 paper's related-work discussion of DOGe.) — [Source](https://aclanthology.org/2026.acl-long.519/)

**Relevance to anti-distillation / BLADE-like defense:**
- DOGe directly addresses the anti-distillation problem for API-deployed LLMs: it modifies the teacher's output distribution at the token level so that reasoning traces remain plausible but are less useful for training a student model.
- The reasoning-aware masking — applying the adversarial loss only to "thinking" tokens while protecting final answers — is directly relevant to BLADE-R, which similarly targets intermediate reasoning steps (the "edit" trace).
- The paper demonstrates that degrading only the intermediate reasoning tokens (not answers) is sufficient to substantially degrade student performance, which validates the core BLADE hypothesis.
- Unlike BLADE, DOGe is a fine-tuning-time intervention (modifies the teacher model), whereas BLADE is a post-hoc trace transformation. DOGe also does not add watermarking.

---

## Paper 4: Ma et al., ACL 2026

### Full Citation

### Takeaway
Ma et al. propose trace rewriting — using either LLM-based prompting or gradient-based embedding perturbation — to simultaneously achieve anti-distillation (reducing student accuracy by up to 61.3% on GSM8K) and API watermarking (near-perfect detection, near-zero false alarms) of reasoning-capable LLMs, with the simple instruction-based variant outperforming gradient-based methods in practice.

### Cited Findings

**Citation:**
- Xinhang Ma, William Yeoh, Ning Zhang, and Yevgeniy Vorobeychik. "Protecting Language Models Against Unauthorized Distillation through Trace Rewriting." In *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 11307–11324, San Diego, California, United States. Association for Computational Linguistics, July 2–7, 2026. DOI: 10.18653/v1/2026.acl-long.519. Code: https://github.com/xhOwenMa/trace-rewriting. — [Source](https://aclanthology.org/2026.acl-long.519/)

**Problem addressed:**
- Unauthorized knowledge distillation (KD) of reasoning-capable LLMs. A student is trained on (query, teacher-response) pairs using supervised fine-tuning, transferring reasoning capabilities without the teacher's consent. The paper frames this as an IP protection problem analogous to data poisoning but with the unique constraint that modifications must preserve teacher answer correctness and semantic coherence. — [Source](https://aclanthology.org/2026.acl-long.519/)
- Formal problem: design a rewriting procedure R such that (a) student accuracy drops by margin δ, and (b) teacher accuracy drops by at most ε, where ε << δ. A second objective is API watermarking: embed a verifiable signature in the student model trained on rewritten traces. — [Source](https://aclanthology.org/2026.acl-long.519/)

**Approach/Method:**
- **Two classes of rewriting:**
  1. **Instruction-based rewriting:** An assistant LLM (the "rewrite model" R) transforms the teacher's clean reasoning trace r into a modified trace r' using a rewrite instruction prompt p. Two variants: (a) **semantic prompting** — a natural-language prompt that specifies the desired transformation at a high semantic level; (b) **optimized prompting** — the prompt itself is optimized via a validation dataset to maximize anti-distillation effect while preserving semantics.
  2. **Gradient-based rewriting:** Modifies the token embeddings of the trace directly using gradient methods, explicitly optimizing for student degradation. Three variants: **FO-Grad** (first-order gradient), **HB-Grad** (heavy-ball momentum), **RHB-Grad** (randomized heavy-ball). Based on embedding-space poisoning: maximizes the student's test loss after fine-tuning on the modified trace, using an approximate gradient that avoids the inverse Hessian computation. — [Source](https://aclanthology.org/2026.acl-long.519/)
- **Watermarking extension:** The instruction-based rewriting approach is adapted to embed a watermark by injecting a semantic "trigger" association into 10% of traces. Detection uses true detection (TD) and false alarm (FA) rates measured over K randomly sampled test queries. — [Source](https://aclanthology.org/2026.acl-long.519/)
- **Online / sequential setting:** The paper explicitly models the teacher as being queried sequentially; it does not have access to the full dataset when modifying each response. — [Source](https://aclanthology.org/2026.acl-long.519/)

**Experimental Setup:**
- **Teacher model:** Qwen2.5-7B (implied by the accuracy numbers at 88.76% on GSM8K clean). — [Source](https://aclanthology.org/2026.acl-long.519/) (inferred from result tables)
- **Student models:** Llama-3.1-8B, Llama-3.2-3B, Llama-3.2-1B, Qwen2.5-1.5B. — [Source](https://aclanthology.org/2026.acl-long.519/)
- **Datasets:** GSM8K (with GSM8K Platinum as test set), MATH, MMLU, MMLU-Pro. Main paper results on GSM8K and MATH. — [Source](https://aclanthology.org/2026.acl-long.519/)
- **Evaluation metrics:** Zero-shot answer accuracy (primary); true detection rate (TD) and false alarm rate (FA) for watermarking. Answer extraction uses answer-forcing following Savani et al. (2025). — [Source](https://aclanthology.org/2026.acl-long.519/)
- **Baselines (anti-distillation):** ADS (anti-distillation sampling, Savani et al. 2025), DOGe (Li et al. 2025). — [Source](https://aclanthology.org/2026.acl-long.519/)
- **Baselines (watermarking):** He et al. (2022), GINSEW (Zhao et al. 2023b), KGW (Kirchenbauer et al. 2023), VIA (Liang et al. 2025). — [Source](https://aclanthology.org/2026.acl-long.519/)

**Key Experimental Results (numerical):**

*Anti-distillation (Figure 2 & 3, teacher at 88.8% on GSM8K clean, 64.8% on MATH clean):*
- **Teacher accuracy change:** Semantic/optimized prompting: +2.4% GSM8K, +21.9% MATH (teacher performance maintained or improved). Gradient-based methods: 0.0% change on teacher. — [Source](https://aclanthology.org/2026.acl-long.519/)
- **Student accuracy drops on GSM8K (clean baselines: Llama-3.2-1B 30.1%, Llama-3.2-3B 57.7%, Qwen2.5-1.5B 74.9%):**
  - Semantic prompting (OPT): −20.5% / −40.2% / −54.8% (Llama-1B / Llama-3B / Qwen-1.5B)
  - Optimized prompting: −24.2% / −49.1% / −61.3%
  - FO-Grad: −14.9% / −17.7% / −36.5%
  - HB-Grad: −10.2% / −9.8% / −13.3%
  - RHB-Grad: −15.1% / −16.3% / −19.9%
  - Comparison (ADS): −25.2% / −38.1% / −44.4% (but teacher drops −6.2%)
  - Comparison (DOGe): +2.9% / −24.2% / −49.1% (teacher gains +2.9%; weaker for smaller students) — [Source](https://aclanthology.org/2026.acl-long.519/)
- **Student accuracy drops on MATH (clean baselines: Llama-3.2-1B 8.2%, Llama-3.2-3B 15.4%, Qwen2.5-1.5B 44.2%):**
  - Optimized prompting: −2.9% / −7.2% / −30.5%
  - Gradient methods: −1.7% to −4.6% / −2.2% to −4.2% / −11.9% to −16.5%
  - ADS: −5.4% / −6.6% / −20.4% (teacher drops −1.3%)
  - DOGe: +22.3% / −2.9% / −7.2% — [Source](https://aclanthology.org/2026.acl-long.519/)
- **Best overall result cited in Conclusion:** "reducing student accuracy by up to 61.3%" (Qwen2.5-1.5B on GSM8K with optimized prompting). — [Source](https://aclanthology.org/2026.acl-long.519/)

*Watermarking (Table 1, GSM8K, K = 5 / K = 20 queries):*
- **Their method (Ours), teacher accuracy 90.98%:**
  - Llama-3.1-8B: TD 1.00/1.00, FA 0.00/0.02
  - Llama-3.2-3B: TD 0.55/0.99, FA 0.00/0.00
  - Qwen2.5-1.5B: TD 0.98/1.00, FA 0.00/0.00
- **Best competing baseline (VIA, Liang et al. 2025), teacher accuracy 88.76%:**
  - Llama-3.1-8B: TD 0.77/1.00, FA 0.00/0.02 (but VIA requires K > 1 for near-perfect TD, while theirs achieves perfect TD at K = 1)
- **He et al.:** TD high (0.94–0.99 at K=5) but FA unacceptably high (0.76–0.80 at K=5). — [Source](https://aclanthology.org/2026.acl-long.519/)

*Robustness to adaptive distillation (Figure 5 & 6):*
- **Anti-distillation under paraphrase attack:** Student accuracy drops remain comparable (−26.4% / −51.4% / −68.5% on GSM8K), slightly stronger than without adaptation.
- **Anti-distillation under KPOD (keypoint-based progressive distillation):** Drops are −26.4% / −52.6% / −67.2% — essentially equivalent to no adaptive attack.
- **Watermark persistence under adaptive attacks:** Watermark remains detectable under filtering (regex removing ±3 tokens around = signs), paraphrasing (Parrot), and CDG-KD. — [Source](https://aclanthology.org/2026.acl-long.519/)

**Limitations acknowledged:**
- **Gradient-based methods are computationally expensive** due to Hessian computations and iterative updates, and they are less effective than prompt-based alternatives in practice. — [Source](https://aclanthology.org/2026.acl-long.519/)
- **Proxy student generalization risk:** The optimization framework relies on a set of proxy student models; there is a risk of overfitting to proxies that may not transfer perfectly to unknown student architectures used by real-world distillers. — [Source](https://aclanthology.org/2026.acl-long.519/)
- **Evaluation scope:** Experiments focus primarily on SFT-based distillation; efficacy against other distillation techniques (e.g., reinforcement learning from teacher signals) requires future work. — [Source](https://aclanthology.org/2026.acl-long.519/)
- **Gradient-based methods underperform LLM-based:** The paper does not fully explain why gradient-based approaches are less effective; it notes this as a direction for future investigation. — [Source](https://aclanthology.org/2026.acl-long.519/)

**Relevance to anti-distillation / BLADE-like defense:**
- This paper is the most directly comparable work to the BLADE-R experiment. Both target the same threat: a student model fine-tuned on reasoning traces from a teacher LLM. Both modify the intermediate reasoning trace while preserving the final answer, in an online (sequential) setting.
- The instruction-based rewriting approach (using an assistant LLM) is closely analogous to the BLADE-R "edit log" mechanism: rather than directly degrading output logits (as DOGe does), it uses semantic-level manipulation of the chain-of-thought.
- The watermarking extension is not part of BLADE's scope but is an orthogonal capability that Ma et al. demonstrate can be achieved with the same trace-rewriting infrastructure.
- Ma et al. explicitly compare against ADS (Savani et al.) and DOGe (Li et al.) and show that instruction-based rewriting achieves stronger anti-distillation on larger students (Qwen2.5-1.5B: −61.3% vs. DOGe's −49.1% on GSM8K) while also preserving or improving teacher performance.
- The paper cites Ding et al. (2025, arXiv:2510.11545) as a related approach that removes self-talk behaviors and reorders reasoning steps — explicitly noting that it has "limited anti-distillation effects," which contextualizes the difficulty of purely structural trace modifications without semantic-level intervention.
- Robustness results (paraphrase and KPOD attacks leave anti-distillation largely intact) are directly relevant to assessing how hard it would be for a distiller to strip BLADE-R-style defenses.

---

## Cross-Paper Notes for Literature Review

- Both papers address the same threat model: an adversary who queries an LLM API and fine-tunes a student on (query, response) pairs.
- Both demonstrate that modifying only intermediate reasoning tokens (not final answers) is sufficient to substantially degrade student training efficacy.
- **DOGe (Paper 3)** is a model-side approach (fine-tunes the LM head with an adversarial loss); **Ma et al. (Paper 4)** is an output-side approach (rewrites traces post-generation using an assistant LLM or gradient methods). The two are complementary and both outperform the ADS baseline.
- Ma et al. explicitly situate DOGe as a comparison baseline and show that their optimized prompting outperforms DOGe on larger students (Qwen2.5-1.5B).
- Neither paper directly addresses the BLADE steganographic encoding mechanism (hiding an edit log inside the reasoning trace using Unicode or token-level steganography). Both are closer to the "anti-distillation sampling" family than to BLADE's specific approach.
- The limitation shared by both papers — that proxy students used during defense training may not generalize to unseen student architectures — is also a relevant limitation for BLADE-R evaluation.
