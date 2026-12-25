# References

## Papers

| Paper | Link | What we use from it |
| --- | --- | --- |
| Zhu et al., On the Learnability of Antidistillation Reasoning Traces (SIFT, BLADE), Findings of EMNLP 2026 | [page](https://aclanthology.org/2026.findings-emnlp.867/), [PDF](https://aclanthology.org/2026.findings-emnlp.867.pdf) | BLADE's method, settings and every target number |
| Savani et al., Antidistillation Sampling (ADS), NeurIPS 2025 | [arXiv 2504.13146](https://arxiv.org/abs/2504.13146) | The GSM8K setup BLADE follows, and the code we build on |
| Li et al., DOGe: Defensive Output Generation | [arXiv 2505.19504](https://arxiv.org/abs/2505.19504) | Background |
| Ding et al., PART: Information-Preserving Reformulation of Reasoning Traces | [arXiv 2510.11545](https://arxiv.org/abs/2510.11545) | Background |
| Ma et al., Protecting Language Models Against Unauthorized Distillation through Trace Rewriting, ACL 2026 | [PDF](https://aclanthology.org/2026.acl-long.519.pdf) | Weak-paraphraser result |
| Hartman et al., Hiding in Plain Sight: Detectability-Aware Antidistillation (TARS) | [arXiv 2604.23238](https://arxiv.org/abs/2604.23238) | Re-query and repetition-filter attacks on ADS |
| Ngo and Chattopadhyay, Antidistillation is Cheap: Style Steering | [arXiv 2611.17772](https://arxiv.org/abs/2611.17772) | Closest earlier test: a strong LLM rewriter undid a style-based defense |
| The Distillation Game: Adaptive Evaluations & Efficient Defenses | [arXiv 2605.22737](https://arxiv.org/abs/2605.22737) | The trace-rewriting length finding; adaptive students |
| What Does It Mean to Break a Distillation Defense? | [arXiv 2606.25059](https://arxiv.org/abs/2606.25059) | Threat-model framing; repetition deletion against ADS |
| Distillation Defenses Easily Break After Reinforcement Learning | [arXiv 2609.35699](https://arxiv.org/abs/2609.35699) | RL after distillation; expanding summaries into traces |

## Code and data

| Resource | Link | Notes |
| --- | --- | --- |
| ADS code | [locuslab/antidistillation-sampling](https://github.com/locuslab/antidistillation-sampling) | BSD-3 licence; pinned at `8b79c724b03e627880c3c998f83d7426b2b9c520` (2026-03-17) |
| BLADE code | `github.com/GradOpt/SIFT` | Listed in the paper; not public on 2026-12-01 |
| GSM8K | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | 7,473 train, 1,319 test |
| GSM8K Platinum | [madrylab/gsm8k-platinum](https://huggingface.co/datasets/madrylab/gsm8k-platinum) | 1,209 test questions; the ADS test split |
| Unicode confusables | [UTS #39 confusables.txt](https://www.unicode.org/Public/security/latest/confusables.txt) | Source for the homoglyph list |

## Models

| Model | Role |
| --- | --- |
| [deepseek-ai/DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) | Teacher |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | BLADE-R proxy |
| [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Cleaner |
| [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) | Student |
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Tokenizer and chat template for the student |
