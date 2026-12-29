# LLM Post-Training Survey

[**Large Language Model Post-Training: An Analytical Survey of Functional Roles and Behavioral Evidence**](https://arxiv.org/abs/2604.07941)

Shiwan Zhao et al. · [arXiv:2604.07941](https://arxiv.org/abs/2604.07941) · [Read the PDF](https://arxiv.org/pdf/2604.07941) · [Code and data v1.0.0](https://github.com/NKU-HLT/LLM-Post-Training-Survey/releases/tag/v1.0.0) · [Quick start](#quick-start) · [Citation](#citation)

## Overview

**Why does a model solve more problems after post-training?** It may reach a useful reasoning step more often, finish correctly more often once it gets there, or do both.

We examine supervised fine-tuning, preference optimization, reinforcement learning, and distillation through three complementary roles.

- **Effective support expansion.** Which previously rare state–action pairs cross a specified frequency threshold?
- **Policy reshaping.** How does probability shift among pairs that meet the threshold at both checkpoints?
- **Behavioral consolidation.** Which behaviors persist through later training or transfer to a model that acts without assistance?

We reviewed 15 comparisons across 14 studies. None reported the matched state–action frequencies needed to distinguish expansion from reshaping. Our fixed-prefix protocol measures how often each model reaches the same partial response and how often it succeeds from there.

![Figure 1. Trajectory sources and supervision signals suggest which roles a training stage may serve. Answer outcomes, prefix reach, conditional success, state–action occupancy, and retention tests help distinguish those roles.](reference/figure_1.png)

*Figure 1. Functional roles and behavioral evidence in LLM post-training.* [View in the paper](https://arxiv.org/pdf/2604.07941v3#page=2)

## Supplementary materials

**Paired behavioral diagnostics on Reasoning Gym** · [Research software and data v1.0.0](https://github.com/NKU-HLT/LLM-Post-Training-Survey/releases/tag/v1.0.0)

This repository contains the code and measurements for the paired checkpoint study in Section 4.5 and the supplementary unit-count probe in Appendix C.10.

How can two models solve the same problems along different paths? We compare DeepSeek-R1-Distill-Qwen-1.5B (Base) and Nemotron-Research-Reasoning-Qwen-1.5B v1 (ProRL) on 100 leg-counting prompts. The analysis tracks answer coverage, the probability of reaching a prefix and success after reaching it. A supplementary probe uses 400 prompts adapted from the same problems to examine local reshaping at shared prefixes.

![Figure 2. Answer coverage across sampling budgets, reach and conditional success, and shared token histories.](reference/figure_2.png)

[Paper-to-code map](RESULTS_MAP.md) · [Methods](METHODS.md) · [Reproduction guide](REPRODUCE.md) · [Sources and permissions](NOTICE)

## Quick start

Run these commands in the repository root on macOS or Linux with Python 3.10 or later. NumPy is the only dependency for the numerical checks. No model downloads, API keys or GPUs are needed. Keep Python assertions enabled.

~~~sh
python3 -m venv ../rg-env
source ../rg-env/bin/activate
python -m pip install -r requirements-analysis.txt
python -B reproduce.py
~~~

Look for **Paper checks: 531/531**, **Paired bootstrap index matches: 10000** and **PASS**. Open `reproduced/table_4.csv` for answer coverage, `reproduced/table_5.csv` for changes in effective support and `reproduced/verification.csv` for individual checks. The calculations use archived observations and fixed review decisions. The reference values were transcribed from the paper.

| Sampling budget | Base | ProRL | Difference in percentage points (95% interval) |
|---|---:|---:|---:|
| pass@1 | 8.34% | 23.28% | +14.94 [9.88, 20.25] |
| pass@8 | 19.31% | 24.25% | +4.94 [0.23, 9.83] |
| pass@16 | 24.40% | 24.50% | +0.10 [−5.13, 5.14] |

The intervals use paired resampling within prompt quotas. The pass@16 interval allows differences in either direction. At equal draw counts, ProRL generated 5.20 times as many evaluation tokens as Base.

## Choose a verification path

| Goal | Files | Command from this directory |
|---|---|---|
| Verify tracked files against the distribution manifest | Repository | `python -B verify_files.py` |
| Recalculate the main results without writing tables | Repository | `python -B reproduce.py --verify-only` |
| Reproduce the supplementary unit-count probe and Table C9 | Repository | `python -B unit_counts/reproduce_counts.py` |
| Run the compact checks and offline tests | Repository | `python -B check_release.py` |
| Reconstruct the main study and supplementary probe from the raw records | Complete archive | `python -B check_release.py --raw ../rg-raw` |

### Complete archive

Raw model responses retain their original wording, including occasional multilingual text.

The full release asset `llm-post-training-survey-v1.0.0-full.zip` contains both directories below. The default GitHub source archive contains the compact package only. Verify the release asset against `SHA256SUMS.txt` before extracting it into an empty directory. On macOS use `shasum -a 256 -c SHA256SUMS.txt` or on Linux use `sha256sum -c SHA256SUMS.txt`.

~~~text
LLM-Post-Training-Survey/    code, compact observations, documentation
rg-raw/                      original model responses, token IDs and replay records
~~~

The full check reads 1,000 compressed shards and four unit-count archives. It rebuilds the six observation tables and the 243-item response annotation queue in a temporary directory, verifies all 12,368 draw seeds and the archived measurements, then applies the recorded judgments. It also checks the first-token distributions and the supplementary probe’s 51,200 responses. To keep the reconstructed tables, follow [Raw reconstruction](REPRODUCE.md#raw-reconstruction).

## Explore the study

- [Protocol](PROTOCOL_EN.md) and [prompt panel](data/panel.json) describe the seven sampling quotas, decoder settings and independent draws.
- [Evidence](evidence/README.md) explains how to inspect selected histories. [Review criteria](gpu/REVIEW.md) describe the AI-assisted judgments and exclusions.
- [Unit counts](unit_counts/README.md) documents the supplementary probe and its sensitivity to the answer parser.
- [Recreate Figure 2](REPRODUCE.md#recreate-figure-2) gives the optional plotting dependencies. [Fresh inference](gpu/README.md) requires a separate environment and model weights.

The main study and supplementary probe use the same checkpoint pair and draw on the same set of 100 leg-counting problems. The panel was used in development. Training overlap is unknown. Rerunning the analysis does not independently validate the semantic judgments. A new inference run can produce different trajectories. The experiments do not isolate the causal effect of a training component or establish long-term retention.

## Citation

Please cite the [survey](https://arxiv.org/abs/2604.07941) when referring to the framework or findings. If you use the code or data, also report the [release version](https://github.com/NKU-HLT/LLM-Post-Training-Survey/releases/tag/v1.0.0) you used. [CITATION.cff](CITATION.cff) lists the paper as the preferred citation and records the software version.

```bibtex
@article{zhao2026llmposttraining,
  title   = {{Large Language Model Post-Training: An Analytical Survey of Functional Roles and Behavioral Evidence}},
  author  = {Zhao, Shiwan and Wang, Zhihu and Zhao, Xuyang and
             Zhou, Jiaming and Xu, Caiyue and Liu, Chenfei and
             Zhang, Liting and Jia, Yuhang and Zhang, Yanzhe and
             Yu, Hualong and Xu, Zichen and Li, Qicheng and
             Qin, Yong},
  journal = {arXiv preprint arXiv:2604.07941},
  year    = {2026},
  doi     = {10.48550/arXiv.2604.07941},
  url     = {https://arxiv.org/abs/2604.07941}
}
```

## License and attribution

[Provenance](PROVENANCE.md) lists the model revisions, benchmark source and changes made for distribution.

| Material | Terms and attribution |
|---|---|
| Original software, tests and scripts | [Apache 2.0](LICENSE) |
| Study design, measurements, annotations, tables, figures and documentation | [CC BY 4.0](LICENSE-DATA.txt) covers the rights the authors hold in these contributions and in the selection and arrangement of the records. |
| Benchmark material | The 100 questions and reference answers come from [Reasoning Gym 0.1.25](https://pypi.org/project/reasoning-gym/0.1.25/). The authors adapted the panel into 400 unit-count prompts. The package uses Apache 2.0. See [NOTICE](NOTICE) for the changes and attribution. |

### Third-party materials and model outputs

We share the responses for scientific inspection and reproduction. The repository includes masked excerpts and token traces. The full ZIP also contains unmasked responses and replay records. Token IDs can reveal the underlying text. Treat generated text as untrusted data that may contain errors.

We ran [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/blob/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562/README.md) (MIT) and [NVIDIA Nemotron-Research-Reasoning-Qwen-1.5B v1](https://huggingface.co/nvidia/Nemotron-Research-Reasoning-Qwen-1.5B/blob/b89048893f95246c6b5749b287f0049e6df42ee9/README.md) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), research and development only) locally. These terms describe the checkpoints. Model weights and tokenizers are distributed separately by their providers.

The authors grant only rights they control. The data license gives no blanket permission to reuse every response or any third-party material it contains. Before redistributing text or recoverable token sequences, especially for commercial use, review [NOTICE](NOTICE) and check the rights applicable to that content.
