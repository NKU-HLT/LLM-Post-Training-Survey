# Sources, scope and citation

These materials accompany *Large Language Model Post-Training: An Analytical Survey of Functional Roles and Behavioral Evidence*. Please cite the paper and specify the release version used for the analysis. For quantitative reuse, name the paired leg-counting panel, decoder and analysis status and include the design fingerprint. Cite the underlying models and generator separately.

- **Base**. Guo et al., *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning* (2025). [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B/tree/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562).
- **ProRL**. Liu et al., *ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models* (2025). [Nemotron-Research-Reasoning-Qwen-1.5B v1](https://huggingface.co/nvidia/Nemotron-Research-Reasoning-Qwen-1.5B/tree/b89048893f95246c6b5749b287f0049e6df42ee9).
- **Task**. Stojanovski et al., *Reasoning Gym: Reasoning Environments for Reinforcement Learning with Verifiable Rewards* (2025). The leg_counting generator comes from [reasoning-gym 0.1.25](https://pypi.org/project/reasoning-gym/0.1.25/). Panel indices, questions and benchmark answers are stored with the design.

## Lineage

**Post hoc position review (Appendix C.8).** We excluded one Base subtotal on LC49 and one ProRL animal quantity on LC99 without replacement. Both prompts remain in the 100-prompt panel. The paper uses 197 prefixes (102 Base, 95 ProRL), 287 counting edges and 90 intervention sites (54 Base, 36 ProRL). The archive retains all 199 candidate histories and all 91 original site records for verification. Only the LC99 position had continuations. We exclude its 48 draws from the estimates, leaving 12,320 of 12,368 draws for analysis. The 6,400 evaluation responses, answer and block estimates, 509 first-token edges and the supplementary unit-count probe are unchanged.

The study team fixed the panel, selection and scoring rules, budgets and thresholds before the formal run. The team generated fresh observations with the frozen engine. No model training, development responses or results from other hardware enter these calculations. The prompt panel had been used in development. Overlap with training material is unknown.

- **Experimental design**. The collection and public fingerprints are listed below. The original checkpoint revisions and all 100 prompts are preserved.
- **Later tools**. The portable launcher, recovery checks, independent CPU statistics, new-run analysis, review reconstruction, selected evidence, figure renderer and documentation support replication. They were not part of the original inference run. The expanded detector is a post hoc rule developed on reviewed examples.
- **Part 1**. This directory contains the maintainable sources, derived observations, locked decisions, selected examples and reference results. Use its MANIFEST.sha256 plus the manifest itself for transfer. The smaller SHA256SUMS covers the 15 distributed CPU inputs and one paper reference. The disposable reproduced/ directory is excluded.
- **Supplementary unit-count probe (§4.5.4 and Appendix C.10)**. Both parts add `unit_counts/` with a separate public checksum list (`frozen.sha256` in part 1). The adapted prompts use the same panel and checkpoint revisions. See the [probe guide](unit_counts/README.md) for the relationship to the main study and the additional analysis.
- **Part 2**. rg-raw contains a byte-preserving selection from the formal study. It includes all 1,000 raw shards, ten stage manifests, the run identity, selected candidates and seal, five detail files and the public design files. The 1,018 files under formal/ were matched against the acquisition hashes. The five design files agree with part 1. The study's original host-local storage instruction applied during collection. Supplement preparation and licensing followed the run. The protocol is distributed in English. The observations are unchanged. The post hoc exclusions described above apply when analyzing the archived run.
- **Excluded**. Neither part contains model weights, third-party packages, machine accounts, operational logs, model caches, pilot responses or superseded analysis reports.

## Terms and attribution

[NOTICE](NOTICE) identifies the upstream sources and scopes of use. The authors license their original software under [Apache 2.0](LICENSE) and their rights in the study records and documentation under [CC BY 4.0](LICENSE-DATA.txt). Those records include measurements, derived tables and review annotations. Both parts contain benchmark questions and reference answers. Part 1 carries masked excerpts and token traces, and part 2 carries complete generated responses and token IDs. Token IDs can reveal the original text. The same limits apply to both representations. The Reasoning Gym 0.1.25 wheel identifies Apache-2.0 and supplies the same Apache text. This study uses its leg-counting task. The generator is obtained separately.

The pinned Base model card lists MIT and the pinned ProRL v1 model card lists CC BY-NC 4.0. These terms concern the upstream models. A model license alone does not establish the rights in an individual response. The authors do not grant model rights or warrant rights in third-party content that a response might reproduce. Preserve the source and change notices when reusing the materials and consult each model card before generating new responses.

## Public distribution v1.0.0

This release includes English translations of the protocol and review rubric. The public code uses neutral names for the study, model directory and attention backend. The [seed schedule](gpu/engine/design/seeds.json) preserves the exact 8,000 autonomous and 4,368 continuation seeds. Each was checked against the original generator and the corresponding archived draw. A new intervention branch outside the schedule uses the public study name as described in the [execution notes](PROTOCOL_EN.md). The supplementary unit-count probe uses a separate seed rule. Its public plan omits a drafting instruction and preserves the analysis criteria.

The experimental prompts, sampling parameters, selection criteria, response records, scoring rules, review decisions and estimates remain unchanged. The public fingerprints below cover the distributed files. The [engine checksum list](gpu/reference/core.sha256) is relative to gpu/engine.

| SHA-256 identifier | At collection | Public distribution |
|---|---|---|
| Protocol checksum list | `9169e696829f77c0f8ae1d08a7e307723c14ce8424b34373a60357d13d7dabfe` | `ec2750f0617788c8876eb4f97ce91a2c65dc4eb2f758f766ce1d2afac0fc8788` |
| Engine | `fac8e01f8400da45d079c0972ca0fc9a7a3f59439a2784e69a07aff1d42f1e29` | `7aba176abc13e5dbe7373995d4d918a883299651f2ec8cbe8fb15c564843b9b8` |
| Unit-count file list | `5730df643ef2995cd7c4afe13d7cead4dd528773ef5ecc428591f38aaae59ded` | `369ac4db99943da11e6087486347e7162682b836bf5ac30a0adbb940428efa0a` |

The offline comparison checks the exact original identity file before validating its engineering results. The launcher uses the public identifiers for fresh runs. The unit-count reconstruction checks the public files and the collection seal on archived shards separately. The release also updates paths, attribution, figure format, documentation and transfer checks. The original run records, model responses, prompts, token IDs, review judgments and reported estimates are unchanged.
