# Study design and execution notes

This is a reading aid for the [translated protocol](gpu/engine/design/PROTOCOL.md), [settings](gpu/engine/design/protocol.json) and [panel](gpu/engine/design/panel.json). The public checksum list covers the translated protocol and the public settings, seed schedule and original panel. The notes on execution and subsequent analyses below document what was actually done. The historical host-specific storage instructions describe the original run.

## Purpose and sample

The study illustrates behavioral diagnostics in an analytical survey. It does not test training gains, consolidation over time, causal attribution to a training component or generalization to unseen tasks. The panel was used in development. Only fresh formal draws enter the estimates. Training overlap is unknown. Do not revise budgets, rules or thresholds after observing results.

All 100 prompts have equal weight. Reasoning Gym 0.1.25 generates leg_counting items with four animal types and two to nine individuals of each type. Deduplicate unordered sets of animal–quantity pairs. Keep generator order, spelling and benchmark answers. Target the first named animal. The first 20 prompts exclude shrimp and woodlice. Use generator seed 20261212 with size 1,024 for those prompts and 61304217 with size 40,000 for the other 80. The panel gives exact zero-based indices. Membership in the first three quotas is interleaved.

| Appendix C.1 row | Stored stratum | Rule | n | Bootstrap order |
|---|---|---|---:|---:|
| 1 | starfish_5 | Starfish first | 10 | 4 |
| 2 | other_2 | No starfish, two legs first | 5 | 1 |
| 3 | other_4 | No starfish, four legs first | 5 | 2 |
| 4 | starfish_first | Starfish first | 20 | 5 |
| 5 | starfish_later | Starfish present later | 20 | 6 |
| 6 | other_counts | No starfish, six, eight or ten legs first | 20 | 3 |
| 7 | unrestricted | No added condition | 20 | 7 |

The final stratum contributes one more starfish-first prompt, for 31 overall. Report the planned first-animal sensitivity. This quota panel is not a population sample.

## Input, sampling and independence

Use the two pinned checkpoints and verify weights, vocabulary and identical prompt IDs. Apply the stored template to the stripped question. The assistant prefill including the newline is input. The first autonomous token has offset zero. Use BF16 forward, FP32 sampling, temperature 0.6, stable descending order and top-p 0.95. Include the first token reaching the cutoff, discard later ones and renormalize. Stop at generated EOS or 8,192 response tokens. EOS counts. Supplied histories and digits consume budget. The accepted batch width and cache capacity were 16 and 8,448. Test both models separately before production with engineering-only prompts and streams. Lock the code, runtime and device assignments.

1. For each model and prompt, generate eight exploration draws. Seal the union of selected sites. Exploration cannot contribute to answer estimates.
2. Replay both checkpoints on both panels of edges without generating answers. Draw fresh evaluation batches A and B with 16 samples each per checkpoint and prompt.
3. For each eligible source-model error site use 16 independent draws in each of three conditions. Record missing sites without replacement. This gives 8,000 autonomous draws and at most 9,600 continuations. Repetitions count. Budgets match draws. Compute costs can differ.

At collection, each draw used the following algorithm. Encode the compact UTF-8 JSON array `[study, seed, model, prompt_id, stage, branch, index]` with no spaces between fields. Take the first 15 hexadecimal characters of SHA-256 as a base-16 integer to seed a separate Python Random stream. The master seed is 730419267. Use `base` or `prorl`, LC IDs, zero-based draw indices, and `explore`, `A`, `B` or `probe`. The autonomous branch is the empty string. A probe branch contains the SHA-256 hex digest of the exact prefix ID array and either `free` or a one-element token ID array. Check collisions before sampling the corresponding draws. The formal data contain 12,368 distinct seeds.

The collection identifier for `study` in Appendix C.2 is `jair_rg100_formal`. The public configuration uses `rg100_formal`. For exact replication use the [seed schedule](gpu/engine/design/seeds.json), indexed by prompt ID, model, stage and zero-based draw index. For probes, first select the branch by the full SHA-256 digest of its compact JSON representation. Keep full integer precision. The engine uses this table for all archived streams. A new probe branch absent from the table uses the algorithm above with the public study name. The supplementary unit-count probe has its own seed rule.

## RQ1. Answer success and repeat coverage

Compute per-prompt pass@1 using all 32 evaluation draws. Average with equal prompt weights and report ProRL minus Base. Secondary coverage at k = 8 and 16 is 1 − C(32−c,k)/C(32,k) for c successes. Tabulate binary coverage within each batch across checkpoints and across batches within checkpoint. Screen for zero successes in A and retest those prompts independently in B. Report eligibility and interventions for this subset. Track tokens, lengths, truncation, conflicting candidates, parse rates and alternative verifiers.

The main verifier requires EOS, a closing reasoning tag and a unique integer in the final region after the last closing tag. Recognize integer boxes, Answer or Final answer lines, answer tags and a bare final line. Accept signs, grouped thousands and repeated equal values. Conflicting values fail. Compare to the benchmark total independently of local counts. The strict rule also requires a box. The permissive rule takes the last candidate from the first available format in that order, allowing missing closure or truncation. Select disputes and stratified agreements for review. The audit never changes program scores.

## RQ2. Recognized blocks and exact histories

For each evaluation response retain the first recognized explicit unit count for the target. Assign consistent, inconsistent or unidentified. The frozen pattern allows specified connectors, plurals and emphasis, Arabic integers, zero through fourteen in words and “no” before leg or legs. The heuristic screens quantities, totals, multiplication, questions, hypothetical and ambiguous statements. Record later changes. An unmatched statement can still express a count. [study.py](gpu/engine/study.py) defines the exact pattern.

Within each prompt and block estimate reach, verified joint mass and conditional success. The block masses sum to pass@1. Decompose the difference using changes times opposite-factor averages only on jointly observed prompts. Keep the full mass difference separately and report block total variation. An unobserved block is not a structural zero.

In exploration order take the first eligible match in each class per prompt and source, independent of final success. Both counts must align exactly to single Arabic digit tokens with continuation space. Keep ten-leg targets in other analyses. Record exclusion reasons. Union exact histories by prompt and token IDs and union observed and benchmark actions at each history. The worked example uses the first eligible inconsistent source in panel order, Base first.

## RQ3. Occupancy

At the root take the union of positive post-truncation actions. At selected prefixes use the sealed action sets. Keep root and counting results separate. Record depth, first exclusion, log reach, token probabilities before and after truncation, masks, log occupancy and independent evaluation visits. Conditional occupancy is R times P. Compare in log space at 0.001 and sensitivity thresholds 0.0001 and 0.01. For uniform population mass divide both occupancy and threshold by 100. Only supplementary length normalization averages each traversal indicator divided by its own generated length.

Report entry, exit, shared and below-both edges and prompt counts. Separate initial exclusion, later path break, local masking and positive subthreshold probability. Compute crossing masses, shared absolute and net changes, and total variation after separately normalizing the shared occupancies. An empty shared set gives no distance. A singleton gives zero.

Check every selected source path including its action for positive probabilities, absolute per-step log error at most 1e-5, cumulative discrepancies, repeatability and threshold agreement. Quarantine inconsistencies. For visits alone, construct simultaneous 95% two-sided exact binomial bounds over both policies and both edge panels with Bonferroni adjustment. Reuse them across thresholds and leave inconclusive pairs unresolved. Estimates concern measured edges only.

## RQ4. Interventions and uncertainty

Use the source checkpoint and the same incremental history for free, observed and benchmark conditions. Verify the complete response and record digit extensions and later changes. An excluded benchmark digit is assisted, with no autonomous action value inferred. Let f, o and b be the condition rates, R prefix reach and pm observed digit probability. Compute the primary b−o and R(b−f) and supplementary R pm (b−o) per site before averaging over eligible prompts. Different source sets do not form matched cross-model interventions.

For fixed-panel normal intervals add independent sample mean variances p(1−p)/(n−1) with squared weights. Report exact binomial bounds on individual boundary cases. For panel sensitivity use NumPy default_rng seed 54893162. Process rows 2, 3, 6, 1, 4, 5, 7 in that order. For each stratum use one choice call with replacement for all 10,000 replicates in panel order. Keep all policies, batches and conditions together. Recompute denominators and shared normalizers with multiplicities. Take the 2.5th and 97.5th percentiles over defined values. These intervals condition on selection and exclude numerical uncertainty. No significance-driven additional sampling.

## Execution and subsequent work

The original protocol requested manual checks. The study used an AI assistant with earlier exposure to summaries and disputed cases, without independent human validation. The sample ranking seed was 28164913. The later shuffle seed 85246157 only assigns masked IDs. See [review procedures](gpu/REVIEW.md) and the [analysis map](RESULTS_MAP.md). Engineering acceptance covers mixed lengths, EOS, the budget boundary, near-cutoff tokens, repeated states, long paths and restarts with identical suffix streams. The original deployment transferred summaries first and retained text on the research host during inference. The later local archive and selected evidence extracts are separate from the inference procedure.
