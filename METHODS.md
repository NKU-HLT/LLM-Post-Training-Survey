# Reading the CPU results

All paths refer to this directory. `data/panel.json` fixes the row order and seven quotas. `data/protocol.json` records revisions, seeds, generation settings and sampling thresholds. The fixed assistant prefill belongs to the input. Response depth starts after that prefill. Generated EOS counts toward length. Sample budgets match draws, not generated tokens.

## Inputs

Each CSV has a header. Draw indices are zero-based. An empty count denotes no detected unit count. A zero digit is a valid count.

| File in data/ | Unit and role |
|---|---|
| selection.csv | One exploratory response. The source selection reason, class and subsequent review determine Table C2. |
| evaluation.csv | One fresh evaluation draw. A/B and draw identify the response within a prompt and checkpoint. Length, main pass flag, alternative verifiers and parsing flags feed Tables 4 and C4. The four recognition columns contain unit counts under the frozen, reasoning-only, flagged-as-unidentified and expanded rules. |
| replay.csv | One selected source path. Depth excludes the action. The maximum per-step absolute log discrepancy includes the action. The cumulative discrepancy compares log reach before the action. Table C3 takes maxima over retained records. |
| edges.csv | One row per checkpoint and edge (799 original edges, 1,598 rows). The edge identifier combines prompt, prefix key and token. Identical token histories on different prompts are distinct. P and pre denote conditional probabilities after and before nucleus truncation. Empty log_R or log_d denotes zero reach or zero within-prompt occupancy. first_zero is a zero-based history index. hits counts traversals among 32 independent draws. normalized is supplementary only. |
| sites.csv | One source checkpoint and prompt at a frozen inconsistent match. logR is log reach, pm and pb are observed and benchmark digit probabilities. Offsets are character positions within the source response. |
| continuations.csv | One of 16 independent draws per condition at a site. The three recognition flags apply to the benchmark condition. |
| indices.json.gz | Original bootstrap row indices with shape 10000 by 100. The program recreates the array from the seed and requires equality. |
| locked.json, answers.csv, counts.csv, probe_review.csv, flagged.csv, rubric.md | Locked judgments, de-identified review results, intervention-site checks, flagged cases and English translation of the review rubric. Audit stage and index identify the draw. |

## Post hoc position review

The archived run first passes validation with all recorded draws. The two entries in REVIEW_EXCLUSIONS in [checks_rg.py](checks_rg.py) identify the source prompt, checkpoint, zero-based draw and full prefix key. [semantic_alignment.py](semantic_alignment.py) checks both entries against the locked judgments and original spans. [analysis_rg.py](analysis_rg.py) then omits the Base subtotal at LC49 (draw 0, depth 427) and the ProRL animal quantity at LC99 (draw 3, depth 446) without selecting replacements. Each excluded history loses all candidate digit edges under both policies. The remaining histories on both prompts stay in scope. No evaluation or first-token record is dropped.

Table C1 reports draws analyzed and its CSV also lists generated totals. Of 4,368 continuations, 4,320 remain after dropping all three arms at the LC99 site. Table C2 accounts for all 800 exploratory draws per model including the two rejected positions. Table C3 uses 197 paths. The calculation then uses 796 paired edges (509 root and 287 counting) and 90 sites. C8 retains the original audit denominators. Fresh samples require their own review.

## Main calculations

1. Table 4 uses all 32 evaluation draws per prompt. With c correct, coverage is 1 − C(32−c,k)/C(32,k). Differences are ProRL minus Base in percentage points. Table C4 counts at least one success separately within each 16-draw batch. Columns 00, 10, 01 and 11 follow the stated comparison order.
   For the post hoc summary in §4.5.2, sum the main verifier's `ok` flags over batches A and B for each prompt and checkpoint. For each checkpoint separately, retain prompts with at least one success in the 32 draws. Give each retained prompt equal weight and take the median of its group's success counts, averaging the middle two counts for even group sizes. An empty group has no median. The two groups can differ. Appendix C.5 counts prompts with 1–3 and 26–32 successes using the same groups. Table 4 still uses all 100 prompts, including those with zero successes.
2. Table C5 pools counts within checkpoint for descriptive rates. The decomposition uses each prompt visited by both policies in that block. Multiply the reach difference by mean conditional success, and the conditional success difference by mean reach. Sum before rounding. The full panel includes prompts without a jointly observed visit. Figure 2b uses pooled rates.
3. Tables 5 and C6 compare log occupancy against log within-prompt thresholds 0.0001, 0.001 and 0.01. The middle threshold corresponds to population occupancy 0.00001 under equal prompt weights. Within each prompt, multiply autonomous prefix reach by the conditional token probability (Section 2.3). Multiply by the prompt weight 1/100 to obtain occupancy under the full prompt distribution (Section 3.3.1). Use traversal probabilities for effective support, even when a length-normalized share is available. Direct decoder evidence and visits-only classifications are separate. Exact two-sided binomial bounds use error probability 0.05/(2 × 796) per interval. See edge_classifications.csv for primary classifications and bounds.
4. Apply Section 3.3.4 separately to first tokens and selected counting edges. An entry establishes expansion even if exits outnumber entries. Exclude pairs below threshold at both checkpoints from all change measures. For each checkpoint, divide each shared edge's occupancy by the total over the same shared set. Half the L1 distance is D_shared. Recompute both normalizers with the multiplicities in each bootstrap sample. Entry and exit masses use signed changes in the crossing direction. Shared change mass uses absolute differences. With one shared edge the distance is zero. With none it is undefined. A zero distance on a subset leaves redistribution elsewhere unresolved.
5. Table C7 uses each checkpoint's own eligible prompts. The benchmark, observed and free continuation success rates `b`, `o` and `f` estimate $q_b$, $q_m$ and $q_f$ in §8.2, respectively. Here R is prefix reach and `pm` is the observed digit’s sampling probability $P_m$. The primary contrasts are b−o and R(b−f). The prespecified supplementary contrast is R pm (b−o). Compute products before averaging. The unweighted b−f comparison was added post hoc. The reviewed sets contain 54 Base and 36 ProRL sites.
6. For each seed-54893162 bootstrap replicate, resample prompts within quotas and keep both policies, all batches and conditions together. Average over eligible prompts, dropping undefined replicates. The 2.5th and 97.5th percentiles describe sensitivity to panel composition at fixed sites. Fixed-panel normal intervals instead use independent sample-mean variances p(1−p)/(n−1), adding arm variances and applying squared reach where required. Endpoints are unadjusted. Individual success intervals for LC01 and LC31 use exact binomial tails.
7. The A-zero group checked independently in B was prespecified. The further restriction to excluded benchmark digits and removal of the LC99 ProRL selection error were post hoc. Low-reach counts use all retained sites at a prespecified threshold in a post hoc check. Appendix C.9 selects the first eligible source site in panel order, Base first, independently of its continuation results.

## First-token decoding sensitivity in Appendix C.6 (post hoc)

For each prompt and checkpoint, read the entire `root_pre` vector in the part 2 replay archive. These little-endian FP32 probabilities already include temperature 0.6. Convert to FP64 and renormalize, sort in descending order with stable token-ID ties, retain the shortest prefix of that order reaching the cutoff, then renormalize. At 1 use the entire distribution. At 0.95 require the same positive token IDs as the original replay and absolute probability differences below 0.00001. The truncated lists in edges.csv alone cannot reconstruct the tail.

For each prompt, full TV is half the sum of absolute differences between the two decoded distributions across **all** first tokens, including zeros and probabilities below 0.001. The overlap in probability mass equals the sum of the smaller probability for each token, or 1 − TV. At top-p 0.99 the median overlap on the fixed 22 prompts is 3.9% after rounding. Compute effective support separately at the within-prompt threshold 0.001. For D_shared pool shared prompt–token pairs over the 100 equally weighted prompts, then normalize each checkpoint's retained probabilities before computing TV. No new answers were sampled.

## Audit and sensitivities

The AI assistant reviewed masked excerpts after seeing earlier aggregate summaries and disputed cases. The review had no independent human validation. The 123 answer and 120 count checks overlap on 86 draws, giving 157 distinct responses. The selection was stratified by predicted class, so agreement is descriptive. The 91 intervention sites were examined separately.

The post hoc rule checks in C8 use archived, per-response recognition outputs. The reasoning-only rule stops at the closing reasoning tag. The screening rule reclassifies flagged matches as unidentified. The expanded rule was developed on reviewed examples. Matched positions retain original probes at unchanged offsets. No new continuations were sampled. Excluding LC99 retains LC31. The LC31 influence analysis drops LC31 from the reviewed set, leaving 35 ProRL sites. The gap-change interval, intervention-location breakdown and prompt overlap check are post hoc.

## Additional fields in results.json

Triples usually contain estimate, lower and upper percentile. Rates labeled pct are percentages. Contrasts labeled pp are percentage points. Occupancy, reach, mass and TV distances use probability units. Section 8.2 bounds use percentage points.

- C4 checks list parsed, truncated, conflicting, verified, strict, permissive and changed-count totals. Starfish subgroups list prompts, draws per model, Base and ProRL successes, then the difference and interval.
- C5 net_counts lists full and joint success differences, ProRL-only visit count in prompts and prompts with neither visit. posthoc.overlap counts eligible sites within the jointly visited consistent block (Appendix C.7).
- C6 reasons list first-token exclusion, later-history exclusion, local exclusion, positive below threshold and effective edges.
- C7 reach lists median reach, mean reach and median prefix length in tokens. C7 zero_A lists A-zero prompts, B draws, B successes, eligible sites, local difference and interval. LC31 lists depth, reach, pm, three success counts in free/observed/benchmark order, and percent of net on-arrival effect. The exclusion row gives n, then b−f and R(b−f) with intervals.
- C8 segment rows give site count, free/observed/benchmark successes and local difference. Recognition rows count benchmark draws, same-position matches, question-filter cases and digit extensions. Matched positions use the original draws at retained sites. The LC99 record describes the rejected probe for audit only. Table-specific field names are in the CSV headers. Additional intervals beyond the published ones are computational checks.

- C1 generated rows list generated continuations, excluded continuations and total generated draws. C8 position_review lists initial, excluded and retained positions.

## Validation boundaries

[checks_rg.py](checks_rg.py) checks complete draw indices for each A/B batch and arm, exploration selection, source identities, conditional occupancy in log space, visits, root masses and normalized traversal totals. Review joins are verified only for the archived analysis. The CPU analysis infers visits-only labels directly from the two simultaneous intervals. At an edge, lower bound at or above the threshold resolves inclusion. Upper bound strictly below the threshold resolves exclusion. Any remaining uncertainty leaves the pair unresolved, regardless of the decoder label.

[Evidence verification](evidence/README.md) separately recomputes all source-path discrepancies and threshold comparisons. [New-run analysis](gpu/README.md#analyze-new-observations) applies design invariants without requiring the archived path counts, exit causes, review labels or LC-specific sites. [Results map](RESULTS_MAP.md) distinguishes the prespecified analyses from subsequent checks. Different estimands use different denominators. Do not pool intervention conditions across checkpoints.

## Post hoc alignment of observed exits

The two cross-history comparisons in Appendix C.8 share the same [AI reading protocol](semantic_rubric.md). The full comparison uses all accepted positions. The exit analysis restricts the Base side to accepted values actually generated at the selected positions on edges that exited effective support. It retains the ProRL side of the full comparison. See [the calculation](REPRODUCE.md#unit-counts-on-exiting-edges) and [threshold-specific denominators](RESULTS_MAP.md#section-45-and-appendix-c8-exiting-counting-edges). The comparison concerns expressed unit counts in selected examples and makes no inference about strategy identity or semantic occupancy.
