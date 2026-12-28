# From observations to the manuscript

The output key `C9` and file `appendix_C9.csv` refer to the LC01 worked example in Appendix C.9. The [supplementary unit-count probe](unit_counts/README.md) has a separate script for Table C9 and the LC60 example in Appendix C.10. Its checks are separate from the 531 reference fields for the main study.

[analysis_rg.py](analysis_rg.py) computes estimates. [reproduce.py](reproduce.py) formats outputs and compares them with [manually transcribed reference fields](reference/paper.txt). The 531 checks include repeated results, individual interval endpoints, labels and undefined values. They do not parse LaTeX or constitute 531 independent tests. An underscore skips an unreported field, a tilde marks an approximate displayed value and null denotes an undefined result. See [methods](METHODS.md) for units and denominators.

| Location | Computation | Inputs (in `data/` unless specified) | Output (under `reproduced/` unless specified) |
|---|---|---|---|
| Abstract, §4.5, Table 4 | answers | evaluation, indices | table_4.csv |
| §4.5.2 and C.5, success counts on covered prompts | answers | evaluation | covered_prompts.csv and C4 in results.json |
| §4.5, Table 5 | support | edges, indices | table_5.csv, edge_classifications.csv |
| Figure 2 | answers, blocks, support | evaluation, edges | figure_2.csv, figure_2c.csv, optional plot_figure2.py |
| §§8.2–8.3, C.7 | interventions | evaluation, sites, continuations | section_7_4.csv and results.json group 7_4 |
| C.1, C.2, Table C1 | allocation, answers | panel, protocol, selection, evaluation, continuations | table_C1.csv and appendix_C2 in results.json |
| C.3, Table C2 | allocation | selection | table_C2.csv |
| C.4, Table C3 | allocation, evidence/verify.py | replay, edges, evidence/records | table_C3.csv |
| C.5, Table C4 | answers | evaluation | table_C4.csv, table_C4_coverage.csv |
| C.5, Table C5 | blocks | evaluation, sites | table_C5.csv, table_C5_decomposition.csv |
| C.6, Table C6 | support | edges | table_C6.csv and C6 in results.json |
| C.7, Table C7 | interventions | evaluation, sites, continuations | table_C7.csv, table_C7_contrasts.csv |
| C.8, Table C8 | blocks, interventions, audit | evaluation, review files, sites, continuations | table_C8.csv, table_C8_sites.csv and C8 in results.json |
| C.9, worked example | interventions, paper_sites | panel, evaluation, sites, continuations | appendix_C9.csv and C9 in results.json |
| §4.5.4, C.10, Table C9 | [unit_counts/reproduce_counts.py](unit_counts/reproduce_counts.py) | `unit_counts/observations.json.gz` | Prints results to the terminal and checks them against `unit_counts/reference.json`. Use `--output PATH` to save a new JSON file. |

### Covered prompts in §4.5.2 and Appendix C.5

In `covered_prompts.csv`, the median is 3 successes in 32 draws for Base across its 30 covered prompts and 32 in 32 for ProRL across its 25. Each checkpoint has its own set of prompts with at least one success. The 22 prompts covered by both checkpoints are used for a separate comparison. Appendix C.5 reports 16 Base prompts with 1–3 successes and 24 ProRL prompts with at least 26. In the C4 group of `results.json`, look for the suffixes `.posthoc.covered_median` and `.covered_rare_frequent`. The 531 checks include the frequency counts. The two new checks verify the medians separately.

### Locating the intervention results

The original output names are retained for compatibility. The group `7_4` is a file identifier, not a current section number.

| Manuscript | Archived calculation and interpretation |
|---|---|
| §4.5 and C.5 | Table C5 reports the full panel and the 54 prompts with a consistent match at both checkpoints. For the 22 jointly solved prompts, `cross_level.py` checks 479/686 verified and 492/704 total ProRL responses beginning on an entering edge. |
| C.7, overlap and reach | `C5.posthoc.overlap` counts the intersection of the 54 jointly visited prompts with each checkpoint's eligible intervention prompts (18 Base, four ProRL). The third field of each C7 reach vector gives median depth (25 and 195 tokens). |
| §4.5, §8.2 and Table C7 | In `table_C7_contrasts.csv`, `primary.local` compares the two supplied digits. For `supplement.replace`, multiply that difference by the observed edge’s within-prompt occupancy. Both `posthoc.free` and `primary.arrival` compare the benchmark digit with free continuation. Only the latter weights each difference by its own prefix reach. Average after weighting across the 54 Base or 36 ProRL sites retained after review. |
| §8.2, upper bounds | In the `7_4` group of `results.json`, `base.bound_pp` and `prorl.bound_pp` give 100 times the mean prefix reach at the retained sites for each checkpoint. These bounds on the absolute change in mean answer success apply to both intervention rules. |
| §8.2, prespecified retest in C.7 | C7 `zero_A` tracks all prompts with no verified answer in 16 batch A draws (74 Base, 76 ProRL). Independent batch B yielded 4/1,184 and 1/1,216 verified answers. |
| §8.2, post hoc comparison at the end of C.7 | In `section_7_4.csv`, read `full`, `zero_A` and `excluded` for reviewed sites (54/36), batch A failures (42/35) and decoder exclusion (40/35). Among sites where the decoder excluded the benchmark digit, the benchmark digit beat the observed digit on 13/40 Base and 5/35 ProRL prompts. The rest tied. These counts use separate continuations at the selected sites. |
| §8.3 and C.7 | `low_reach` and `low_reach_wins` in the same CSV use the **full** sets. They count sites below 0.001 and, among them, sites with more verified continuations after the benchmark digit than the observed digit. |
| C.8 | See Table C8 for the recognition variants and matched positions in the reviewed sample. The separate semantic and exit checks below use the locked AI-assisted review. |

### Published comparisons in §4.6

Table B1 records the 15 comparisons from 14 studies. The four algorithm analyses in §§5.1, 5.2, 6.1 and 6.5 describe which decisions receive supervision under Eqs. (13)–(16). The paired study in §4.5 compares fixed checkpoints and does not measure training gradients or test training interventions.

- **SFT and preference learning (§§5.1–5.2).** The LIMO bounds use published MATH500 totals and the additional deterministic assumptions in §3.3.5 for edge counts. The DPO comparison concerns a fixed reference and the same preference pairs.
- **RLVR coverage (§6.1).** For our leg-counting comparison, see `table_4.csv` in the output directory. It estimates pass@1, pass@8 and pass@16 from 32 evaluation draws per prompt and checkpoint. The pass@1024 comparison in Wu et al. (v5, Tables 18–19) uses a different protocol. The archive cannot reproduce that reversal. The supplied-fragment comparison in Yang (v3, Appendix D.4) is also separate from the digit interventions in Table C7.
- **Transitions and retention (§§7.1–7.3).** Tables 9–10 describe training stages and their supervision. Table B1 identifies the published Tülu 3, scratchpad-removal, AceReason and AgentArk comparisons. The check below uses published AceReason counts to verify the bounds and paired retention in §7.2.
- **Supervision allocation (§8.4).** Table B1 retains ReLIFT's fixed-schedule and random-selection scores, HPT's 7B comparison with LUFFY and the 1.5B threshold ablation. The 1.5B random control matches the number of SFT prompts at each step (41.9% for HPT versus 37.8% for random assignment). These results come from the cited studies. The matched-cost comparison proposed in §8.4 has no training run in this archive.

### Open problems and conclusions (§§9–10)

The tests in §§9.2.1–9.2.2 are proposals. The archive documents repeated sampling (Table C4), site eligibility (Table C2) and sensitivity to recognition rules (Table C8). Whether diagnostics predict training gains or improve allocation at matched cost remains open.

For §10, read the two rows of `table_5.csv` separately. At the first token, 157 entries and 269 exits give a net loss of 112 pairs, with redistribution among 83 retained pairs. At the selected counting decisions the shared set is empty, so the distance is undefined. For the two different controls in the digit comparison, see `primary.local` and `primary.arrival` above. Divide ProRL's generated tokens by Base's in `table_C4.csv` (9,275,650 / 1,784,063) to obtain the 5.20 ratio at equal draw counts.

### Observed retention across checkpoints (§§3.4 and 7.2, Table B1)

[check_retention.py](check_retention.py) uses the P, E, S and O columns of [Wu et al., arXiv v5, Table 7](https://arxiv.org/pdf/2507.14843v5#page=15) for the AceReason-7B comparison at pass@2048. In this order the counts are (10, 2, 2, 36) on LiveBench-L and (109, 1, 1, 17) on LiveBench-C. With N equal to their sum, a = P + S and b = P + E, the possible joint count ranges from max(0, a + b − N) through min(a, b). Divide each endpoint by a and compare with the reported paired count P divided by a. This checks observed coverage retention at the stated budget. It cannot determine retention of latent success probabilities or intermediate decisions.

### Post hoc comparison of coverage and first-token support (§4.5 and Appendix C.5)

For §4.5 and the opening paragraph of C.6, [cross_level.py](cross_level.py) checks the unique maximum of each root distribution in data/edges.csv using column P. The most probable first token was `First` (5338) for Base and `Alright` (71486) for ProRL on each of 100 prompts. The equally weighted means for Base and ProRL were 70.01% and 0.00% for `First`, and 1.66% and 80.78% for `Alright`. Tokens with leading spaces have distinct IDs. [first_token_top_p.py](first_token_top_p.py) checks the maxima from part 2 at temperature 0.6 and top-p 0.95. Neither check uses sampled token frequencies to infer the mode.

[Cross-level analysis](cross_level.py) joins [first-token IDs](first_tokens.csv) to data/evaluation.csv by prompt, checkpoint, batch and draw. The token is `ids[0]` in the corresponding part 2 evaluation record. The optional raw check also compares trace lengths and initial log probabilities. Each prompt's support comes from data/edges.csv at the fixed within-prompt threshold 0.001. The script reconciles first-token visit counts with the archived root counts. It prints its checks without writing files.

Coverage requires at least one verified answer per checkpoint in the selection draws. The pooled table uses 32 draws per prompt and checkpoint for both grouping and counting. For split comparisons, select on A and count on B, then reverse the roles. The two directions share data. The net-gain fraction divides the selected prompts' difference in verified counts by the full-panel difference. The entry fraction divides the selected prompts' verified ProRL responses on entering edges by all such responses in the evaluation batch. The repeated-coverage check intersects the two prompt sets. All of these analyses use frozen predictions and labels.

For the 531 checks, results.json contains the reported intervals. The post hoc subgroup intervals below are printed separately. All use data/indices.json.gz. For Table C5, the full-panel mass gap and the jointly observed decomposition have different denominators. Figure 2b pools responses. Figure 2c shows illustrative paths. The CPU visit classification uses only the interval endpoints.

### First-token decoding sensitivity (§4.5 and the unnumbered table in Appendix C.6)

[first_token_top_p.py](first_token_top_p.py) reads the original prompts, settings, outcomes and root edges in data/ and the entire first-token distribution from each part 2 `formal/raw/LC*/{base,prorl}_replay.json.gz`. It recomputes [ten cutoffs](reference/first_token_top_p.csv) independently of the 531 checks. The paper displays 0.90, 0.95, 0.99 and 1.00. Keep all 22 prompts jointly solved at least once in 32 draws per checkpoint at 0.95 fixed throughout. The 13/22 in §4.5 is the 0.95 row. Coverage at other cutoffs is unknown.

| CSV columns | Unit and denominator |
|---|---|
| disjoint_fixed22, median_full_TV_fixed22 | Count of disjoint effective first-token supports and median full-distribution TV among those 22 prompts |
| entries100, exits100, shared100, D_shared100 | Entering, exiting and retained prompt–token pairs across 100 prompts and distance over pooled retained pairs |
| disjoint_all100, median_full_TV_all100 | Additional full-panel count and median for all 100 prompts |

### Subgroup estimates and intervention overlap (§4.5 and Appendix C.5)

[cross_level.py](cross_level.py) checks the unnumbered table before Table C5. This post hoc split checks for starfish anywhere in the four animal names in data/panel.json. The prespecified first-animal split in the main reconstruction is unchanged. Each checkpoint has 32 evaluation draws per prompt. For c successes the estimator at k draws is 1 − choose(32 − c, k) / choose(32, k). Average paired ProRL minus Base differences within each subgroup and express the result in percentage points.

Each of the 10,000 stored paired quota resamples is filtered by subgroup after sampling. Keep duplicate prompts, recompute the subgroup denominator, and subtract the pass@1 gap from the pass@16 gap in the same resample. Take the 2.5th and 97.5th percentiles with linear interpolation. The intervals describe sensitivity to prompt composition within the original quotas. Other animal combinations vary across subgroups.

Jointly covered prompts have at least one verified answer per checkpoint over the 32 draws. Intersect these IDs with the reviewed ProRL rows of data/sites.csv, excluding the LC99 intervention. LC92 is the only common prompt. The count 744/745 is over verified ProRL responses, 22/22 is over jointly covered prompts, and 35/36 is over ProRL intervention sites. The first two refer to problems without starfish and the last to problems with starfish.

### First exclusion along a counting prefix (§4.5 and Appendix C.6)

The same script joins data/replay.csv and the non-root rows of data/edges.csv by prompt and exact prefix key. The source decoder can reach the history. For the other decoder, the zero-based index `first_zero` identifies the first excluded token before the candidate digit. The script checks that all candidates agree on that index. Of 197 retained histories, 162 (82.2%) have index zero and 35 have a later exclusion. Counting each candidate digit separately yields 241 and 46 of 287 edges. These counts include all retained histories regardless of the effective-support threshold. With `--raw`, the script also finds the first zero directly in each checkpoint's replay probability path.

## When the analysis was specified

| Status | Comparisons |
|---|---|
| Prespecified primary | Paired pass@1 gap, occupancy at 0.001, local b−o and on-arrival R(b−f) |
| Prespecified secondary and sensitivity | pass@8 and pass@16, repeat coverage, split by whether starfish appeared first, strict and permissive scoring, A-zero screen with B retest, thresholds 0.0001 and 0.01, R pm (b−o), separate length-normalized observations |
| Prespecified procedures | Block accounting, exact-state union, source replay, sample-based bounds, fixed-panel and prompt intervals, first eligible example, audit sampling |
| Post hoc in §4.5 and C.5 | Median successes on each checkpoint's covered prompts, joint coverage, first-token membership, verified counts, A/B split checks, starfish in any position and overlap with intervention sites |
| Post hoc in §4.5 and C.6 | First-token modes and mean probabilities, first excluded prefix token by history and candidate digit edge, first-token top-p sweep and full-distribution TV |
| Actual review | AI-assisted masked assessment in place of the planned manual check. No independent human validation |
| Post hoc | Change in the coverage gap with budget, overlap with jointly visited prompts, b−f, intervention location, alternative recognition and position matching, exclusion of the two misidentified positions on LC49 and LC99, then a separate sensitivity check without LC31 |
| Post hoc in §§8.2–8.3 and C.7 | Further restriction to excluded digits for the subset comparison. Reach checks use all 90 reviewed sites. |

The complete raw-run comparison checks decompressed trajectory fingerprints separately from numerical estimates. The generic new-run analysis skips original review labels and all case-specific conclusions. A new eligibility set can legitimately change denominators, selected histories and undefined estimates.

## Section 4.5 and C.8, unit counts across distinct histories

Run `python3 -B semantic_alignment.py` with both parts. See [review guide](REPRODUCE.md#unit-counts-across-distinct-histories). Accepted positions 197/199. Comparable prompts 89/90. Of these, 48 shared the benchmark count, 14 shared only an incorrect count and 27 shared none.

## Section 4.5 and Appendix C.8, exiting counting edges

Run `python3 -B exit_alignment.py` from part 1 with part 2 present. See [the protocol for this post hoc check](REPRODUCE.md#unit-counts-on-exiting-edges). The script uses the occupancy and token fields in `data/edges.csv`, observed tokens in `evidence/records/paths.json.gz`, the archived exploratory responses and the locked AI review. See [per-edge records](reference/exit_items.csv) and [prompt totals](reference/exit_totals.csv).

| Within-prompt threshold | Exits | Observed actions | Prompts with exits | Eligible prompts | Shared benchmark | Shared incorrect only | Any shared value |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.0001 | 82 | 78 | 70 | 70 | 41 | 9 | 50/70 |
| 0.001 (primary) | 70 | 67 | 63 | 63 | 35 | 9 | 44/63 |
| 0.01 | 43 | 41 | 38 | 37 | 23 | 5 | 28/37 |

At 0.01 the only exiting action for LC66 was an alternative candidate. Removing that action leaves 37 eligible prompts. Table C6 counts all prompts with exits, including LC66. The threshold applies to the Base edge comparison, with no occupancy requirement on another selected ProRL history. The 531 field checks and the frozen protocol are unchanged.
