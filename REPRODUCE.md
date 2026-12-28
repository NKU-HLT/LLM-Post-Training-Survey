# Supplementary materials, part 1 — Paired diagnostics on Reasoning Gym

This directory supports the paired Reasoning Gym study. It contains the source code, frozen design, compact observations and review decisions. Part 2, `rg-raw`, supplies the original generation and replay records separately. Both directories include [attribution and scope](NOTICE), the [Apache 2.0 software license](LICENSE) and the [CC BY 4.0 data license](LICENSE-DATA.txt).

Recalculate the numerical results of the 100-prompt leg-counting study in *Large Language Model Post-Training: An Analytical Survey of Functional Roles and Behavioral Evidence*. Section 4.5 illustrates how the framework distinguishes answer coverage, reach of a recognized counting statement, and occupancy of an exact prefix–token pair. Section 4.6 synthesizes published comparisons separately from the paired study. For Section 8.2, see [the intervention results](RESULTS_MAP.md#locating-the-intervention-results) for the independent retest, the post hoc subset and the two intervention rules. Section 8.3 uses the reach constraint to propose tests of training interventions. The [results map](RESULTS_MAP.md) locates the underlying counts, selection rules and sensitivity analyses in Appendices C.5–C.10. Neither checkpoint was trained here.

[Figure 2](reference/figure_2.png) and the [CPU verification summary](reference/verification.txt) are fixed references from the checked run. You can read them before installing anything. Neither is an input to the calculations.

**Post hoc position review (Appendix C.8).** We excluded one Base subtotal on LC49 and one ProRL animal quantity on LC99 without replacement. Both prompts remain in the 100-prompt panel. The paper uses 197 prefixes (102 Base, 95 ProRL), 287 counting edges and 90 intervention sites (54 Base, 36 ProRL). The archive retains all 199 candidate histories and all 91 original site records for verification. Only the LC99 position had continuations. We exclude its 48 draws from the estimates, leaving 12,320 of 12,368 draws for analysis. The 6,400 evaluation responses, answer and block estimates, 509 first-token edges and the supplementary unit-count probe are unchanged.

## Retention bounds in §§3.4 and 7.2 and Table B1

Run `python3 -B check_retention.py` to reproduce the overlap bounds and observed retention for LiveBench-L and LiveBench-C. This standard-library check uses published counts from [Wu et al., v5, Table 7](https://arxiv.org/pdf/2507.14843v5#page=15). It checks the arithmetic only. The original model outputs for these two literature examples are outside this package.

## Post hoc coverage and prefix analyses in §4.5 and Appendices C.5–C.6

For §4.5.2, `python3 -B reproduce.py` computes the median number of successes across each checkpoint's own covered prompts. It checks the two medians separately from the 531 fields. Both checks also run with `--verify-only`. See [methods](METHODS.md) for the inclusion rule.

Run `python3 -B cross_level.py` to check the most probable first token on each of the 100 prompts (§4.5) and the mean probabilities of `First` and `Alright` (Appendix C.6). The check uses the original decoder probabilities in part 1. The top-p script below independently checks the unique maxima against all 200 raw replay vectors at the original cutoff.

The script uses the Python 3.10+ standard library and prints the two tables in Appendix C.5 following Table C5. It also verifies the subgroup table and paired intervals for starfish in any position, overlap with the ProRL intervention sample, disjoint first-token supports and the fractions of ProRL responses starting with an entering edge. For C.6 it counts first exclusions by distinct prefix and by candidate digit edge. To verify all 6,400 token IDs and the exclusion positions against the original draws and replay paths, run `python3 -B cross_level.py --raw ../rg-raw/formal`. See [the results map](RESULTS_MAP.md) for denominators. These post hoc checks are additional to the 531 reference fields.

## First-token sensitivity to top-p in §4.5 and Appendix C.6

The [ten-cutoff CSV](reference/first_token_top_p.csv) includes the four rows in Appendix C.6. To recompute the table from 200 archived probability vectors, unpack part 2 beside this directory and run the following command here with Python 3.10+ and NumPy 2.2–2.x.

~~~sh
python3 -B first_token_top_p.py --raw ../rg-raw/formal
~~~

The script prints CSV to standard output and reports verification on standard error. It checks the original first-token distributions and compares all ten rows with the archived CSV. This separate post hoc check needs no model weights or GPU. The 531 checks still run with part 1 alone. The 22 prompts were selected once at top-p 0.95. Other cutoffs change only the first-token distributions. See [methods](METHODS.md) for the two distances and [results map](RESULTS_MAP.md) for the denominators.

## Supplementary unit-count probe

The [supplementary probe](unit_counts/README.md) in §4.5.4 and Appendix C.10 (Table C9) uses 400 prompts adapted from the same 100 problems and 51,200 fresh draws. The script prints the LC60 local distance and digit draws alongside the pooled results. With the CPU dependencies below, run `python3 -B unit_counts/reproduce_counts.py` here. Add `--raw ../rg-raw/unit_counts` to verify the four additional archives. These checks are separate from the 531 reference fields below.

## What can be reproduced for the main study

| Workflow | Verification status and scope |
|---|---|
| CPU recalculation | All 531 reference-field checks passed at manuscript precision using the archived observations and locked judgments. |
| Reconstruction from part 2 | Checked offline from all 1,000 original shards. The six regenerated observation tables match part 1 under the documented comparison rules. With the locked judgments, all 531 reference-field checks pass. |
| Original GPU experiment | The study ran on two RTX 3090 cards. The original software versions, model revisions, sampling protocol and engineering checks are recorded. |
| Fresh GPU installation and rerun | The setup instructions describe how to repeat the protocol. A clean installation and end-to-end run using the portable launcher have not been independently validated. |

CPU recalculation does not regenerate responses, run model forward passes or reassess the original semantic judgments. Different hardware, software versions or numerical kernels can affect token probabilities near the nucleus cutoff. A changed draw can alter later prefixes, site selection and estimates. Exact trajectory agreement across environments is not guaranteed. For different observations use the [new-run analysis](gpu/README.md#analyze-new-observations) without the archived judgments.

## One-minute CPU check

From this directory, with Python 3.10 or later and NumPy `>=2.2,<3` installed, run the following. No downloads or output writes are needed.

~~~sh
python3 -B verify_files.py
python3 -B reproduce.py --verify-only
python3 -B evidence/verify.py
~~~

Expect `Paper checks: 531/531`, `Paired bootstrap index matches: 10000` and `PASS`. The evidence check independently verifies all 103 Base and 96 ProRL source paths before reporting replay errors on the 102 and 95 retained paths. It also checks identifiers for the original review. For a new installation see [CPU recalculation](#cpu-recalculation).

## Choose a workflow

| Goal | Start here | Requirements |
|---|---|---|
| Check the main study’s 531 reference fields | [CPU instructions](#cpu-recalculation) | Bundled data, Python and NumPy |
| Reproduce the supplementary unit-count probe and Table C9 | [Probe instructions](#supplementary-unit-count-probe) | Bundled data, Python and NumPy |
| Rebuild observations from the original records | [Raw reconstruction](#raw-reconstruction) | Both parts, Python and NumPy on Linux or macOS |
| Inspect the original study design | [Frozen protocol](gpu/engine/design/PROTOCOL.md), [settings](data/protocol.json), [panel](data/panel.json) | No model files |
| Generate a fresh paired run | [GPU instructions](gpu/README.md) | Separate Linux environment, two GPUs and both pinned models |
| Compare a completed run with the paper | [Run comparison](gpu/README.md#compare-a-completed-run) | Completed raw run, Python and NumPy |
| Analyze a rerun with different responses | [New-run statistics](gpu/README.md#analyze-new-observations) | Fresh observation files or a completed paired run, Python and NumPy |
| Inspect selected paths and review records | [Evidence guide](evidence/README.md) | Included extracts and standard library |

See the [English protocol companion](PROTOCOL_EN.md), [paper and output map](RESULTS_MAP.md), [sources and use](PROVENANCE.md) and [recovery guide](gpu/README.md#interruption-and-recovery).

CPU recalculation is self-contained and offline after installing NumPy. All generation commands are separate and require explicit opt-in. The compact check uses selected traces and masked excerpts for audit. The full generation records are in part 2. Obtain model files separately only for a new inference run. The CPU and GPU copies of the panel and configuration are byte-identical. Run `python3 -B gpu/run.py audit` on Linux or macOS for a model-free source and design check.

## CPU recalculation

Use Python 3.10 or later with NumPy `>=2.2,<3` as specified in [requirements-analysis.txt](requirements-analysis.txt). The original statistical environment used NumPy 2.2.6. The independent CPU check also passed with Python 3.13 and NumPy 2.4.4. From this directory, install the dependency only if needed.

~~~sh
python3 -m pip install -r requirements-analysis.txt
python3 -B reproduce.py
python3 -B -m unittest discover -s tests -v
~~~

Use `python3 -B reproduce.py --verify-only` for the statistical checks without writing results. The separate evidence command above checks stored replay probabilities. To generate files, use `python3 -B reproduce.py` or add `--out DIR` for an empty writable directory or a previous output directory. Failed checks return a nonzero exit code.

The tests write synthetic or copied inputs only under temporary directories. The CPU analysis never imports the GPU engine. On a read-only installation use `--verify-only` or `--out` with a writable path. Keep the generated marker `rg100_output.txt` if you plan to refresh an existing output directory.

## Inspect the output

The following files are generated locally under `reproduced/` by default. They are excluded from the transfer manifest. Running only `--verify-only` leaves this directory untouched.

| Output | Contents |
|---|---|
| `verification.txt`, `verification.csv` | Summary and individual comparisons with [paper reference fields](reference/paper.txt). The 531 checks cover 522 numerical fields (including repeated findings and interval endpoints), four labels and five undefined values. The reference was transcribed manually. These checks do not parse LaTeX or provide independent statistical tests. |
| `results.json` | Full estimates, interval endpoints and additional numerical diagnostics |
| `table_4.csv`, `table_5.csv` | Answer coverage and effective support |
| `covered_prompts.csv` | Covered prompt counts and median successes in §4.5.2, with the frequency counts in Appendix C.5 |
| `figure_2.csv`, `figure_2c.csv` | Measurements for panels a–b and c. The paths in panel c are schematic. |
| `table_C1.csv` through `table_C8.csv` | Appendix tables with separate lower-panel files for C4, C5, C7 and C8 |
| `section_7_4.csv`, `appendix_C9.csv` | Appendix C.7 selection steps and reach checks (§§8.2–8.3), and the Appendix C.9 worked example |

See the [methods and field guide](METHODS.md) for units and denominators. The checks join each intervention site to its two source-policy edges using the prompt, model, exact prefix key and digit token. Reach and action probabilities must agree. Invalid replay errors, inconsistent exclusions and excess measured probability mass stop analysis.

The analysis reads per-draw observations, recorded replay measurements and locked review decisions. It recomputes summaries independently of the original aggregate report. Only the comparison step reads the expected results. Integer counts are compared exactly. For display, the verifier rounds decimal ties away from zero after removing numerical noise beyond 14 significant digits. Full precision is retained in JSON. A missing shared set gives a JSON null.

## Raw reconstruction

For the original task, part 2 contains 1,000 compressed shards (about 168 MiB) plus design and verification records. Place the two directories side by side. Run these commands from part 1 with the CPU dependencies above and a new output directory outside both inputs. The comparison tool is under `gpu/` because it reads the engine format. This command runs entirely on CPU.

~~~sh
python3 -B verify_files.py
python3 -B ../rg-raw/verify_files.py
python3 -B gpu/compare_run.py ../rg-raw/formal ../rg100-rebuilt
~~~

Before exclusions, expect 1,600 selection records, 6,400 evaluation draws, 1,598 checkpoint-specific edge rows, 199 source-path checks, 91 intervention sites and 4,368 continuations. The script rebuilds the 243-item review queue, checks its mapping, and uses the locked judgments only after the recorded payloads and measurements match. See `../rg100-rebuilt/comparison.json` for the outcome and the [comparison guide](gpu/README.md#compare-a-completed-run) for tolerances and exit codes. The full records reveal checkpoint and item identities. For a masked reading, follow the [review procedure](gpu/REVIEW.md) before inspecting the reconstruction.

The frozen protocol records the original instruction to keep data on the collection host during the run. The authors subsequently archived the records and prepared these materials for replication. The formal protocol and primary analyses are unchanged. The alternate recognition rules and exclusions described in Appendix C.8 are post hoc. Reusing the original AI-assisted judgments is different from an independent semantic review. See the [analysis map](RESULTS_MAP.md) and [evidence guide](evidence/README.md).

## Recreate Figure 2

Run after CPU recalculation. The optional dependencies are separate from NumPy.

~~~sh
python3 -m pip install -r requirements-figure.txt
python3 -B plot_figure2.py
~~~

The script reads `figure_2.csv` and `figure_2c.csv` and writes `figure_2.pdf` and `figure_2.png` in `reproduced/` by default. Use `--input DIR --out DIR` for other paths. The repository includes the PNG preview. Both generated files stay in the local output directory by default. The portable renderer uses Helvetica and Times Bold. To reproduce the reference typography with locally available fonts, append `--fonts "/path/to/Arial.ttf" "/path/to/Arial Bold.ttf" --serif-bold "/path/to/Georgia Bold.ttf"`. Font files are not distributed. The plot layout targets the paper's data range. Inspect labels if using it with new results. Panel c uses schematic branches.

## Scope

Base is DeepSeek-R1-Distill-Qwen-1.5B. ProRL is Nemotron-Research-Reasoning-Qwen-1.5B v1. Both checkpoints were fixed. This quota panel had been used during protocol development. The formal run used fresh draws. Overlap with training data is unknown. The results of the main study and supplementary probe are specific to their respective tasks and the decoder used. Neither estimates training gains.

## Integrity and availability

For a transfer, copy the files listed in MANIFEST.sha256 and the manifest itself. Preserve their relative paths, case and bytes. The receiving account needs directory traversal and file read access. Include the two hidden Git configuration files listed in the manifest. Keep the original file permissions private where appropriate. Run `python3 -B verify_files.py` after copying. Alternatively, use `sha256sum -c MANIFEST.sha256` on Linux or `shasum -a 256 -c MANIFEST.sha256` on macOS. This manifest covers the maintained sources, documentation and reference data. It excludes itself and the disposable `reproduced/` outputs. `SHA256SUMS` is the smaller input list checked by the CPU program. Keep the two environments separate. CPU users do not need the GPU packages.

For the complete supplementary materials, preserve both directories, each with its own manifest and notices. Part 1 alone supports the compact checks. Part 2 is required to inspect all original responses. No GPU, weights or remote service is needed for either CPU route. To cite or reuse the study, see [provenance](PROVENANCE.md) and [NOTICE](NOTICE). Apache 2.0 covers the authors' software. CC BY 4.0 covers the authors' rights in measurements, annotations, tables, documentation and other study materials. Part 1 includes benchmark items, masked model excerpts and token sequences that can reveal text. The masked review excerpts omit the checkpoint, prompt ID, automatic label and reference value. Readers may still recognize an item from the text. Check the [source-specific limits](NOTICE) before redistributing content. Obtain weights separately under the providers' terms for new inference.

## Unit counts across distinct histories

The post hoc alignment in Section 4.5 and Appendix C.8 uses the 199 selected exploratory positions. It does not replace the response-block audit, intervention-site audit or original protocol. Run from part 1 with part 2 beside it, using Python 3.10+.

~~~sh
python3 -B semantic_alignment.py --show 1 199
python3 -B semantic_alignment.py --out reproduced/semantic
~~~

Use only the first command and the [rubric](semantic_rubric.md) for a new reading. Increase `--width` for context. The S identifiers here are specific to this shuffled queue and are unrelated to the 91 site IDs in the earlier review. The second command verifies the [recorded single AI review](semantic_review.csv) and rubric against `review.sha256`, links the digit offsets and token histories to the raw exploratory records, checks the published counts and exports two unmasked CSVs. The program verifies calculations using saved judgments. It does not independently validate meaning. Draw and character offsets start at zero. Prefix keys join to the replay evidence. The columns in semantic_prompts.csv contain distinct accepted digits separated by a vertical bar. Empty fields mean an empty set.

## Unit counts on exiting edges

For the post hoc analysis in Section 4.5 and Appendix C.8, keep both parts side by side and run from part 1 with Python 3.10+.

~~~sh
python3 -B exit_alignment.py --out reproduced/exits
~~~

This command also runs the full semantic alignment check. It joins the locked AI readings to the original exploratory token at each selected position. For each within-prompt threshold, it selects counting edges whose occupancy met the threshold under Base and fell below it under ProRL. Use the prompt ID together with the prefix key and token ID to identify an edge. Exclude alternative tokens that Base did not generate at that position in the selected response. For each eligible prompt, compare the remaining Base values with all accepted ProRL values from selected histories of that prompt. Count each prompt once, giving priority to a shared benchmark value.

The script compares every output row with [exit_items.csv](reference/exit_items.csv) and [exit_totals.csv](reference/exit_totals.csv). Omit `--out` to check without exporting files. At the primary threshold, 67 of 70 exits were observed in selected responses. Of 63 prompts, 35 shared the benchmark value, nine shared only an incorrect value, and 19 shared none. The resulting 44/63 uses a narrower set than the full 62/89 comparison. Neither fraction estimates agreement on future draws. The checks reuse a single AI-assisted review without independent human validation. They require no GPU or new generation.
