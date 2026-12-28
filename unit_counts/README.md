# Supplementary unit-count probe (§4.5.4, Appendix C.10 and Table C9)

## Offline verification

Use Python 3.10 or later with NumPy >=2.2 and <3. Run from this directory. Keep assertions enabled. No network, weights or GPU are needed.

~~~sh
python3 -B reproduce_counts.py
python3 -B reproduce_counts.py --raw ../../rg-raw/unit_counts
~~~

The distributed checksums cover the translated protocol, public names, and the main study’s seed schedule. The probe uses its own seed rule. The raw records retain their original seal. See [provenance](../PROVENANCE.md#public-distribution-v100).

The first command verifies the frozen inputs and regenerates the reported statistics from `observations.json.gz`. The second also checks the four raw files and metadata against the frozen design, replays path products from saved decoder probabilities, checks sampled log probabilities on tracked paths and reconstructs the compact records. Both compare with `reference.json`, a snapshot generated from the archived run. Add `--output PATH` to save the results and individual cases to a new file. The reference comparison checks reproducibility. It does not independently validate the model scores.

## Study boundaries

[PLAN.md](PLAN.md) records the exploratory design frozen before the new draws. The public copy omits an administrative instruction. The experiment used fresh responses. Earlier exploration informed the prompts and parser. Earlier draws do not enter these estimates. This local freeze was not an external registration. The inherited design files describe the main study ([English guide](../PROTOCOL_EN.md)). For this probe the plan and frozen code specify the task, response budget and scoring.

Use the 400 sentence rows of `questions.jsonl` in order, four per problem. Exclude label rows. Each prompt supplies earlier animals' benchmark unit counts. Generation starts after a closed empty thinking block. Temperature is 0.6, top-p is 0.95 and each draw ends at EOS or 96 tokens. Each model generates four batches of 16 per input. The seed is the integer represented by the first 15 hexadecimal digits of SHA-256 over the compact UTF-8 JSON array ["fb2", model, problem ID, slot, batch, lane]. Slots start at 1, batches and lanes at 0. See `study.digest` and `collect.py`.

Each compact row stores the prompt index, model, five branches (reach and positive next-token probabilities), and 64 observations. Draw fields are seed, matched format, next token ID, recognition category, first recognized integer, complete-answer integer and cap flag. Missing values are null. The frozen parser in `rules.py` requires the exact prefix through “has” and distinguishes direct counts from a field after a copied placeholder. It does not use the token cap as evidence that a number ended.

## Reading the results

- Table C9 uses `formats` and `total`. In order, the six counts are reachable, shared, target, absolute shift of at least 10 percentage points among targets, joint sampling criterion among targets, and both criteria. The table displays columns 1, 2, 3 and 6. The format keys follow the table order. “Reachable” requires positive reach under both decoders. The “≥ 2 shared digits” column counts prefixes where at least two distinct digits each have within-prompt occupancy of at least 0.001 under both checkpoints. “Target” additionally requires the benchmark digit among those shared digits. The 33 two-digit targets contribute to the edge analysis but are ineligible for single-digit target comparisons.
- Token IDs 15 through 24 encode digits 0 through 9. Multiply path reach by the decoder probability of a digit at that path. A conditional score at an unreachable path contributes zero occupancy. The sampling criterion requires both models to generate the benchmark digit and at least one common retained alternative at that exact history. A missing sample cannot establish zero reach.
- `cases` reports problem ID, slot, format and ProRL minus Base change in the benchmark digit's share among retained digits in percentage points. At the primary threshold, 17 of the 37 target prefixes met both criteria. All 17 used the boxed format without math delimiters. The keys 0.0001, 0.001 and 0.01 give counts under each threshold. The post hoc `same_two` check requires identical two-token decoder supports. `LC60` gives pairs of Base and ProRL percentages for reach, conditional probability and within-prompt occupancy.
- `pooled` gives the shared edge count, Base and ProRL masses averaged over 400 prompts, normalized total variation on those edges, and percentile endpoints. The 492 edges include retained digits even at histories with only one shared digit. The post hoc 95% interval uses 10,000 paired resamples of 100 problem IDs within seven quotas (NumPy default_rng, seed 546203), keeping each set of four prompts together. This measures sensitivity to panel composition.
- `first`, `direct`, `strict` and `cap` are percentages of all 25,600 draws per checkpoint. They measure a matching first count, a matching direct count, a matching single complete answer with EOS, and truncation. A first count can be recognized before truncation. These text outcomes do not define token-level occupancy or explain the original total-count accuracy gap.

## Auxiliary checks for Appendix C.10

For the LC60 example in Appendix C.10, the script prints a separate post hoc check for the fourth animal (grasshopper) at the boxed prefix. For each checkpoint, normalize the two retained occupancies for digits 4 and 6 to sum to one. Half the sum of absolute differences between these share vectors is 0.394 to three decimals. The two edges share the same prefix, so reach cancels in each normalization. Independent of that calculation, the observed digit counts are 34 and 18 for Base and 15 and 21 for ProRL out of 64 draws per checkpoint. The distance uses the replay probabilities at full precision. The frozen reference file is unchanged.

Both commands above also verify the `auxiliary` object in [reference.json](reference.json). Its `details` list identifies the 17 selected cases by problem, animal, slot and format. The records give reach, conditional probability, within-prompt occupancy and share of the benchmark digit, plus sampled counts by retained digit. The first four quantities are fractions. Use `--output` to export the full results.

### Pooled edges and local comparisons

At the primary within-prompt threshold of 0.001, the pooled distance uses every retained digit edge. A local comparison needs at least two retained digits at the same exact history.

| Retained digits per prefix | Prefixes | Retained edges |
|---:|---:|---:|
| 0 | 1,620 | 0 |
| 1 | 284 | 284 |
| 2 | 81 | 162 |
| 3 | 14 | 42 |
| 4 | 1 | 4 |
| Total | 2,000 | 492 |

The 96 prefixes in the “≥ 2 shared digits” column of Table C9 contribute 208 edges. The other 284 retained edges each come from a prefix with only one retained digit. Such an edge can change its share in the pooled comparison even though its local share stays at one.

### Direction and repeated observations

The table compares ProRL with Base for the benchmark digit at the 17 prefixes meeting both criteria. The conditional probability uses the full decoder distribution at that prefix. The local share normalizes occupancy over its retained digits. Within-prompt occupancy includes the probability of autonomously reaching the prefix.

| Quantity | Increased | Decreased | Tied |
|---|---:|---:|---:|
| Conditional probability | 13 | 4 | 0 |
| Share among retained digits | 12 | 5 | 0 |
| Within-prompt occupancy | 9 | 8 | 0 |

At 14 of the 17 prefixes, both checkpoints sampled the target at least twice and the same retained alternative at least twice each. The 64 draws per checkpoint and prompt include draws that missed the prefix. This sensitivity check leaves the original selection unchanged.

A post hoc check examined all 983 draws traversing a retained digit edge at the 17 selected prefixes (655 Base and 328 ProRL). In each draw, the strict parser accepted an EOS-terminated single answer whose integer matched the sampled digit. This check includes competing digits. It verifies the reading of the digit in these observed answers and makes no claim about unobserved continuations or correctness on the original task.

### Sensitivity to answer recognition

Each rate uses all 25,600 draws for that checkpoint across the 400 adapted prompts. Differences are ProRL minus Base in percentage points, calculated before rounding. The rules score the same draws.

| Matching rule | Base | ProRL | Difference (pp) | Paired 95% interval (pp) |
|---|---:|---:|---:|---:|
| First explicit count, including an immediate field after N | 32.41% | 42.06% | +9.65 | [+7.10, +12.28] |
| Direct count in the first sentence | 32.41% | 22.41% | −10.00 | [−12.25, −7.72] |
| Single complete answer ending at EOS | 32.41% | 29.24% | −3.17 | [−5.37, −0.94] |

The prespecified response analysis averages paired differences over the four slots of each original problem and resamples problem IDs within the seven quotas. It uses 10,000 paired resamples with seed 546203 and the 2.5th and 97.5th percentiles. These intervals describe sensitivity to panel composition with the realized draws held fixed. The separate interval for the pooled distance was added post hoc.

## Fresh inference

Keep the deposit read-only. In a separate working directory copy `frozen.sha256` and the files it lists, preserving their relative paths. Follow the [model and environment guide](../gpu/README.md) for revisions and dependencies. The public launcher expects a sibling `../rg_matched/` containing `.venv/bin/python`, `models/base/`, `models/prorl/` and `models/revisions.json`. On an allocated Linux host with four available GPUs and CUDA 12.8, run `bash launch.sh` from the working copy. The script checks the freeze and writes separate shards. New trajectories may differ. The offline commands above check the archived run and require an exact match.
