# Repeating the paired Reasoning Gym study

Use the [CPU instructions](../README.md) to verify the paper from the supplied observations. Use this guide to generate new observations. All commands below start at the **parent of this directory**, alongside `reproduce.py`. Use a Bash shell. Never point a new workspace at the research archive.

The companion raw directory provides an existing run for [CPU reconstruction](../REPRODUCE.md#raw-reconstruction). Use a separate workspace for new runs. Read the [upstream terms and attribution](../NOTICE) before obtaining either checkpoint. The NVIDIA checkpoint is marked CC BY-NC 4.0. Neither checkpoint is included.

## Reproduction boundary

The [CPU verification summary](../reference/verification.txt) reports agreement with the manuscript from archived observations. The [recorded environment](reference/environment.txt) describes the original experiment. The portable installation commands and launcher have not been independently validated in a fresh GPU environment. Offline checks verify code, design and archived evidence. They do not certify a new GPU installation.

An independent run can produce different trajectories, selected sites and estimates even with the same seeds and protocol. Use [comparison](#compare-a-completed-run) to check identity or [new-run analysis](#analyze-new-observations) to estimate results from different draws. Only an exact match of the required records allows the comparison tool to reuse locked judgments.

## What is frozen

The [English companion](../PROTOCOL_EN.md) explains quota ordering, seeds and analysis status. The [protocol](engine/design/PROTOCOL.md) is available in English, including the historical storage instructions. [protocol.json](engine/design/protocol.json) is the machine-readable specification. [panel.json](engine/design/panel.json) supplies the exact 100 prompts, quotas, generator seeds and indices of Appendix C.1. The public engine reads the original [draw seeds](engine/design/seeds.json) and uses neutral names for the model directory and attention backend. The remaining seven engine sources and long-sequence check match the collection copies. See [the collection and public checksums](../PROVENANCE.md#public-distribution-v100).

| Source | Responsibility |
|---|---|
| [study.py](engine/study.py) | Generator reconstruction, checksums, prompt, RNG streams, verification, recognition, selection |
| [backend.py](engine/backend.py) and [matched.py](engine/matched.py) | BF16 forward, FP32 stable nucleus sampling, fixed-width incremental replay and forced continuations |
| [acceptance.py](engine/acceptance.py) and [longbench.py](engine/checks/longbench.py) | Separate engineering prompts and streams, replay and restoration checks |
| [pipeline.py](engine/pipeline.py) | Stage order, per-prompt immutable files, candidate seal and replay checks |
| [report.py](engine/report.py) | Automated summaries, bootstrap indices, per-edge measurements and audit queue |
| [compare_run.py](compare_run.py), [mask_review.py](mask_review.py), [expanded.py](expanded.py) | Export, review alignment and post hoc recognition checks |

## Offline checks

These steps need Python and NumPy only. They neither inspect a live GPU nor certify a new installation.

~~~bash
python3 -B gpu/run.py audit
python3 -B evidence/verify.py
python3 -B gpu/test_offline.py
(cd gpu/engine && CUDA_VISIBLE_DEVICES="" python3 -B -m unittest test_cpu.Rules)
~~~

## Planning a run

- The original run used two 24 GB RTX 3090 cards concurrently. Recorded peak PyTorch reserved memory was 7,582 MiB per process in the long engineering tests. This is a stress-test observation, not a minimum VRAM requirement. Leave headroom for CUDA, other allocations and longer batches.
- Timestamps of the archived identity and summary place the formal pipeline at roughly six hours, excluding setup, engineering checks and review. Allow extra time for installation, downloads, validation and retries. The two original long checks took about 392 and 272 seconds respectively.
- The original raw shards used about 168 MiB. As a planning allowance, reserve at least 1 GiB per run plus additional space for models, caches and intermediate data. A separate 30 GiB or more for two model snapshots, the CUDA environment and build caches is a starting budget. Source builds may need more.
- For a close replication use the recorded versions below. A newer OS with the same supported CUDA stack is a portability experiment. Do not silently change packages, model revisions or kernels to force a match. A CPU-only paper check needs none of these resources.

## Prepare the GPU environment

The recorded host ran Ubuntu 18.04.6 x86-64, Python 3.10.19, NVIDIA driver 570.169 and CUDA 12.8. Base used GPU 0 and ProRL GPU 1, each a GeForce RTX 3090. Use an isolated host or allocation with both devices assigned to this job. The launcher sets one numeric device per process. Keep the mapping fixed. Use a filesystem that supports hard links, symbolic links and advisory locks.

[environment.txt](reference/environment.txt) records installed versions. The following recipe separates PyTorch and FlashAttention from the remaining [package pins](requirements-runtime.txt). Use compatible local wheels if needed. Building FlashAttention from source needs a CUDA toolkit and compatible compiler. The original environment is the reference for any installation differences. This is a reconstruction recipe, without cached wheels.

~~~bash
set -euo pipefail
export RG_HOME="$HOME/rg100-replication"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
mkdir -p "$RG_HOME"
python3.10 -m venv "$RG_HOME/venv"
source "$RG_HOME/venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r gpu/requirements-runtime.txt
MAX_JOBS=4 python -m pip install --no-build-isolation flash-attn==2.8.3
python -m pip check
export MODELS="$RG_HOME/models"
export WORK="$RG_HOME/paired-run"
~~~

Use existing files when available. Each of `$MODELS/base/` and `$MODELS/prorl/` must contain `config.json`, `tokenizer.json` and `model.safetensors`. The full repository revisions and six SHA-256 digests are in the frozen settings. Base is `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` at `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`. ProRL v1 is `nvidia/Nemotron-Research-Reasoning-Qwen-1.5B` at `b89048893f95246c6b5749b287f0049e6df42ee9`.

~~~text
$RG_HOME/
  venv/
  models/
    base/    config.json  tokenizer.json  model.safetensors
    prorl/   config.json  tokenizer.json  model.safetensors
  paired-run/  created by init, must initially be absent
~~~

If you need those files and have access under the respective model terms, this optional command downloads only missing artifacts from the pinned revisions. Existing mismatches stop the check.

~~~bash
python -B gpu/run.py fetch --models "$MODELS" --download
~~~

Initialize once in a **new** directory. Initialization checks hashes before creating the workspace, copies the public engine, links only the six verified files and derives the revision record from the specification. Keep the model files in place. The second command disables CUDA, reconstructs all questions with Reasoning Gym 0.1.25, checks tokenizers, input IDs, versions and seeds, and runs the original CPU tests and synthetic integration check. It requires the GPU software environment and local files, including the tokenizer. Use normal Python assertion settings.

~~~bash
python -B gpu/run.py init --models "$MODELS" --work "$WORK"
python -B gpu/run.py check --work "$WORK"
~~~

For another numeric assignment, use `python -B gpu/run.py init --models "$MODELS" --work "$WORK" --devices 2,5` **in place of** the default init. Supply Base then ProRL indices. Both must belong to any existing CUDA_VISIBLE_DEVICES allocation. Empty visibility disables initialization and GPU stages. UUID-only allocations are unsupported. Never override scheduler isolation. The assignment is recorded once and passed to each worker. Use a new workspace and acceptance for any change. The original long test accepts only indices 0 and 1. For other numeric allocations the launcher creates a separate workspace-only stress script that changes just its allow-list. The original harness and nine inference and analysis sources remain byte-identical.

## Run the stages

The following block **uses both GPUs**. Run one command at a time in order, stopping on errors. Each GPU command launches the two checkpoints concurrently and waits for both. Selection and analysis run on CPU. Model loading stays offline.

~~~bash
python -B gpu/run.py accept   --work "$WORK" --execute-gpu
python -B gpu/run.py explore  --work "$WORK" --execute-gpu
python -B gpu/run.py select   --work "$WORK"
python -B gpu/run.py replay   --work "$WORK" --execute-gpu
python -B gpu/run.py evaluate --work "$WORK" --execute-gpu
python -B gpu/run.py probe    --work "$WORK" --execute-gpu
python -B gpu/run.py analyze  --work "$WORK"
~~~

- **Acceptance.** The short test covers EOS, the final admissible position, mixed lengths, the nucleus boundary, reversed replay order and supplied histories. A separate 16-lane stress test checks long paths, prefix and action restarts, and all three suffixes. Both models must pass before sealing. Files in [reference/](reference/) describe the original host and are never installed as fresh clearance.
- **Decoding.** Use batch 16, cache 8,448, temperature 0.6 and top-p 0.95, including the first token reaching the cutoff. The fixed assistant prefill belongs to the input. Supplied prefixes and digits consume response budget. Stop at generated EOS, counted in length, or 8,192 response tokens. Replay consumes the same token history one step at a time. A source exclusion, per-step absolute log discrepancy above 1e-5 or threshold flip stops the run.
- **Selection.** Each checkpoint supplies eight exploratory draws per prompt. Select the first eligible consistent and inconsistent match separately. Require aligned single digits and remaining budget. Merge by prompt and exact prefix IDs. Seal the union before scoring either checkpoint. Do not replace missing sites.
- **Evaluation.** A and B contribute 16 fresh draws each per prompt and model. Only the source checkpoint receives 16 draws in each of free, observed-digit and benchmark-digit conditions at each inconsistent site. The benchmark condition can supply an excluded digit. The resulting score is assisted. Replay adds no draws.
- **Analysis.** The frozen engine checks all stage manifests, revalidates response IDs and selection, then writes `details/` and `export/` in `$WORK/engine/runs/formal`. Its summary is automated and predates semantic review. Use the [CPU methods](../METHODS.md) for the manuscript's final units, intervals and sensitivity analyses.

### Interruption and recovery

Read `$WORK/<stage>-<model>.log` (engineering logs use `smoke` and `long`). In a second shell with the same environment, run `python -B gpu/run.py status --work "$WORK"`. Counts track files only. Each of explore, replay, A, B and probe ends with 200 files across checkpoints, including empty probe records. Completion requires successful commands and valid manifests.

After engineering acceptance and while workers are stopped, use `python -B gpu/run.py recover --work "$WORK"` in the GPU environment for a CPU-only check. The launcher also runs the check automatically before reusing formal outputs. It compares run identity and acceptance, validates completed stage hashes, reconstructs sealed selection and checks incomplete groups by prompt. Checks include seeds, lengths, decoded text, forced prefixes, arm membership, replay endpoints and source alignment as applicable. Before a stage manifest exists, structural validation cannot prove byte identity to a lost copy. An acceptance interruption is resumed with the accept command itself.

After a clean interruption, repeat the interrupted command with the same workspace. The engine uses atomic per-prompt writes and skips existing shards. The launcher reuses completed engineering reports in that workspace. Wait for prior workers to exit before restarting. For changed hardware, software, weights, failed consistency checks or conflicting files, preserve the failed run for inspection and start with a new workspace after diagnosis. Do not delete the candidate seal or mix shards between runs.

## Compare a completed run

This step uses only CPU and NumPy. The first argument is the completed run containing `identity.json`, stage manifests, `raw/`, `details/`, candidates and seal. The second must be a new directory outside the package and the run.

~~~bash
python -B gpu/compare_run.py "$WORK/engine/runs/formal" "$RG_HOME/comparison"
~~~

Use Linux or macOS for the comparison and new-run utilities. They use the POSIX launcher module. Under Bash with `set -e`, exit 2 stops the command sequence. Inspect comparison.json before treating this as a changed run. The bridge verifies the run identity, ten stage manifests, draw seeds, bootstrap indices and selection seal. It regenerates six observation tables, applies the alternate recognition rules, and reconstructs the masked queue and mapping. It compares decompressed JSON fingerprints, so gzip metadata has no effect. A 1e-12 absolute tolerance applies only to derived log quantities in the CSV comparison across math libraries. The frozen replay test remains unchanged. The root word display uses the archived token lookup. A new root ID without a label retains its numeric ID.

| Outcome | Interpretation |
|---|---|
| Exit 0 | Payloads, masked review, mapping and observations match. Only then are locked judgments attached and the paper checks applied to regenerated observations. Read `comparison.json`, `results.json` and the table CSVs. |
| Exit 2 with `comparison.json` reporting changes | The new run differs. Keep the new observation tables, inspect the first difference per table and use the run's automated summary. No archived labels or paper-specific site exclusions are applied. |
| Other error | Inspect the failing check and logs. A partial directory is not a verified export. |

For a different run, keep `review/mapping.json.gz` private. Review `review/masked.json.gz` using the criteria in [the audit guidance](REVIEW.md) before revealing the mapping. Lock fresh judgments and reassess intervention sites before interpreting semantic sensitivity. Do not copy labels based on prompt ID or sample index alone. Keep response text, review files and detailed traces in controlled storage.

## Analyze new observations

Use a dedicated output directory. Choose **one** of the two input routes below. There is no requirement that observations match the archived run.

~~~bash
python -B gpu/analyze_new.py "$WORK/engine/runs/formal" "$RG_HOME/fresh"
# Alternatively, reuse observations already exported by compare_run.py
python -B gpu/analyze_new.py "$RG_HOME/comparison/data" "$RG_HOME/fresh-from-tables"
~~~

The raw route checks a completed run and prepares masked review files. The table route expects the six exported CSVs, the two design JSON files and indices.json.gz. It validates structure, design and resampling indices, without access to the original shards. Both routes record hashes and validation scope in provenance.json. The results include fresh estimates, fixed and composition intervals, classifications, table CSVs, figure inputs and screen_before_review.csv. These programs do not import archived semantic labels into new estimates. The two sources may select the same exact history. Counts and eligibility can vary. Empty estimates are null in JSON and blank in CSV. Numeric token IDs remain available for novel root words.

Use results.json and the [analysis map](../RESULTS_MAP.md) for interpretation. Paper-specific LC31 checks and LC49/LC99 exclusions, the original worked example and semantic agreement rates are intentionally absent. The preliminary funnel ends before semantic screening. Treat alternative recognition rules as post hoc even in a new run. A fresh review is needed before drawing conclusions from a case-specific error analysis.

## Troubleshooting

| Symptom | Action |
|---|---|
| Package resolution, CUDA or FlashAttention failure | Use an isolated Python 3.10 environment. Check the recorded pip version, CUDA 12.8 toolkit, compiler and PyTorch cu128 build. Install PyTorch before FlashAttention. For a compatible prebuilt wheel, check Python, PyTorch, CUDA and C++ ABI compatibility. Lower MAX_JOBS if the build runs out of RAM. |
| Model digest, vocabulary or input mismatch | Check the exact six files, revision and directory layout. Replace invalid files in a new model location. Do not bypass preflight. |
| Unexpected card, permission error or missing CUDA | Check the granted allocation, numeric device visibility and workspace permissions. Do not redirect jobs outside the allocation. |
| Incomplete stage or invalid shard | Stop workers, preserve the workspace and inspect the named file and log. Recheck with recover. Resume only if the existing files pass. |
| Replay drift, exclusion, threshold flip or memory failure | Save the failed logs and environment. Investigate the runtime, then repeat acceptance in a fresh directory. Do not relax the tolerance or mix runs. |
| Exit 1 | A check or process failed. Read the error and any stage log. A partial output directory does not establish completion. |
| Exit 2 | CLI usage error, or a comparison with detected changes when comparison.json was written by this attempt. Use analyze_new.py for the latter. |
| Exit 0 | The requested operation succeeded. A status count alone does not certify a complete run. |

The original run produced 8,000 autonomous draws, 54 Base and 37 ProRL intervention sites, and 4,368 continuations. The 199 exact prefixes contributed 290 task edges alongside 509 root edges. These are the original counts before review. The two position exclusions leave 197 prefixes, 287 counting edges and 54 Base and 36 ProRL sites with 4,320 continuations in the paper. New numerical environments can change decoding near a cutoff and all subsequent draws. Record any differences. Do not alter thresholds or add draws to match the published counts.
