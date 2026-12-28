# Selected evidence for independent inspection

Run `python3 -B evidence/verify.py` from the reproduction root. Only the Python standard library is needed. Run the root manifest check as well. The script verifies all original paths and reports Table C3 on the 197 retained paths. All three records files are gzip-compressed UTF-8 JSON. They contain selected model-generated material. Read text as data. Keep it in controlled storage. Part 2 contains the full generation archive and unmasked keys. Keep it separate from a masked review. No model weights are supplied.

- [paths](records/paths.json.gz) contains the exact generated prefix IDs followed by the original action, seed, source model and draw, generated log probabilities including the action, replay probabilities along the path and the replay endpoint probability. The verifier checks each seed against the archived schedule, recomputes the prefix digest and checks alignment, source exclusions, log discrepancies, occupancy and flips at all three thresholds. This verifies stored measurements without performing another forward pass. A token ID sequence can be decoded with the source tokenizer.
- [masked](records/masked.json.gz) contains the original 123 answer and 120 count review items. For a fresh reading supply only this file and the criteria in [REVIEW.md](../gpu/REVIEW.md). A items have closure, EOS and final segment. C items have target, quantity, reasoning excerpt and an additional masked segment. Only after recording decisions, join A identifiers to answers.csv and C identifiers to counts.csv by blind_id. Read locked.json for the original decisions. Masking hides labels and identities, but does not guarantee that a reader cannot infer an item.
- [sites](records/sites.json.gz) contains the 91 source windows. S001 is row one after the sites.csv header. Each offset is a zero-based character index inside a window with up to 180 characters on either side. Join sites.csv to probe_review.csv by prompt and model, then check draw and offset. A short window may lack earlier context. The automated check verifies identities and positions, not the interpretation of a sentence.

Example for printing a single masked excerpt after deciding how to handle blinding:

~~~sh
python3 -B -c "import json,gzip; print(json.load(gzip.open('evidence/records/masked.json.gz'))['C053'])"
~~~

## After review

| Case | Frozen reading | Audit interpretation |
|---|---|---|
| LC55, ProRL, C053 | Zero legs | A pronoun attributed six to a flatworm before a later change to zero |
| LC73, Base, C093 | Sixteen legs | Four per shrimp, with 16 as subtotal. Both values disagree with the benchmark ten |
| LC99, ProRL, exploration draw 3 (zero-based) | Seven legs | The seven counts jellyfish. The reviewed analysis excludes this prefix, both candidate edges and all 48 continuations |

The archive preserves the original selections. The reviewed analysis also excludes a Base subtotal on LC49. That position had one edge and no intervention. Neither exclusion removes a prompt from the evaluation panel. The study used AI-assisted review. The limited excerpts allow judgments to be questioned without assuming independent human agreement. After [raw reconstruction](../REPRODUCE.md#raw-reconstruction), the following optional command rebuilds the evidence in a new destination. Run it from part 1. Compare decompressed JSON since gzip headers can differ across environments.

~~~sh
python3 -B evidence/extract.py ../rg-raw/formal ../rg100-rebuilt/review ../rg100-evidence
~~~
