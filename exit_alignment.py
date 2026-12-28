"""Check unit counts on exiting edges in Section 4.5 and Appendix C.8.

Only the frozen exploratory draws are used. An alternative token included
for replay need not have been produced in the selected response.
"""
import argparse
import csv
import json
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import semantic_alignment as semantic
from checks_rg import EXCLUDED_PREFIXES

HERE = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def joined_inputs(raw):
    # Recompute readings from the locked review, including the link to raw spans.
    with tempfile.TemporaryDirectory() as d:
        semantic.analyze(semantic.gather(HERE, raw), Path(d))
        positions = rows(Path(d) / "semantic_positions.csv")
        prompts = rows(Path(d) / "semantic_prompts.csv")
    reference = {r["prompt"]: int(r["reference"]) for r in prompts}
    prorl = {r["prompt"]: {int(v) for v in r["prorl_values"].split("|") if v}
             for r in prompts}
    # The same token history can occur on different prompts.
    marked = {(r["prompt"], r["prefix_key"]): r for r in positions}
    paths = semantic.load(HERE / "evidence/records/paths.json.gz")
    original = {(p["prompt"], p["key"]): str(p["ids"][-1]) for p in paths}
    assert marked.keys() == original.keys() and len(marked) == 199
    assert {k for k,r in marked.items() if r['accepted']=='0'} == EXCLUDED_PREFIXES
    edges = defaultdict(dict)
    for r in rows(HERE / "data/edges.csv"):
        if r["key"] == "root" or (r["prompt"], r["key"]) in EXCLUDED_PREFIXES:
            continue
        pair = (r["prompt"], r["key"], r["token"])
        assert r["model"] not in edges[pair]
        edges[pair][r["model"]] = float(r["log_d"] or "-inf")
    assert len(edges) == 287
    assert all(set(v) == {"base", "prorl"} for v in edges.values())
    return edges, original, marked, reference, prorl


def check_table(name, table, out):
    with (HERE / "reference" / name).open(encoding="utf-8", newline="") as f:
        expected = list(csv.reader(f))
    if [[str(x) for x in row] for row in table] != expected:
        raise ValueError(f"Mismatch in {name}")
    if out:
        out.mkdir(parents=True, exist_ok=True)
        with (out / name).open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(table)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all checks execute.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=HERE.parent / "rg-raw")
    ap.add_argument("--out", type=Path, help="Optional directory for per-edge and summary CSVs")
    args = ap.parse_args()
    edges, original, marked, reference, prorl = joined_inputs(args.raw)
    cfg = json.loads((HERE / "data/protocol.json").read_text(encoding="utf-8"))
    items = [["threshold", "prompt", "prefix_key", "token", "base_observed_unit_value",
              "prorl_selected_values", "match"]]
    totals = [["threshold", "all_exits", "observed_exits", "candidate_only",
               "prompts_with_exits", "comparable_prompts", "shared_benchmark",
               "only_shared_nonbenchmark", "none_shared"]]
    for eps in cfg["thresholds"]:
        by_prompt = defaultdict(set)
        all_prompts = set()
        exits = observed = 0
        for (pid, key, token), log_d in sorted(edges.items()):
            if not log_d["prorl"] < math.log(eps) <= log_d["base"]:
                continue
            exits += 1
            all_prompts.add(pid)
            r = marked[pid, key]
            assert r["model"] == "base" and log_d["prorl"] == -math.inf
            value, match = "", "candidate_only"
            if token == original[pid, key]:
                assert r["accepted"] == "1"
                observed += 1
                value = int(r["marked_digit"])
                by_prompt[pid].add(value)
                match = "different"
                if value in prorl[pid]:
                    match = "benchmark" if value == reference[pid] else "nonbenchmark"
            items.append([eps, pid, key, token, value, "|".join(map(str, sorted(prorl[pid]))), match])
        skipped = all_prompts.difference(by_prompt)
        assert skipped == ({"LC66"} if eps == 0.01 else set())
        counts = Counter()
        for pid, values in by_prompt.items():
            assert prorl[pid]
            shared = values & prorl[pid]
            counts["benchmark" if reference[pid] in shared else
                   "incorrect" if shared else "none"] += 1
        totals.append([eps, exits, observed, exits-observed, len(all_prompts), len(by_prompt),
                       counts["benchmark"], counts["incorrect"], counts["none"]])
        label = "primary" if eps == cfg["primary_threshold"] else "sensitivity"
        overlap = counts["benchmark"] + counts["incorrect"]
        print(f"{label} {eps:g}: {observed}/{exits} observed exits, "
              f"{overlap}/{len(by_prompt)} prompts share a count "
              f"({counts['benchmark']} benchmark, {counts['incorrect']} incorrect only), "
              f"candidate-only prompts: {sorted(skipped)}")
    check_table("exit_items.csv", items, args.out)
    check_table("exit_totals.csv", totals, args.out)
    print("PASS: Section 4.5 and Appendix C.8, all exit records and prompt totals.")


if __name__ == "__main__":
    main()
