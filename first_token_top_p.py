"""Recompute the post hoc top-p check in Section 4.5 and Appendix C.6 on CPU.

Use the archived probability vectors for the first token only. The 22 prompts
remain fixed at the original sampling setting. Write CSV to stdout and compare
with the independently computed reference unless --no-check is supplied.
"""
import argparse
import base64
import csv
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ("base", "prorl")
CUTOFFS = (0.90, 0.925, 0.95, 0.96, 0.975, 0.98, 0.99, 0.995, 0.999, 1.0)
HEADER = ("top_p", "disjoint_fixed22", "disjoint_all100", "entries100",
          "exits100", "shared100", "D_shared100", "median_full_TV_fixed22",
          "median_full_TV_all100")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def load_panel():
    cfg = json.loads((DATA / "protocol.json").read_text(encoding="utf-8"))
    check((cfg["temperature"], cfg["top_p"], cfg["primary_threshold"]) ==
          (0.6, 0.95, 0.001), "Unexpected original configuration")
    panel = [r["id"] for r in json.loads((DATA / "panel.json").read_text(encoding="utf-8"))]
    check(len(set(panel)) == len(panel) == 100, "Invalid panel")
    draws = {(x, m): {} for x in panel for m in MODELS}
    for row in read_rows(DATA / "evaluation.csv"):
        group = draws[row["prompt"], row["model"]]
        key = row["phase"], int(row["draw"])
        check(key not in group and row["ok"] in {"0", "1"}, "Invalid draw")
        group[key] = int(row["ok"])
    expected = {(phase, i) for phase in ("A", "B") for i in range(16)}
    check(all(r.keys() == expected for r in draws.values()), "Incomplete draws")
    joint = {x for x in panel if all(any(draws[x, m].values()) for m in MODELS)}
    check(len(joint) == 22, "Joint coverage mismatch")
    known = {key: {} for key in draws}
    for row in read_rows(DATA / "edges.csv"):
        if row["key"] == "root" and float(row["P"]) > 0:
            known[row["prompt"], row["model"]][int(row["token"])] = float(row["P"])
    return cfg, panel, joint, known


def distribution(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        encoded = json.load(f)["root_pre"]
    probs = np.frombuffer(base64.b64decode(encoded, validate=True), "<f4").astype(np.float64)
    check(np.all(probs >= 0) and abs(probs.sum() - 1) < 1e-5, str(path))
    # Temperature is already included. Preserve token ID order for ties.
    probs /= probs.sum()
    order = np.argsort(-probs, kind="stable")
    return probs, order, np.cumsum(probs[order])


def decode(dist, p):
    probs, order, cdf = dist
    if p == 1:
        return probs
    k = np.searchsorted(cdf, p, side="left") + 1
    kept = order[:k]
    result = np.zeros_like(probs)
    result[kept] = probs[kept] / cdf[k-1]
    return result


def calculate(formal):
    cfg, panel, joint, known = load_panel()
    epsilon = cfg["primary_threshold"]
    tv = {p: {} for p in CUTOFFS}
    counts = {p: [0, 0] for p in CUTOFFS}
    shared = {p: [] for p in CUTOFFS}
    disjoint = {p: set() for p in CUTOFFS}
    for x in panel:
        pair = [distribution(formal / "raw" / x / f"{m}_replay.json.gz") for m in MODELS]
        for p in CUTOFFS:
            a, b = [decode(d, p) for d in pair]
            if p == cfg["top_p"]:
                for m, probs in zip(MODELS, (a, b)):
                    ref = known[x, m]
                    check(set(np.flatnonzero(probs)) == ref.keys() and
                          all(abs(probs[i] - v) < 1e-5 for i, v in ref.items()),
                          f"Original decoder mismatch for {x} {m}")
                    mode = 5338 if m == "base" else 71486
                    check(np.argmax(probs) == mode and np.count_nonzero(probs == probs[mode]) == 1,
                          f"Unexpected or tied first-token mode for {x} {m}")
            # TV is evaluated across the entire vocabulary, including nonshared actions.
            tv[p][x] = np.abs(a - b).sum() / 2
            old, new = a >= epsilon, b >= epsilon
            counts[p][0] += np.count_nonzero(new & ~old)
            counts[p][1] += np.count_nonzero(old & ~new)
            mask = old & new
            if mask.any():
                shared[p].extend(zip(a[mask], b[mask]))
            else:
                disjoint[p].add(x)
    for p in CUTOFFS:
        # Equal prompt weights cancel in each of the two pooled normalizers.
        check(shared[p], f"Undefined shared distance at {p}")
        mass = np.asarray(shared[p])
        shares = mass / mass.sum(axis=0)
        distance = np.abs(shares[:, 0] - shares[:, 1]).sum() / 2
        medians = [np.median([tv[p][x] for x in group]) for group in (joint, panel)]
        yield [p, len(disjoint[p] & joint), len(disjoint[p]), *counts[p], len(mass),
               *[f"{v:.7f}" for v in (distance, *medians)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT.parent / "rg-raw" / "formal",
                        help="Part 2 formal directory containing raw/LC*/... replay files")
    parser.add_argument("--no-check", action="store_true", help="Skip comparison to reference CSV")
    args = parser.parse_args()
    if not (args.raw / "raw").is_dir():
        parser.error("Unpack part 2 alongside part 1 or pass --raw PATH_TO_FORMAL")
    rows = list(calculate(args.raw))
    if not args.no_check:
        ref = list(read_rows(ROOT / "reference" / "first_token_top_p.csv"))
        check(len(rows) == len(ref) == len(CUTOFFS), "Missing cutoff")
        for row, expected in zip(rows, ref):
            for field, value in zip(HEADER, row):
                check(math.isclose(float(expected[field]), float(value), rel_tol=0, abs_tol=5e-8),
                      f"Mismatch at cutoff {row[0]} in {field}")
        print("PASS §4.5 first-token modes and Appendix C.6, 200 root distributions and 10 cutoffs",
              file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(rows)


if __name__ == "__main__":
    main()

