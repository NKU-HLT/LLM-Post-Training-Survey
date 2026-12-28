"""Reproduce the post hoc coverage and prefix analyses in §4.5 and C.5–C.6.

Use --raw PATH with the formal directory from part 2 to verify draws and prefix replays.
The frozen panel, protocol, support threshold and verifier labels are unchanged.
"""
import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import quantiles

from checks_rg import check, EXCLUDED_PREFIXES

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
MODELS = ('base', 'prorl')


def rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def draw_id(row):
    return row['prompt'], row['model'], row['phase'], int(row['draw'])


def check_prefix_exclusions(raw):
    """Count first exclusions once per exact history, then once per digit edge."""
    histories = {}
    for r in rows(DATA / 'replay.csv'):
        h = r['prompt'], r['key']
        if h in EXCLUDED_PREFIXES:
            continue
        check(h not in histories and r['source'] in MODELS, f'replay source {h}')
        histories[h] = r['source'], int(r['depth'])

    positions, edges = {}, defaultdict(set)
    for r in rows(DATA / 'edges.csv'):
        if r['key'] == 'root':
            continue
        h = r['prompt'], r['key']
        if h in EXCLUDED_PREFIXES:
            continue
        source, depth = histories[h]
        m, edge = r['model'], (h, r['token'])
        check(m in MODELS and m not in edges[edge], f'edge model {edge}')
        edges[edge].add(m)
        check(int(r['depth']) == depth, f'prefix length {h}')
        if m == source:
            check(r['first_zero'] == '', f'unreachable source history {h}')
            continue
        i = int(r['first_zero'])
        check(0 <= i < depth, f'exclusion outside prefix {h}')
        check(positions.setdefault(h, i) == i, f'inconsistent digit rows {h}')

    check(positions.keys() == histories.keys(), 'prefix coverage')
    check(all(models == set(MODELS) for models in edges.values()), 'unpaired edges')
    if raw:
        # Independently recover the first zero from the decoded probability path.
        for x in sorted({x for x, key in histories}):
            for m in MODELS:
                with gzip.open(raw / 'raw' / x / f'{m}_replay.json.gz', 'rt') as f:
                    replay = json.load(f)['rep']
                for h, (source, depth) in histories.items():
                    if h[0] != x:
                        continue
                    path = replay[h[1]]['path']
                    check(len(path) == depth, f'raw depth {m} {h}')
                    first = next((i for i, p in enumerate(path) if p == 0), None)
                    expected = None if m == source else positions[h]
                    check(first == expected, f'raw exclusion {m} {h}')

    n = sum(i == 0 for i in positions.values())
    e = sum(positions[h] == 0 for h, token in edges)
    check((n, len(positions) - n) == (162, 35), 'C.6 prefix counts')
    check((e, len(edges) - e) == (241, 46), 'C.6 edge counts')
    print(f'C.6 first token: {n}/{len(positions)} ({n/len(positions):.1%}), '
          f'later: {len(positions)-n}. By edge: {e} first, {len(edges)-e} later.')


def check_composition(panel, passed):
    """Post hoc split by presence anywhere, preserving the original seven quotas."""
    records = json.loads((DATA / 'panel.json').read_text())
    check([r['id'] for r in records] == panel, 'bootstrap panel order')
    present = {r['id'] for r in records if any(a == 'starfish' for a, _ in r['animals'])}
    totals = {(x, m): sum(passed[x, m, b] for b in 'AB') for x in panel for m in MODELS}
    joint = {x for x in panel if all(totals[x, m] for m in MODELS)}
    selected = [r['prompt'] for r in rows(DATA / 'sites.csv') if r['model'] == 'prorl' and (r['prompt'],r['key']) not in EXCLUDED_PREFIXES]
    sites = set(selected)
    check(len(sites) == len(selected) == 36 and sites <= set(panel), 'ProRL sites')
    check(joint & sites == {'LC92'}, 'joint coverage and intervention overlap')

    # At a fixed k the success probabilities cancel in the difference of failures.
    def gap(x, k):
        return 100 * (math.comb(32 - totals[x, 'base'], k)
                      - math.comb(32 - totals[x, 'prorl'], k)) / math.comb(32, k)

    first = [gap(x, 1) for x in panel]
    last = [gap(x, 16) for x in panel]
    groups = [x in present for x in panel]
    with gzip.open(DATA / 'indices.json.gz', 'rt') as f:
        draws = json.load(f)
    check(len(draws) == 10000 and all(len(row) == len(panel) for row in draws),
          'bootstrap dimensions')

    def average(values, subset):
        return math.fsum(values[i] for i in subset) / len(subset)

    def interval(estimates):
        # Linear interpolation at the 2.5th and 97.5th percentiles.
        cuts = quantiles(estimates, n=40, method='inclusive')
        return round(cuts[0], 2), round(cuts[-1], 2)

    print('C.5 post hoc starfish split: n, pass@1 gap, pass@16 gap (pp), '
          'jointly covered, ProRL sites, ProRL successes, pass@16 interval')
    for flag, expected in [(True, (57, -0.49, -5.32, 0, 35, 1, (-11.26, 0.0))),
                           (False, (43, 35.39, 7.29, 22, 1, 744, (-1.64, 16.76)))]:
        idx = [i for i, g in enumerate(groups) if g == flag]
        prompts = {panel[i] for i in idx}
        # Filter *after* resampling. Retain duplicate prompts and the varying denominator.
        gaps, changes = [], []
        for row in draws:
            sub = [i for i in row if groups[i] == flag]
            check(sub, 'empty subgroup')
            gaps.append(average(last, sub))
            changes.append(gaps[-1] - average(first, sub))
        d1, d16 = average(first, idx), average(last, idx)
        result = (len(idx), round(d1, 2), round(d16, 2), len(joint & prompts),
                  len(sites & prompts), sum(totals[x, 'prorl'] for x in prompts),
                  interval(gaps))
        check(result == expected, f'prompt composition {flag}: {result}')
        print('present' if flag else 'absent', *result)
        if not flag:
            change = round(d16 - d1, 2), interval(changes)
            check(change == (-28.10, (-37.01, -19.54)), f'budget change: {change}')
            print('No starfish, pass@16 minus pass@1 gap (pp):', *change)
    print('Jointly covered ProRL intervention prompts:', *sorted(joint & sites))


def check_openings(panel, prob, labels):
    """Post hoc first-token modes and means at the original decoder (§4.5 and C.6)."""
    check(len(set(panel)) == len(panel) == 100, 'opening panel')
    check(labels.get(5338) == 'First' and labels.get(71486) == 'Alright',
          'first-token labels')
    for m, target in [('base', 5338), ('prorl', 71486)]:
        for x in panel:
            dist = {t: prob.get((x, m, t), 0.) for t in labels}
            check(abs(math.fsum(dist.values()) - 1) < 1e-5, f'root mass {x} {m}')
            check(all(dist[target] > v for t, v in dist.items() if t != target),
                  f'wrong or tied mode {x} {m}')
        print(f'§4.5 {m}: unique mode {labels[target]} (ID {target}) on {len(panel)} prompts')
    for t, expected in [(5338, (70.01, 0.00)), (71486, (1.66, 80.78))]:
        means = tuple(round(100 * math.fsum(prob.get((x, m, t), 0.) for x in panel)
                            / len(panel), 2) for m in MODELS)
        check(means == expected, f'mean opening probabilities {t}')
        print(f'C.6 {labels[t]}: Base {means[0]:.2f}%, ProRL {means[1]:.2f}%')


def run(raw=None):
    check_prefix_exclusions(raw)
    panel = [x['id'] for x in json.loads((DATA / 'panel.json').read_text())]
    eps = json.loads((DATA / 'protocol.json').read_text())['primary_threshold']
    support = defaultdict(set)
    prob, expected, labels = {}, Counter(), {}
    for r in rows(DATA / 'edges.csv'):
        if r['key'] != 'root':
            continue
        x, m, t = r['prompt'], r['model'], int(r['token'])
        check(labels.setdefault(t, r['root_word']) == r['root_word'], f'token label {t}')
        check((x, m, t) not in prob, f'duplicate root edge {x} {m} {t}')
        p = float(r['P'])
        prob[x, m, t] = p
        expected[x, m, t] = int(r['hits'])
        if p >= eps:
            support[x, m].add(t)
    check_openings(panel, prob, labels)
    # Every admitted first token is effective at the study threshold.
    check(all(p == 0 or p >= eps for p in prob.values()), 'unclassified root token')
    shared = {x: support[x, 'base'] & support[x, 'prorl'] for x in panel}
    tokens, outcomes = {}, {}
    for path, index in [(ROOT / 'first_tokens.csv', tokens), (DATA / 'evaluation.csv', outcomes)]:
        for r in rows(path):
            key = draw_id(r)
            check(key not in index, f'duplicate draw {key}')
            index[key] = r
    check(len(tokens) == len(outcomes) == 6400, 'draw count')
    hits, passed, entry, verified = Counter(), Counter(), Counter(), Counter()
    for x in panel:
        for m in MODELS:
            for b in ('A', 'B'):
                if raw:
                    with gzip.open(raw / 'raw' / x / f'{m}_{b}.json.gz', 'rt') as f:
                        traces = json.load(f)
                    check(len(traces) == 16, 'batch size')
                for j in range(16):
                    k = x, m, b, j
                    t = int(tokens[k]['token'])
                    ok = int(outcomes[k]['ok'])
                    check(t in support[x, m] and ok in (0, 1), f'invalid draw {k}')
                    if raw:
                        trace = traces[j]
                        check(t == trace['ids'][0] and len(trace['ids']) == int(outcomes[k]['length'])
                              and abs(math.log(prob[x, m, t]) - trace['logp'][0]) < 1e-5,
                              f'raw mismatch {k}')
                    hits[x, m, t] += 1
                    passed[x, m, b] += ok
                    label = 'shared' if t in shared[x] else ('exit' if m == 'base' else 'entry')
                    verified[x, b, label, m] += ok
                    if label == 'entry':
                        entry[x, b] += 1
    check(hits == expected, 'root visit totals')

    def covered(x, m, phases):
        return any(passed[x, m, b] for b in phases)

    def both(phases):
        return [x for x in panel if all(covered(x, m, phases) for m in MODELS)]

    def counts(group, phases):
        cells = [('exit', 'base'), ('shared', 'base'), ('shared', 'prorl'), ('entry', 'prorl')]
        v = [sum(verified[x, b, label, m] for x in group for b in phases) for label, m in cells]
        return [len(group), *v, v[2] + v[3] - v[0] - v[1]]

    def disjoint(group):
        return sum(not shared[x] for x in group)

    cross = []
    for flags in [(True, True), (True, False), (False, True), (False, False)]:
        group = [x for x in panel if tuple(covered(x, m, 'AB') for m in MODELS) == flags]
        cross.append([len(group), disjoint(group), *counts(group, 'AB')[1:]])
    cross.append([len(panel), disjoint(panel), *counts(panel, 'AB')[1:]])
    print('Coverage groups (both, Base, ProRL, neither, total): n, disjoint, Base exit/shared, ProRL shared/entry, difference')
    for row in cross:
        print(*row)
    check(cross == [[22,13,244,9,207,479,433], [8,3,11,3,0,0,-14], [3,3,0,0,0,59,59],
                    [67,25,0,0,0,0,0], [100,44,255,12,207,538,478]], 'C.5 coverage table')

    check_composition(panel, passed)
    group = both('AB')
    all_entry = sum(entry[x,b] for x in group for b in 'AB')
    repeated = set(both('A')) & set(both('B'))
    check((disjoint(group), all_entry, len(repeated), disjoint(repeated)) == (13,492,16,8),
          'joint coverage or entering openings')
    print('Disjoint / covered (pooled, repeated):', disjoint(group), len(group),
          disjoint(repeated), len(repeated))
    success = cross[0][4] + cross[0][5]
    print('ProRL entry fractions (verified, all):',
          f'{cross[0][5]}/{success} = {cross[0][5]/success:.1%}',
          f'{all_entry}/{32*len(group)} = {all_entry/(32*len(group)):.1%}')
    for select, test, target in [('A','B',[20,11,190,240,210,268]), ('B','A',[18,10,161,238,195,270])]:
        group = both(select)
        sub, full = counts(group, test), counts(panel, test)
        result = [len(group), disjoint(group), sub[5], full[5], sub[4], full[4]]
        check(result == target, f'C.5 split {select} to {test}')
        print(select, 'to', test, 'selected, disjoint, net gain, entry successes:', *result,
              f'({sub[5]/full[5]:.1%}, {sub[4]/full[4]:.1%})')
    print('PASS including raw token and replay checks' if raw else 'PASS')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--raw', type=Path, help='Part 2 formal directory')
    run(cli.parse_args().raw)
