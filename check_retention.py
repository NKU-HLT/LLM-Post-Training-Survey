"""Arithmetic for Sections 3.4 and 7.2 and Table B1. No model files required.

Source: Wu et al., https://arxiv.org/pdf/2507.14843v5, Table 7, pass@2048.
Counts transcribed in column order P, E, S, O (both, new, lost, neither).
The script recomputes bounds and descriptive empirical retention. It does
not independently reconstruct the paper's original generations.
"""
from fractions import Fraction

COUNTS = {'LiveBench-L': (10, 2, 2, 36), 'LiveBench-C': (109, 1, 1, 17)}


def retention(n, a, b, shared):
    if not (0 < a <= n and 0 <= b <= n):
        raise ValueError('Invalid totals or undefined retention')
    lower = max(0, a + b - n)
    upper = min(a, b)
    if not lower <= shared <= upper:
        raise ValueError('Shared count inconsistent with the margins')
    return tuple(Fraction(k, a) for k in (lower, upper, shared))


def run():
    expected = {'LiveBench-L': (50, 12, 12, '0.0%', '100.0%', '83.3%'),
                'LiveBench-C': (128, 110, 110, '83.6%', '100.0%', '99.1%')}
    for name, row in COUNTS.items():
        shared, new, lost, neither = row
        n, a, b = sum(row), shared + lost, shared + new
        ratios = retention(n, a, b, shared)
        values = n, a, b, *(f'{float(x):.1%}' for x in ratios)
        if values != expected[name]:
            raise ValueError(f'{name}: {values}')
        print(f'{name}: N={n}, a={a}, b={b}, overlap >= {max(0, a+b-n)}, '
              f'allowed [{values[3]}, {values[4]}], paired {shared}/{a} = {values[5]}')
    print('PASS published-count arithmetic')


if __name__ == '__main__':
    run()
