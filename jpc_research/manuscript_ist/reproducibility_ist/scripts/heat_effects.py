"""Exact heat-level signed-rank intervals and illustrative paired-t design calculations."""
import csv
import itertools
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import chi2, norm, t

ROOT = Path(__file__).resolve().parents[1]
GASES = ('CO', 'CO2')
REG9 = tuple(f'h{i:02}' for i in range(1, 11) if i != 5)
MARGIN = 0.2


def walsh_interval(d, alpha):
    """Invert the exact signed-rank sign-permutation distribution.

    Central nonrandomized interval under independent symmetric differences;
    using closed order-statistic endpoints gives at least nominal coverage.
    None endpoints represent an unbounded interval when no rejection is possible.
    """
    n = len(d)
    walsh = sorted((a+b)/2 for a,b in itertools.combinations_with_replacement(sorted(d), 2))
    ranks = range(1, n+1)
    null = np.bincount([sum(r*s for r,s in zip(ranks, signs)) for signs in itertools.product((0,1), repeat=n)])
    tail = np.cumsum(null)/(2**n)
    valid = np.flatnonzero(tail <= alpha/2)
    if not len(valid):
        return [None, None], 1.0
    k = int(valid[-1])
    return [float(walsh[k]), float(walsh[-1-k])], float(1-2*tail[k])


def power(n, delta, sd):
    if sd == 0:
        return 1.0
    cutoff = t.ppf(.975, n-1)
    nc = delta * sqrt(n) / sd
    def conditional(u):
        threshold = cutoff * sqrt(chi2.ppf(u, n-1)/(n-1))
        return norm.sf(threshold-nc) + norm.cdf(-threshold-nc)
    return quad(conditional, 0, 1, epsabs=1e-9)[0]


def design(d):
    sd = float(np.std(d, ddof=1)); n = len(d)
    # Solve on the standardized scale (noncentrality at these n is modest).
    mde = sd * brentq(lambda x: power(n, x, 1)-.8, 0, 10)
    lo, hi = 1, 2
    while power(hi, MARGIN, sd) < .8:
        lo, hi = hi, hi * 2
    while hi-lo > 1:
        mid = (lo+hi)//2
        if power(mid, MARGIN, sd) < .8:
            lo = mid
        else:
            hi = mid
    n_needed = hi
    return dict(sd=sd, mde80=mde, heats80_for_margin=n_needed)


def stats(d, plan=False):
    ci, level = walsh_interval(d, .05)
    ci90, _ = walsh_interval(d, .10)
    a, b = ci90
    return dict(n=len(d), mean=float(np.mean(d)),
                hl=float(np.median([(a+b)/2 for a,b in itertools.combinations_with_replacement(d, 2)])),
                ci95=ci, coverage95=level, ci90=ci90,
                rules_out_gain_02=(a is not None and a > -MARGIN),
                rules_out_harm_02=(b is not None and b < MARGIN),
                equivalence_02=(a is not None and b is not None and a > -MARGIN and b < MARGIN),
                **(design(d) if plan else {}))


def load_results(root=ROOT):
    r = root/'results'
    audit = json.loads((r/'confounder_and_perturbation_audit.json').read_text(encoding='utf8'))['species']
    sweep = json.loads((r/'oxygen_scale_sweep.json').read_text(encoding='utf8'))['species']
    leads = json.loads((r/'reference_inputs.json').read_text(encoding='utf8'))['leads']
    with (r/'per_heat_matched_optical_ridge.csv').open(newline='', encoding='utf8') as f:
        optical = list(csv.DictReader(f))
    with (r/'per_heat_unified_hgb.csv').open(newline='', encoding='utf8') as f:
        unified = {(q['species'],q['heat']):q for q in csv.DictReader(f) if q['case']=='clean'}
    out = {}
    for gas in GASES:
        g = audit[gas]; u = g['primary_and_unified_models']['per_heat']
        cf = {'Reg-9': stats([u[h]['HGB_OkOES']-u[h]['HGB_Ok'] for h in REG9], True),
              'All-10': stats([v['HGB_OkOES']-v['HGB_Ok'] for v in u.values()])}
        for k, v in g['within_grid'].items():
            cf[k] = stats([p['O_k+OES']-p['O_k'] for p in v['per_heat'].values()])
        gas_rows = [row for row in optical if row['species'] == gas]
        assert len(gas_rows) == len({row['heat'] for row in gas_rows}) == 10
        assert sum(int(row['matched_rows']) for row in gas_rows) == {'CO':12297, 'CO2':12377}[gas]
        assert sum(int(row['matched_rows']) for row in gas_rows if row['reg9']=='1') == {'CO':11652, 'CO2':11725}[gas]
        for row in gas_rows:
            heat = row['heat']
            assert row['reg9'] == unified[gas,heat]['reg9']
            assert float(row['lead_s']) == leads[gas]['per_heat'][heat]['lead_s']
            assert np.isfinite(float(row['mae'])) and float(row['mae']) >= 0
        oes = {row['heat']:float(row['mae']) for row in optical if row['species']==gas and row['reg9']=='1'}
        assert set(oes) == set(REG9)
        b = float(np.mean(list(oes.values())))
        real = {k:v for k,v in g['realistic_perturbations'].items() if k not in ('gain_+30%', 'gain_-30%', 'opt_sat_100')}
        out[gas] = dict(effects=cf, optical_mae=b,
                        max_real_spline=max(v['mae']['Spline_Ok'] for v in real.values()),
                        max_real_hgb=max(v['mae']['HGB_Ok'] for v in real.values()),
                        sweep_hgb={k:v['mae']['hgb_o_only'] for k,v in sweep[gas].items()},
                        boundary_spline=g['realistic_perturbations']['gain_+30%']['mae']['Spline_Ok'])
    return out


if __name__ == '__main__':
    print(json.dumps(load_results(), indent=2, allow_nan=False))
