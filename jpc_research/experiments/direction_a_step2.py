"""Step 2: matched heat-level benchmarks for recorded BOF gas signals.

From the workspace root: python jpc_research/experiments/direction_a_step2.py
Dependencies: numpy, scipy, scikit-learn, numba, python-calamine.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / 'jpc_research' / 'manuscript_ist' / 'reproducibility_ist'
OUT = ROOT / 'jpc_research' / 'results' / 'direction_a_step2'
sys.path.insert(0, str(ROOT / '.stage03-deps-py314'))
sys.path.insert(0, str(REF / 'experiments'))
os.environ.setdefault('BOF_DATA_DIR', str(ROOT / 'data' / 'Data'))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '4')

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler
from ist_controls import (DT, SPECIES, HEATS, REG9, checked_leads, load_heats,
                          task1, task3, process_features, HistGradientBoostingRegressor)

HORIZON_S = 30.0
HISTORY_S = (0, 2, 5, 10, 20)
HISTORY_AGES = (0, 5)
RIDGE = (.1, 1., 10., 100., 1000., 10000.)
PAIRS = [('oxygen_spline_oes', 'oxygen_spline'), ('oxygen_hgb_oes', 'oxygen_hgb'),
         ('arx_oes', 'arx'), ('arx_5s_oes', 'arx_5s'),
         ('arx', 'oxygen_spline'), ('arx', 'persistence'), ('arx_5s', 'persistence_5s')]


@dataclass
class FoldRows:
    y: np.ndarray
    oxygen: np.ndarray
    rates: np.ndarray
    oes: np.ndarray
    history: dict


def history_matrix(gases, k, age):
    if np.min(k) < round((age + max(HISTORY_S)) / DT):
        raise ValueError('Unavailable history requested')
    return np.column_stack([gases[g][k - round((age + lag) / DT)]
                            for g in SPECIES for lag in HISTORY_S])


def matched_rows(heat, f, x, species, lead):
    k = np.flatnonzero(f['enh_ok'][:len(heat.o) - lead])
    k = k[k >= 59]
    if not len(k) or lead <= 0:
        raise ValueError('Empty common scoring support or invalid horizon')
    y = heat.gas[species][k + lead]
    return FoldRows(y, x[k, 1:2], x[k, 2:], f['enh'][k],
                    {age: history_matrix(heat.gas, k, age) for age in HISTORY_AGES})


def pool(rows, keys, field):
    return np.concatenate([getattr(rows[h], field) for h in keys])


def weight(rows, keys):
    n = [len(rows[h].y) for h in keys]
    return np.repeat([sum(n) / (len(n) * ni) for ni in n], n)


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def ridge_predictions(rows, train, val, age, with_oes, alphas):
    o = pool(rows, train, 'oxygen')
    tf = SplineTransformer(n_knots=8, degree=3, extrapolation='linear').fit(o)
    x, xv = [tf.transform(o)], [tf.transform(rows[val].oxygen)]
    extra, extra_v = [], []
    if age is not None:
        extra.extend([pool(rows, train, 'rates'), np.concatenate([rows[h].history[age] for h in train])])
        extra_v.extend([rows[val].rates, rows[val].history[age]])
    if with_oes:
        extra.append(pool(rows, train, 'oes'))
        extra_v.append(rows[val].oes)
    if extra:
        z, zv = np.column_stack(extra), np.column_stack(extra_v)
        sc = StandardScaler().fit(z)
        x.append(sc.transform(z))
        xv.append(sc.transform(zv))
    x, xv = np.column_stack(x), np.column_stack(xv)
    y, w = pool(rows, train, 'y'), weight(rows, train)
    return [np.maximum(0., Ridge(alpha=a).fit(x, y, sample_weight=w).predict(xv)) for a in alphas]


def ridge_tuned(rows, train, test, age, with_oes):
    scores = []
    for v in train:
        pp = ridge_predictions(rows, tuple(h for h in train if h != v), v, age, with_oes, RIDGE)
        scores.append([mae(rows[v].y, p) for p in pp])
    a = RIDGE[np.argmin(np.mean(scores, axis=0))]
    return ridge_predictions(rows, train, test, age, with_oes, [a])[0], a


def hgb_tuned(rows, train, test, with_oes):
    x = {h: np.c_[r.oxygen, r.oes] if with_oes else r.oxygen for h, r in rows.items()}

    def fit(tr, val, leaf):
        p = HistGradientBoostingRegressor(max_leaf_nodes=leaf, min_samples_leaf=40, max_iter=120,
                                          learning_rate=.06, l2_regularization=1,
                                          early_stopping=False, random_state=2026).fit(
            np.concatenate([x[h] for h in tr]), pool(rows, tr, 'y'), sample_weight=weight(rows, tr))
        return np.maximum(0., p.predict(x[val]))

    leaf = min((7, 15), key=lambda l: np.mean([
        mae(rows[v].y, fit(tuple(h for h in train if h != v), v, l)) for v in train]))
    return fit(train, test, leaf), leaf


def phase_template(rows, final, train, test):
    # Progress denominator uses training heats only. Ramp / plateau / decay at fixed 30/70%.
    med = np.median([final[h] for h in train])

    def proxy(a):
        p = a.oxygen[:, 0] / med
        envelope = np.clip(np.minimum(p / .30, (1 - p) / .30), 0, 1)
        return np.maximum(0., a.rates[:, 0]) * envelope

    x, y, w = np.concatenate([proxy(rows[h]) for h in train]), pool(rows, train, 'y'), weight(rows, train)
    amplitude = max(0., np.dot(w * x, y) / np.dot(w * x, x))
    return amplitude * proxy(rows[test]), float(amplitude)


def audit_history(heats, features):
    # Future analyzer observations and future spectral frames must not affect past features.
    h = heats['h05']
    for age in HISTORY_AGES:
        k = np.array([100, 300])
        for i in k:
            changed = {g: v.copy() for g, v in h.gas.items()}
            cut = i - round(age / DT) + 1
            for v in changed.values():
                v[cut:] += 1e4
            np.testing.assert_array_equal(history_matrix(h.gas, np.array([i]), age),
                                          history_matrix(changed, np.array([i]), age))
    prefix_n = 200
    prefix = task3.features(task1.make_stream(h, x=h.spectra[:prefix_n], clipping_policy='floor'))
    assert prefix['enh_ok'].any()
    np.testing.assert_array_equal(prefix['enh_ok'], features['h05']['enh_ok'][:prefix_n])
    np.testing.assert_allclose(prefix['enh'], features['h05']['enh'][:prefix_n], equal_nan=True)


def run(with_hgb=True):
    out_dir = OUT if with_hgb else OUT.with_name(OUT.name + '_linear')
    refs = checked_leads()  # Also verifies SHA-256 of all source workbooks.
    heats = load_heats()
    print('Workbook hashes and structure verified; generating OES inputs.', flush=True)
    f = task3.feature_set({h: task1.make_stream(a, clipping_policy='floor') for h, a in heats.items()})
    audit_history(heats, f)
    x = {h: process_features(a.t, a.o, False) for h, a in heats.items()}
    final = {h: a.o[-1] for h, a in heats.items()}
    results = []
    for protocol, cohort in [('fixed30_all10', HEATS), ('fixed30_reg9_refit', REG9), ('archive_leads_all10', HEATS)]:
        for species in SPECIES:
            for test in cohort:
                lead_s = (refs[species]['per_heat'][test]['lead_s']
                          if protocol == 'archive_leads_all10' else HORIZON_S)
                ld = round(lead_s / DT)
                rows = {h: matched_rows(heats[h], f[h], x[h], species, ld) for h in cohort}
                train = tuple(h for h in cohort if h != test)
                r = rows[test]
                j = SPECIES.index(species) * len(HISTORY_S)
                pp = {'persistence': r.history[0][:, j], 'persistence_5s': r.history[5][:, j]}
                pars = {}
                pp['phase_template'], pars['phase_amplitude'] = phase_template(rows, final, train, test)
                for label, age in [('oxygen_spline', None), ('arx', 0), ('arx_5s', 5)]:
                    for add in (False, True):
                        k = label + ('_oes' if add else '')
                        pp[k], pars[k + '_alpha'] = ridge_tuned(rows, train, test, age, add)
                if with_hgb:
                    for add in (False, True):
                        k = 'oxygen_hgb' + ('_oes' if add else '')
                        pp[k], pars[k + '_leaves'] = hgb_tuned(rows, train, test, add)
                if any(p.shape != r.y.shape or not np.isfinite(p).all() for p in pp.values()):
                    raise ValueError('Invalid predictions on common support')
                results.append(dict(protocol=protocol, species=species, heat=test, lead_s=lead_s,
                                    matched_n=len(r.y), training_heats=' '.join(train),
                                    **{k: mae(r.y, p) for k, p in pp.items()}, **pars))
                print(protocol, species, test, len(r.y), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'per_heat.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with (REF / 'results' / 'per_heat_unified_models.csv').open(encoding='utf-8') as file:
        ref = {(r['species'], r['heat']): r for r in csv.DictReader(file)}
    parity = {}
    for model, original in [('oxygen_spline', 'Spline_Ok'), ('oxygen_spline_oes', 'Spline_OkOES'),
                            ('oxygen_hgb', 'HGB_Ok'), ('oxygen_hgb_oes', 'HGB_OkOES')]:
        if model not in pp:
            continue
        parity[model] = max(abs(r[model] - float(ref[r['species'], r['heat']][original]))
                            for r in results if r['protocol'] == 'archive_leads_all10')
    groups = {}
    for test_config in dict.fromkeys(r['protocol'] for r in results):
        groups[test_config] = {}
        for sp in SPECIES:
            rs = [r for r in results if r['protocol'] == test_config and r['species'] == sp]
            contrasts = {}
            for a, b in PAIRS:
                if a not in pp or b not in pp:
                    continue
                d = np.array([r[a] - r[b] for r in rs])
                contrasts[a + '_minus_' + b] = dict(mean=float(d.mean()), median=float(np.median(d)),
                    min=float(d.min()), max=float(d.max()), wins=int(sum(d < -1e-12)), n=len(d))
            groups[test_config][sp] = dict(heats=len(rs), matched_rows=sum(r['matched_n'] for r in rs),
                mae={k: float(np.mean([r[k] for r in rs])) for k in pp}, contrasts=contrasts)
    obj = dict(sklearn=sklearn.__version__, numpy=np.__version__, fixed_horizon_s=HORIZON_S,
               history_lags_s=HISTORY_S, max_mae_difference_vs_archived_reference=parity, results=groups)
    (out_dir / 'summary.json').write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')
    print('Completed; reference MAE parity:', parity, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--without-hgb', action='store_true', help='Skip tree refits; write separate linear-model outputs.')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(with_hgb=not args.without_hgb)
