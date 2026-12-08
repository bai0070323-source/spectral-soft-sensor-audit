"""Controlled frame-random vs leave-one-heat-out audit for incremental OES value.

Run at the workspace root:
    python -u jpc_research/experiments/direction_a_step3_split_audit.py

All models are fixed in advance; no model is selected on the audit splits.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / 'jpc_research' / 'manuscript_ist' / 'reproducibility_ist'
EXPERIMENTS = REF / 'experiments'
STEP2_EXPERIMENTS = ROOT / 'jpc_research' / 'experiments'
OUT = ROOT / 'jpc_research' / 'results' / 'direction_a_step3'
sys.path.insert(0, str(ROOT / '.stage03-deps-py314'))
sys.path.insert(0, str(EXPERIMENTS))
sys.path.insert(0, str(STEP2_EXPERIMENTS))
os.environ.setdefault('BOF_DATA_DIR', str(ROOT / 'data' / 'Data'))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '4')

import numpy as np
from threadpoolctl import threadpool_limits
import direction_a_step2 as step2

HEATS = tuple(step2.HEATS)
REG9 = tuple(step2.REG9)
SPECIES = tuple(step2.SPECIES)
DT = step2.DT
LEAD = round(30.0 / DT)
SEEDS = (2026, 2027, 2028)
N_FOLDS = 10
ALPHAS = (0.1, 10.0, 100.0)
PRIMARY_ALPHA = 10.0
MODELS = (
    'hgb_o2', 'hgb_o2_oes',
    'arx_a0p1', 'arx_oes_a0p1', 'arx_a10', 'arx_oes_a10', 'arx_a100', 'arx_oes_a100',
    'ridge4d_a10', 'ridge4d_oes_a10',
)
COMPARISONS = (
    ('hgb_o2_oes', 'hgb_o2'),
    ('arx_oes_a0p1', 'arx_a0p1'),
    ('arx_oes_a10', 'arx_a10'),
    ('arx_oes_a100', 'arx_a100'),
    ('ridge4d_oes_a10', 'ridge4d_a10'),
)


@dataclass
class HeatRows:
    issue: np.ndarray
    y: np.ndarray
    oxygen: np.ndarray
    rates: np.ndarray
    history: np.ndarray
    process4: np.ndarray
    oes: np.ndarray


def random_fold_plan(sizes: dict[str, int], seed: int, n_folds: int = N_FOLDS):
    """Balanced random test indices, independently permuted within each heat."""
    rng = np.random.default_rng(seed)
    plan = [{h: np.empty(0, dtype=int) for h in sizes} for _ in range(n_folds)]
    for heat, n in sizes.items():
        perm = rng.permutation(n)
        for fold in range(n_folds):
            plan[fold][heat] = perm[fold::n_folds]
        joined = np.concatenate([fold[heat] for fold in plan])
        if len(joined) != n or not np.array_equal(np.sort(joined), np.arange(n)):
            raise AssertionError(f'Random folds do not cover {heat} exactly once')
    return plan


def train_weights(train_indices: dict[str, np.ndarray], heats: tuple[str, ...]) -> np.ndarray:
    counts = [len(train_indices[h]) for h in heats]
    if any(n == 0 for n in counts):
        raise ValueError('Empty training heat')
    total = sum(counts)
    return np.concatenate([np.full(n, total / (len(counts) * n)) for n in counts])


def pack(rows: dict[str, HeatRows], indices: dict[str, np.ndarray], heats: tuple[str, ...], field: str):
    return np.concatenate([getattr(rows[h], field)[indices[h]] for h in heats], axis=0)


def unpack_predictions(model, x_test, y_test, weights, test_indices, test_heats):
    model.fit(x_test, y_test, sample_weight=weights)
    pred = {}
    for h in test_heats:
        pred[h] = np.maximum(0.0, model.predict(x_test[h]))
        if len(pred[h]) != len(test_indices[h]) or not np.isfinite(pred[h]).all():
            raise AssertionError('Bad or missing prediction on test rows')
    return pred


def fit_predict(rows: dict[str, HeatRows], train_idx: dict[str, np.ndarray],
                test_idx: dict[str, np.ndarray], train_heats: tuple[str, ...],
                test_heats: tuple[str, ...], model_name: str):
    y_train = pack(rows, train_idx, train_heats, 'y')
    w_train = train_weights(train_idx, train_heats)
    if not np.isfinite(y_train).all() or len(y_train) != len(w_train):
        raise AssertionError('Invalid training data')

    if model_name.startswith('hgb_'):
        x_kind = 'oxygen' if model_name == 'hgb_o2' else 'oxygen_oes'
        x_train = []
        for h in train_heats:
            r = rows[h]
            x_train.append(r.oxygen[train_idx[h]] if x_kind == 'oxygen' else
                           np.column_stack([r.oxygen[train_idx[h]], r.oes[train_idx[h]]]))
        x = np.concatenate(x_train)
        x_test = {h: (rows[h].oxygen[test_idx[h]] if x_kind == 'oxygen' else
                      np.column_stack([rows[h].oxygen[test_idx[h]], rows[h].oes[test_idx[h]]]))
                  for h in test_heats}
        est = step2.HistGradientBoostingRegressor(
            max_leaf_nodes=7, min_samples_leaf=40, max_iter=120, learning_rate=0.06,
            l2_regularization=1.0, early_stopping=False, random_state=2026)
        est.fit(x, y_train, sample_weight=w_train)
        out = {h: np.maximum(0.0, est.predict(x_test[h])) for h in test_heats}
        if any(not np.isfinite(p).all() for p in out.values()):
            raise AssertionError('HGB produced non-finite test predictions')
        return out

    # All Ridge variants use preprocessing fitted only on the current training split.
    if model_name.startswith('arx_'):
        with_oes = '_oes_' in model_name
        alpha_key = model_name.rsplit('_a', 1)[1]
        alpha = {'0p1': 0.1, '10': 10.0, '100': 100.0}[alpha_key]
        o_train = pack(rows, train_idx, train_heats, 'oxygen')
        spline = step2.SplineTransformer(n_knots=8, degree=3, extrapolation='linear').fit(o_train)
        s_train = spline.transform(o_train)
        s_test = {h: spline.transform(rows[h].oxygen[test_idx[h]]) for h in test_heats}
        extras = []
        extras_test = {h: [] for h in test_heats}
        for field in ('rates', 'history'):
            extras.append(pack(rows, train_idx, train_heats, field))
            for h in test_heats:
                extras_test[h].append(getattr(rows[h], field)[test_idx[h]])
        if with_oes:
            extras.append(pack(rows, train_idx, train_heats, 'oes'))
            for h in test_heats:
                extras_test[h].append(rows[h].oes[test_idx[h]])
        raw = np.column_stack(extras)
        scaler = step2.StandardScaler().fit(raw)
        x_train = np.column_stack([s_train, scaler.transform(raw)])
        x_test = {h: np.column_stack([s_test[h], scaler.transform(np.column_stack(extras_test[h]))])
                  for h in test_heats}
    elif model_name.startswith('ridge4d_'):
        with_oes = model_name == 'ridge4d_oes_a10'
        alpha = PRIMARY_ALPHA
        raw = pack(rows, train_idx, train_heats, 'process4')
        extras_test = {h: rows[h].process4[test_idx[h]] for h in test_heats}
        if with_oes:
            raw = np.column_stack([raw, pack(rows, train_idx, train_heats, 'oes')])
            extras_test = {h: np.column_stack([extras_test[h], rows[h].oes[test_idx[h]]])
                           for h in test_heats}
        scaler = step2.StandardScaler().fit(raw)
        x_train = scaler.transform(raw)
        x_test = {h: scaler.transform(extras_test[h]) for h in test_heats}
    else:
        raise ValueError(f'Unknown model: {model_name}')

    if not np.isfinite(x_train).all() or any(not np.isfinite(v).all() for v in x_test.values()):
        raise AssertionError('Preprocessing generated non-finite values')
    est = step2.Ridge(alpha=alpha).fit(x_train, y_train, sample_weight=w_train)
    out = {h: np.maximum(0.0, est.predict(x_test[h])) for h in test_heats}
    if any(not np.isfinite(p).all() for p in out.values()):
        raise AssertionError('Ridge produced non-finite test predictions')
    return out


def mean_mae(y: np.ndarray, p: np.ndarray) -> float:
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise AssertionError('Target/prediction row identity or finiteness failed')
    return float(np.mean(np.abs(y - p)))


def heat_rows(heats, features, proc, species):
    out = {}
    for h in HEATS:
        heat = heats[h]
        base = step2.matched_rows(heat, features[h], proc[h], species, LEAD)
        issue = np.flatnonzero(features[h]['enh_ok'][:len(heat.o) - LEAD] &
                                (np.arange(len(heat.o) - LEAD) >= 59))
        if len(issue) != len(base.y):
            raise AssertionError('Mismatch with Step 2 matched scoring rows')
        latest = step2.history_matrix(heat.gas, issue, age=0)
        process4 = proc[h][issue, :4]
        item = HeatRows(issue=issue, y=base.y, oxygen=base.oxygen, rates=base.rates,
                        history=latest, process4=process4, oes=features[h]['enh'][issue])
        if any(len(getattr(item, field)) != len(issue)
               for field in ('y', 'oxygen', 'rates', 'history', 'process4', 'oes')):
            raise AssertionError('Feature rows are not aligned')
        out[h] = item
    return out


def adjacent_fraction(rows: dict[str, HeatRows], train_idx, test_idx, test_heats):
    num = den = 0
    for h in test_heats:
        issues = rows[h].issue
        train_issue = set(issues[train_idx[h]].tolist())
        for p in issues[test_idx[h]]:
            den += 1
            if (int(p) - 1 in train_issue) or (int(p) + 1 in train_issue):
                num += 1
    return num / den if den else float('nan')


def summarize_delta(ds):
    a = np.asarray(ds, dtype=float)
    return dict(mean=float(a.mean()), median=float(np.median(a)), min=float(a.min()),
                max=float(a.max()), wins=int(np.sum(a < -1e-12)), heats=int(a.size))


def check_split_helpers():
    sizes = {'a': 23, 'b': 37, 'c': 41}
    a = random_fold_plan(sizes, 2026)
    b = random_fold_plan(sizes, 2026)
    if any(not np.array_equal(x[h], y[h]) for x, y in zip(a, b) for h in sizes):
        raise AssertionError('Random split is not seed-reproducible')
    if any(len(f[h]) < 1 for f in a for h in sizes):
        raise AssertionError('Empty random holdout partition')


def main():
    check_split_helpers()
    # Verifies all 10 workbook hashes against the frozen reference before fitting.
    step2.checked_leads()
    heats = step2.load_heats()
    features = step2.task3.feature_set({h: step2.task1.make_stream(a, clipping_policy='floor')
                                        for h, a in heats.items()})
    step2.audit_history(heats, features)
    proc = {h: step2.process_features(a.t, a.o, False) for h, a in heats.items()}
    rows_by_species = {s: heat_rows(heats, features, proc, s) for s in SPECIES}
    counts = {s: sum(len(rows_by_species[s][h].y) for h in HEATS) for s in SPECIES}
    if counts != {'CO': 12399, 'CO2': 12399}:
        raise AssertionError(f'Unexpected 30-s matched support: {counts}')
    for h in HEATS:
        if not np.array_equal(rows_by_species['CO'][h].issue, rows_by_species['CO2'][h].issue):
            raise AssertionError(f'CO/CO2 issue masks differ for {h}')
    print('Verified workbook hashes, causal feature audit, and 12,399 matched rows per gas.', flush=True)

    per_heat_rows = []
    leakage = {}
    splits = [('loho', None)] + [(f'random_{seed}', seed) for seed in SEEDS]
    for species in SPECIES:
        rows = rows_by_species[species]
        sizes = {h: len(rows[h].y) for h in HEATS}
        # LOHO predictions: each test heat is wholly absent from training.
        loho_pred = {h: {} for h in HEATS}
        loho_train_n, loho_adj = {}, {}
        for test in HEATS:
            train_heats = tuple(h for h in HEATS if h != test)
            train_idx = {h: np.arange(sizes[h]) for h in train_heats}
            test_idx = {test: np.arange(sizes[test])}
            if test in train_heats:
                raise AssertionError('LOHO test heat leaked into training')
            loho_train_n[test] = sum(len(v) for v in train_idx.values())
            loho_adj[test] = adjacent_fraction(rows, {**train_idx, test: np.empty(0, int)},
                                                 test_idx, (test,))
            for model_name in MODELS:
                pred = fit_predict(rows, train_idx, test_idx, train_heats, (test,), model_name)[test]
                loho_pred[test][model_name] = pred
            print(f'LOHO {species} {test} complete', flush=True)

        # Balanced, deterministic random-frame folds. Every eligible row is test exactly once per seed.
        rand_predictions = {seed: {h: {m: np.full(sizes[h], np.nan) for m in MODELS} for h in HEATS}
                            for seed in SEEDS}
        rand_adj = {seed: {h: np.zeros(sizes[h], dtype=bool) for h in HEATS} for seed in SEEDS}
        rand_train_sizes = {seed: [] for seed in SEEDS}
        for seed in SEEDS:
            plan = random_fold_plan(sizes, seed)
            cover = {h: np.zeros(sizes[h], dtype=np.int8) for h in HEATS}
            for fold_id, test_idx in enumerate(plan):
                train_idx = {h: np.setdiff1d(np.arange(sizes[h]), test_idx[h], assume_unique=True)
                             for h in HEATS}
                train_heats = HEATS
                train_n = sum(len(v) for v in train_idx.values())
                rand_train_sizes[seed].append(train_n)
                for h in HEATS:
                    cover[h][test_idx[h]] += 1
                    train_issue = set(rows[h].issue[train_idx[h]].tolist())
                    for ix in test_idx[h]:
                        p = int(rows[h].issue[ix])
                        rand_adj[seed][h][ix] = (p - 1 in train_issue) or (p + 1 in train_issue)
                for model_name in MODELS:
                    pred = fit_predict(rows, train_idx, test_idx, train_heats, HEATS, model_name)
                    for h in HEATS:
                        if np.isfinite(rand_predictions[seed][h][model_name][test_idx[h]]).any():
                            raise AssertionError('A random test row was predicted more than once')
                        rand_predictions[seed][h][model_name][test_idx[h]] = pred[h]
                print(f'RANDOM {seed} {species} fold {fold_id + 1}/{N_FOLDS}', flush=True)
            if any(not np.all(c == 1) for c in cover.values()):
                raise AssertionError(f'Random split failed exact test coverage for seed {seed}')
            for h in HEATS:
                for m in MODELS:
                    if not np.isfinite(rand_predictions[seed][h][m]).all():
                        raise AssertionError(f'Missing random OOF predictions: {seed}/{h}/{m}')

        # One heat-level MAE per heat and split; for random CV all out-of-fold predictions are recombined.
        for h in HEATS:
            y = rows[h].y
            ntrain_random = rand_train_sizes
            per_heat_rows.append(dict(
                split='loho', seed='', species=species, heat=h, n_test_rows=len(y),
                n_train_rows_mean=loho_train_n[h], n_train_rows_min=loho_train_n[h],
                n_train_rows_max=loho_train_n[h], adjacent_issue_neighbor_in_train_fraction=loho_adj[h],
                **{m: mean_mae(y, loho_pred[h][m]) for m in MODELS}))
            for seed in SEEDS:
                pred = rand_predictions[seed][h]
                per_heat_rows.append(dict(
                    split='random_frame_10fold', seed=seed, species=species, heat=h,
                    n_test_rows=len(y), n_train_rows_mean=float(np.mean(rand_train_sizes[seed])),
                    n_train_rows_min=int(np.min(rand_train_sizes[seed])),
                    n_train_rows_max=int(np.max(rand_train_sizes[seed])),
                    adjacent_issue_neighbor_in_train_fraction=float(np.mean(rand_adj[seed][h])),
                    **{m: mean_mae(y, pred[m]) for m in MODELS}))

        leakage[species] = {
            'loho_neighbor_train_fraction_mean': float(np.mean(list(loho_adj.values()))),
            'random_neighbor_train_fraction_by_seed': {
                str(seed): float(np.mean([np.mean(rand_adj[seed][h]) for h in HEATS])) for seed in SEEDS},
            'random_training_rows_by_seed': {
                str(seed): dict(mean=float(np.mean(rand_train_sizes[seed])),
                                min=int(np.min(rand_train_sizes[seed])),
                                max=int(np.max(rand_train_sizes[seed]))) for seed in SEEDS},
        }

    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(per_heat_rows[0])
    with (OUT / 'per_heat.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_heat_rows)

    # Independent aggregation directly from saved per-heat rows.
    summary = {'protocol': '30 s fixed horizon; fixed model settings; same OES-matched support; no frame-level p-values',
               'per_gas_matched_rows': counts, 'seeds': list(SEEDS), 'n_random_folds': N_FOLDS,
               'random_split_leakage_diagnostics': leakage, 'results': {}}
    for sp in SPECIES:
        summary['results'][sp] = {}
        loho = {r['heat']: r for r in per_heat_rows if r['species'] == sp and r['split'] == 'loho'}
        def aggregate(records):
            base = {m: float(np.mean([float(r[m]) for r in records])) for m in MODELS}
            deltas = {f'{oes}_minus_{base_name}': summarize_delta(
                [float(r[oes]) - float(r[base_name]) for r in records])
                      for oes, base_name in COMPARISONS}
            return {'equal_heat_mae': base, 'paired_oes_minus_base': deltas}
        summary['results'][sp]['loho'] = aggregate(list(loho.values()))
        summary['results'][sp]['random_frame_10fold'] = {}
        summary['results'][sp]['random_minus_loho_delta'] = {}
        random_average = {}
        for seed in SEEDS:
            rec = [r for r in per_heat_rows if r['species'] == sp and r['split'] == 'random_frame_10fold'
                   and int(r['seed']) == seed]
            summary['results'][sp]['random_frame_10fold'][str(seed)] = aggregate(rec)
            random_average[str(seed)] = {r['heat']: r for r in rec}
            summary['results'][sp]['random_minus_loho_delta'][str(seed)] = {
                f'{oes}_minus_{base_name}': summarize_delta([
                    (float(random_average[str(seed)][h][oes]) - float(random_average[str(seed)][h][base_name])) -
                    (float(loho[h][oes]) - float(loho[h][base_name])) for h in HEATS])
                for oes, base_name in COMPARISONS}
        # Heat-balanced mean across the three random partitions, descriptive only.
        rbar = []
        for h in HEATS:
            candidates = [random_average[str(seed)][h] for seed in SEEDS]
            rbar.append({'heat': h, **{m: float(np.mean([float(r[m]) for r in candidates])) for m in MODELS}})
        summary['results'][sp]['random_three_seed_mean'] = aggregate(rbar)
        summary['results'][sp]['random_three_seed_mean_minus_loho_delta'] = {
            f'{oes}_minus_{base_name}': summarize_delta([
                (float(r[oes]) - float(r[base_name])) - (float(loho[r['heat']][oes]) - float(loho[r['heat']][base_name]))
                for r in rbar]) for oes, base_name in COMPARISONS}
        # h05-excluded scoring only; fits remain all-heat and the result is explicitly labeled descriptive.
        reg_summary = {'loho_score_reg9_excluding_h05_only': aggregate([loho[h] for h in REG9]),
                       'random_frame_10fold_score_reg9_excluding_h05_only': {},
                       'random_minus_loho_delta_reg9_score_only': {}}
        reg_random = {}
        for seed in SEEDS:
            rec = [random_average[str(seed)][h] for h in REG9]
            reg_summary['random_frame_10fold_score_reg9_excluding_h05_only'][str(seed)] = aggregate(rec)
            reg_random[str(seed)] = {r['heat']: r for r in rec}
            reg_summary['random_minus_loho_delta_reg9_score_only'][str(seed)] = {
                f'{oes}_minus_{base_name}': summarize_delta([
                    (float(reg_random[str(seed)][h][oes]) - float(reg_random[str(seed)][h][base_name])) -
                    (float(loho[h][oes]) - float(loho[h][base_name])) for h in REG9])
                for oes, base_name in COMPARISONS}
        reg_bar = [{'heat': h, **{m: float(np.mean([float(reg_random[str(seed)][h][m]) for seed in SEEDS]))
                                  for m in MODELS}} for h in REG9]
        reg_summary['random_three_seed_mean_score_reg9_excluding_h05_only'] = aggregate(reg_bar)
        summary['results'][sp]['regular_heat_scored_only'] = reg_summary

    meta = dict(method='Nestedness by construction: all scaling/basis fitting and supervised fitting see train rows only.',
                main_split='leave-one-heat-out', random_split='balanced within-heat random 10-fold; repeated seeds are split sensitivities, not new cohorts',
                history_inputs='CO and CO2 at issue time k and lags 2, 5, 10, 20 s; plus cumulative oxygen and 10/30 s oxygen rates',
                optical_inputs='same past-only 32 descriptors and matched rows as step 2',
                hgb='cumulative oxygen with/without OES; max_leaf_nodes=7; other settings as step 2; no tuning in this audit',
                arx='8-knot cubic spline of cumulative oxygen + 10/30 s rates + 10 lagged gas values; alpha=10 primary, 0.1/100 sensitivity; training-only scaler',
                ridge4d='time, cumulative oxygen, 10/30 s rates with/without OES; alpha=10; training-only scaler',
                weights='equal total sample weight per represented training heat',
                score='MAE per heat then equal mean across heats; non-negative prediction clipping as in step 2',
                neighbor_metric='fraction of test issue rows with at least one immediately adjacent matched issue row of the same heat present in training',
                warnings=['Random-frame results are not new-heat generalization performance.',
                          'Model-family and information-set contrasts are parallel comparisons, not additive causal components.',
                          'Units remain archive-reported; oxygen/off-gas physical closure was not verified.'])
    summary['method'] = meta
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Saved', OUT / 'per_heat.csv', 'and', OUT / 'summary.json', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
