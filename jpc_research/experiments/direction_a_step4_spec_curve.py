"""Frozen empirical specification curve for Direction A step 4."""
from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / 'jpc_research' / 'manuscript_ist' / 'reproducibility_ist'
EXPERIMENTS = REF / 'experiments'
STEP2_EXPERIMENTS = ROOT / 'jpc_research' / 'experiments'
OUT = ROOT / 'jpc_research' / 'results' / 'direction_a_step4'
sys.path.insert(0, str(ROOT / '.stage03-deps-py314'))
sys.path.insert(0, str(EXPERIMENTS))
sys.path.insert(0, str(STEP2_EXPERIMENTS))
os.environ.setdefault('BOF_DATA_DIR', str(ROOT / 'data' / 'Data'))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '4')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits
import direction_a_step2 as step2

HEATS = tuple(step2.HEATS)
REG9 = tuple(step2.REG9)
SPECIES = tuple(step2.SPECIES)
HORIZONS = (15, 30, 45)
OES_SPECS = ('bands16', 'full32')
FAMILIES = ('oxygen_hgb', 'oxygen_spline', 'arx_age0', 'arx_age5')
ALPHA = 10.0
EXPECTED_ROWS = {15: 12699, 30: 12399, 45: 12099}


def make_rows(heat, features, process, species, lead):
    return step2.matched_rows(heat, features, process, species, lead)


def hgb_predict(rows, train, test, optical):
    def x(r):
        return r.oxygen if optical is None else np.column_stack((r.oxygen, r.oes[:, :16] if optical == 'bands16' else r.oes))
    model = step2.HistGradientBoostingRegressor(
        max_leaf_nodes=7, min_samples_leaf=40, max_iter=120, learning_rate=.06,
        l2_regularization=1., early_stopping=False, random_state=2026)
    model.fit(np.concatenate([x(rows[h]) for h in train]), step2.pool(rows, train, 'y'),
              sample_weight=step2.weight(rows, train))
    pred = np.maximum(0., model.predict(x(rows[test])))
    if not np.isfinite(pred).all():
        raise AssertionError('Nonfinite HGB prediction')
    return pred


def ridge_predict(rows, train, test, family, optical):
    if family == 'oxygen_spline':
        age = None
    elif family == 'arx_age0':
        age = 0
    elif family == 'arx_age5':
        age = 5
    else:
        raise ValueError(family)
    if optical is None:
        candidate_rows = rows
    else:
        width = 16 if optical == 'bands16' else 32
        candidate_rows = {h: replace(r, oes=r.oes[:, :width]) for h, r in rows.items()}
    pred = step2.ridge_predictions(candidate_rows, train, test, age=age,
                                   with_oes=optical is not None, alphas=[ALPHA])[0]
    if not np.isfinite(pred).all():
        raise AssertionError('Nonfinite Ridge prediction')
    return pred


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def make_plot(summary_rows):
    colors = {'oxygen_hgb': '#1f77b4', 'oxygen_spline': '#ff7f0e',
              'arx_age0': '#2ca02c', 'arx_age5': '#9467bd'}
    markers = {'bands16': 'o', 'full32': 's'}
    fig, axes = plt.subplots(2, 1, figsize=(16, 11), sharex=True, constrained_layout=True)
    for ax, sp in zip(axes, SPECIES):
        rs = [r for r in summary_rows if r['species'] == sp]
        rs = sorted(rs, key=lambda z: (int(z['horizon_s']), FAMILIES.index(z['family']), OES_SPECS.index(z['oes_spec'])))
        x = np.arange(len(rs))
        mean = np.array([float(r['mean_delta']) for r in rs])
        lo = np.array([float(r['min_delta']) for r in rs])
        hi = np.array([float(r['max_delta']) for r in rs])
        for family in FAMILIES:
            for oes in OES_SPECS:
                ids = [i for i, r in enumerate(rs) if r['family'] == family and r['oes_spec'] == oes]
                if ids:
                    ax.errorbar(x[ids], mean[ids], yerr=[mean[ids]-lo[ids], hi[ids]-mean[ids]],
                                fmt=markers[oes], color=colors[family], capsize=2, markersize=5,
                                label=f'{family} / {oes}')
        ax.axhline(0, color='black', linewidth=1)
        ax.set_ylabel(f'{sp}: ΔMAE (archive units)')
        ax.grid(axis='y', alpha=.25)
        ax.legend(ncol=4, fontsize=8, loc='best')
        labels = [f"{r['horizon_s']}s\n{r['family']}\n{r['oes_spec']}" for r in rs]
        ax.set_xticks(x, labels, rotation=0, fontsize=7)
    fig.suptitle('Frozen OES specification curve: LOHO, paired matched support')
    fig.savefig(OUT / 'spec_curve.png', dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Frozen SHA-256 checks and the same past-only transforms used in step 2.
    step2.checked_leads()
    heats = step2.load_heats()
    features = step2.task3.feature_set({h: step2.task1.make_stream(a, clipping_policy='floor')
                                        for h, a in heats.items()})
    step2.audit_history(heats, features)
    process = {h: step2.process_features(a.t, a.o, False) for h, a in heats.items()}
    heat_rows, issue_indices = {}, {}
    total_rows = {}
    for sp in SPECIES:
        for horizon in HORIZONS:
            lead = round(horizon / step2.DT)
            key = (sp, horizon)
            heat_rows[key] = {}
            issue_indices[key] = {}
            for h in HEATS:
                r = make_rows(heats[h], features[h], process[h], sp, lead)
                issue = np.flatnonzero(features[h]['enh_ok'][:len(heats[h].o)-lead] &
                                        (np.arange(len(heats[h].o)-lead) >= 59))
                if len(issue) != len(r.y):
                    raise AssertionError(f'Issue support differs for {sp}/{h}/{horizon}')
                heat_rows[key][h] = r
                issue_indices[key][h] = issue
            total_rows[key] = sum(len(heat_rows[key][h].y) for h in HEATS)
            if total_rows[key] != EXPECTED_ROWS[horizon]:
                raise AssertionError(f'Unexpected {sp}/{horizon}s support: {total_rows[key]}')
        for horizon in HORIZONS:
            for h in HEATS:
                if not np.array_equal(issue_indices[(sp, horizon)][h], issue_indices[(SPECIES[0], horizon)][h]):
                    raise AssertionError('Gas supports differ on the same horizon')
    print('Verified hashes, causal preprocessing and expected support by horizon.', flush=True)

    per_heat, summary = [], []
    anchor_diffs = {}
    for sp in SPECIES:
        for horizon in HORIZONS:
            key = (sp, horizon)
            rows = heat_rows[key]
            fold_values = {(fam, opt): {} for fam in FAMILIES for opt in OES_SPECS}
            for test in HEATS:
                train = tuple(h for h in HEATS if h != test)
                base_predictions = {}
                for family in FAMILIES:
                    if family == 'oxygen_hgb':
                        base_predictions[family] = hgb_predict(rows, train, test, None)
                    else:
                        base_predictions[family] = ridge_predict(rows, train, test, family, None)
                    for oes in OES_SPECS:
                        pred = (hgb_predict(rows, train, test, oes) if family == 'oxygen_hgb' else
                                ridge_predict(rows, train, test, family, oes))
                        delta = step2.mae(rows[test].y, pred) - step2.mae(rows[test].y, base_predictions[family])
                        fold_values[(family, oes)][test] = (pred, base_predictions[family], delta)
                        per_heat.append(dict(species=sp, horizon_s=horizon, family=family, oes_spec=oes,
                            heat=test, matched_n=len(rows[test].y),
                            base_mae=step2.mae(rows[test].y, base_predictions[family]),
                            oes_mae=step2.mae(rows[test].y, pred), delta=delta))
                print(f'Spec LOHO {sp} {horizon}s {test}', flush=True)

            for family in FAMILIES:
                for oes in OES_SPECS:
                    records = [r for r in per_heat if r['species']==sp and r['horizon_s']==horizon
                               and r['family']==family and r['oes_spec']==oes]
                    d = np.array([r['delta'] for r in records], dtype=float)
                    base = np.array([r['base_mae'] for r in records], dtype=float)
                    aug = np.array([r['oes_mae'] for r in records], dtype=float)
                    reg = [r for r in records if r['heat'] in REG9]
                    summary.append(dict(species=sp, horizon_s=horizon, family=family, oes_spec=oes,
                        matched_rows=total_rows[key], mean_base_mae=float(base.mean()),
                        mean_oes_mae=float(aug.mean()), mean_delta=float(d.mean()),
                        median_delta=float(np.median(d)), min_delta=float(d.min()), max_delta=float(d.max()),
                        improves=int(np.sum(d < -1e-12)), n_heats=len(d),
                        reg9_score_only_mean_delta=float(np.mean([r['delta'] for r in reg])),
                        reg9_score_only_improves=int(np.sum([r['delta'] < -1e-12 for r in reg]))))

    # Anchors: exact per-heat parity with the frozen step-3A 30-s fixed-spec models.
    ref_path = ROOT / 'jpc_research' / 'results' / 'direction_a_step3' / 'per_heat.csv'
    ref = {(r['species'], r['heat']): r for r in csv.DictReader(ref_path.open(encoding='utf-8'))
           if r['split'] == 'loho'}
    for sp in SPECIES:
        for family, base_key, oes_key in (
            ('oxygen_hgb', 'hgb_o2', 'hgb_o2_oes'),
            ('arx_age0', 'arx_a10', 'arx_oes_a10')):
            errors = []
            for r in per_heat:
                if r['species']==sp and r['horizon_s']==30 and r['family']==family and r['oes_spec']=='full32':
                    target = ref[sp, r['heat']]
                    errors.extend([abs(float(r['base_mae'])-float(target[base_key])),
                                   abs(float(r['oes_mae'])-float(target[oes_key]))])
            anchor_diffs[f'{sp}_{family}'] = max(errors)
            if not errors or max(errors) > 1e-9:
                raise AssertionError(f'30-s reference parity failed: {sp}/{family}: {max(errors) if errors else None}')

    write_csv(OUT / 'spec_heat.csv', per_heat)
    write_csv(OUT / 'spec_summary.csv', summary)
    make_plot(summary)
    metadata = dict(protocol='Frozen LOHO specification curve; same matched rows within every paired contrast.',
        horizons_s=HORIZONS, horizons_are_archived_offsets_not_measured_transport_times=True,
        families=FAMILIES, oes_representations=OES_SPECS, ridge_alpha=ALPHA,
        hgb=dict(max_leaf_nodes=7, min_samples_leaf=40, max_iter=120, learning_rate=.06,
                 l2_regularization=1., early_stopping=False, random_state=2026),
        expected_matched_rows=EXPECTED_ROWS, actual_matched_rows={f'{sp}_{h}':v for (sp,h),v in total_rows.items()},
        per_heat_anchor_max_abs_errors=anchor_diffs,
        metrics='MAE per heat; equal-heat average; Δ=OES MAE minus same-family no-OES MAE.',
        reg9='Score-only removal of h05; every LOHO fit remains as in All-10.',
        inference='No frame-level iid p-values or model-selection claim; declared grid only.')
    (OUT / 'spec_metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n',encoding='utf-8')
    print('Saved specification curve outputs and exact anchors:', anchor_diffs, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
