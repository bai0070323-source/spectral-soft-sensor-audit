"""Finish Direction A step 3: coverage support and test-tuned-selection traps.

Run from the workspace root:
    python -u jpc_research/experiments/direction_a_step3_traps.py
All candidates and audit scenarios are fixed in advance; no significance tests are run.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / 'jpc_research' / 'manuscript_ist' / 'reproducibility_ist'
EXPERIMENTS = REF / 'experiments'
STEP2_EXPERIMENTS = ROOT / 'jpc_research' / 'experiments'
OUT = ROOT / 'jpc_research' / 'results' / 'direction_a_step3_traps'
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
SPECIES = tuple(step2.SPECIES)
LEAD = round(30.0 / step2.DT)
HGB_CANDIDATES = (7, 15)
ARX_CANDIDATES = tuple(step2.RIDGE)
DROP_FRACTION = 0.20
DROP_SEED = 20261205
TOL = 1e-9


def get_reference():
    path = step2.OUT / 'per_heat.csv'
    rows = [r for r in csv.DictReader(path.open(encoding='utf-8'))
            if r['protocol'] == 'fixed30_all10']
    ref = {(r['species'], r['heat']): r for r in rows}
    if len(ref) != 20:
        raise AssertionError(f'Expected 20 frozen Step-2 LOHO rows, got {len(ref)}')
    return ref


def make_rows(heats, features, proc, species):
    out = {}
    native = {}
    for h in HEATS:
        heat = heats[h]
        # Complete eligible archive issue universe before applying OES availability.
        eligible = np.arange(59, len(heat.o) - LEAD, dtype=int)
        available = features[h]['enh_ok'][eligible]
        native[h] = dict(eligible_rows=len(eligible), native_oes_rows=int(available.sum()),
                         native_oes_fraction=float(available.mean()))
        r = step2.matched_rows(heat, features[h], proc[h], species, LEAD)
        issue = np.flatnonzero(features[h]['enh_ok'][:len(heat.o) - LEAD] &
                                (np.arange(len(heat.o) - LEAD) >= 59))
        if not np.array_equal(issue, eligible[available]):
            raise AssertionError(f'Unexpected support/availability mismatch at {h}')
        if len(issue) != len(eligible) or not available.all():
            raise AssertionError(f'Native OES availability is not full on eligible rows at {h}')
        out[h] = r
    return out, native


def hgb_candidates(rows, train, test, with_oes):
    x = {h: (np.column_stack([r.oxygen, r.oes]) if with_oes else r.oxygen)
         for h, r in rows.items()}
    y = step2.pool(rows, train, 'y')
    w = step2.weight(rows, train)
    X = np.concatenate([x[h] for h in train])
    out = {}
    for leaf in HGB_CANDIDATES:
        est = step2.HistGradientBoostingRegressor(
            max_leaf_nodes=leaf, min_samples_leaf=40, max_iter=120,
            learning_rate=0.06, l2_regularization=1.0,
            early_stopping=False, random_state=2026).fit(X, y, sample_weight=w)
        p = np.maximum(0.0, est.predict(x[test]))
        if not np.isfinite(p).all():
            raise AssertionError('HGB candidate produced non-finite values')
        out[leaf] = p
    return out


def candidate_label(v):
    return f'{float(v):g}'


def mae(y, p):
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise AssertionError('Invalid target/prediction pairing')
    return float(np.mean(np.abs(y - p)))


def equal_heat_summary(values):
    a = np.asarray(values, dtype=float)
    return dict(mean=float(np.mean(a)), median=float(np.median(a)), min=float(np.min(a)),
                max=float(np.max(a)), n_heats=int(len(a)))


def save_csv(path, rows):
    if not rows:
        raise ValueError(f'No output rows for {path}')
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    step2.checked_leads()  # validates hashes of the ten original workbooks
    ref = get_reference()
    heats = step2.load_heats()
    features = step2.task3.feature_set({h: step2.task1.make_stream(a, clipping_policy='floor')
                                        for h, a in heats.items()})
    step2.audit_history(heats, features)
    proc = {h: step2.process_features(a.t, a.o, False) for h, a in heats.items()}
    rows_by_species = {}
    native_by_heat = None
    for sp in SPECIES:
        rows_by_species[sp], native = make_rows(heats, features, proc, sp)
        if native_by_heat is None:
            native_by_heat = native
        elif native != native_by_heat:
            raise AssertionError('Native optical support differs by target species')
        if sum(len(rows_by_species[sp][h].y) for h in HEATS) != 12399:
            raise AssertionError('Step-2 scoring support changed')

    # Shared held-out 20% masks; generated once per heat, used for both gases and both model families.
    rng = np.random.default_rng(DROP_SEED)
    masks = {}
    for h in HEATS:
        n = len(rows_by_species['CO'][h].y)
        n_hide = int(np.floor(DROP_FRACTION * n))
        random_keep = np.ones(n, dtype=bool)
        random_keep[rng.choice(n, size=n_hide, replace=False)] = False
        late_keep = np.ones(n, dtype=bool)
        if n_hide:
            late_keep[n - n_hide:] = False
        masks[h] = {'full': np.ones(n, dtype=bool), 'random20_drop': random_keep,
                    'late20_drop_offline': late_keep}

    candidate_rows, tuning_rows, coverage_rows = [], [], []
    pred_bank = {}
    nested_choice = {}
    for sp in SPECIES:
        rows = rows_by_species[sp]
        pred_bank[sp] = {}
        nested_choice[sp] = {}
        for test in HEATS:
            train = tuple(h for h in HEATS if h != test)
            saved = ref[sp, test]
            if set(saved['training_heats'].split()) != set(train):
                raise AssertionError(f'Step-2 training heat set differs for {sp}/{test}')
            if int(saved['matched_n']) != len(rows[test].y):
                raise AssertionError(f'Step-2 matched row count differs for {sp}/{test}')
            pred_bank[sp][test] = {}
            nested_choice[sp][test] = {}
            for group in ('hgb', 'arx'):
                for arm, with_oes in (('base', False), ('fusion', True)):
                    if group == 'hgb':
                        candidates = hgb_candidates(rows, train, test, with_oes)
                        values = HGB_CANDIDATES
                        ref_key = f'oxygen_hgb{ "_oes" if with_oes else "" }'
                        selected = int(float(saved[ref_key + '_leaves']))
                    else:
                        values = ARX_CANDIDATES
                        candidates = dict(zip(values, step2.ridge_predictions(
                            rows, train, test, age=0, with_oes=with_oes, alphas=values)))
                        ref_key = f'arx{ "_oes" if with_oes else "" }'
                        selected = float(saved[ref_key + '_alpha'])
                    if selected not in candidates:
                        raise AssertionError(f'Saved nested choice not in candidate grid: {sp}/{test}/{group}/{arm}')
                    candidate_maes = {v: mae(rows[test].y, candidates[v]) for v in values}
                    nested_mae = candidate_maes[selected]
                    if abs(nested_mae - float(saved[ref_key])) > TOL:
                        raise AssertionError(f'Step-2 selected candidate parity failed: {sp}/{test}/{ref_key}: '
                                             f'{nested_mae} vs {saved[ref_key]}')
                    pred_bank[sp][test][f'{group}_{arm}'] = candidates
                    nested_choice[sp][test][f'{group}_{arm}'] = selected
                    oracle = min(values, key=lambda v: candidate_maes[v])
                    for v in values:
                        candidate_rows.append(dict(species=sp, heat=test, group=group, arm=arm,
                                                   candidate=candidate_label(v), mae=candidate_maes[v],
                                                   nested_selected=int(v == selected),
                                                   test_oracle_selected=int(v == oracle)))
                    tuning_rows.append(dict(species=sp, heat=test, group=group, arm=arm,
                                            nested_candidate=candidate_label(selected), nested_mae=nested_mae,
                                            test_oracle_candidate=candidate_label(oracle),
                                            test_oracle_mae=candidate_maes[oracle],
                                            test_oracle_absolute_delta=nested_mae - candidate_maes[oracle],
                                            step2_reference_mae=float(saved[ref_key]),
                                            parity_abs_difference=abs(nested_mae-float(saved[ref_key]))))
            print(f'Candidates and Step-2 parity {sp} {test}', flush=True)

    # Coverage/support audit on fixed nested predictions; models are not refit after synthetic dropout.
    for sp in SPECIES:
        rows = rows_by_species[sp]
        for h in HEATS:
            y = rows[h].y
            for group in ('hgb', 'arx'):
                base_label = nested_choice[sp][h][f'{group}_base']
                fusion_label = nested_choice[sp][h][f'{group}_fusion']
                base_pred = pred_bank[sp][h][f'{group}_base'][base_label]
                fusion_pred = pred_bank[sp][h][f'{group}_fusion'][fusion_label]
                base_all = mae(y, base_pred)
                for scenario, keep in masks[h].items():
                    coverage = float(np.mean(keep))
                    base_retained = mae(y[keep], base_pred[keep])
                    fusion_retained = mae(y[keep], fusion_pred[keep])
                    unmatched_delta = fusion_retained - base_all
                    matched_delta = fusion_retained - base_retained
                    policy_pred = np.where(keep, fusion_pred, base_pred)
                    fallback_policy_delta = mae(y, policy_pred) - base_all
                    if abs((unmatched_delta - matched_delta) - (base_retained - base_all)) > 1e-10:
                        raise AssertionError('Support mismatch identity failed')
                    if abs(fallback_policy_delta - coverage * matched_delta) > 1e-10:
                        raise AssertionError('Fallback policy identity failed')
                    coverage_rows.append(dict(species=sp, heat=h, group=group, scenario=scenario,
                                              n_issue=len(y), n_retained=int(keep.sum()), coverage=coverage,
                                              base_mae_all=base_all, base_mae_retained=base_retained,
                                              fusion_mae_retained=fusion_retained,
                                              unmatched_delta_fusion_retained_minus_base_all=unmatched_delta,
                                              matched_delta_same_rows=matched_delta,
                                              fallback_policy_delta_all_rows=fallback_policy_delta,
                                              algebra_error_unmatched_identity=(unmatched_delta-matched_delta)-(base_retained-base_all),
                                              algebra_error_policy_identity=fallback_policy_delta-coverage*matched_delta))

    # Tuning selection diagnostics: oracle uses outer-test labels and is deliberately invalid for generalization.
    tuning_summary = {}
    for sp in SPECIES:
        tuning_summary[sp] = {}
        for group in ('hgb', 'arx'):
            base_key, fusion_key = f'{group}_base', f'{group}_fusion'
            nested_base, nested_fusion = [], []
            oracle_both_base, oracle_both_fusion = [], []
            oracle_fusion_only = []
            global_candidates = {}
            candidate_grid = HGB_CANDIDATES if group == 'hgb' else ARX_CANDIDATES
            for arm, key in (('base', base_key), ('fusion', fusion_key)):
                total = {v: [] for v in candidate_grid}
                for h in HEATS:
                    y = rows_by_species[sp][h].y
                    for v, p in pred_bank[sp][h][key].items():
                        total[v].append(mae(y, p))
                global_candidates[arm] = min(candidate_grid, key=lambda v: float(np.mean(total[v])))
            per_heat_select = []
            for h in HEATS:
                y = rows_by_species[sp][h].y
                bbank = pred_bank[sp][h][base_key]
                fbank = pred_bank[sp][h][fusion_key]
                bsel = nested_choice[sp][h][base_key]
                fsel = nested_choice[sp][h][fusion_key]
                b_nested, f_nested = mae(y, bbank[bsel]), mae(y, fbank[fsel])
                b_oracle = min(bbank, key=lambda v: mae(y, bbank[v]))
                f_oracle = min(fbank, key=lambda v: mae(y, fbank[v]))
                b_oracle_mae, f_oracle_mae = mae(y, bbank[b_oracle]), mae(y, fbank[f_oracle])
                f_only_mae = f_oracle_mae
                nested_base.append(b_nested); nested_fusion.append(f_nested)
                oracle_both_base.append(b_oracle_mae); oracle_both_fusion.append(f_oracle_mae)
                oracle_fusion_only.append(f_only_mae)
                per_heat_select.append(dict(heat=h, base_nested_candidate=candidate_label(bsel),
                    fusion_nested_candidate=candidate_label(fsel), base_oracle_candidate=candidate_label(b_oracle),
                    fusion_oracle_candidate=candidate_label(f_oracle),
                    base_nested_mae=b_nested, base_oracle_mae=b_oracle_mae,
                    fusion_nested_mae=f_nested, fusion_oracle_mae=f_oracle_mae,
                    fusion_only_oracle_delta=f_only_mae-b_nested,
                    nested_delta=f_nested-b_nested, oracle_both_delta=f_oracle_mae-b_oracle_mae,
                    global_base_candidate=candidate_label(global_candidates['base']),
                    global_fusion_candidate=candidate_label(global_candidates['fusion']),
                    global_base_mae=mae(y, bbank[global_candidates['base']]),
                    global_fusion_mae=mae(y, fbank[global_candidates['fusion']])))
                if b_oracle_mae > b_nested + TOL or f_oracle_mae > f_nested + TOL:
                    raise AssertionError('Test-oracle absolute MAE must not exceed nested selected MAE')
                if f_only_mae > f_nested + TOL:
                    raise AssertionError('Fusion-only test oracle is not optimistic')
            nested_delta = np.asarray(nested_fusion) - np.asarray(nested_base)
            both_delta = np.asarray(oracle_both_fusion) - np.asarray(oracle_both_base)
            f_only_delta = np.asarray(oracle_fusion_only) - np.asarray(nested_base)
            if np.any(f_only_delta > nested_delta + TOL):
                raise AssertionError('Fusion-only oracle delta must not exceed nested delta')
            global_base = global_candidates['base']; global_fusion = global_candidates['fusion']
            global_base_mae = [r['global_base_mae'] for r in per_heat_select]
            global_fusion_mae = [r['global_fusion_mae'] for r in per_heat_select]
            tuning_summary[sp][group] = dict(
                candidate_grid=[candidate_label(v) for v in candidate_grid],
                nested=dict(base_mae=float(np.mean(nested_base)), fusion_mae=float(np.mean(nested_fusion)),
                            delta=float(np.mean(nested_delta))),
                test_oracle_both_arms=dict(base_mae=float(np.mean(oracle_both_base)),
                    fusion_mae=float(np.mean(oracle_both_fusion)), delta=float(np.mean(both_delta)),
                    base_absolute_optimism=float(np.mean(nested_base)-np.mean(oracle_both_base)),
                    fusion_absolute_optimism=float(np.mean(nested_fusion)-np.mean(oracle_both_fusion)),
                    delta_change_vs_nested=float(np.mean(both_delta)-np.mean(nested_delta))),
                test_oracle_fusion_only=dict(base_mae=float(np.mean(nested_base)),
                    fusion_mae=float(np.mean(oracle_fusion_only)), delta=float(np.mean(f_only_delta)),
                    fusion_absolute_optimism=float(np.mean(nested_fusion)-np.mean(oracle_fusion_only)),
                    delta_change_vs_nested=float(np.mean(f_only_delta)-np.mean(nested_delta))),
                global_posthoc_same_heat_reuse=dict(base_candidate=candidate_label(global_base),
                    fusion_candidate=candidate_label(global_fusion), base_mae=float(np.mean(global_base_mae)),
                    fusion_mae=float(np.mean(global_fusion_mae)),
                    delta=float(np.mean(global_fusion_mae)-np.mean(global_base_mae))),
                selected_nested_base=[candidate_label(nested_choice[sp][h][base_key]) for h in HEATS],
                selected_nested_fusion=[candidate_label(nested_choice[sp][h][fusion_key]) for h in HEATS],
                per_heat_oracle=per_heat_select)

    OUT.mkdir(parents=True, exist_ok=True)
    save_csv(OUT / 'candidate_mae.csv', candidate_rows)
    save_csv(OUT / 'per_heat_tuning.csv', tuning_rows)
    save_csv(OUT / 'per_heat_coverage.csv', coverage_rows)
    result = dict(protocol=dict(horizon_s=30, eligible_rows_per_gas=12399,
            native_support='All eligible issue rows have OES feature support after the 59-row warm-up in these workbooks.',
            dropout_fraction=DROP_FRACTION, random_mask_seed=DROP_SEED,
            masks='20% uniformly hidden within each heat, shared across arms/species; last 20% hidden offline sensitivity',
            predictions='Step-2 nested LOHO predictions; synthetic availability masks applied after prediction; no refit',
            unmatched_metric='Fusion MAE on retained rows minus baseline MAE on all rows; invalid as paired incremental comparison',
            matched_metric='Fusion and baseline MAE on identical retained rows',
            fallback_policy='Use fusion where OES is available and baseline otherwise; score all rows',
            tuning_grids=dict(hgb_leaves=HGB_CANDIDATES, arx_alpha=ARX_CANDIDATES),
            oracle='Outer-test-label-selected candidate; deliberately invalid, descriptive optimism diagnostic only',
            global_posthoc='One candidate selected using mean outer-test LOHO MAE and scored on those same heats; reuse/selection diagnostic, not independent validation',
            units='Archive-reported units; physical flow units unverified.',
            inference='No frame-level iid tests, p-values, or population-level uncertainty claims.'),
        native_availability_by_heat=native_by_heat,
        native_availability_summary=dict(eligible_rows=sum(v['eligible_rows'] for v in native_by_heat.values()),
            available_rows=sum(v['native_oes_rows'] for v in native_by_heat.values()),
            fraction=sum(v['native_oes_rows'] for v in native_by_heat.values())/
                     sum(v['eligible_rows'] for v in native_by_heat.values())),
        coverage_by_gas={})
    for sp in SPECIES:
        result['coverage_by_gas'][sp] = {}
        for scenario in ('full', 'random20_drop', 'late20_drop_offline'):
            rr = [r for r in coverage_rows if r['species'] == sp and r['scenario'] == scenario]
            result['coverage_by_gas'][sp][scenario] = {}
            for group in ('hgb', 'arx'):
                g = [r for r in rr if r['group'] == group]
                result['coverage_by_gas'][sp][scenario][group] = dict(
                    mean_coverage=float(np.mean([r['coverage'] for r in g])),
                    base_mae_all=float(np.mean([r['base_mae_all'] for r in g])),
                    base_mae_retained=float(np.mean([r['base_mae_retained'] for r in g])),
                    fusion_mae_retained=float(np.mean([r['fusion_mae_retained'] for r in g])),
                    unmatched_delta=float(np.mean([r['unmatched_delta_fusion_retained_minus_base_all'] for r in g])),
                    matched_delta=float(np.mean([r['matched_delta_same_rows'] for r in g])),
                    fallback_policy_delta=float(np.mean([r['fallback_policy_delta_all_rows'] for r in g])),
                    max_abs_algebra_error=max(max(abs(r['algebra_error_unmatched_identity']),
                                                    abs(r['algebra_error_policy_identity'])) for r in g))
        result['coverage_by_gas'][sp]['native_availability'] = dict(
            eligible_rows=sum(v['eligible_rows'] for v in native_by_heat.values()),
            available_rows=sum(v['native_oes_rows'] for v in native_by_heat.values()),
            fraction=result['native_availability_summary']['fraction'])
    result['tuning'] = tuning_summary
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Saved', OUT, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
