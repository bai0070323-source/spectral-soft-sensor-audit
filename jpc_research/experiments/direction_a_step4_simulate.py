"""Frozen semi-synthetic learning and paired-inference calibration for Direction A."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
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
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits
import direction_a_step2 as step2

N_DEFAULT = (5, 10, 20, 50, 100)
THETAS = (0.0, 0.2, 0.5, 1.0)
D_EFFECTS = (0.0, 0.2, 0.5, 1.0)
M_FRAMES = 64
PHI = 0.85
REPS_LEARN = 200
REPS_INFER = 1500
SEED_LEARN = 20261206
SEED_INFER = 20261207
ALPHA_RIDGE = 2.0


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows to write: {path}')
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build_templates():
    """Use oxygen and brightness only; gas targets are not read for labels or features."""
    step2.checked_leads()
    heats = step2.load_heats()
    streams = {h: step2.task1.make_stream(a, clipping_policy='floor') for h, a in heats.items()}
    features = step2.task3.feature_set(streams)
    if step2.task3.FULL_NAMES[28] != 'brightness':
        raise AssertionError(f'Feature column 28 is {step2.task3.FULL_NAMES[28]}, not brightness')
    bank_p, bank_b = [], []
    for h in step2.HEATS:
        heat = heats[h]
        lead = round(30.0 / step2.DT)
        issue = np.flatnonzero(features[h]['enh_ok'][:len(heat.o)-lead] &
                               (np.arange(len(heat.o)-lead) >= 59))
        if len(issue) < 96:
            raise AssertionError(f'Too few causal issue rows for template {h}')
        pick = np.rint(np.linspace(0, len(issue)-1, 96)).astype(int)
        if len(np.unique(pick)) != 96:
            raise AssertionError('Template downsampling selected duplicate rows')
        p = np.asarray(heat.o[issue[pick]], dtype=float) / 3400.0
        b = np.asarray(features[h]['enh'][issue[pick], 28], dtype=float)
        if not (np.isfinite(p).all() and np.isfinite(b).all()):
            raise AssertionError('Nonfinite oxygen/brightness template')
        bank_p.append(p)
        bank_b.append(b)
    bank_p = np.asarray(bank_p)
    bank_b = np.asarray(bank_b)
    poly = np.column_stack([np.ones(bank_p.size), bank_p.ravel(), bank_p.ravel()**2, bank_p.ravel()**3])
    coef = np.linalg.lstsq(poly, bank_b.ravel(), rcond=None)[0]
    residual = bank_b.ravel() - poly @ coef
    scale = float(np.std(residual, ddof=0))
    if not np.isfinite(scale) or scale <= 0:
        raise AssertionError('Brightness residual has zero/nonfinite scale')
    z = (residual / scale).reshape(bank_p.shape)
    return bank_p, z, dict(template_heats=list(step2.HEATS), points_per_template=96,
        brightness_feature_name=step2.task3.FULL_NAMES[28], brightness_feature_index=28,
        brightness_cubic_oxygen_residual_scale=scale,
        brightness_cubic_coefficients=coef.tolist(),
        note='Templates are drawn from all ten BOF heats; original gas targets are not used in the DGP.')


def random_frame_plan(n_heat: int, frames: int, folds: int, rng):
    plan = []
    cover = np.zeros((n_heat, frames), dtype=np.int8)
    permutations = {h: rng.permutation(frames) for h in range(n_heat)}
    for f in range(folds):
        test = {}
        for h in range(n_heat):
            idx = permutations[h][f::folds]
            test[h] = idx
            cover[h, idx] += 1
        plan.append(test)
    if not np.all(cover == 1) or any(not len(plan[f][h]) for f in range(folds) for h in range(n_heat)):
        raise AssertionError('Random frame folds do not cover every heat-frame exactly once')
    return plan


def ar1_noise(n_heat, frames, marginal_sd, phi, rng):
    innovations = marginal_sd * np.sqrt(1.0 - phi**2)
    out = np.empty((n_heat, frames), dtype=float)
    out[:, 0] = marginal_sd * rng.normal(size=n_heat)
    for j in range(1, frames):
        out[:, j] = phi * out[:, j-1] + innovations * rng.normal(size=n_heat)
    return out


def solve_ridge_multi(x_array, y_by_heat, train_idx, train_heats, alpha=ALPHA_RIDGE):
    """WLS Ridge with unpenalized intercept, equal total weight per training heat, RHS multi-target."""
    counts = np.array([len(train_idx[h]) for h in train_heats], dtype=float)
    if np.any(counts == 0):
        raise AssertionError('Empty training heat in simulation split')
    n_heat = len(train_heats)
    total = float(counts.sum())
    p = x_array.shape[2] + 1
    gram = np.zeros((p, p), dtype=float)
    rhs = np.zeros((p, y_by_heat.shape[2]), dtype=float)
    for h, nh in zip(train_heats, counts):
        idx = train_idx[h]
        w = total / (n_heat * nh)
        z = np.column_stack([np.ones(len(idx)), x_array[h][idx]])
        y = y_by_heat[h][idx]
        gram += w * (z.T @ z)
        rhs += w * (z.T @ y)
    penalty = np.eye(p) * alpha
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(gram + penalty, rhs)
    return beta


def predict_by_splits(x_by_heat, y_by_heat, rng):
    first = next(iter(x_by_heat.values()))
    n_heat, frames = first.shape[:2]
    models = tuple(x_by_heat)
    outputs = {}
    for split in ('loho', 'random_frame_10fold'):
        preds = {m: np.full_like(y_by_heat, np.nan) for m in models}
        if split == 'loho':
            plans = []
            for held in range(n_heat):
                train = {h: np.arange(frames) for h in range(n_heat) if h != held}
                test = {held: np.arange(frames)}
                plans.append((train, test, tuple(train), (held,)))
        else:
            tests = random_frame_plan(n_heat, frames, 10, rng)
            plans = []
            for test in tests:
                train = {h: np.setdiff1d(np.arange(frames), test[h], assume_unique=True)
                         for h in range(n_heat)}
                plans.append((train, test, tuple(range(n_heat)), tuple(range(n_heat))))
        for train_idx, test_idx, train_heats, test_heats in plans:
            for model in models:
                beta = solve_ridge_multi(x_by_heat[model], y_by_heat, train_idx, train_heats)
                for h in test_heats:
                    test_z = np.column_stack([np.ones(len(test_idx[h])),
                                              x_by_heat[model][h][test_idx[h]]])
                    pred = test_z @ beta
                    if not np.isfinite(pred).all():
                        raise AssertionError('Nonfinite semi-synthetic prediction')
                    if np.isfinite(preds[model][h, test_idx[h]]).any():
                        raise AssertionError('Simulation row predicted more than once')
                    preds[model][h, test_idx[h]] = pred
        for model in models:
            if not np.isfinite(preds[model]).all():
                raise AssertionError(f'Missing OOF predictions: {split}/{model}')
        outputs[split] = preds
    return outputs


def simulate_learning(n_values, reps, seed):
    rng = np.random.default_rng(seed)
    templates_p, templates_z, template_meta = build_templates()
    rows = []
    model_pairs = (('brightness_only', 'base', 'brightness'),
                   ('brightness_plus_synthetic_fingerprint', 'base', 'brightness_fingerprint'))
    for n in n_values:
        rep_rows = []
        for rep in range(reps):
            proto = rng.integers(0, len(templates_p), size=n)
            p = templates_p[proto].copy()
            z = templates_z[proto].copy()
            b = rng.normal(0.0, 1.0, size=(n, 1))
            e = ar1_noise(n, p.shape[1], 1.5, .85, rng)
            fingerprint_heat = rng.normal(size=(n, 12))
            base_signal = 30.0 + 12.0*p - 10.0*p**2 + 3.0*p**3 + b + e
            y_by_heat = np.stack([base_signal + theta*z for theta in THETAS], axis=2)
            x = {
                'base': np.stack([p, p**2, p**3], axis=2),
                'brightness': np.stack([p, p**2, p**3, z], axis=2),
                'brightness_fingerprint': np.concatenate([
                    np.stack([p, p**2, p**3, z], axis=2),
                    np.broadcast_to(fingerprint_heat[:, None, :], (n, p.shape[1], 12))], axis=2),
            }
            predictions = predict_by_splits(x, y_by_heat, rng)
            for split, preds in predictions.items():
                base = preds['base']
                base_mae = np.mean(np.abs(y_by_heat-base), axis=1).mean(axis=0)
                for label, _, aug_name in model_pairs:
                    aug = preds[aug_name]
                    aug_mae = np.mean(np.abs(y_by_heat-aug), axis=1).mean(axis=0)
                    delta = aug_mae - base_mae
                    for j, theta in enumerate(THETAS):
                        rep_rows.append(dict(n_heats=n, repetition=rep, split=split,
                            fingerprint='off' if aug_name=='brightness' else 'on',
                            augmented_model=label, theta=theta,
                            base_mae=float(base_mae[j]), augmented_mae=float(aug_mae[j]),
                            delta=float(delta[j])))
            if (rep+1) % max(1, reps//10) == 0:
                print(f'Learning simulation n={n} {rep+1}/{reps}', flush=True)
        rows.extend(rep_rows)

    summary = []
    keys = ('n_heats','split','fingerprint','augmented_model','theta')
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    for key, rr in groups.items():
        ds = np.array([r['delta'] for r in rr])
        summary.append(dict(zip(keys,key), repetitions=len(rr),
            base_mae=float(np.mean([r['base_mae'] for r in rr])),
            augmented_mae=float(np.mean([r['augmented_mae'] for r in rr])),
            mean_delta=float(ds.mean()), mcse_delta=float(ds.std(ddof=1)/np.sqrt(len(ds))),
            delta_q025=float(np.quantile(ds,.025)), delta_q975=float(np.quantile(ds,.975)),
            fraction_delta_negative=float(np.mean(ds<0)),
            fraction_delta_negative_interpretation='Descriptive learned-benefit frequency, not type-I error.'))
    # Paired split difference uses the same repetition/cohort/theta/fingerprint/model.
    index = {(r['n_heats'],r['repetition'],r['split'],r['fingerprint'],r['augmented_model'],r['theta']):r['delta'] for r in rows}
    for r in summary:
        n, split, fp, model, theta = (r[k] for k in keys)
        if split == 'random_frame_10fold':
            diff = np.array([index[(n,rep,'random_frame_10fold',fp,model,theta)]-
                             index[(n,rep,'loho',fp,model,theta)] for rep in range(reps)])
            r['random_minus_loho_mean_delta'] = float(diff.mean())
            r['random_minus_loho_mcse'] = float(diff.std(ddof=1)/np.sqrt(reps))
        else:
            r['random_minus_loho_mean_delta'] = None
            r['random_minus_loho_mcse'] = None
    return rows, summary, template_meta


def signed_rank_k(n, alpha=.05):
    pmf = np.array([1.0])
    for rank in range(1, n+1):
        nxt = np.zeros(len(pmf)+rank, dtype=float)
        nxt[:len(pmf)] += .5*pmf
        nxt[rank:rank+len(pmf)] += .5*pmf
        pmf = nxt
    if abs(float(pmf.sum())-1.0) > 1e-12:
        raise AssertionError(f'Signed-rank PMF mass error for n={n}')
    cdf = np.cumsum(pmf)
    valid = np.flatnonzero(cdf <= alpha/2 + 1e-15)
    return (int(valid[-1]) if len(valid) else None), pmf


def signed_rank_interval_batch(means, k):
    reps, n = means.shape
    if k is None:
        return np.full(reps, -np.inf), np.full(reps, np.inf), np.zeros(reps, dtype=bool)
    i, j = np.triu_indices(n)
    walsh = (means[:, i] + means[:, j]) / 2.0
    lower_order, upper_order = k, walsh.shape[1]-1-k
    part = np.partition(walsh, (lower_order, upper_order), axis=1)
    lower, upper = part[:, lower_order], part[:, upper_order]
    return lower, upper, np.ones(reps, dtype=bool)


def verify_signed_rank_dp():
    sys.path.insert(0, str(REF / 'scripts'))
    import heat_effects
    for n in (5,6,9,10):
        k, _ = signed_rank_k(n)
        sample = np.array([0.173*i + 0.013*i*i for i in range(1,n+1)], dtype=float)
        walsh = np.sort(np.array([(a+b)/2 for ii,a in enumerate(sample) for b in sample[ii:]]))
        if k is None:
            expected = [None,None]
        else:
            expected = [float(walsh[k]), float(walsh[-1-k])]
        actual,_ = heat_effects.walsh_interval(sample,.05)
        if expected != actual:
            raise AssertionError(f'DP critical/order-statistic parity failed at n={n}: {expected} vs {actual}')


def ar1_var_of_mean(m, phi):
    lags = np.arange(1,m,dtype=float)
    return float((m + 2.0*np.sum((m-lags)*phi**lags))/(m*m))


def frame_noise_batch(batch, n, m, marginal_sd, phi, rng):
    out = np.empty((batch,n,m), dtype=float)
    out[:,:,0] = marginal_sd*rng.normal(size=(batch,n))
    step_sd = marginal_sd*np.sqrt(1.0-phi**2)
    for j in range(1,m):
        out[:,:,j] = phi*out[:,:,j-1] + step_sd*rng.normal(size=(batch,n))
    return out


def infer_batch(n, pilot_sd, reps, rng, campaign=False, batch_size=32, effects=D_EFFECTS):
    v = ar1_var_of_mean(M_FRAMES, PHI)
    u_sd = pilot_sd*np.sqrt(1.0-v)
    out = {d:{method:{'reject':[], 'coverage':[], 'width':[], 'finite':[]} 
              for method in ('paired_t','signed_rank','frame_iid_t')} for d in effects}
    done = 0
    while done < reps:
        b = min(batch_size,reps-done)
        e = frame_noise_batch(b,n,M_FRAMES,pilot_sd,PHI,rng)
        if campaign:
            n_campaigns = int(np.ceil(n/5))
            g = rng.normal(size=(b,n_campaigns))
            z = rng.normal(size=(b,n))
            u = u_sd*(np.sqrt(.5)*g[:,np.arange(n)//5] + np.sqrt(.5)*z)
        else:
            u = u_sd*rng.normal(size=(b,n))
        d0 = u[:,:,None] + e
        mean0 = d0.mean(axis=2)
        # Exact rank-sum DP interval for location; all effect shifts reuse it by equivariance.
        k,_ = signed_rank_k(n)
        low0, high0, finite = signed_rank_interval_batch(mean0,k)
        cov_sr = (~finite) | ((low0<=0)&(high0>=0))
        width_sr = np.where(finite, high0-low0, np.inf)
        # paired-t baseline interval coverage/width, also location-shift equivariant.
        sd_heat = mean0.std(axis=1,ddof=1)
        tcrit_heat = student_t.ppf(.975,n-1)
        half_heat = tcrit_heat*sd_heat/np.sqrt(n)
        cov_t = np.abs(mean0.mean(axis=1)) <= half_heat
        width_t = 2.0*half_heat
        # Deliberately invalid frame-IID interval: it ignores within-heat AR(1) dependence.
        flat = d0.reshape(b,n*M_FRAMES)
        sd_frame = flat.std(axis=1,ddof=1)
        tcrit_frame = student_t.ppf(.975,n*M_FRAMES-1)
        half_frame = tcrit_frame*sd_frame/np.sqrt(n*M_FRAMES)
        cov_frame = np.abs(flat.mean(axis=1)) <= half_frame
        width_frame = 2.0*half_frame
        for d in effects:
            shifted_mean = mean0-d
            paired_tstat = shifted_mean.mean(axis=1)/(sd_heat/np.sqrt(n))
            reject_t = np.abs(paired_tstat) > tcrit_heat
            shifted_frame = flat-d
            frame_tstat = shifted_frame.mean(axis=1)/(sd_frame/np.sqrt(n*M_FRAMES))
            reject_frame = np.abs(frame_tstat) > tcrit_frame
            if k is None:
                reject_sr = np.zeros(b,dtype=bool)
            else:
                reject_sr = (low0-d>0) | (high0-d<0)
            out[d]['paired_t']['reject'].extend(reject_t.tolist())
            out[d]['paired_t']['coverage'].extend(cov_t.tolist())
            out[d]['paired_t']['width'].extend(width_t.tolist())
            out[d]['paired_t']['finite'].extend([True]*b)
            out[d]['signed_rank']['reject'].extend(reject_sr.tolist())
            out[d]['signed_rank']['coverage'].extend(cov_sr.tolist())
            out[d]['signed_rank']['width'].extend(width_sr.tolist())
            out[d]['signed_rank']['finite'].extend(finite.tolist())
            out[d]['frame_iid_t']['reject'].extend(reject_frame.tolist())
            out[d]['frame_iid_t']['coverage'].extend(cov_frame.tolist())
            out[d]['frame_iid_t']['width'].extend(width_frame.tolist())
            out[d]['frame_iid_t']['finite'].extend([True]*b)
        done += b
    rows=[]
    for d in effects:
        for method,vals in out[d].items():
            rej=np.asarray(vals['reject'],dtype=bool)
            cov=np.asarray(vals['coverage'],dtype=bool)
            widths=np.asarray(vals['width'],dtype=float)
            finite=np.asarray(vals['finite'],dtype=bool)
            wr=widths[finite]
            rows.append(dict(n_heats=n,effect_d=d,method=method,repetitions=reps,
                rejection_rate=float(rej.mean()),rejection_mcse=float(np.sqrt(rej.mean()*(1-rej.mean())/reps)),
                coverage=float(cov.mean()),coverage_mcse=float(np.sqrt(cov.mean()*(1-cov.mean())/reps)),
                median_interval_width=float(np.median(wr)) if len(wr) else None,
                finite_interval_fraction=float(finite.mean()),
                dgp='campaign_clustered_null' if campaign else 'independent_heat_location'))
    return rows


def pilot_sds():
    path = ROOT / 'jpc_research' / 'results' / 'direction_a_step2' / 'per_heat.csv'
    rows = [r for r in csv.DictReader(path.open(encoding='utf-8')) if r['protocol']=='fixed30_all10']
    out={}
    for gas in step2.SPECIES:
        d=np.array([float(r['arx_oes'])-float(r['arx']) for r in rows if r['species']==gas],dtype=float)
        out[gas]=float(np.std(d,ddof=1))
        if out[gas] <= 0 or not np.isfinite(out[gas]):
            raise AssertionError(f'Invalid pilot SD for {gas}')
    return out


def simulate_inference(n_values,reps,seed):
    verify_signed_rank_dp()
    pilots=pilot_sds()
    rng=np.random.default_rng(seed)
    rows=[]
    for gas,pilot in pilots.items():
        for n in n_values:
            independent=infer_batch(n,pilot,reps,rng,campaign=False)
            for r in independent:
                r.update(species=gas,pilot_sd=pilot,phi=PHI,frames_per_heat=M_FRAMES)
            rows.extend(independent)
            if n in (10,50):
                clustered=infer_batch(n,pilot,reps,rng,campaign=True,effects=(0.0,))
                for r in clustered:
                    r.update(species=gas,pilot_sd=pilot,phi=PHI,frames_per_heat=M_FRAMES)
                rows.extend(clustered)
            print(f'Inference calibration {gas} n={n} complete',flush=True)
    return rows,pilots


def make_plots(learning_summary,inference_rows,outdir):
    fig,axes=plt.subplots(2,2,figsize=(13,9),sharex=True,constrained_layout=True)
    ns=sorted({int(r['n_heats']) for r in learning_summary})
    for i,split in enumerate(('loho','random_frame_10fold')):
        for j,fp in enumerate(('off','on')):
            ax=axes[i,j]
            for n in ns:
                rs=[r for r in learning_summary if r['split']==split and r['fingerprint']==fp
                    and r['n_heats']==n and r['augmented_model']==('brightness_only' if fp=='off' else 'brightness_plus_synthetic_fingerprint')]
                rs=sorted(rs,key=lambda x:float(x['theta']))
                ax.errorbar([float(r['theta']) for r in rs],[float(r['mean_delta']) for r in rs],
                    yerr=[float(r['mcse_delta']) for r in rs],marker='o',capsize=2,label=f'n={n}')
            ax.axhline(0,color='black',lw=1)
            ax.set_title(f'{split}; synthetic fingerprints {fp}')
            ax.set_ylabel('ΔMAE: augmented − base')
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
    for ax in axes[-1,:]: ax.set_xlabel('Injected brightness coefficient θ')
    fig.suptitle('Semi-synthetic incremental learning (MCSE bars)')
    fig.savefig(outdir/'learning_sim.png',dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True,constrained_layout=True)
    for ax,gas in zip(axes,step2.SPECIES):
        rr=[r for r in inference_rows if r['species']==gas and r['dgp']=='independent_heat_location' and abs(float(r['effect_d'])-.2)<1e-12]
        for method in ('paired_t','signed_rank','frame_iid_t'):
            z=sorted([r for r in rr if r['method']==method],key=lambda x:int(x['n_heats']))
            ax.errorbar([int(r['n_heats']) for r in z],[float(r['rejection_rate']) for r in z],
                yerr=[float(r['rejection_mcse']) for r in z],marker='o',capsize=2,label=method)
        ax.axhline(.05,color='black',lw=1,ls='--')
        ax.set_title(f'{gas}; true mean improvement d=0.2')
        ax.set_xlabel('Independent heats n')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel('Rejection / power (95% two-sided)')
    fig.suptitle('Paired-inference calibration; frame-IID is an invalid simulation-only comparator')
    fig.savefig(outdir/'inference_sim.png',dpi=180)
    plt.close(fig)


def run(smoke=False):
    outdir=OUT/'_smoke' if smoke else OUT
    outdir.mkdir(parents=True,exist_ok=True)
    n_values=(5,10) if smoke else N_DEFAULT
    r_learn=3 if smoke else REPS_LEARN
    r_infer=20 if smoke else REPS_INFER
    learning_raw,learning_summary,template_meta=simulate_learning(n_values,r_learn,SEED_LEARN)
    inference_rows,pilots=simulate_inference(n_values,r_infer,SEED_INFER)
    write_csv(outdir/'learning_replicates.csv',learning_raw)
    write_csv(outdir/'learning_sim.csv',learning_summary)
    write_csv(outdir/'inference_sim.csv',inference_rows)
    make_plots(learning_summary,inference_rows,outdir)
    meta=dict(learning_seed=SEED_LEARN,inference_seed=SEED_INFER,
        learning_repetitions=r_learn,inference_repetitions=r_infer,
        n_values=n_values,theta_values=THETAS,d_effects=D_EFFECTS,
        fingerprint_features=12,fingerprint_description='Synthetic, independent per heat and held fixed within heat; not measured spectrum or furnace ID.',
        dgp_template=template_meta, pilot_sd_by_gas=pilots,
        ar1=dict(phi=PHI,frames_per_heat=M_FRAMES,learning_noise_sd=1.5),
        signed_rank_dp_verified_against_bruteforce_n=(5,6,9,10),
        interpretation=['P(learned ΔMAE<0) is not a type-I error rate.',
            'Frame-IID method appears only as a simulation anti-example; no frame-level iid test is performed on real data.',
            'The semi-synthetic learning experiment reuses ten BOF feature templates and is not external validation.',
            'The stylized DGP and pilot SD do not prescribe a real-study margin or recruitment target.'],
        scenario='smoke test only; not official results' if smoke else 'full prespecified simulation results')
    (outdir/'simulation_metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Saved simulation outputs to',outdir,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true',help='Tiny separate smoke run; does not write official outputs.')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(smoke=args.smoke)
