"""Shared signal transforms and reference configuration for the IST open-loop audit."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
sys.path.insert(0, str(ROOT / 'src'))
from common import DT, SPECIES, load_heats, workbook_dir
import solve_task1 as task1
import solve_task3 as task3

HEATS = tuple(f'h{i:02}' for i in range(1, 11))
REG9 = tuple(h for h in HEATS if h != 'h05')
MODELS = ('hgb_o_only','hgb_o_rates','hgb_o_only_spectra','hgb_process','hgb_process_spectra')
PAIRS = [(0,3),(0,4),(1,3),(2,0),(4,3),(4,0),(2,4)]
SCENARIOS = (
    ('clean', 'Nominal', 1., 1., 0., 0.),
    ('clock_1p5x', '1.5x clock', 1.5, 1., 0., 0.),
    ('clock_2p0x', '2x clock', 2., 1., 0., 0.),
    ('o2_gain_1p30', '+30% oxygen', 1., 1.30, 0., 0.),
    ('o2_drift_0p70', '-30% oxygen', 1., .70, 0., 0.),
    ('opt_sat_30', '30% optical saturation', 1., 1., .30, 0.),
    ('opt_sat_60', '60% optical saturation', 1., 1., .60, 0.),
    ('opt_sat_100', 'Full optical saturation', 1., 1., 1., 0.),
    ('opt_drop_50', '50% optical dropout', 1., 1., 0., .50),
)


def checked_leads():
    ref = json.loads((RESULTS / 'reference_inputs.json').read_text(encoding='utf8'))
    actual = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in workbook_dir().glob('Attachment *.xlsb')}
    if actual != ref['input_sha256']:
        raise ValueError('Workbooks missing or SHA-256 mismatch; see data/README.md')
    return ref['leads']


def process_features(t, oxygen, dynamic=False):
    t, oxygen = np.asarray(t), np.asarray(oxygen)
    idx = np.arange(len(t))

    def rate(near_s, far_s):
        near = np.maximum(0, idx-round(near_s/DT))
        far = np.maximum(0, idx-round(far_s/DT))
        return (oxygen[near]-oxygen[far])/np.maximum(DT, t[near]-t[far])

    cols = [t, oxygen, rate(0, 10), rate(0, 30)]
    if dynamic:
        cutoffs = (0, 2, 5, 10, 20, 30, 60)
        cols.extend(rate(a,b) for a,b in zip(cutoffs,cutoffs[1:]))
    return np.column_stack(cols)


def optical_stress(base_feat, t_stress, o_stress, gamma=1., sat_frac=0., drop_frac=0.):
    """Reproduce the archived feature-level saturation and dropout inputs."""
    f = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k,v in base_feat.items()}
    f['t'], f['o'] = t_stress, o_stress
    n = len(f['base']); warmup = 59
    if sat_frac > 0:
        start = warmup + int((1.-sat_frac)*(n-warmup))
        f['clip'][start:] = True
        sat = float(np.log1p(65535.))
        f['enh'][start:, :8] = sat
        f['enh'][start:, 8:16] = 0.
        f['enh'][start:, 16:24] = 1./8.
        f['enh'][start:, 28] = sat
        f['enh'][start:, 29:32] = 0.
        f['base'][start:, :8] = sat
        f['base'][start:, 8:16] = 0.
    if drop_frac > 0:
        start = warmup+int((1.-drop_frac)*(n-warmup))
        f['enh_ok'][start:] = False
        f['base_ok'][start:] = False
    return f


def errors(y, pred, mask):
    if not mask.any() or not np.isfinite(pred[mask]).all():
        raise ValueError('Missing common-support predictions')
    e = pred[mask]-y[mask]
    return dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e**2).mean())),
                coverage=float(mask.mean()), n=int(mask.sum()))


def bootstrap_contrast(deltas, n_boot=10000, seed=2026):
    """Retain bootstrap summaries in reference artifacts, not as primary inference."""
    d = np.asarray(deltas, dtype=float)
    assert d.size > 1 and np.isfinite(d).all()
    lo, hi = np.quantile(np.random.default_rng(seed).choice(d, (n_boot,len(d))).mean(axis=1), [.025,.975])
    w, l = int(sum(d < -1e-12)), int(sum(d > 1e-12))
    return dict(delta_mean=float(d.mean()), delta_median=float(np.median(d)), ci95_low=float(lo), ci95_high=float(hi),
                delta_min=float(d.min()), delta_max=float(d.max()), wins=w, losses=l, ties=int(len(d)-w-l), n_heats=len(d))
