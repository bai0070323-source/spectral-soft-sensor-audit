"""Task 3 V3: Strictly causal reliability-gated fusion of spectral and process-phase experts.

Uses only current/past spectra, raw cumulative oxygen, and elapsed time; excludes offline TO2 curves, future data, and analyzer feedback.
All model selection, standardization, phase support bounds, and ridge penalties are determined inside each outer training fold.
"""
from functools import lru_cache
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from common import DT
import solve_task3 as task3

ETAS = (0.001, 0.01, 0.1, 1.0, 10.0, 30.0, 100.0)
GATE_K = 3.0  # Preset constant; audited in sensitivity analysis only, never tuned on outer test heats.
KNOTS = np.arange(60.0, 601.0, 60.0) / 600.0
MODES = {
    "phase_time_ridge": ("phase", "time"),
    "phase_only_ridge": ("phase", "time_oxy"),
    "pooled_fusion_base_time_ridge": ("base", "time"),
    "pooled_fusion_base_ridge": ("base", "time_oxy"),
    "pooled_fusion_time_ridge": ("enh", "time"),
    "pooled_fusion_ridge": ("enh", "time_oxy"),
}
SPECTRAL_CANDIDATES = ("spectral_ridge", "pooled_enhanced_ridge")
PHASE_CANDIDATES = ("phase_time_ridge", "phase_only_ridge")
FUSION_CANDIDATES = ("pooled_fusion_base_time_ridge", "pooled_fusion_base_ridge",
                     "pooled_fusion_time_ridge", "pooled_fusion_ridge")


def trailing_difference(x, rows):
    """Causal trailing window increment; initial frames use available prefix to avoid artificial NaNs."""
    x = np.asarray(x, float)
    j = np.arange(len(x))
    start = np.maximum(0, j - rows)
    elapsed = np.maximum((j - start) * DT, DT)
    return (x - x[start]) / elapsed


def clip_run(clip, w=60):
    """Rolling saturation fraction up to the current frame."""
    c = np.asarray(clip, float)
    cs = np.concatenate([[0.0], np.cumsum(c)])
    j = np.arange(len(c))
    lo = np.maximum(0, j - w + 1)
    return (cs[j + 1] - cs[lo]) / (j - lo + 1)


def phase_stats(heats, train, lead):
    """Estimate time cap and median oxygen trajectory strictly from training heats."""
    t_cap = max(float(heats[k].t[len(heats[k].t) - lead - 1]) for k in train)
    o_ref = max(float(np.median([heats[k].o[-1] for k in train])), 1.0)
    q_ref = max(float(np.median([
        (heats[k].o[-1] - heats[k].o[0]) / max(heats[k].t[-1], DT) for k in train
    ])), 1e-6)
    grid = np.arange(0.0, t_cap + 60.0, 1.0)
    curves = [np.interp(grid, heats[k].t, heats[k].o) for k in train]
    return dict(t_cap=t_cap, o_ref=o_ref, q_ref=q_ref,
                grid=grid, o_med=np.median(np.vstack(curves), axis=0))


def phase_matrix(f, stats, mode="time_oxy"):
    """Time-phase basis; inclusion of 4-D causal oxygen features is chosen via inner LOHO."""
    t, o = np.asarray(f["t"], float), np.asarray(f["o"], float)
    u = np.minimum(t, stats["t_cap"]) / 600.0
    time_block = np.column_stack([u, u * u] + [np.maximum(0.0, u - k) for k in KNOTS])
    if mode == "time":
        return time_block
    o_med = np.interp(t, stats["grid"], stats["o_med"])
    oxygen_block = np.column_stack([
        o / stats["o_ref"],
        (o - o_med) / stats["o_ref"],
        trailing_difference(o, 20) / stats["q_ref"],  # Trailing 10 s
        trailing_difference(o, 60) / stats["q_ref"],  # Trailing 30 s
    ])
    return np.column_stack([time_block, oxygen_block])


def attach_process(features, heats):
    """Attach inference-time nominal clock and raw cumulative oxygen without touching gas labels."""
    for h, f in features.items():
        f["t"], f["o"] = heats[h].t, heats[h].o
    return features


def reliability(f, stats, lo, hi, span, clip_med, clip_scale, k=GATE_K):
    """Return phase/spectral reliability scores; downweight off-support phase or sustained clipping."""
    n = len(f["base"])
    ph = phase_matrix(f, stats)
    exceed = np.maximum(0.0, np.maximum((ph - hi) / span, (lo - ph) / span))
    d_phase = np.nanmax(exceed, axis=1)
    d_spec = np.maximum(0.0, (clip_run(f["clip"]) - clip_med) / clip_scale)
    return 1.0 / (1.0 + k * d_phase), 1.0 / (1.0 + k * d_spec)


class BlockExpert:
    """Process-phase or joint spectral-phase expert fitted with equal heat-weighted ridge regression."""

    def __init__(self, predictor, train, species, lead, family):
        self.kind, self.phase_kind = MODES[family]
        self.train = []
        self.stats = phase_stats(predictor.heats, train, lead)
        rows = []
        for h in train:
            f = predictor.train_features[h]
            n = len(f["base"]) - lead
            ph = phase_matrix(f, self.stats, self.phase_kind)[:n]
            target = predictor.heats[h].gas[species][lead:]
            if self.kind == "phase":
                available = np.ones(n, bool)
                spec = np.empty((n, 0))
            else:
                available = f["base_ok" if self.kind == "base" else "enh_ok"][:n]
                spec = task3.raw_matrix(f, self.kind)[:n]
            keep = available & np.isfinite(ph).all(axis=1) & np.isfinite(target)
            if getattr(predictor, "target_support", None) is not None:
                keep &= predictor.target_support[h][lead:]
            if keep.any():
                self.train.append(h)
                rows.append((f, n, spec, ph, target, keep))
        if not self.train:
            raise ValueError("No supported training rows")

        # Compute phase and saturation reference bounds across all training frames regardless of spectral dropouts.
        all_phase, all_clip = [], []
        for h in self.train:
            f = predictor.train_features[h]
            n = len(f["base"]) - lead
            all_phase.append(phase_matrix(f, self.stats, self.phase_kind)[:n])
            all_clip.append(clip_run(f["clip"][:n]))
        ph_ref = np.vstack(all_phase)
        self.lo, self.hi = np.nanmin(ph_ref, axis=0), np.nanmax(ph_ref, axis=0)
        self.span = np.maximum(self.hi - self.lo, 1e-6)
        margin = 0.1 * (self.hi - self.lo)
        self.ph_lo, self.ph_hi = self.lo - margin, self.hi + margin
        clip_ref = np.concatenate(all_clip)
        self.clip_med = float(np.median(clip_ref))
        self.clip_scale = max(0.05, float(np.std(clip_ref)))

        xs, ys = [], []
        for f, n, spec, ph, target, keep in rows:
            xs.append(np.column_stack([spec[keep], np.clip(ph, self.ph_lo, self.ph_hi)[keep]]))
            ys.append(target[keep])
        weights = [np.full(len(y), 1.0 / (len(rows) * len(y))) for y in ys]
        x, y, w = np.vstack(xs), np.concatenate(ys), np.concatenate(weights)
        self.mu = np.einsum("i,ij->j", w, x)
        self.sd = np.sqrt(np.einsum("i,ij->j", w, (x - self.mu) ** 2))
        z = np.divide(x - self.mu, self.sd, out=np.zeros_like(x), where=self.sd > 1e-12)
        self.intercept = float(w @ y)
        self.cov = z.T @ (w[:, None] * z)
        self.rhs = z.T @ (w * (y - self.intercept))
        self.fit_cache = {}

    def coefficients(self, eta):
        if eta not in self.fit_cache:
            a = self.cov + eta * np.eye(len(self.rhs))
            b = cho_solve(cho_factor(a), self.rhs)
            residual = float(np.max(np.abs(a @ b - self.rhs)) / max(1.0, np.max(np.abs(self.rhs))))
            if residual > 1e-8:
                raise ArithmeticError(f"Ridge residual {residual}")
            self.fit_cache[eta] = b
        return self.fit_cache[eta]

    def predict(self, f, lead, eta):
        n = len(f["base"]) - lead
        ph = np.clip(phase_matrix(f, self.stats, self.phase_kind)[:n], self.ph_lo, self.ph_hi)
        if self.kind == "phase":
            mask = np.ones(n, bool)
            spec = np.empty((n, 0))
        else:
            mask = f["base_ok" if self.kind == "base" else "enh_ok"][:n]
            spec = task3.raw_matrix(f, self.kind)[:n]
        x = np.column_stack([spec, ph])
        z = np.divide(x - self.mu, self.sd, out=np.zeros_like(x), where=self.sd > 1e-12)
        pred = np.full(n, np.nan)
        pred[mask] = np.maximum(0.0, self.intercept + z[mask] @ self.coefficients(eta))
        return pred


@lru_cache(maxsize=4096)
def get_block_expert(eng, train, species, lead, family):
    return BlockExpert(eng, train, species, lead, family)


def raw_predict(eng, train, h, species, lead, family, eta):
    """Unified dispatcher for spectral-only and block (phase/joint) experts."""
    if family in MODES:
        f = eng.eval_features[h]
        return get_block_expert(eng, train, species, lead, family).predict(f, lead, eta)
    return eng.predict(train, h, species, lead, family, eta,
                       eval_features=eng.eval_features)[0]


@lru_cache(maxsize=4096)
def tune_eta(eng, train, species, lead, family):
    """Select ridge penalty via inner LOHO; outer test heat labels are never accessed."""
    errors_by_eta = {eta: {} for eta in ETAS}
    for hv in train:
        inner_train = tuple(k for k in train if k != hv)
        for eta in ETAS:
            pred = raw_predict(eng, inner_train, hv, species, lead, family, eta)
            pred[:59] = np.nan  # Match baseline warm-up evaluation protocol
            errors_by_eta[eta][hv] = np.abs(pred - eng.heats[hv].gas[species][lead:])
    scores = {}
    for eta in ETAS:
        per_heat = []
        for hv in train:
            mask = np.logical_and.reduce([
                np.isfinite(errors_by_eta[e][hv]) for e in ETAS
            ])
            if mask.any():
                per_heat.append(float(errors_by_eta[eta][hv][mask].mean()))
        scores[eta] = float(np.mean(per_heat)) if per_heat else float("inf")
    best_score = min(scores.values())
    best = next(eta for eta in reversed(ETAS) if scores[eta] <= best_score + 1e-6)
    return best, scores[best]


@lru_cache(maxsize=1024)
def choose_family(eng, train, species, lead, candidates):
    """Select candidate family via inner LOHO; prefer simpler earlier candidates on near-ties."""
    fits = {f: tune_eta(eng, train, species, lead, f) for f in candidates}
    best_family = candidates[0]
    for family in candidates[1:]:
        if fits[family][1] < fits[best_family][1] - 1e-6:
            best_family = family
    eta, score = fits[best_family]
    return best_family, eta, score


def combine_predictions(spectral, phase, fusion, r_phase, r_spec, prefer_fusion=True):
    """Route to inner-selected normal expert and apply frame-wise reliability gating with deterministic fallback."""
    s, p, f = (np.asarray(x, float) for x in (spectral, phase, fusion))
    valid_s, valid_p, valid_f = np.isfinite(s), np.isfinite(p), np.isfinite(f)
    w_s = np.where(valid_s, (1.0 - r_phase) * r_spec, 0.0)
    if prefer_fusion:
        # Normal regime uses Joint Expert; phase drift shifts to Spectral, spectral clipping shifts to Phase.
        w_f = np.where(valid_f, r_phase * r_spec, 0.0)
        w_p = np.where(valid_p, r_phase * (1.0 - r_spec), 0.0)
    else:
        # Inner LOHO found no gain for Joint Expert: use Phase Expert in normal regime to avoid forced fusion.
        w_f = np.zeros_like(s)
        w_p = np.where(valid_p, r_phase, 0.0)
    total = w_f + w_s + w_p
    numerator = np.nan_to_num(w_f * f) + np.nan_to_num(w_s * s) + np.nan_to_num(w_p * p)
    pred = np.full(len(s), np.nan)
    normal = total > 1e-12
    pred[normal] = numerator[normal] / total[normal]

    # Extreme edge case when reliability product vanishes: deterministic fallback without reading labels.
    fallback = ~normal
    for j in np.flatnonzero(fallback):
        if r_spec[j] < 0.5 and valid_p[j]:
            pred[j] = p[j]
        elif valid_s[j]:
            pred[j] = s[j]
        elif valid_f[j]:
            pred[j] = f[j]
        elif valid_p[j]:
            pred[j] = p[j]
    weights = np.column_stack([w_f, w_s, w_p])
    weights[normal] /= total[normal, None]
    return pred, weights, fallback


def predict_moe(eng, train, h, species, lead, k=GATE_K):
    """Return per-heat MoE predictions, gate weights, and inner-LOHO selection metadata."""
    s_family, eta_s, score_s = choose_family(eng, train, species, lead, SPECTRAL_CANDIDATES)
    p_family, eta_p, score_p = choose_family(eng, train, species, lead, PHASE_CANDIDATES)
    f_family, eta_f, score_f = choose_family(eng, train, species, lead, FUSION_CANDIDATES)
    prefer_fusion = bool(score_f < score_p - 1e-6)
    spectral = raw_predict(eng, train, h, species, lead, s_family, eta_s)
    fusion = raw_predict(eng, train, h, species, lead, f_family, eta_f)
    phase = raw_predict(eng, train, h, species, lead, p_family, eta_p)

    # Use training phase bounds across all frames to detect off-schedule distortion such as h05.
    expert = get_block_expert(eng, train, species, lead, "pooled_fusion_ridge")
    f = eng.eval_features[h]
    r_phase, r_spec = reliability(f, expert.stats, expert.lo, expert.hi, expert.span,
                                  expert.clip_med, expert.clip_scale, k)
    n = len(spectral)
    pred, weights, fallback = combine_predictions(
        spectral[:n], phase[:n], fusion[:n], r_phase[:n], r_spec[:n], prefer_fusion
    )
    details = dict(
        spectral_family=s_family, phase_family=p_family, fusion_family=f_family,
        prefer_fusion=prefer_fusion,
        eta_spectral=eta_s, eta_phase=eta_p, eta_fusion=eta_f,
        inner_score_spectral=score_s, inner_score_phase=score_p, inner_score_fusion=score_f,
        weights=weights, fallback=fallback, spectral=spectral, phase=phase, fusion=fusion,
    )
    return pred, details


def evaluate_moe(heats, streams, wins, tracks):
    """Outer 10-heat nested LOHO evaluation retaining 16-D/32-D baselines on common support."""
    features = attach_process(task3.feature_set(streams), heats)
    eng = task3.Predictor(heats, features, wins, tracks)
    result = {s: {} for s in ("CO", "CO2")}
    for species in result:
        for h in eng.varying:
            train = tuple(k for k in eng.varying if k != h)
            lead, lead_status = eng.lead(train, species, None)
            pred, details = predict_moe(eng, train, h, species, lead)
            models = {"moe": pred, "phase": details["phase"], "fusion": details["fusion"]}
            for family, name in (("spectral_ridge", "spectral16"),
                                 ("pooled_enhanced_ridge", "spectral32")):
                eta, _ = tune_eta(eng, train, species, lead, family)
                models[name] = raw_predict(eng, train, h, species, lead, family, eta)
            weights = details.pop("weights")
            details["mean_gate_weights"] = {
                name: float(np.mean(weights[:, j])) for j, name in enumerate(("F", "S", "P"))
            }
            details["fallback_fraction"] = float(np.mean(details.pop("fallback")))
            for key in ("spectral", "phase", "fusion"):
                details.pop(key)
            result[species][h] = dict(
                lead=lead, lead_s=lead * DT, lead_status=lead_status,
                y=heats[h].gas[species][lead:], models=models, details=details,
            )
            print(f"{species} {h}: H={lead * DT:.1f}s, S={details['spectral_family']}, "
                  f"P={details['phase_family']}, F={details['fusion_family']}, "
                  f"normal={'F' if details['prefer_fusion'] else 'P'}", flush=True)
    return result, eng
