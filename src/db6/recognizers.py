"""Source-only scaling and blocked calibration LDA DA / RI DA.

Pure array API; test features/labels never enter fit_recognizer. Real fitting is
disabled unless both execution flags are explicitly enabled in a future config.
"""
from dataclasses import dataclass
from pathlib import Path
import importlib.util
import numpy as np
from src.db6.indices import LABELS, REPS, CHANNELS, identity, expected_sources, validate_rows, assert_disjoint

from src.core import metric_definitions as metrics
GRID = (0., .2, .4, .6, .8, 1.)

@dataclass(frozen=True)
class WindowBatch:
    session: str
    x: np.ndarray
    rows: np.ndarray

def extract_td5(emg, rows):
    """In-memory extraction only; caller must load only an authorized recording.

    Does not filter, demean, rectify, normalize, or read any files. No real EMG
    is passed here in v0.3 verification. Rows must refer to published samples.
    """
    wave = metrics.matrix(emg)
    a = np.asarray(rows)
    if wave.shape[1] != 16 or a.ndim != 2 or a.shape[1] != 5 or a.dtype.kind not in 'iu' or len(a) == 0:
        raise ValueError('Expected 16-channel recording and integer window rows')
    kept = wave[:, CHANNELS]
    if np.any(np.ptp(kept, axis=0) == 0):
        raise ValueError('Constant retained hardware channel: exclude whole session')
    if np.any(a[:, 0] < 0) or np.any(a[:, 1] > len(wave)) or np.any(a[:, 1]-a[:, 0] != 500):
        raise ValueError('Invalid window bounds')
    return np.vstack([metrics.td5(kept[start:stop]) for start, stop in a[:, :2]])

def _validate(sources, calibration, blocks, synthetic):
    target = calibration.session
    expected = expected_sources(target)
    if len(sources) != len(expected) or {b.session for b in sources} != set(expected):
        raise ValueError('Sources must be exactly the eligible earlier days of the target subject')
    reps = np.unique(calibration.rows[:, 3])
    if len(reps) != 1 or reps[0] not in REPS or len(blocks) != 2:
        raise ValueError('Need one full calibration repetition and two halves')
    for b in sources:
        validate_rows(b.rows, REPS)
    validate_rows(calibration.rows, reps)
    dim = metrics.matrix(calibration.x).shape[1]
    if not synthetic and dim != 70:
        raise ValueError('Real TD5 input must have 70 unscaled features')
    for b in [*sources, calibration, *blocks]:
        x = metrics.matrix(b.x)
        if len(x) != len(b.rows) or x.shape[1] != dim:
            raise ValueError('Feature/index dimensions differ')
    # Halves must be the exact prescribed subsets of full calibration, including
    # feature values, so an independently normalized block cannot enter silently.
    for block, b in enumerate(blocks):
        if b.session != target:
            raise ValueError('Calibration halves from different session')
        validate_rows(b.rows, reps, block)
        for c in LABELS:
            full_rows = calibration.rows[calibration.rows[:, 2] == c]
            start = full_rows[:, 0].min() + 1000*block
            if b.rows[b.rows[:, 2] == c, 0].min() != start:
                raise ValueError('Half not at prescribed central segment position')
        lookup = {tuple(row[:4]): i for i, row in enumerate(calibration.rows)}
        for row, x in zip(b.rows, b.x):
            i = lookup.get(tuple(row[:4]))
            if i is None or not np.array_equal(x, calibration.x[i]):
                raise ValueError('Half features do not match full-calibration raw features')
    assert_disjoint(blocks[0].rows, blocks[1].rows)

def class_stats(x, y):
    means, covs = [], []
    if set(np.unique(y)) != set(LABELS):
        raise ValueError('Need all seven active classes')
    for c in LABELS:
        a = x[y == c]
        means.append(a.mean(axis=0))
        covs.append(metrics.covariance(a))
    return np.asarray(means), np.asarray(covs)

def select_sources(candidates, target_means, anchor, rho=.1):
    """Classwise RI; stable exact ties resolved by earliest day then trial."""
    names = sorted(candidates, key=identity)
    means, covs, selected, distances = [], [], {}, {}
    for i, c in enumerate(LABELS):
        ds = [metrics.half_mahalanobis(candidates[n][0][i]-target_means[i],
              metrics.regularize(candidates[n][1][i], anchor, rho)) for n in names]
        winner = names[int(np.argmin(ds))]
        means.append(candidates[winner][0][i])
        covs.append(candidates[winner][1][i])
        selected[c] = winner
        distances[c] = dict(zip(names, ds))
    return (np.asarray(means), np.asarray(covs)), selected, distances

def parameters(source_stats, target_stats, tau, lam, anchor, rho=.1):
    if not (0 <= tau <= 1 and 0 <= lam <= 1):
        raise ValueError('Adaptation parameters outside [0,1]')
    sm, sc = source_stats
    tm, tc = target_stats
    means = (1-tau)*sm + tau*tm
    cov = metrics.regularize(np.mean((1-lam)*sc + lam*tc, axis=0), anchor, rho)
    chol = np.linalg.cholesky(cov)
    weights = np.linalg.solve(chol.T, np.linalg.solve(chol, means.T))
    intercept = -.5*np.sum(means*weights.T, axis=1) + np.log(1/len(LABELS))
    return means, cov, weights, intercept

def _predict_scaled(x, params):
    return np.asarray(LABELS)[np.argmax(x @ params[2] + params[3], axis=1)]

def balanced_error(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    if y.ndim != 1 or pred.shape != y.shape or set(np.unique(y)) != set(LABELS) or not set(np.unique(pred)) <= set(LABELS):
        raise ValueError('Balanced error requires all seven true classes and valid predictions')
    return float(np.mean([np.mean(pred[y == c] != c) for c in LABELS]))

@dataclass
class FittedRecognizer:
    method: str
    scaling: dict
    params: tuple
    audit: dict

    def predict(self, unscaled_features):
        return _predict_scaled(metrics.apply_scaling(unscaled_features, self.scaling), self.params)

def fit_recognizer(sources, calibration, blocks, method, *, config=None, synthetic=False):
    """Fit from historical sources + one calibration repetition ONLY.

    synthetic=True is solely a test fixture declaration, not a data provenance
    detector. Production code must never use it for actual DB6 data.
    """
    if not synthetic and not (config and config.get('execution_enabled') is True and config.get('model_training_enabled') is True):
        raise PermissionError('Real model fitting disabled by current execution configuration')
    if method not in ('LDA_DA', 'RI_DA'):
        raise ValueError('Unknown recognizer')
    if config is not None:
        if config.get('adaptation_grid') != list(GRID) or config.get('covariance', {}).get('rho') != .1:
            raise ValueError('This implementation is locked to the v0.2 grid and rho')
    sources = sorted(sources, key=lambda b: identity(b.session))
    _validate(sources, calibration, blocks, synthetic)
    source_x = np.vstack([b.x for b in sources])
    source_y = np.concatenate([b.rows[:, 2] for b in sources])
    scaling = metrics.source_scaling(source_x)
    z = metrics.apply_scaling(source_x, scaling)
    pooled = class_stats(z, source_y)
    anchor = max(float(np.trace(pooled[1].mean(axis=0))/z.shape[1]), 1e-12)
    candidates = {b.session: class_stats(metrics.apply_scaling(b.x, scaling), b.rows[:, 2]) for b in sources}
    fold_errors, fold_audit = [], []
    for train_id in (0, 1):
        train, val = blocks[train_id], blocks[1-train_id]
        train_stats = class_stats(metrics.apply_scaling(train.x, scaling), train.rows[:, 2])
        selected, distances = {}, {}
        src = pooled
        if method == 'RI_DA':
            src, selected, distances = select_sources(candidates, train_stats[0], anchor)
        zv = metrics.apply_scaling(val.x, scaling)
        errors = [balanced_error(val.rows[:, 2], _predict_scaled(zv, parameters(src, train_stats, tau, lam, anchor)))
                  for tau in GRID for lam in GRID]
        fold_errors.append(errors)
        fold_audit.append(dict(training_block=train_id, validation_block=1-train_id,
                               selected_sources=selected, selection_RI=distances))
    avg = np.mean(fold_errors, axis=0)
    # Grid enumerated tau then lambda in ascending order: argmin implements exact ties.
    best = int(np.argmin(avg))
    tau, lam = GRID[best//len(GRID)], GRID[best % len(GRID)]
    full_z = metrics.apply_scaling(calibration.x, scaling)
    full_stats = class_stats(full_z, calibration.rows[:, 2])
    selected, distances, final_source = {}, {}, pooled
    if method == 'RI_DA':
        final_source, selected, distances = select_sources(candidates, full_stats[0], anchor)
    final = parameters(final_source, full_stats, tau, lam, anchor)
    metric_values = metrics.ri_si({c: z[source_y == c] for c in LABELS},
                                 {c: full_z[calibration.rows[:, 2] == c] for c in LABELS})
    metric_values['ri_per_class'] = metric_values['ri_per_class'].tolist()
    metric_values['log1p_ri_mean'] = float(np.log1p(metric_values['ri_mean']))
    metric_values['log1p_si_source'] = float(np.log1p(metric_values['si_source']))
    metric_values['log1p_si_target_reg'] = float(np.log1p(metric_values['si_target_reg']))
    audit = dict(method=method, synthetic=synthetic, source_sessions=[b.session for b in sources],
                 target_session=calibration.session, calibration_repetition=int(calibration.rows[0, 3]),
                 source_rows=len(source_x), calibration_rows=len(calibration.x), source_anchor=anchor,
                 retained_dimensions=z.shape[1], retained_feature_indices=np.flatnonzero(scaling['keep']).tolist(),
                 covariance_condition_number=float(np.linalg.cond(final[1])), tau=tau, lam=lam,
                 folds=fold_audit, selected_sources=selected, selection_RI=distances,
                 grid=[dict(tau=t, lam=l, fold_errors=[float(e[i]) for e in fold_errors], mean_error=float(avg[i]))
                       for i, (t, l) in enumerate((t, l) for t in GRID for l in GRID)],
                 calibration_metrics=metric_values, test_data_used_for_fit=False)
    return FittedRecognizer(method, scaling, final, audit)
