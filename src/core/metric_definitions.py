"""v0.2 pure TD5/RI/SI definitions; no files, classifiers or real-data execution."""
import numpy as np

FEATURE_ORDER = ('MAV', 'WL', 'VAR', 'SSC', 'ZC')

def matrix(x, min_rows=1):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < min_rows or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError('Expected a finite sample-by-dimension matrix')
    return x

def td5(wave):
    """One sample-by-channel window; channel-major MAV,WL,VAR,SSC,ZC."""
    x = matrix(wave, 3)
    mav = np.abs(x).mean(axis=0)
    wl = np.abs(np.diff(x, axis=0)).sum(axis=0)
    var = x.var(axis=0, ddof=1)
    # Compare signs instead of multiplying to avoid overflow in products.
    left, right = x[1:-1] - x[:-2], x[1:-1] - x[2:]
    ssc = (((left > 0) & (right > 0)) | ((left < 0) & (right < 0))).sum(axis=0)
    zc = (((x[:-1] < 0) & (x[1:] > 0)) | ((x[:-1] > 0) & (x[1:] < 0))).sum(axis=0)
    result = np.stack([mav, wl, var, ssc, zc], axis=1).ravel()
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite feature result')
    return result

def source_scaling(source):
    x = matrix(source, 2)
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    keep = sd > 0
    if not keep.any() or not np.isfinite(sd).all():
        raise ValueError('Degenerate source scaling')
    return dict(mean=mean, sd=sd, keep=keep)

def apply_scaling(x, stats):
    x = matrix(x)
    if x.shape[1] != len(stats['mean']):
        raise ValueError('Feature dimensions differ')
    k = stats['keep']
    z = (x[:, k] - stats['mean'][k]) / stats['sd'][k]
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite transformed features')
    return z

def covariance(x):
    x = matrix(x, 2)
    d = x - x.mean(axis=0)
    return d.T @ d / (len(x) - 1)

def regularize(cov, anchor, rho=0.10):
    c = matrix(cov)
    if c.shape[0] != c.shape[1] or not np.isfinite(anchor) or anchor <= 0 or not 0 < rho <= 1:
        raise ValueError('Invalid covariance regularization')
    c = (c + c.T) / 2
    r = (1-rho)*c + rho*anchor*np.eye(len(c))
    np.linalg.cholesky(r)  # Fail explicitly instead of silently using a pseudoinverse.
    return r

def half_mahalanobis(delta, cov):
    delta = np.asarray(delta, dtype=np.float64)
    c = matrix(cov)
    if delta.ndim != 1 or c.shape != (len(delta), len(delta)) or not np.isfinite(delta).all():
        raise ValueError('Invalid distance arguments')
    y = np.linalg.solve(np.linalg.cholesky(c), delta)
    return 0.5*float(np.linalg.norm(y))

def ri_si(source_classes, calibration_classes, rho=0.10):
    """Mappings class label -> standardized rows. Returns raw indices, not predictions."""
    labels = sorted(source_classes)
    if len(labels) < 2 or labels != sorted(calibration_classes):
        raise ValueError('Need matching classes')
    src = [matrix(source_classes[k], 2) for k in labels]
    tar = [matrix(calibration_classes[k], 2) for k in labels]
    dim = src[0].shape[1]
    if any(x.shape[1] != dim for x in src + tar):
        raise ValueError('Feature dimensions differ')
    cs = [covariance(x) for x in src]
    ct = [covariance(x) for x in tar]
    cw = np.mean(cs, axis=0)
    anchor = max(float(np.trace(cw)/dim), 1e-12)
    sw = regularize(cw, anchor, rho)
    ms = [x.mean(axis=0) for x in src]
    mt = [x.mean(axis=0) for x in tar]
    ri = [half_mahalanobis(a-b, regularize(c, anchor, rho)) for a,b,c in zip(ms,mt,cs)]
    si_s, si_t = [], []
    for i, mean in enumerate(mt):
        si_s.append(min(half_mahalanobis(mean-other, sw) for j,other in enumerate(mt) if j!=i))
        st = regularize(ct[i], anchor, rho)
        si_t.append(min(half_mahalanobis(mean-other, st) for j,other in enumerate(mt) if j!=i))
    return dict(labels=labels, ri_per_class=np.array(ri), ri_mean=float(np.mean(ri)),
                si_source=float(np.mean(si_s)), si_target_reg=float(np.mean(si_t)),
                source_anchor=anchor, dimension=dim)
