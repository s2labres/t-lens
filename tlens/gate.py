"""The T-Lens score, its calibrated threshold, and per-call explanations."""
import numpy as np


def standardize(v, ref):
    """z-score v by the mean and standard deviation of v[ref]; missing values get 0 (the reference mean)."""
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    m = ref & ok
    return np.where(ok, (v - v[m].mean()) / v[m].std(), 0.0)


def score(u, a, entropy, calibration):
    """s = z(u) + z(a) + z(e), standardized on calibration calls to tool-required requests."""
    return standardize(u, calibration) + standardize(a, calibration) + standardize(entropy, calibration)


def threshold(scores, target=0.05):
    """Threshold that blocks a share `target` of the given (calibration) scores: block when score > threshold."""
    s = np.sort(np.asarray(scores, float)[np.isfinite(scores)])[::-1]
    k = int(np.floor(target * len(s)))
    return float(s[k]) if k < len(s) else -np.inf


def block(scores, t):
    s = np.asarray(scores, float)
    return np.isfinite(s) & (s > t)


def percentile(values, reference):
    """Percentile of each value among the reference values."""
    ref = np.sort(np.asarray(reference, float)[np.isfinite(reference)])
    return np.searchsorted(ref, np.asarray(values, float), side='left') / len(ref)


def reasons(parts, calibration, top=0.05):
    """Name a part as a reason when it is in its top `top` share among calibration calls.

    parts: dict name -> per-call values (components and U-Space categories).
    Returns dict name -> boolean array."""
    out = {}
    for name, v in parts.items():
        v = np.where(np.isfinite(v), v, -np.inf)
        ref = v[calibration & np.isfinite(v)]
        out[name] = v > np.quantile(ref, 1 - top)
    return out
