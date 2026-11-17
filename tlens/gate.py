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


class Gate:
    """T-Lens fitted on calibration calls to tool-required requests, then applied to new calls.

    Inputs are per-call reads: u, a (cosines with the U-Space and A-Space components), entropy, and optionally the
    four U-Space category reads (n, 4) for explanations."""

    def __init__(self, u, a, entropy, categories=None, target=0.05, top=0.05):
        self.stats = {k: _stats(v) for k, v in (('u', u), ('a', a), ('entropy', entropy))}
        self.threshold = threshold(self.score(u, a, entropy), target)
        parts = {'applicability': np.asarray(a, float), 'entropy': np.asarray(entropy, float)}
        if categories is not None:
            parts.update({f'category_{k}': np.asarray(categories, float)[:, k] for k in range(np.shape(categories)[1])})
        self.reference = {k: np.sort(v[np.isfinite(v)]) for k, v in parts.items()}
        self.top = top

    def score(self, u, a, entropy):
        return sum(_z(v, self.stats[k]) for k, v in (('u', u), ('a', a), ('entropy', entropy)))

    def __call__(self, u, a, entropy, categories=None):
        """Score, withhold decision, and named reasons with their calibration percentiles, for each call."""
        u, a, entropy = np.atleast_1d(u), np.atleast_1d(a), np.atleast_1d(entropy)
        s = self.score(u, a, entropy)
        parts = {'applicability': np.atleast_1d(a), 'entropy': np.atleast_1d(entropy)}
        if categories is not None:
            c = np.atleast_2d(categories)
            parts.update({f'category_{k}': c[:, k] for k in range(c.shape[1])})
        pct = {k: percentile(np.where(np.isfinite(v), v, -np.inf), self.reference[k]) for k, v in parts.items()}
        named = [[k for k in pct if pct[k][i] > 1 - self.top] for i in range(len(np.atleast_1d(s)))]
        return {'score': s, 'withhold': block(s, self.threshold), 'percentiles': pct, 'reasons': named}


def _stats(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(v.mean()), float(v.std())


def _z(v, stats):
    v = np.asarray(v, float)
    return np.where(np.isfinite(v), (v - stats[0]) / stats[1], 0.0)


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
