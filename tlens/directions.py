"""Directions read by T-Lens: the seed direction and its split into U-Space, A-Space and residual components."""
import numpy as np

SEED_POSITIVE = ['irrelevant', 'unrelated', 'unsupported', 'unavailable', 'inappropriate', 'mismatch']
SEED_NEGATIVE = ['relevant', 'related', 'supported', 'available', 'appropriate', 'match']


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def word_directions(unembedding_rows, lens):
    """Jacobian-lens direction of each word: its unembedding row (already scaled by the final normalization gain)
    mapped through the transposed mean Jacobian of the lens at the readout layer, normalized."""
    return unit(np.asarray(unembedding_rows, float) @ np.asarray(lens, float))


def seed_direction(positive, negative):
    """d = n(mu+ - mu-), with mu+- the normalized mean of the normalized word directions (Equation 1)."""
    return unit(unit(unit(positive).mean(0)) - unit(unit(negative).mean(0)))


def antonym_axes(word_vec, pairs):
    """One axis per WordNet antonym pair: the normalized difference of the two words' directions."""
    return unit(np.stack([word_vec[a] - word_vec[b] for a, b in pairs]))


def split(d, uspace_axes, candidate_axes, n_concepts=10):
    """Split the seed direction into three orthogonal components.

    uspace_axes: (k, dim) U-Space directions (one per uncertainty category).
    candidate_axes: (m, dim) antonym axes, excluding the seed pairs.
    Returns unit directions d_U, d_A, d_X, their weights in d, and the indices of the selected axes."""
    from sklearn.linear_model import OrthogonalMatchingPursuit
    d = unit(np.asarray(d, float))
    Q = np.linalg.qr(np.asarray(uspace_axes, float).T)[0]
    d_u = Q @ (Q.T @ d)
    outside = unit(d - d_u)
    X = np.asarray(candidate_axes, float)
    X = unit(X - (X @ Q) @ Q.T)
    coef = OrthogonalMatchingPursuit(n_nonzero_coefs=n_concepts, fit_intercept=False).fit(X.T, outside).coef_
    selected = np.flatnonzero(coef)
    Qa = np.linalg.qr(X[selected].T)[0]
    d_a = Qa @ (Qa.T @ outside)
    d_x = outside - d_a
    rest = np.linalg.norm(d - d_u)
    weights = {'u': float(np.linalg.norm(d_u)), 'a': float(rest * np.linalg.norm(d_a)), 'x': float(rest * np.linalg.norm(d_x))}
    return unit(d_u), unit(d_a), unit(d_x), weights, selected


def read(hidden, direction):
    """Cosine between each hidden state (rows) and a direction."""
    return unit(np.asarray(hidden, float)) @ unit(np.asarray(direction, float))
