"""Interpolation operators, diffusion coordinates and quadratic kernel."""
import csv
from scipy.interpolate import CubicSpline
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path

def manifold(res):
    distances = cdist(res, res)

    def neighbors(d, k):
        mask = np.zeros_like(d, dtype=bool)
        np.put_along_axis(mask, d.argsort(axis=1)[:, :k + 1], True, axis=1)
        return mask | mask.T
    g = shortest_path(np.where(neighbors(distances, 15), distances, np.inf), directed=False)
    assert np.isfinite(g).all()
    w = np.exp(-g ** 2 / (4 * 30)) * neighbors(g, 32)
    q = w.sum(1) ** (-1.2)
    w = w * q[:, None] * q[None, :]
    s = w.sum(1) ** (-0.5)
    lam, vec = np.linalg.eigh(s[:, None] * w * s[None, :])
    z = s[:, None] * vec[:, -2:-14:-1]
    return z / np.linalg.norm(z, axis=0)

def kernel(a, b):
    return (30 + (1 + a @ b.T) / 13) ** 2
from scipy.interpolate import interp1d
from scipy.optimize import minimize
from scipy.special import expit
import os
data = np.load(os.environ['ROM_DATA'], allow_pickle=False)
x = data['mu'] * 100000.0
Y = data['velocity'][1, :, :, 0]

def errors(a, b):
    return 100 * np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)

def branches(t, F, q):
    return (interp1d(t, F, axis=0)(q), CubicSpline(t, F)(q))
