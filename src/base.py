"""Shared gate training with a reduced representation. Only training fields enter the fit."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from model import *
import pandas as pd
from scipy.optimize import check_grad
from pathlib import Path

def train(Y, tr, te, seed=42):
    # Only Y[tr] and query coordinates can be read up to the return statement.
    t = x[tr]
    q = x[te]
    A = Y[tr]
    m = A.mean(0)
    r = 12
    width = 6
    heads = 1
    alpha = 1
    U = np.linalg.svd(A - m, full_matrices=False)[2][:12]
    a = (A - m) @ U.T
    res = A - m - a @ U
    z = manifold(res)
    F = np.c_[a, z]
    W = np.linalg.solve(kernel(z, z) + 0.014 * np.eye(len(t)), res)

    def decode(f):
        return f[:, :12] @ U + kernel(f[:, 12:], z) @ W
    L, C = map(np.array, zip(*(branches(np.delete(t, i), np.delete(F, i, 0), t[i]) for i in range(1, len(t) - 1))))
    B = L - F[1:-1]
    D = C - L
    scale = np.sum(B ** 2 + D ** 2)
    e = decode(L) - (A[1:-1] - m)
    u = e @ U[:r].T @ U[:r]
    V = (decode(C) - decode(L - D)) / 2
    T = decode(C) - decode(L) - V
    v = D[:, :r] @ U[:r]
    H = np.stack([np.stack([u, v, 0 * u], 1), np.stack([e - u, V - v, T], 1)], 1)
    G = np.einsum('nbik,nbjk->nbij', H, H) / np.sum(A[1:-1] ** 2, axis=1)[:, None, None, None]
    denom = G[:, :, 0, 0].sum(1).mean()
    G /= denom
    mask = np.arange(F.shape[1]) >= r
    X = np.log(t[1:-1, None] / 20)
    Q = np.log(q[:, None] / 20)
    l, c = branches(t, F, q)
    ls, cs = branches(t, np.eye(len(t)), q)

    def forward(p, x):
        h = np.tanh(x * p[:width] + p[width:2 * width])
        g = expit(np.c_[h, np.ones(len(x))] @ p[2 * width:].reshape(width + 1, -1))
        return (h, np.broadcast_to(g, (len(x), 2)))

    def loss(p):
        lam = reg
        h, g = forward(p, X)
        R = B + g[:, mask.astype(int)] * D
        value = (R ** 2).sum() / scale
        grad = 2 * np.column_stack([(R[:, j] * D[:, j]).sum(1) for j in [~mask, mask]]) / scale
        b = np.stack([np.ones_like(g), g, g * g], 2)
        w = np.einsum('nbij,nbj->nbi', G, b)
        value += alpha * np.sum(w * b) / len(g)
        grad += alpha * 2 * (w[:, :, 1] + 2 * g * w[:, :, 2]) / len(g)
        d = grad * g * (1 - g)
        if heads == 1:
            d = d.sum(1, keepdims=True)
        dh = d @ p[2 * width:].reshape(width + 1, -1)[:-1].T * (1 - h * h)
        out = np.r_[(dh * X).sum(0), dh.sum(0), (np.c_[h, np.ones(len(X))].T @ d).ravel()]
        return (value + lam * (p @ p), out + 2 * lam * p)
    reg = 0.001
    init = np.random.default_rng(seed).normal(0, 0.3, 19)
    deriv = check_grad(lambda p: loss(p)[0], lambda p: loss(p)[1], init)
    assert deriv < 1e-05, deriv
    fit = minimize(loss, init, jac=True, method='L-BFGS-B', options={'maxiter': 1000})
    assert fit.success, fit.message
    g = forward(fit.x, Q)[1][:, :1]
    S = ls + g * (cs - ls)
    raw = m + decode(l + g * (c - l))
    pred = dict(raw=raw, corr=raw + 0.014 * (S @ W), direct=S @ A, linear=ls @ A, spline=cs @ A)
    # Predicted field a0+g*a1+g^2*a2 and correction b0+g*b1 in original units.
    a0 = m + decode(l)
    a1 = (decode(c) - decode(2 * l - c)) / 2
    a2 = m + decode(c) - a0 - a1
    b0 = 0.014 * (ls @ W)
    b1 = 0.014 * ((cs - ls) @ W)
    np.testing.assert_allclose(raw, a0 + g * a1 + g * g * a2, atol=1e-08, rtol=0)
    np.testing.assert_allclose(pred['corr'], raw + b0 + g * b1, atol=1e-10, rtol=0)
    np.testing.assert_allclose(pred['spline'], CubicSpline(t, A, axis=0)(q), atol=1e-09, rtol=0)

    def emit(g):
        g = g.reshape(-1, 1)
        s = ls + g * (cs - ls)
        return (m + decode(l + g * (c - l)) + 0.014 * (s @ W), s @ A)
    return (emit, g[:, 0], fit, deriv)

def split(method):
    if method == 'five':
        return [np.arange(k, 99, 5) for k in range(1, 6)]
    if method == 'spread':
        return [np.arange(k, 99, 14) for k in range(1, 15)]
    if method == 'block':
        return np.arange(1, 99).reshape(14, 7)
    if method == 'loo':
        return np.arange(1, 99).reshape(-1, 1)
    raise ValueError(method)
