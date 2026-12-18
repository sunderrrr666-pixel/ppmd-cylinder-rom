"""Appendix A. Width, regularization and state-loss sensitivity across five folds."""
from model import *
import pandas as pd
from scipy.optimize import check_grad
from scipy.spatial.distance import pdist
rows = []
designs = []

def trial(train, test, r, kind, seed, field, fold, rep, width, lam, alpha):
    y = Y if field == 'u' else data['velocity'][1].reshape(100, -1)
    A = y[train]
    t = x[train]
    q = x[test]
    m = A.mean(0)
    k = r + 12 if kind == 'pod' else r
    U = np.linalg.svd(A - m, full_matrices=False)[2][:k]
    a = (A - m) @ U.T
    if kind == 'pod':
        F = a

        def decode(f):
            return f @ U
    else:
        res = A - m - a @ U
        z = manifold(res)
        F = np.c_[a, z]
        W = np.linalg.solve(kernel(z, z) + 0.014 * np.eye(len(t)), res)

        def decode(f):
            return f[:, :r] @ U + kernel(f[:, r:], z) @ W
    L, C = map(np.array, zip(*(branches(np.delete(t, i), np.delete(F, i, 0), t[i]) for i in range(1, len(t) - 1))))
    B = L - F[1:-1]
    D = C - L
    # Two orthogonal contributions to a common normalized loss.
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
    probe = np.random.default_rng(13).uniform(size=(len(L), 2))
    b = np.stack([np.ones_like(probe), probe, probe ** 2], 2)
    calc = np.einsum('nbi,nbij,nbj->n', b, G, b) * denom
    actual = decode(L + probe[:, mask.astype(int)] * D) + m
    np.testing.assert_allclose(calc, (errors(actual, A[1:-1]) / 100) ** 2, rtol=1e-06, atol=1e-10)
    X = np.log(t[1:-1, None] / 20)
    scale = np.sum(B ** 2 + D ** 2)

    def forward(p, x):
        h = np.tanh(x * p[:width] + p[width:2 * width])
        g = expit(np.c_[h, np.ones(len(x))] @ p[2 * width:].reshape(width + 1, -1))
        return (h, np.broadcast_to(g, (len(x), 2)))
    for heads in [1]:

        def loss(p):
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
        init = np.random.default_rng(seed).normal(0, 0.3, 3 * width + 1)
        if fold == 1 and rep == 0 and (seed == 42):
            assert check_grad(lambda p: loss(p)[0], lambda p: loss(p)[1], init) < 1e-05
        fit = minimize(loss, init, jac=True, method='L-BFGS-B', options={'maxiter': 1000})
        assert fit.success, fit.message
        g = forward(fit.x, np.log(q[:, None] / 20))[1]
        l, c = branches(t, F, q)
        pred = m + decode(l + g[:, :1] * (c - l))
        eye = np.eye(len(t))
        ls, cs = branches(t, eye, q)
        corrected = pred + 0.014 * (ls + g[:, :1] * (cs - ls)) @ W
        rows.extend(zip([width] * len(q), [lam] * len(q), [alpha] * len(q), [seed] * len(q), [fold] * len(q), test, g[:, 0], errors(pred, y[test]), errors(corrected, y[test])))
        designs.append([width, lam, alpha, seed, fold, fit.nit, fit.fun])
for width in [3, 6, 12]:
    for lam in [0.0001, 0.001, 0.01]:
        for alpha in [1, 0, 0.1, 10] if width == 6 and lam == 0.001 else [1]:
            for seed in [7, 19, 42, 63, 97]:
                for k in range(1, 6):
                    te = np.arange(k, 99, 5)
                    trial(np.setdiff1d(np.arange(100), te), te, 12, 'hybrid', seed, 'u', k, 0, width, lam, alpha)
d = pd.DataFrame(rows, columns='width lam alpha seed fold idx gate raw corrected'.split())
keys = ['width', 'lam', 'alpha', 'seed']
assert len(d) == 5880 and (not d.duplicated(keys + ['idx']).any()) and np.isfinite(d).all().all()
d.to_csv('points.csv', index=False)
pd.DataFrame(designs, columns=keys + ['fold', 'iterations', 'objective']).to_csv('fits.csv', index=False)
a = d.groupby(keys)[['raw', 'corrected']].mean()
a['raw97'] = d[d.idx != 1].groupby(keys).raw.mean()
a['first'] = d[d.idx == 1].groupby(keys).raw.mean()
a['firstgate'] = d[d.idx == 1].groupby(keys).gate.mean()
a.to_csv('seeds.csv')
b = a.groupby(level=[0, 1, 2]).mean()
b['min'] = a.raw.groupby(level=[0, 1, 2]).min()
b['max'] = a.raw.groupby(level=[0, 1, 2]).max()
b.to_csv('summary.csv')
print(b.round(6).to_string())
