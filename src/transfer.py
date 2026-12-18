"""Table 4.11 and transfer of oracle weights between two output rules."""
import numpy as np
import pandas as pd
from numpy.polynomial import Polynomial as Poly
from model import x, Y, kernel, branches, manifold
from base import train
floors = []

def polynomial(M):
    # rows of M are the vector coefficients at powers 0,1,2
    b = M @ M.T
    return Poly([b[0, 0], 2 * b[0, 1], b[1, 1] + 2 * b[0, 2], 2 * b[1, 2], b[2, 2]])

def solve(M, maximize=False):
    p = polynomial(M)
    g = [0.0, 1.0] + [float(z.real) for z in p.deriv().roots() if abs(z.imag) < 1e-08 and 0 <= z.real <= 1]

    def exact(u):
        return np.linalg.norm(np.array([1, u, u * u]) @ M)
    u = (max if maximize else min)(g, key=exact)
    q = exact(u)
    grid = p(np.linspace(0, 1, 10001))
    if maximize:
        assert q * q + 1e-09 >= grid.max()
    else:
        assert q * q <= grid.min() + 1e-09
    return (u, q)
rows = []
for fold in range(1, 6):
    test = np.arange(fold, 99, 5)
    tr = np.setdiff1d(np.arange(100), test)
    t = x[tr]
    F = Y[tr]
    m = F.mean(0)
    U = np.linalg.svd(F - m, full_matrices=False)[2][:12]
    a = (F - m) @ U.T
    E = F - m - a @ U
    Z = manifold(E)
    A = Z @ Z.T
    K = kernel(Z, Z)
    B = np.linalg.solve(K + 0.014 * np.eye(len(tr)), E)
    L, C = branches(t, np.eye(len(tr)), x[test])
    masked = Y.copy()
    masked[test] = np.nan
    emit, gates, _, _ = train(masked, tr, test, 42)
    for i, l, c, g in zip(test, L, C, gates):
        scale = 100 / np.linalg.norm(Y[i])
        h = c - l
        v = l @ A
        w = h @ A
        M = np.stack([v * v - l @ (A * A), 2 * v * w - h @ (A * A), w * w]) @ B * (scale / 169)
        u, e = solve(M, True)

        def field(g):
            s = l + g * h
            return m + s @ a @ U + (kernel((s @ Z)[None], Z)[0] + 0.014 * s) @ B

        def gap(g):
            return np.array([1, g, g * g]) @ M
        err = 0.0
        for j in [0.0, 1.0, 0.5, u, g]:
            err = max(err, np.max(abs(scale * (field(j) - (l + j * h) @ F) - gap(j))))
        assert err < 1e-07
        N = np.stack([l @ F - Y[i], h @ F, np.zeros_like(m)]) * scale
        g_d = np.clip(-N[0] @ N[1] / np.dot(N[1], N[1]), 0, 1) if np.any(N[1]) else 0.0
        min_d = np.linalg.norm(N[0] + g_d * N[1])
        gg, min_c = solve(N + M)
        min_c2 = scale * np.linalg.norm(field(gg) - Y[i])
        actual_c = scale * np.linalg.norm(field(g) - Y[i])
        actual_d = scale * np.linalg.norm((l + g * h) @ F - Y[i])
        np.testing.assert_allclose(min_c2, min_c, atol=1e-07, rtol=0)
        # The correction is affine in g. Subtract it to recover the raw residual.
        R = N + M
        R[:2] -= np.stack([l, h]) @ B * (scale * 0.014)
        _, minimum = solve(R)
        raw = np.linalg.norm(np.array([1.0, g, g * g]) @ R)
        for name, actual, floor in [('raw', raw, minimum), ('corrected', actual_c, min_c), ('direct', actual_d, min_d)]:
            assert actual >= floor - 1e-07
            floors.append((i, fold, name, g, actual, floor, actual - floor))
        d0 = np.linalg.norm(gap(g))
        diff = abs(min_c - min_d)
        assert max(d0, diff) <= e + 1e-09
        # Evaluate each rule at the other rule's minimizer, in percentage points.
        cd = scale * np.linalg.norm(field(g_d) - Y[i]) - min_c2
        dc = np.linalg.norm(N[0] + gg * N[1]) - min_d
        assert min(cd, dc) >= -1e-08 and max(cd, dc) <= 2 * e + 1e-08
        rows.append((i, fold, g_d, gg, min_d, min_c, e, cd, dc, 2 * e))
df = pd.DataFrame(rows, columns='idx fold argmin_direct argmin_corrected min_direct min_corrected epsilon direct_to_corrected corrected_to_direct bound'.split()).sort_values('idx')
df.to_csv('transfer.csv', index=False)
print(df.iloc[:, 4:].agg(['mean', 'median', 'max']).to_string())
print(df.loc[df.direct_to_corrected.idxmax()])
print(df.loc[df.corrected_to_direct.idxmax()])
out = pd.DataFrame(floors, columns='idx fold method gate actual floor gap'.split()).sort_values(['method', 'idx'])
out.to_csv('pointwise.csv', index=False)
summary = out.groupby('method', sort=False)[['actual', 'floor', 'gap']].mean()
summary['share_first9_pct'] = 100 * out[out.idx <= 9].groupby('method').gap.sum() / out.groupby('method').gap.sum()
summary = summary.loc[['raw', 'corrected', 'direct']]
print(summary.round(5))
summary.to_csv('table4_11.csv')
