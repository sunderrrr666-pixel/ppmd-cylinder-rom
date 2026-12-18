"""Paired low-dimensional and full-field training with held-out velocities masked."""
from base import *

def direct(A, t, q, seed):
    identity = np.eye(len(t))
    L, C = map(np.array, zip(*(branches(np.delete(t, i), np.delete(identity, i, 0), t[i]) for i in range(1, len(t) - 1))))
    B = L @ A - A[1:-1]
    D = (C - L) @ A
    normsq = lambda v: (v * v).sum(1)
    b = normsq(B)
    d = normsq(D)
    h = (B * D).sum(1)
    u = normsq(A[1:-1])
    sf = sum(b + d)
    sy = sum(b / u)
    assert min(sf, sy, *u) > 0
    a = 1 / sf + 1 / (u * sy)
    X = np.log(t[1:-1, None] / 20)

    def forward(p, z):
        f = np.tanh(z * p[:6] + p[6:12])
        g = expit(f @ p[12:18] + p[-1])
        return (f, g)

    def loss(p):
        f, g = forward(p, X)
        value = a @ (b + g * (2 * h + g * d))
        e = 2 * a * (h + g * d) * g * (1 - g)
        df = e[:, None] * p[12:18] * (1 - f * f)
        grad = np.r_[(df * X).sum(0), df.sum(0), f.T @ e, e.sum()]
        return (value + 0.001 * (p @ p), grad + 0.002 * p)
    p = np.random.default_rng(seed).normal(0, 0.3, 19)
    deriv = check_grad(lambda p: loss(p)[0], lambda p: loss(p)[1], p)
    assert deriv < 1e-05
    fit = minimize(loss, p, jac=True, method='L-BFGS-B', options={'maxiter': 1000})
    assert fit.success, fit.message
    g = forward(fit.x, np.log(q[:, None] / 20))[1]
    c = np.clip(-(a @ h) / (a @ d), 0, 1) if a @ d > 0 else 0.0
    l, s = branches(t, A, q)
    return (g, c, l + g[:, None] * (s - l), l + c * (s - l), fit, deriv)
if __name__ == '__main__':
    vel = data['velocity'][:, :, :, 0]
    results = []
    logs = []
    for mode in ['five', 'spread', 'block']:
        for j, (snap, time) in enumerate(zip(data['ids'], data['times'])):
            if mode == 'five' and snap != 150:
                continue
            for fold, te in enumerate(split(mode), 1):
                tr = np.setdiff1d(np.arange(100), te)
                mask = vel[j].copy()
                mask[te] = np.nan
                for seed in [42, 7, 19, 63, 97]:
                    d, c, dd, cc, fit1, der1 = direct(mask[tr], x[tr], x[te], seed)
                    emit, p, fit2, der2 = train(mask, tr, te, seed)
                    pc, pd0 = emit(p)
                    dc, dd2 = emit(d)
                    np.testing.assert_allclose(dd, dd2, rtol=0, atol=1e-09)
                    for name, fit, err in [('D', fit1, der1), ('P', fit2, der2)]:
                        logs.append([mode, snap, fold, seed, name, err, fit.nit, fit.fun, *fit.x])
                    val = vel[j][te]
                    scores = [errors(y, val) for y in (pc, pd0, dc, dd, cc)]
                    for i, idx in enumerate(te):
                        results.append([mode, snap, time, fold, seed, idx, p[i], d[i], c, *[s[i] for s in scores]])
            print(mode, snap, len(results), flush=True)
    r = pd.DataFrame(results, columns='split snap time fold seed idx gp gd gc PC PD DC DD Const'.split())
    r.to_csv('scores.csv', index=False)
    z = pd.DataFrame(logs, columns='split snap fold seed gate gradient_check iterations loss'.split() + [f'p{i}' for i in range(19)])
    z.to_csv('fits_full.csv', index=False)
    print('grad diff', z.gradient_check.max())
    assert len(r) == 3430 and len(z) == 890
