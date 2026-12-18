"""Check direct interpolation independently against saved gates and objectives."""
from base import *
d = pd.read_csv('scores.csv')
p = pd.read_csv('fits_full.csv')
assert len(d) == 3430 and len(p) == 890 and (p.gradient_check.max() < 1e-05)
V = data['velocity'][:, :, :, 0]
worst = np.zeros(5)
n = 0
for (mode, snap, fold), s in d.groupby(['split', 'snap', 'fold']):
    Y = V[list(data['ids']).index(snap)]
    te = split(mode)[fold - 1]
    tr = np.setdiff1d(np.arange(100), te)
    t = x[tr]
    A = Y[tr]
    L, C = map(np.array, zip(*(branches(np.delete(t, i), np.delete(A, i, 0), t[i]) for i in range(1, len(t) - 1))))
    B = L - A[1:-1]
    D = C - L
    T = np.sum(B * B + D * D)
    u = (A[1:-1] ** 2).sum(1)
    U = sum((B * B).sum(1) / u)

    def objective(g):
        residual = B + np.asarray(g).reshape(-1, 1) * D
        return (residual ** 2).sum() / T + ((residual ** 2).sum(1) / u).sum() / U
    grid = np.linspace(0, 1, 21)
    best = min(map(objective, grid))
    l, c = branches(t, A, x[te])
    for seed, f in s.groupby('seed'):
        f = f.sort_values('idx')
        assert list(f.idx) == list(te)
        z = p.query('split==@mode and snap==@snap and fold==@fold and seed==@seed and gate=="D"').iloc[0]
        w = z[['p' + str(i) for i in range(19)]].to_numpy(float)

        def gate(t):
            return expit(w[-1] + np.tanh(np.log(t[:, None] / 20) * w[:6] + w[6:12]) @ w[12:18])
        v = objective(gate(t[1:-1])) + 0.001 * w @ w
        score = lambda g: errors(l + np.asarray(g).reshape(-1, 1) * (c - l), Y[te])
        k = f.gc.iloc[0]
        assert objective(k) <= best + 1e-12
        dif = [abs(v - z.loss), abs(gate(x[te]) - f.gd).max(), abs(score(f.gd) - f.DD).max(), abs(score(f.gp) - f.PD).max(), abs(score(k) - f.Const).max()]
        worst = np.maximum(worst, dif)
        n += 1
print(n, 'direct fits checked. Largest differences for loss, gate, DD, PD, Const:', worst)
assert n == 445 and worst.max() < 1e-08
