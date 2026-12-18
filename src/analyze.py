"""Aggregate paired experiments into Tables 5.19 and 5.20."""
from base import *
s = pd.read_csv('scores.csv')
order = ['PC', 'PD', 'DC', 'DD', 'Const']
assert len(s) == 3430 and s.groupby(['split', 'snap', 'idx']).size().eq(5).all()
summ = []
detail = []
points = []
for (mode, snap), d in s.groupby(['split', 'snap'], sort=False):
    v = d.groupby('idx')[order + ['gp', 'gd', 'gc']].mean()
    assert list(v.index) == list(range(1, 99))
    u = d.groupby('seed')[order].mean()
    a = v.DD - v.PD
    b = v.PC - v.PD
    c = v.DC - v.DD
    e = u.DD - u.PD
    assert np.allclose(v.PC - v.DD, b - a)
    name = {'five': '交错', 'spread': '分散', 'block': '连续'}[mode] + '　' + str(round(d.time.iloc[0], 2))
    summ.append([name, *v[order].mean()])
    detail.append([name, a.mean(), int((a > 1e-08).sum()), a[:9].mean(), a[9:].mean(), b.mean()])
    print(name, '5seed', v[order].mean().round(7).values, '42', u.loc[42].round(7).values)
    print('DD-PD positive n,low,rest,median,1,2,range,DC-PC, DC-DD', int((a > 1e-08).sum()), np.round([a[:9].mean(), a[9:].mean(), a.median(), a[1], a[2], e.min(), e.max(), (v.DC - v.PC).mean(), c.mean()], 7))
    print('low gates', np.round(v[['gp', 'gd', 'gc']].iloc[:2].values, 5), 'without first,first2', a[1:].mean(), a[2:].mean())
    v['contrast'] = a
    v['split'] = mode
    v['snap'] = snap
    points.append(v)

def table(rows, n):
    import csv
    with open('table5_' + str(n) + '.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow([x if isinstance(x, (int, str)) else f'{x:.4f}'.replace('-', '−') for x in r])
table(summ, 19)
table(detail, 20)
pd.concat(points).to_csv('by_viscosity.csv')
s.groupby(['split', 'snap', 'seed'])[order].mean().to_csv('by_seed.csv')
