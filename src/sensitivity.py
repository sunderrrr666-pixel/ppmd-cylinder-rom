"""Table 5.21. Remove each seven-query window from scoring, without refitting."""
import pandas as pd
import numpy as np
from pathlib import Path
import csv
d = pd.read_csv('scores.csv')
assert len(d) == 3430 and (not d.duplicated(['snap', 'split', 'idx', 'seed']).any())
q = d[d.split != 'five'].copy()
assert len(q) == 2940 and (q.fold == np.where(q.split == 'block', (q.idx - 1) // 7 + 1, (q.idx - 1) % 14 + 1)).all()
assert set(q.seed) == {7, 19, 42, 63, 97}
results = []
table = []
for snap, s in q.groupby('snap'):
    for output, diff in [('direct', s.DD - s.PD), ('corrected', s.DC - s.PC)]:
        paired = s.assign(diff=diff).pivot(index=['idx', 'seed'], columns='split', values='diff')
        assert paired.shape == (490, 2) and paired.notna().all().all()
        v = paired.groupby('idx').mean()
        assert v.index.tolist() == list(range(1, 99))
        r = []
        for i in range(1, 93):
            mean = v.drop(range(i, i + 7)).mean()
            np.testing.assert_allclose(mean, (v.sum() - v.loc[i:i + 6].sum()) / 91, atol=1e-12, rtol=0)
            r.append([snap, output, i, i + 6, mean.spread, mean.block, mean.spread * mean.block < 0])
        results += r
        print('Windows with no sign reversal:', snap, output, [z[2] for z in r if not z[-1]])
        if output == 'direct':
            for name, label in [('spread', '分散'), ('block', '连续')]:
                a = v[name].iloc[:7].mean()
                b = v[name].iloc[7:].mean()
                assert np.isclose((7 * a + 91 * b) / 98, v[name].mean())
                assert abs(a) > 1e-08 and abs(b) > 1e-08
                threshold = f'{100 * b / (b - a):.4f}%' if a * b < 0 else '无'
                fmt = lambda x: f'{x:.5f}'.replace('-', '−')
                table.append([f'{s.time.iloc[0]:.2f}　{label}', fmt(a), fmt(b), fmt(v[name].mean()), threshold])
pd.DataFrame(results, columns='snapshot output first last spread block opposite_signs'.split()).to_csv('windows.csv', index=False)
with open('table5_21.csv', 'w', encoding='utf-8-sig', newline='') as f:
    csv.writer(f).writerows(table)
for row in table:
    print('|'.join(row))
