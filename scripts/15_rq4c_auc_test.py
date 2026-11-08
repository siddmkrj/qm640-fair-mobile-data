"""RQ4c: does ranking quality (AUC) drop from the 2022 validation year to the 2023-2024 test years?
Two independent samples, Hanley-McNeil (1982) standard error for each AUC, two-sided z-test at alpha = 0.05.
Usage: python3 scripts/15_rq4c_auc_test.py <tables_final_dir>"""
import sys, os, numpy as np, pandas as pd
from scipy import stats
T = sys.argv[1]
p = pd.read_csv(os.path.join(T, 'rq4_performance.csv'))
def se(a, n, prev):
    n1 = n * prev; n0 = n - n1; q1 = a / (2 - a); q2 = 2 * a * a / (1 + a)
    return np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))
rows = []
for m, g in p.groupby('model'):
    v, t = g[g.split == 'val'].iloc[0], g[g.split == 'test'].iloc[0]
    s1, s2 = se(v.auc, v.n, v.positive_rate), se(t.auc, t.n, t.positive_rate)
    z = (t.auc - v.auc) / np.sqrt(s1 ** 2 + s2 ** 2)
    rows.append(dict(model=m, auc_val=v.auc, auc_test=t.auc, diff=t.auc - v.auc, z=z, p=2 * stats.norm.sf(abs(z)),
                     prevalence_val=v.positive_rate, prevalence_test=t.positive_rate, brier_val=v.brier, brier_test=t.brier))
out = pd.DataFrame(rows); out.to_csv(os.path.join(T, 'rq4c_auc_test.csv'), index=False); print(out.round(4).to_string())
