"""Final report statistics: RQ1, RQ2, RQ3b re-weighting, RQ5 tests.
Run 07_rq3_rq5_representation.py on the de-duplicated counts first (see README).
Usage: python3 scripts/12_final_stats.py <eda_dir> <eda_final_dir> <out_dir>
All tests at alpha = 0.05. Circle-cluster bootstrap uses 200 resamples, seed 640."""
import sys, os, json, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.oneway import anova_oneway
from scipy import stats
import patsy
sys.path.insert(0, os.path.dirname(__file__))
from common_final import load_sample, weights, wmedian, CATS, PROVS
warnings.filterwarnings('ignore')
EDA, EDAF, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(640); B = 200
S = {}
df = load_sample(EDA, EDAF)
S['sample'] = dict(rows=int(len(df)), circles=int(df.circle.nunique()), signal_missing=float(df.signal_dbm.isna().mean()),
                   active_missing=float(df.active.isna().mean()), years=[int(df.year.min()), int(df.year.max())])
print(S['sample'], flush=True)

# ---------------- RQ1 descriptives and Welch ANOVA
desc = df.groupby('category', observed=True).agg(n=('speed_mbps', 'size'), mean_mbps=('speed_mbps', 'mean'), median_mbps=('speed_mbps', 'median'),
                                                sd_mbps=('speed_mbps', 'std'), mean_log=('log_speed', 'mean'), sd_log=('log_speed', 'std'))
desc.to_csv(os.path.join(OUT, 'rq1_descriptives.csv'))
groups = [g.log_speed.values for _, g in df.groupby('category', observed=True)]
w = anova_oneway(groups, use_var='unequal', welch_correction=True)
ss_b = sum(len(g) * (g.mean() - df.log_speed.mean()) ** 2 for g in groups); ss_t = ((df.log_speed - df.log_speed.mean()) ** 2).sum()
S['rq1_welch'] = dict(F=float(w.statistic), df1=float(w.df_num), df2=float(w.df_denom), p=float(w.pvalue), eta2=float(ss_b / ss_t))

# ---------------- RQ1 mixed models
d = df.dropna(subset=['signal_dbm', 'log_active']).copy()
d['yr'] = d.year - 2018
fA = 'log_speed ~ C(category) + C(year)'
fB = 'log_speed ~ C(category) + C(year) + signal_dbm + log_active'
mA = smf.mixedlm(fA, d, groups=d['circle']).fit(reml=False)
mB = smf.mixedlm(fB, d, groups=d['circle']).fit(reml=False)
mT = smf.mixedlm('log_speed ~ C(category) * yr', d, groups=d['circle']).fit(reml=False)
def tidy(m, name):
    t = pd.DataFrame(dict(term=m.params.index, coef=m.params.values, se=m.bse.values, p=m.pvalues.values))
    t['lo'] = t.coef - 1.96 * t.se; t['hi'] = t.coef + 1.96 * t.se; t['model'] = name; return t
pd.concat([tidy(mA, 'Model A'), tidy(mB, 'Model B'), tidy(mT, 'Trend model')]).to_csv(os.path.join(OUT, 'rq1_models.csv'), index=False)
icc = lambda m: float(m.cov_re.iloc[0, 0] / (m.cov_re.iloc[0, 0] + m.scale))
k = 'C(category)[T.C]'
def pick(m):
    return dict(catA=float(m.params['C(category)[T.A]']), catB=float(m.params['C(category)[T.B]']), catC=float(m.params[k]),
                catC_se=float(m.bse[k]), catC_p=float(m.pvalues[k]), icc=icc(m), aic=float(m.aic), llf=float(m.llf))
S['rq1_A'] = pick(mA); S['rq1_B'] = pick(mB)
S['rq1_B'].update(signal=float(mB.params['signal_dbm']), signal_p=float(mB.pvalues['signal_dbm']),
                  log_active=float(mB.params['log_active']), log_active_p=float(mB.pvalues['log_active']))
S['rq1_lrt_controls'] = dict(lr=float(2 * (mB.llf - mA.llf)), df=2, p=float(stats.chi2.sf(2 * (mB.llf - mA.llf), 2)))
S['rq1_n'] = int(len(d))
S['rq1_trend'] = {kk: dict(coef=float(mT.params[kk]), se=float(mT.bse[kk]), p=float(mT.pvalues[kk])) for kk in mT.params.index if 'yr' in kk}
print('RQ1 done', flush=True)

# circle-cluster bootstrap of the OLS Category C coefficient (Model A and Model B formulas)
circles = d.circle.unique(); idx_by = {c: np.where(d.circle.values == c)[0] for c in circles}
def boot_coef(formula, data, wcol=None, reps=B):
    y, X = patsy.dmatrices(formula, data, return_type='dataframe')
    j = list(X.columns).index(k); Xv, yv = X.values, y.values.ravel()
    wv = data[wcol].values if wcol else np.ones(len(yv))
    def fit(ix):
        sw = np.sqrt(wv[ix]); beta = np.linalg.lstsq(Xv[ix] * sw[:, None], yv[ix] * sw, rcond=None)[0]
        return beta[j] if Xv[ix][:, j].any() else np.nan
    full = fit(np.arange(len(yv)))
    bs = np.array([fit(np.concatenate([idx_by[c] for c in rng.choice(circles, len(circles))])) for _ in range(reps)])
    return full, bs
for name, f in [('A', fA), ('B', fB)]:
    full, bs = boot_coef(f, d)
    S[f'rq1_{name}_ols_boot'] = dict(coef=float(full), lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)), reps=B)
print('bootstrap done', flush=True)

# ---------------- RQ2 provider x category
m2 = smf.mixedlm('log_speed ~ C(category) * C(provider) + C(year) + signal_dbm + log_active', d, groups=d['circle']).fit(reml=False)
m2b = smf.mixedlm('log_speed ~ C(category) + C(provider) + C(year) + signal_dbm + log_active', d, groups=d['circle']).fit(reml=False)
tidy(m2, 'RQ2 interaction').to_csv(os.path.join(OUT, 'rq2_model.csv'), index=False)
lr = 2 * (m2.llf - m2b.llf); S['rq2_lrt'] = dict(lr=float(lr), df=9, p=float(stats.chi2.sf(lr, 9)), aic_main=float(m2b.aic), aic_int=float(m2.aic))
V = m2.cov_params(); gaps = []
for p in PROVS:
    terms = [k] + ([f'{k}:C(provider)[T.{p}]'] if p != 'Jio' else [])
    est = float(sum(m2.params[t] for t in terms)); se = float(np.sqrt(V.loc[terms, terms].values.sum()))
    gaps.append(dict(provider=p, gap_log=est, se=se, lo=est - 1.96 * se, hi=est + 1.96 * se, p=float(2 * stats.norm.sf(abs(est / se))),
                     gap_pct=float(np.expm1(est) * 100)))
gaps = pd.DataFrame(gaps); gaps.to_csv(os.path.join(OUT, 'rq2_adjusted_C_gap_by_provider.csv'), index=False)
cell = df.groupby(['category', 'provider'], observed=True).agg(n=('speed_mbps', 'size'), median_mbps=('speed_mbps', 'median')).reset_index()
cell.to_csv(os.path.join(OUT, 'rq2_cells.csv'), index=False)
print('RQ2 done', flush=True)

# ---------------- RQ3b re-weighting
dw = weights(df, EDAF, EDA)
S['rq3b_weights'] = dict(rows_zero_sub_weight=int((dw.w_sub.fillna(0) == 0).sum()), w_test_missing=int(dw.w_test.isna().sum()))
dw = dw[dw.w_test.notna()].copy(); dw['w_sub'] = dw.w_sub.fillna(0)
rows = []
for p in PROVS:
    g = dw[dw.provider == p]
    rows.append(dict(provider=p, median_test_w=wmedian(g.speed_mbps, g.w_test), median_sub_w=wmedian(g.speed_mbps, g.w_sub) if g.w_sub.sum() > 0 else np.nan,
                     share_tests=g.w_test.sum() / dw.w_test.sum(), share_subs=g.w_sub.sum() / dw.w_sub.sum()))
rk = pd.DataFrame(rows)
rk['rank_test_w'] = rk.median_test_w.rank(ascending=False).astype(int); rk['rank_sub_w'] = rk.median_sub_w.rank(ascending=False).astype(int)
rk.to_csv(os.path.join(OUT, 'rq3b_provider_ranking.csv'), index=False)
crow = []
for c in CATS:
    g = dw[dw.category == c]
    crow.append(dict(category=c, median_test_w=wmedian(g.speed_mbps, g.w_test), median_sub_w=wmedian(g.speed_mbps, g.w_sub)))
pd.DataFrame(crow).to_csv(os.path.join(OUT, 'rq3b_category_medians.csv'), index=False)
# weighted gap: WLS log_speed ~ category + year, circle-cluster SE, and bootstrap of the difference
res = {}
for wc in ['w_test', 'w_sub']:
    dd = dw[dw[wc] > 0]
    m = smf.wls('log_speed ~ C(category) + C(year)', dd, weights=dd[wc]).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(dd.circle)[0]})
    res[wc] = dict(catC=float(m.params[k]), se=float(m.bse[k]), p=float(m.pvalues[k]), lo=float(m.conf_int().loc[k, 0]), hi=float(m.conf_int().loc[k, 1]))
dw2 = dw[dw.w_sub > 0].reset_index(drop=True)
cir2 = dw2.circle.unique(); ib2 = {c: np.where(dw2.circle.values == c)[0] for c in cir2}
y2, X2 = patsy.dmatrices('log_speed ~ C(category) + C(year)', dw2, return_type='dataframe'); j2 = list(X2.columns).index(k)
def wfit(ix, wv):
    sw = np.sqrt(wv[ix]); return np.linalg.lstsq(X2.values[ix] * sw[:, None], y2.values.ravel()[ix] * sw, rcond=None)[0][j2]
diff = []
for _ in range(B):
    ix = np.concatenate([ib2[c] for c in rng.choice(cir2, len(cir2))])
    if not X2.values[ix][:, j2].any(): continue
    diff.append(wfit(ix, dw2.w_sub.values) - wfit(ix, dw2.w_test.values))
full = wfit(np.arange(len(dw2)), dw2.w_sub.values) - wfit(np.arange(len(dw2)), dw2.w_test.values)
res['difference_sub_minus_test'] = dict(est=float(full), lo=float(np.percentile(diff, 2.5)), hi=float(np.percentile(diff, 97.5)), reps=len(diff))
S['rq3b_gap'] = res
print('RQ3b done', flush=True)

# ---------------- RQ5 coverage tests (needs 07 outputs in OUT)
cov = pd.read_csv(os.path.join(OUT, 'rq5_tests_per_1000_active_by_circle.csv'))
gs = [g.tests_per_1000_active_per_year.values for _, g in cov.groupby('category')]
kw = stats.kruskal(*gs)
rho = stats.spearmanr(cov.category.map({'Metro': 1, 'A': 2, 'B': 3, 'C': 4}), cov.tests_per_1000_active_per_year)
S['rq5_kruskal'] = dict(H=float(kw.statistic), p=float(kw.pvalue), n_circles=int(len(cov)))
S['rq5_spearman'] = dict(rho=float(rho.statistic), p=float(rho.pvalue))
S['rq5_by_category'] = cov.groupby('category').tests_per_1000_active_per_year.median().to_dict()
# sensitivity: Haryana tests jump tenfold in 2023-2024 (Airtel and Jio), so repeat without Haryana
cx = cov[cov.circle != 'Haryana']
kw2 = stats.kruskal(*[g.tests_per_1000_active_per_year.values for _, g in cx.groupby('category')])
rho2 = stats.spearmanr(cx.category.map({'Metro': 1, 'A': 2, 'B': 3, 'C': 4}), cx.tests_per_1000_active_per_year)
S['rq5_without_haryana'] = dict(H=float(kw2.statistic), p=float(kw2.pvalue), rho=float(rho2.statistic), rho_p=float(rho2.pvalue), n_circles=int(len(cx)))
pt = pd.read_csv(os.path.join(EDAF, 'pop_tests_circle_provider_year.csv'))
S['haryana_tests_by_year'] = pt[pt.circle == 'Haryana'].groupby('year').n.sum().to_dict()
mp = pd.read_csv(os.path.join(EDA, 'missing_by_year_provider.csv'))
mp['miss'] = (mp.n * mp.circle_missing_rate).round(); mp['have'] = mp.n - mp.miss
ct = mp.pivot_table(index='year', values=['miss', 'have'], aggfunc='sum')
chi, p, dof, _ = stats.chi2_contingency(ct.values)
S['rq5_missing_by_year_chi2'] = dict(chi2=float(chi), df=int(dof), p=float(p), cramers_v=float(np.sqrt(chi / ct.values.sum())))
ctp = mp.pivot_table(index='provider', values=['miss', 'have'], aggfunc='sum')
chi, p, dof, _ = stats.chi2_contingency(ctp.values)
S['rq5_missing_by_provider_chi2'] = dict(chi2=float(chi), df=int(dof), p=float(p), cramers_v=float(np.sqrt(chi / ctp.values.sum())),
                                         rates=(ctp.miss / (ctp.miss + ctp.have)).to_dict())
json.dump(S, open(os.path.join(OUT, 'stats_summary.json'), 'w'), indent=1, default=float)
print(json.dumps(S, indent=1, default=float)); print(rk.round(3).to_string()); print(gaps.round(3).to_string())
print('DONE')
