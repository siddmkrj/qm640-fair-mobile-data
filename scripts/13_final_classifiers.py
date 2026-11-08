"""Final report RQ4: poor-speed classifiers, fairness, mitigation, explanation.
Usage: python3 scripts/13_final_classifiers.py <eda_dir> <eda_final_dir> <out_dir> [model_dir]
Target: poor = 1 if 4G download speed < 20th percentile of all de-duplicated 2018-2024 4G download tests (threshold.csv).
The threshold is a fixed definition of 'poor', set once like a service benchmark. Models never see it as a feature.
Temporal split: train 2018-2021, validation 2022, test 2023-2024. The test years are used once, at the end.
Models: rule on signal (current practice proxy), logistic regression (baseline), LightGBM, MLP neural network.
Each model's decision threshold is the one that maximises F1 on the 2022 validation year."""
import sys, os, json, warnings, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (roc_auc_score, f1_score, recall_score, precision_score, accuracy_score, confusion_matrix,
                             brier_score_loss, roc_curve, precision_recall_curve)
import lightgbm as lgb, joblib
sys.path.insert(0, os.path.dirname(__file__))
from common_final import load_sample, weights, CATS, PROVS
warnings.filterwarnings('ignore')
EDA, EDAF, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; MD = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(640)
S = {}
thr = float(pd.read_csv(os.path.join(EDAF, 'threshold.csv')).set_index('window').loc['all 2018-2024', 'p20'])
df = weights(load_sample(EDA, EDAF), EDAF, EDA)
df['poor'] = (df.speed_mbps < thr).astype(int)
df['category'] = df.category.astype(str); df['provider'] = df.provider.astype(str)
split = np.where(df.year <= 2021, 'train', np.where(df.year == 2022, 'val', 'test'))
tr, va, te = df[split == 'train'].copy(), df[split == 'val'].copy(), df[split == 'test'].copy()
S['threshold_mbps'] = thr
S['split'] = {n: dict(rows=int(len(x)), years=f'{x.year.min()}-{x.year.max()}', positive_rate=float(x.poor.mean())) for n, x in [('train', tr), ('val', va), ('test', te)]}
print(S, flush=True)
CAT_F, NUM_F = ['provider', 'category', 'circle'], ['signal_dbm', 'signal_missing', 'log_active', 'month_sin', 'month_cos']
med_sig, med_act = tr.signal_dbm.median(), tr.log_active.median()
def prep(d):
    X = d[CAT_F].copy()
    X['signal_missing'] = d.signal_dbm.isna().astype(int); X['signal_dbm'] = d.signal_dbm.fillna(med_sig)
    X['log_active'] = d.log_active.fillna(med_act)
    X['month_sin'] = np.sin(2 * np.pi * d.month / 12); X['month_cos'] = np.cos(2 * np.pi * d.month / 12)
    return X[CAT_F + NUM_F]
ct = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_F), ('num', StandardScaler(), NUM_F)])
Xtr_raw, Xva_raw, Xte_raw = prep(tr), prep(va), prep(te)
ct.fit(Xtr_raw); Xtr, Xva, Xte = ct.transform(Xtr_raw), ct.transform(Xva_raw), ct.transform(Xte_raw)
fnames = list(ct.get_feature_names_out())
ytr, yva, yte = tr.poor.values, va.poor.values, te.poor.values
balanced = lambda y: np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))

def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p); f = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    return float(th[np.nanargmax(f[:-1])])

class Rule:   # current practice proxy: weak signal means poor speed
    def fit(self, X, y, sample_weight=None): return self
    def predict_proba(self, X):
        s = 1 / (1 + np.exp(X[:, fnames.index('num__signal_dbm')]))   # weaker signal -> higher score, same scale in every split
        return np.c_[1 - s, s]

t0 = time.time()
models = {}
models['Rule: weak signal (current practice)'] = Rule().fit(Xtr, ytr)
models['Logistic regression (baseline)'] = LogisticRegression(max_iter=3000, C=1.0).fit(Xtr, ytr, sample_weight=balanced(ytr))
print('logit', round(time.time() - t0), flush=True)
# small trees: on the 2022 validation year, larger trees and more rounds lower AUC because they learn 2018-2021 patterns (drift)
LGB = dict(learning_rate=0.05, num_leaves=15, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1)
lg = lgb.LGBMClassifier(n_estimators=1000, **LGB)
lg.fit(Xtr, ytr, sample_weight=balanced(ytr), eval_set=[(Xva, yva)], eval_sample_weight=[balanced(yva)], eval_metric='auc',
       callbacks=[lgb.early_stopping(100, verbose=False)])
models['LightGBM'] = lg; S['lightgbm_best_iteration'] = int(lg.best_iteration_)
print('lgbm', round(time.time() - t0), lg.best_iteration_, flush=True)
# MLP: balance classes by oversampling positives in the training set (MLPClassifier has no class weights)
pos = np.where(ytr == 1)[0]; extra = rng.choice(pos, (ytr == 0).sum() - len(pos), replace=True); ix = rng.permutation(np.r_[np.arange(len(ytr)), extra])
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', alpha=1e-2, batch_size=1024, learning_rate_init=1e-3, max_iter=60,
                    early_stopping=True, validation_fraction=0.1, n_iter_no_change=6, random_state=42)
mlp.fit(Xtr[ix], ytr[ix]); models['MLP neural network (64-32)'] = mlp
S['mlp'] = dict(epochs=int(mlp.n_iter_), layers=[64, 32], params=int(sum(c.size for c in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)))
print('mlp', round(time.time() - t0), mlp.n_iter_, flush=True)

def metrics(y, p, t):
    h = (p >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, h, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, h), precision=precision_score(y, h, zero_division=0), recall=recall_score(y, h), f1=f1_score(y, h),
                auc=roc_auc_score(y, p), brier=brier_score_loss(y, np.clip(p, 0, 1)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
def group_table(d, y, p, t, model, sp):
    h = (p >= t).astype(int); out = []
    for gv in ['category', 'provider']:
        for g in sorted(d[gv].unique()):
            m = (d[gv] == g).values; tn, fp, fn, tp = confusion_matrix(y[m], h[m], labels=[0, 1]).ravel()
            out.append(dict(model=model, split=sp, group_var=gv, group=g, n=int(m.sum()), positives=int(y[m].sum()), recall=tp / max(tp + fn, 1),
                            fnr=fn / max(tp + fn, 1), fpr=fp / max(fp + tn, 1), selection_rate=h[m].mean(),
                            auc=roc_auc_score(y[m], p[m]) if 0 < y[m].mean() < 1 else np.nan))
    return out
def fair_summary(gt):
    out = []
    for (m, sp, gv), g in gt.groupby(['model', 'split', 'group_var']):
        out.append(dict(model=m, split=sp, group_var=gv, fnr_max=g.fnr.max(), fnr_min=g.fnr.min(), fnr_gap=g.fnr.max() - g.fnr.min(),
                        worst_group=g.loc[g.fnr.idxmax(), 'group'], best_group=g.loc[g.fnr.idxmin(), 'group'],
                        eq_odds_diff=max(g.recall.max() - g.recall.min(), g.fpr.max() - g.fpr.min()),
                        four_fifths=g.selection_rate.min() / g.selection_rate.max()))
    return pd.DataFrame(out)

perf, groups, roc_rows, cms, cal = [], [], [], [], []
probs = {}
for name, m in models.items():
    p = {s: m.predict_proba(X)[:, 1] for s, X in [('train', Xtr), ('val', Xva), ('test', Xte)]}; probs[name] = p
    t = best_threshold(yva, p['val'])
    for s, y, d in [('train', ytr, tr), ('val', yva, va), ('test', yte, te)]:
        r = metrics(y, p[s], t); r.update(model=name, split=s, n=int(len(y)), positive_rate=float(y.mean()), threshold=t); perf.append(r)
        groups += group_table(d, y, p[s], t, name, s)
    fpr, tpr, _ = roc_curve(yte, p['test']); k = np.unique(np.linspace(0, len(fpr) - 1, 400).astype(int))
    roc_rows += [dict(model=name, fpr=fpr[i], tpr=tpr[i]) for i in k]
    if name != 'Rule: weak signal (current practice)':
        q = pd.qcut(p['test'], 10, duplicates='drop')
        c = pd.DataFrame(dict(b=q, p=p['test'], y=yte)).groupby('b', observed=True).agg(mean_pred=('p', 'mean'), obs_rate=('y', 'mean')).reset_index(drop=True)
        c['model'] = name; cal.append(c)
perf = pd.DataFrame(perf); perf.to_csv(os.path.join(OUT, 'rq4_performance.csv'), index=False)
gt = pd.DataFrame(groups); gt.to_csv(os.path.join(OUT, 'rq4_group_metrics.csv'), index=False)
fs = fair_summary(gt); fs.to_csv(os.path.join(OUT, 'rq4_fairness_summary.csv'), index=False)
pd.DataFrame(roc_rows).to_csv(os.path.join(OUT, 'rq4_roc_test.csv'), index=False)
pd.concat(cal).to_csv(os.path.join(OUT, 'rq4_calibration_test.csv'), index=False)
# best model is chosen on validation AUC (not on test)
vperf = perf[perf.split == 'val'].set_index('model')
best = vperf.auc.idxmax(); S['best_model'] = best
print(perf[['model', 'split', 'auc', 'f1', 'recall', 'precision', 'accuracy', 'threshold']].round(3).to_string(), flush=True)

# bootstrap CI (1,000 row resamples) of the test FNR gap across circle categories and providers, all models
def fnr_gap(y, h, g):
    r = []
    for v in np.unique(g):
        m = (g == v) & (y == 1)
        if m.sum(): r.append(1 - h[m].mean())
    return max(r) - min(r)
boot = []
for name in models:
    t = perf[(perf.model == name) & (perf.split == 'test')].threshold.iloc[0]; h = (probs[name]['test'] >= t).astype(int)
    for gv in ['category', 'provider']:
        g = te[gv].values; bs = []
        for _ in range(1000):
            ix = rng.integers(0, len(yte), len(yte)); bs.append(fnr_gap(yte[ix], h[ix], g[ix]))
        boot.append(dict(model=name, group_var=gv, fnr_gap=fnr_gap(yte, h, g), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
pd.DataFrame(boot).to_csv(os.path.join(OUT, 'rq4_fnr_gap_bootstrap.csv'), index=False)

# ---------------- RQ4b mitigation on LightGBM
def lgbm(sw):
    m = lgb.LGBMClassifier(n_estimators=S['lightgbm_best_iteration'], **LGB)
    return m.fit(Xtr, ytr, sample_weight=sw)
grp = (tr.category + '|' + tr.provider).values
pg = pd.Series(grp).value_counts(normalize=True); py = pd.Series(ytr).value_counts(normalize=True)
pgy = pd.Series(list(zip(grp, ytr))).value_counts(normalize=True)
w_kc = np.array([pg[g] * py[y] / pgy[(g, y)] for g, y in zip(grp, ytr)])
w_rep = tr.w_sub.fillna(0).values / tr.w_test.values; w_rep = np.where(np.isfinite(w_rep), w_rep, 0); w_rep = w_rep / w_rep[w_rep > 0].mean()
mit = {'LightGBM (no mitigation)': models['LightGBM'],
       'Reweighing by group and label (Kamiran & Calders)': lgbm(w_kc * balanced(ytr)),
       'Subscriber representation weights (RQ3b)': lgbm(np.clip(w_rep, 0.05, 20) * balanced(ytr))}
mrows, mgroups = [], []
for name, m in mit.items():
    pv, pt = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]; t = best_threshold(yva, pv)
    r = metrics(yte, pt, t); r.update(mitigation=name, threshold=t); mrows.append(r); mgroups += group_table(te, yte, pt, t, name, 'test')
# post-processing: per-category thresholds set on 2022 so each category's recall equals the overall validation recall (equal opportunity)
pv, pt = probs['LightGBM']['val'], probs['LightGBM']['test']; t0_ = best_threshold(yva, pv); target = recall_score(yva, (pv >= t0_).astype(int))
tg = {}
for c in CATS:
    m = (va.category == c).values & (yva == 1); s = np.sort(pv[m]); tg[c] = float(s[int(np.floor((1 - target) * len(s)))]) if len(s) else t0_
tt = te.category.map(tg).values; h = (pt >= tt).astype(int)
tn, fp, fn, tp = confusion_matrix(yte, h).ravel()
r = dict(accuracy=accuracy_score(yte, h), precision=precision_score(yte, h), recall=recall_score(yte, h), f1=f1_score(yte, h), auc=roc_auc_score(yte, pt),
         brier=brier_score_loss(yte, pt), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), mitigation='Group thresholds for equal recall (Hardt et al.)', threshold=np.nan)
mrows.append(r)
mgroups += group_table(te.assign(_t=tt), yte, pt - tt + 0.5, 0.5, r['mitigation'], 'test')
mr = pd.DataFrame(mrows); mg = pd.DataFrame(mgroups); mfs = fair_summary(mg.rename(columns={'model': 'model'}))
mr = mr.merge(mfs[mfs.group_var == 'category'][['model', 'fnr_gap', 'four_fifths', 'worst_group']].rename(columns={'model': 'mitigation', 'fnr_gap': 'fnr_gap_category', 'four_fifths': 'four_fifths_category', 'worst_group': 'worst_category'}), on='mitigation')
mr = mr.merge(mfs[mfs.group_var == 'provider'][['model', 'fnr_gap', 'four_fifths', 'worst_group']].rename(columns={'model': 'mitigation', 'fnr_gap': 'fnr_gap_provider', 'four_fifths': 'four_fifths_provider', 'worst_group': 'worst_provider'}), on='mitigation')
mr.to_csv(os.path.join(OUT, 'rq4b_mitigation.csv'), index=False); mg.to_csv(os.path.join(OUT, 'rq4b_mitigation_groups.csv'), index=False)
S['group_thresholds'] = tg
print(mr[['mitigation', 'auc', 'f1', 'recall', 'fnr_gap_category', 'four_fifths_category', 'fnr_gap_provider']].round(3).to_string(), flush=True)

# ---------------- explanation: SHAP values from LightGBM (TreeSHAP via pred_contrib) on 5,000 test rows
ix = rng.choice(len(yte), 5000, replace=False)
contrib = models['LightGBM'].booster_.predict(Xte[ix], num_iteration=S['lightgbm_best_iteration'], pred_contrib=True)[:, :-1]
orig = [f.split('__', 1)[1] for f in fnames]
base = []
for f in orig:
    for c in CAT_F:
        if f.startswith(c + '_'): base.append(c); break
    else: base.append(f)
sh = pd.DataFrame(np.abs(contrib), columns=fnames).T.groupby(base).sum().T.mean().sort_values(ascending=False)
sh.rename('mean_abs_shap').to_csv(os.path.join(OUT, 'rq4_shap_importance.csv'))
sig = pd.DataFrame(dict(signal_dbm=te.signal_dbm.fillna(med_sig).values[ix], shap=contrib[:, fnames.index('num__signal_dbm')]))
sig.to_csv(os.path.join(OUT, 'rq4_shap_signal.csv'), index=False)
cm = []
for name in models:
    r = perf[(perf.model == name) & (perf.split == 'test')].iloc[0]; cm.append(dict(model=name, tn=r.tn, fp=r.fp, fn=r.fn, tp=r.tp))
pd.DataFrame(cm).to_csv(os.path.join(OUT, 'rq4_confusion_test.csv'), index=False)
if MD:
    os.makedirs(MD, exist_ok=True)
    joblib.dump(dict(preprocess=ct, model=models['LightGBM'], threshold=float(perf[(perf.model == 'LightGBM') & (perf.split == 'val')].threshold.iloc[0]),
                     group_thresholds=tg, poor_mbps=thr, med_sig=float(med_sig), med_act=float(med_act), features=CAT_F + NUM_F, trained_on='2018-2021'),
                os.path.join(MD, 'lightgbm_poor_speed.joblib'), compress=3)
json.dump(S, open(os.path.join(OUT, 'classifier_summary.json'), 'w'), indent=1, default=float)
print(json.dumps(S, indent=1, default=float)); print(fs[fs.split == 'test'].round(3).to_string()); print('DONE', round(time.time() - t0))
