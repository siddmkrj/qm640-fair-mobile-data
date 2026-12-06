"""Figures for the final report from the de-duplicated outputs.
Usage: python3 scripts/14_final_figures.py <tables_final_dir> <fig_dir>
Same style as 09_figures.py. EDA figures from 09 are reused unchanged."""
import pandas as pd, numpy as np, sys, os, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
TAB, FIG = sys.argv[1:3]; os.makedirs(FIG, exist_ok=True)
PROV = ['Jio', 'Airtel', 'Vi', 'BSNL']; PC = {'Jio': '#2B6CB0', 'Airtel': '#E05A3A', 'Vi': '#2E9E6B', 'BSNL': '#D9A400'}
CATS = ['Metro', 'A', 'B', 'C']; CC = {'Metro': '#1F3A5F', 'A': '#3F7CAC', 'B': '#7FB2D9', 'C': '#C8102E'}
MODELS = ['Rule: weak signal (current practice)', 'Logistic regression (baseline)', 'LightGBM', 'MLP neural network (64-32)']
SHORT = {'Rule: weak signal (current practice)': 'Signal rule', 'Logistic regression (baseline)': 'Logistic regression',
         'LightGBM': 'LightGBM', 'MLP neural network (64-32)': 'MLP neural network'}
MC = {MODELS[0]: '#BBBBBB', MODELS[1]: '#7FB2D9', MODELS[2]: '#1F3A5F', MODELS[3]: '#C8102E'}
plt.rcParams.update({'font.family': 'serif', 'font.size': 12, 'axes.titlesize': 12, 'axes.labelsize': 12, 'legend.fontsize': 11, 'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.alpha': .25, 'grid.linewidth': .5, 'axes.axisbelow': True})
def save(fig, name): fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=300, facecolor='white'); plt.close(fig)

# representation ratio by category and provider (de-duplicated counts)
r = pd.read_csv(os.path.join(TAB, 'rq3_representation_by_category.csv')); pv = r.pivot(index='category', columns='provider', values='representation_ratio').reindex(CATS)[PROV]
fig, ax = plt.subplots(figsize=(6.5, 3.4)); x = np.arange(len(CATS)); w = .2
for i, pr in enumerate(PROV):
    ax.bar(x + (i - 1.5) * w, pv[pr], w, color=PC[pr], label=pr, linewidth=0)
    for xi, v in zip(x + (i - 1.5) * w, pv[pr]): ax.text(xi, v + .03, f"{v:.2f}", ha='center', fontsize=8.5, rotation=90, va='bottom')
ax.axhline(1, color='#333', lw=1, ls='--'); ax.text(3.5, 1.25, 'parity = 1.0', fontsize=10.5, ha='right')
ax.set_xticks(x); ax.set_xticklabels(CATS); ax.set_xlabel('Circle category'); ax.set_ylabel('Test share ÷ subscriber share')
ax.legend(ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.2)); ax.set_ylim(0, 2.1); save(fig, 'f20_representation_ratio.png')

# tests per 1,000 active subscribers per year, by circle, coloured by category
c = pd.read_csv(os.path.join(TAB, 'rq5_tests_per_1000_active_by_circle.csv')).sort_values('tests_per_1000_active_per_year')
fig, ax = plt.subplots(figsize=(6.5, 5.6))
ax.barh(c.circle, c.tests_per_1000_active_per_year, color=[CC[k] for k in c.category], height=.7, linewidth=0)
for i, v in enumerate(c.tests_per_1000_active_per_year): ax.text(v + .1, i, f"{v:.1f}", va='center', fontsize=10)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=CC[k], label=k) for k in CATS], title='Circle category', frameon=False, loc='lower right', ncol=2); ax.tick_params(axis='y', labelsize=10.5); ax.set_xlim(0, 39)
ax.set_xlabel('Tests per 1,000 active subscribers per year'); save(fig, 'f21_tests_per_1000_by_circle.png')

# RQ2 adjusted Category C gap by provider with 95% CI
g = pd.read_csv(os.path.join(TAB, 'rq2_adjusted_C_gap_by_provider.csv')).set_index('provider').reindex(PROV)
fig, ax = plt.subplots(figsize=(6.5, 3.2)); y = np.arange(len(PROV))[::-1]
pct = lambda v: np.expm1(v) * 100
ax.errorbar(pct(g.gap_log), y, xerr=[pct(g.gap_log) - pct(g.lo), pct(g.hi) - pct(g.gap_log)], fmt='none', ecolor='#555', capsize=4, lw=1.2)
ax.scatter(pct(g.gap_log), y, color=[PC[p] for p in PROV], s=60, zorder=3)
for yi, (v, p) in zip(y, zip(pct(g.gap_log), g.p)): ax.text(v, yi + .3, f"{v:+.1f}% (p = {p:.3f})", ha='center', fontsize=10.5)
ax.axvline(0, color='#333', lw=1, ls='--'); ax.set_yticks(y); ax.set_yticklabels(PROV); ax.set_ylim(-.6, 3.7)
ax.set_xlabel('Category C speed relative to Metro, same provider, after controls (%)'); save(fig, 'f22_rq2_gap_by_provider.png')

# ROC curves on the 2023-2024 test years
roc = pd.read_csv(os.path.join(TAB, 'rq4_roc_test.csv')); perf = pd.read_csv(os.path.join(TAB, 'rq4_performance.csv'))
fig, ax = plt.subplots(figsize=(6.5, 3.9))
for m in MODELS:
    d = roc[roc.model == m]; a = perf[(perf.model == m) & (perf.split == 'test')].auc.iloc[0]
    ax.plot(d.fpr, d.tpr, color=MC[m], lw=2.2 if m == 'LightGBM' else 1.6, label=f"{SHORT[m]}\n(AUC = {a:.3f})")
ax.plot([0, 1], [0, 1], color='#333', lw=1, ls='--', label='Chance\n(AUC = 0.500)')
ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate (recall)'); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
ax.legend(frameon=False, fontsize=10.5, loc='center left', bbox_to_anchor=(1.02, .5), labelspacing=.9); save(fig, 'f23_roc_test.png')

# confusion matrix, LightGBM, test years
cm = pd.read_csv(os.path.join(TAB, 'rq4_confusion_test.csv')).set_index('model').loc['LightGBM']
M = np.array([[cm.tn, cm.fp], [cm.fn, cm.tp]]); tot = M.sum()
fig, ax = plt.subplots(figsize=(5.2, 3.8)); ax.grid(False)
ax.imshow(M, cmap='Greys', vmin=0, vmax=M.max() * 1.6)
lab = [['True negative', 'False positive'], ['False negative', 'True positive']]
for i in range(2):
    for j in range(2): ax.text(j, i, f"{lab[i][j]}\n{M[i, j]:,}\n({M[i, j] / tot * 100:.1f}%)", ha='center', va='center', fontsize=12)
ax.set_xticks([0, 1]); ax.set_xticklabels(['Predicted OK', 'Predicted poor']); ax.set_yticks([0, 1]); ax.set_yticklabels(['Actual OK', 'Actual poor'])
for s in ax.spines.values(): s.set_visible(False)
save(fig, 'f24_confusion_lightgbm.png')

# calibration on the test years
cal = pd.read_csv(os.path.join(TAB, 'rq4_calibration_test.csv'))
fig, ax = plt.subplots(figsize=(6.0, 4.0))
for m in MODELS[1:]:
    d = cal[cal.model == m]; ax.plot(d.mean_pred, d.obs_rate, marker='o', color=MC[m], lw=1.6, label=SHORT[m])
ax.plot([0, 1], [0, 1], color='#333', lw=1, ls='--', label='Perfect calibration')
ax.set_xlabel('Mean predicted probability (decile)'); ax.set_ylabel('Observed share of poor tests'); ax.set_xlim(0, 1); ax.set_ylim(0, .5)
ax.legend(frameon=False, fontsize=10.5); save(fig, 'f25_calibration_test.png')

# SHAP importance, LightGBM
sh = pd.read_csv(os.path.join(TAB, 'rq4_shap_importance.csv'), index_col=0).mean_abs_shap.sort_values()
nice = {'provider': 'Provider', 'signal_dbm': 'Signal strength (dBm)', 'circle': 'Circle', 'log_active': 'Log active subscribers (load)',
        'signal_missing': 'Signal missing flag', 'month_sin': 'Month (sine)', 'category': 'Circle category', 'month_cos': 'Month (cosine)'}
fig, ax = plt.subplots(figsize=(6.5, 3.0)); ax.barh([nice.get(i, i) for i in sh.index], sh.values, color='#1F3A5F', height=.6, linewidth=0)
for i, v in enumerate(sh.values): ax.text(v + .001, i, f"{v:.3f}", va='center', fontsize=10.5)
ax.set_xlabel('Mean |SHAP value| (log-odds), 5,000 test rows'); save(fig, 'f26_shap_importance.png')

# FNR by group for all four models, test years
gm = pd.read_csv(os.path.join(TAB, 'rq4_group_metrics.csv')); gm = gm[gm.split == 'test']
for gv, order, name, xl in [('category', CATS, 'f27_fnr_by_category.png', 'Circle category'), ('provider', PROV, 'f28_fnr_by_provider.png', 'Provider')]:
    sub = gm[gm.group_var == gv]; x = np.arange(len(order)); w = .2
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for i, m in enumerate(MODELS):
        v = sub[sub.model == m].set_index('group').reindex(order).fnr
        ax.bar(x + (i - 1.5) * w, v, w, color=MC[m], label=SHORT[m], linewidth=0)
    ax.set_xticks(x); ax.set_xticklabels(order); ax.set_xlabel(xl); ax.set_ylabel('FNR, 2023–2024'); ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=10.5, ncol=4, loc='lower center', bbox_to_anchor=(.5, 1.0), columnspacing=1, handlelength=1.2); save(fig, name)

# mitigation trade-off: AUC against category and provider FNR gap
mi = pd.read_csv(os.path.join(TAB, 'rq4b_mitigation.csv'))
lab = {'LightGBM (no mitigation)': 'No mitigation', 'Reweighing by group and label (Kamiran & Calders)': 'Reweighing (group × label)',
       'Subscriber representation weights (RQ3b)': 'Subscriber weights', 'Group thresholds for equal recall (Hardt et al.)': 'Group thresholds'}
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for _, r in mi.iterrows():
    ax.annotate('', xy=(r.fnr_gap_provider, r.auc), xytext=(r.fnr_gap_category, r.auc), arrowprops=dict(arrowstyle='-', color='#BBBBBB', lw=1))
ax.scatter(mi.fnr_gap_category, mi.auc, s=70, color='#C8102E', label='FNR gap across circle categories', zorder=3)
ax.scatter(mi.fnr_gap_provider, mi.auc, s=70, marker='s', color='#1F3A5F', label='FNR gap across providers', zorder=3)
off = {'No mitigation': (.02, .005, 'left'), 'Group thresholds': (0, -.012, 'center'), 'Subscriber weights': (0, .006, 'center'), 'Reweighing (group × label)': (0, .006, 'left')}
for _, r in mi.iterrows():
    L = lab[r.mitigation]; dx, dy, ha = off[L]; ax.text(r.fnr_gap_category + dx, r.auc + dy, L, fontsize=10.5, ha=ha)
ax.set_xlabel('False-negative-rate gap, 2023–2024 (lower is fairer)'); ax.set_ylabel('AUC, 2023–2024'); ax.set_xlim(0, 1); ax.set_ylim(.56, .70)
ax.legend(frameon=False, fontsize=10.5, loc='lower right'); save(fig, 'f29_mitigation_tradeoff.png')
print('final figures written')
