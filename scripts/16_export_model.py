"""Refit and save the deployed LightGBM poor-speed model with the settings chosen in script 13.
Run on the machine that serves the dashboard, so the saved file matches its library versions.
Usage: python3 scripts/16_export_model.py <eda_dir> <eda_final_dir> <tables_final_dir> <model_dir>"""
import sys, os, json
import numpy as np, pandas as pd, joblib, lightgbm as lgb
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
sys.path.insert(0, os.path.dirname(__file__))
from common_final import load_sample
EDA, EDAF, TAB, MD = sys.argv[1:5]; os.makedirs(MD, exist_ok=True)
S = json.load(open(os.path.join(TAB, 'classifier_summary.json')))
perf = pd.read_csv(os.path.join(TAB, 'rq4_performance.csv'))
thr = S['threshold_mbps']
df = load_sample(EDA, EDAF); df = df[df.year <= 2021].copy()
df['category'] = df.category.astype(str); df['provider'] = df.provider.astype(str)
y = (df.speed_mbps < thr).astype(int).values
CAT_F, NUM_F = ['provider', 'category', 'circle'], ['signal_dbm', 'signal_missing', 'log_active', 'month_sin', 'month_cos']
ms, ma = df.signal_dbm.median(), df.log_active.median()
X = df[CAT_F].copy(); X['signal_missing'] = df.signal_dbm.isna().astype(int); X['signal_dbm'] = df.signal_dbm.fillna(ms)
X['log_active'] = df.log_active.fillna(ma); X['month_sin'] = np.sin(2 * np.pi * df.month / 12); X['month_cos'] = np.cos(2 * np.pi * df.month / 12)
X = X[CAT_F + NUM_F]
ct = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_F), ('num', StandardScaler(), NUM_F)]).fit(X)
w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
m = lgb.LGBMClassifier(n_estimators=S['lightgbm_best_iteration'], learning_rate=0.05, num_leaves=15, min_child_samples=500, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1).fit(ct.transform(X), y, sample_weight=w)
t = float(perf[(perf.model == 'LightGBM') & (perf.split == 'val')].threshold.iloc[0])
joblib.dump(dict(preprocess=ct, model=m, threshold=t, group_thresholds=S['group_thresholds'], poor_mbps=thr, med_sig=float(ms), med_act=float(ma),
                 features=CAT_F + NUM_F, trained_on='2018-2021'), os.path.join(MD, 'lightgbm_poor_speed.joblib'), compress=3)
print('saved', os.path.join(MD, 'lightgbm_poor_speed.joblib'), 'trees', S['lightgbm_best_iteration'], 'threshold', round(t, 3))
