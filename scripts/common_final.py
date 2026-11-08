"""Shared loaders for the final-report scripts (12, 13, 14)."""
import os
import numpy as np
import pandas as pd

CATS = ['Metro', 'A', 'B', 'C']
PROVS = ['Jio', 'Airtel', 'Vi', 'BSNL']


def active_subscribers(eda_dir):
    """Mean active (VLR) subscribers per year x TRAI circle x provider from the parsed TRAI tables."""
    sub = pd.read_csv(os.path.join(eda_dir, 'trai_subscribers_by_circle_operator.csv'))
    sub['year'] = sub.month.str[:4].astype(int)
    sub['vlr_pct'] = pd.to_numeric(sub.vlr_pct, errors='coerce')
    sub['active'] = sub.subscribers * sub.vlr_pct.fillna(sub.vlr_pct.median()) / 100
    return (sub.groupby(['year', 'circle', 'operator'], as_index=False).active.mean()
               .rename(columns={'operator': 'provider', 'circle': 'circle_trai'}))


def load_sample(eda_dir, edaf_dir):
    """De-duplicated stratified 4G download sample with log speed and log active subscribers."""
    df = pd.read_csv(os.path.join(edaf_dir, 'analysis_sample_4g_download_dedup.csv'))
    df['log_speed'] = np.log1p(df.speed_mbps)
    df['circle_trai'] = df.circle.replace({'Chennai': 'Tamil Nadu'})
    df = df.merge(active_subscribers(eda_dir), on=['year', 'circle_trai', 'provider'], how='left')
    df['log_active'] = np.log(df.active / 1e6)
    df['category'] = pd.Categorical(df.category, CATS)
    df['provider'] = pd.Categorical(df.provider, PROVS)
    return df


def weights(df, edaf_dir, eda_dir):
    """Two weights per sample row.
    w_test: design weight = population de-duplicated tests in the cell / sample tests in the cell (per-test view).
    w_sub : within each year, circle x provider cells carry their share of active subscribers (per-subscriber view).
    Chennai shares the Tamil Nadu TRAI figure, split by test volume. Cells with no TRAI subscribers get w_sub = 0."""
    pop = pd.read_csv(os.path.join(edaf_dir, 'pop_4g_dl_circle_provider_year.csv'))
    key = ['circle', 'provider', 'year']
    ns = df.groupby(key, observed=True).size().rename('n_s').reset_index()
    ns['provider'] = ns.provider.astype(str)
    cell = ns.merge(pop[key + ['n']], on=key, how='left').rename(columns={'n': 'n_pop'})
    cell['w_test'] = cell.n_pop / cell.n_s
    cell['circle_trai'] = cell.circle.replace({'Chennai': 'Tamil Nadu'})
    act = active_subscribers(eda_dir)
    cell = cell.merge(act, on=['year', 'circle_trai', 'provider'], how='left')
    # split the Tamil Nadu figure between Chennai and Tamil Nadu by test volume
    tot = cell.groupby(['circle_trai', 'provider', 'year']).n_pop.transform('sum')
    cell['active_cell'] = cell.active * cell.n_pop / tot
    cell['active_cell'] = cell.active_cell.fillna(0)
    ty = cell.groupby('year').n_pop.transform('sum')
    share = cell.active_cell / cell.groupby('year').active_cell.transform('sum')
    cell['w_sub'] = share * ty / cell.n_s
    out = df.copy(); out['provider_s'] = out.provider.astype(str)
    out = out.merge(cell[['circle', 'provider', 'year', 'w_test', 'w_sub']].rename(columns={'provider': 'provider_s'}),
                    on=['circle', 'provider_s', 'year'], how='left').drop(columns='provider_s')
    return out


def wmedian(x, w):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w); return float(x[np.searchsorted(c, c[-1] / 2)])
