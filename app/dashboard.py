"""Fair Mobile Data Service dashboard (QM 640 capstone).
Run from the repository root:  streamlit run app/dashboard.py
Reads only the aggregate outputs in data/ and the trained model in models/. No personal data."""
import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, 'data', 'tables_final')
E = os.path.join(ROOT, 'data', 'eda_final')
CAT = {'Delhi': 'Metro', 'Mumbai': 'Metro', 'Kolkata': 'Metro', 'Chennai': 'Metro', 'Maharashtra': 'A', 'Gujarat': 'A', 'Andhra Pradesh': 'A',
       'Karnataka': 'A', 'Tamil Nadu': 'A', 'Kerala': 'B', 'Punjab': 'B', 'Haryana': 'B', 'UP East': 'B', 'UP West': 'B', 'Rajasthan': 'B',
       'Madhya Pradesh': 'B', 'West Bengal': 'B', 'Himachal Pradesh': 'C', 'Bihar': 'C', 'Orissa': 'C', 'Assam': 'C', 'North East': 'C',
       'Jammu & Kashmir': 'C'}

st.set_page_config(page_title='Fair Mobile Data Service', layout='wide')


@st.cache_data
def load(name, folder=T):
    return pd.read_csv(os.path.join(folder, name))


@st.cache_resource
def model():
    return joblib.load(os.path.join(ROOT, 'models', 'lightgbm_poor_speed.joblib'))


st.title('Fair Mobile Data Service in India')
st.caption('MySpeed crowdsourced tests (TRAI, data.gov.in) and TRAI subscriber data, April 2018 to December 2024. '
           'Speeds are de-duplicated 4G download tests. Source code: github.com/siddmkrj/qm640-fair-mobile-data')
tab1, tab2, tab3, tab4 = st.tabs(['1. Speed by circle', '2. Who is measured', '3. Model fairness', '4. Poor-speed risk check'])

with tab1:
    pop = load('pop_4g_dl_circle_provider_year.csv', E)
    c1, c2 = st.columns([1, 3])
    circle = c1.selectbox('Circle', sorted(pop.circle.unique()), index=sorted(pop.circle.unique()).index('Bihar'))
    c1.metric('Circle category', CAT[circle])
    g = pop[pop.circle == circle].pivot_table(index='year', columns='provider', values='median_mbps'); g.index = g.index.astype(str)
    c2.subheader(f'Median 4G download speed (Mbps), {circle}')
    c2.line_chart(g)
    st.markdown('**Adjusted Category C gap by provider** (mixed model with signal and load controls, log points; negative means slower than Metro)')
    gap = load('rq2_adjusted_C_gap_by_provider.csv')
    gap['gap %'] = gap.gap_pct.round(1); gap['95% CI (log)'] = gap.lo.round(3).astype(str) + ' to ' + gap.hi.round(3).astype(str)
    st.dataframe(gap[['provider', 'gap %', '95% CI (log)', 'p']].round(3), hide_index=True)

with tab2:
    rep = load('rq3_representation_by_circle.csv')
    circle2 = st.selectbox('Circle ', sorted(rep.circle.unique()), index=sorted(rep.circle.unique()).index('Bihar'))
    r = rep[rep.circle == circle2].set_index('provider')
    c1, c2 = st.columns(2)
    c1.subheader('Test share and subscriber share')
    c1.bar_chart(r[['test_share', 'subscriber_share']])
    c2.subheader('Representation ratio (1 = fair)')
    c2.bar_chart(r[['representation_ratio']])
    cov = load('rq5_tests_per_1000_active_by_circle.csv').sort_values('tests_per_1000_active_per_year')
    st.subheader('Tests per 1,000 active subscribers per year, by circle')
    st.bar_chart(cov.set_index('circle')[['tests_per_1000_active_per_year']])
    st.caption('Low values mean the circle is under-measured. Use this to target awareness campaigns for the MySpeed app.')

with tab3:
    gm = load('rq4_group_metrics.csv')
    m = st.selectbox('Model', ['LightGBM', 'Logistic regression (baseline)', 'MLP neural network (64-32)', 'Rule: weak signal (current practice)'])
    gv = st.radio('Group by', ['category', 'provider'], horizontal=True)
    x = gm[(gm.model == m) & (gm.split == 'test') & (gm.group_var == gv)].set_index('group')
    c1, c2 = st.columns(2)
    c1.subheader('False-negative rate (missed poor tests), 2023 to 2024')
    c1.bar_chart(x[['fnr']])
    c2.subheader('Selection rate (share flagged poor)')
    c2.bar_chart(x[['selection_rate']])
    ff = x.selection_rate.min() / x.selection_rate.max()
    st.metric('Four-fifths ratio', f'{ff:.2f}', delta='passes' if ff >= 0.8 else 'fails (below 0.80)', delta_color='normal' if ff >= 0.8 else 'inverse')
    st.subheader('Mitigation options for LightGBM')
    mit = load('rq4b_mitigation.csv')
    st.dataframe(mit[['mitigation', 'auc', 'recall', 'fnr_gap_category', 'fnr_gap_provider', 'four_fifths_category']].round(3), hide_index=True)

with tab4:
    M = model()
    st.write(f"Flags a 4G download test as poor (below {M['poor_mbps']:.2f} Mbps). Model: LightGBM trained on {M['trained_on']} data.")
    c1, c2, c3 = st.columns(3)
    prov = c1.selectbox('Provider', ['Jio', 'Airtel', 'Vi', 'BSNL'])
    circ = c2.selectbox('Circle  ', sorted(CAT), index=sorted(CAT).index('Bihar'))
    month = c3.slider('Month', 1, 12, 6)
    sig = st.slider('Signal strength (dBm)', -120, -50, -95)
    load_m = st.number_input('Active subscribers of this provider in this circle (millions)', 0.1, 150.0, 20.0)
    X = pd.DataFrame([dict(provider=prov, category=CAT[circ], circle=circ, signal_dbm=sig, signal_missing=0, log_active=np.log(load_m),
                           month_sin=np.sin(2 * np.pi * month / 12), month_cos=np.cos(2 * np.pi * month / 12))])[M['features']]
    p = float(M['model'].predict_proba(M['preprocess'].transform(X))[0, 1])
    t_fair = M['group_thresholds'].get(CAT[circ], M['threshold'])
    c1, c2, c3 = st.columns(3)
    c1.metric('Probability of poor speed', f'{p:.2f}')
    c2.metric('Flag (single threshold)', 'POOR' if p >= M['threshold'] else 'OK')
    c3.metric('Flag (equal-recall threshold)', 'POOR' if p >= t_fair else 'OK')
    st.warning('Audit finding: this model leans on provider identity. Use it for planning and audit, not to rank providers. See the model card in docs/.')
