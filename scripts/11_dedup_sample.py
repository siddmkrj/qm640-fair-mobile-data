"""Final report: de-duplicated data, population counts, threshold, and stratified analysis sample.
Usage: python3 scripts/11_dedup_sample.py <parquet_dir> <out_dir>

Why: 6.9% of MySpeed rows repeat all eight raw fields. By chance alone, fewer than 0.5% would repeat,
so the repeats are treated as export duplicates and dropped (one copy kept).
Outputs (out_dir):
  dedup_log.csv                       rows before and after de-duplication, per year
  pop_tests_circle_provider_year.csv  all de-duplicated tests (any technology) per circle x provider x year (RQ3, RQ5)
  pop_4g_dl_circle_provider_year.csv  de-duplicated 4G download tests with a circle, per cell, with median speed (design weights)
  threshold.csv                       20th percentile of 4G download speed, training years 2018-2021 and other windows
  analysis_sample_4g_download_dedup.csv  up to 15,000 tests per provider x circle category, seed 0.42
"""
import duckdb, sys, os
P, OUT = sys.argv[1] + "/*.parquet", sys.argv[2]
os.makedirs(OUT, exist_ok=True)
TMP = os.path.expanduser("~/ducktmp"); DD = os.path.join(TMP, "dedup"); os.makedirs(DD, exist_ok=True)
con = duckdb.connect()
con.execute(f"SET memory_limit='1500MB'; SET threads=3; SET preserve_insertion_order=false; SET temp_directory='{TMP}'")
con.execute(f"""
CREATE VIEW raw AS SELECT * FROM read_parquet('{P}');
CREATE VIEW clean AS
SELECT
  CASE operator WHEN 'JIO' THEN 'Jio' WHEN 'AIRTEL' THEN 'Airtel'
       WHEN 'IDEA' THEN 'Vi' WHEN 'VODAFONE' THEN 'Vi' WHEN 'Vi India' THEN 'Vi'
       WHEN 'CELLONE' THEN 'BSNL' WHEN 'BSNL' THEN 'BSNL' END AS provider,
  operator AS operator_raw, technology, download AS test_type, speed_kbps, speed_kbps / 1000.0 AS speed_mbps,
  CASE WHEN speed_kbps >= 149000 THEN 1 ELSE 0 END AS speed_capped,
  TRY_CAST(signal_strength AS DOUBLE) AS signal_dbm,
  CASE WHEN lsa = 'NA' OR lsa IS NULL THEN NULL ELSE lsa END AS circle,
  CASE
    WHEN lsa IN ('Delhi','Mumbai','Kolkata','Chennai') THEN 'Metro'
    WHEN lsa IN ('Maharashtra','Gujarat','Andhra Pradesh','Karnataka','Tamil Nadu') THEN 'A'
    WHEN lsa IN ('Kerala','Punjab','Haryana','UP East','UP West','Rajasthan','Madhya Pradesh','West Bengal') THEN 'B'
    WHEN lsa IN ('Himachal Pradesh','Bihar','Orissa','Assam','North East','Jammu & Kashmir') THEN 'C'
    ELSE NULL END AS category,
  month, year
FROM raw
WHERE (year BETWEEN 2019 AND 2024 OR (year = 2018 AND month >= 4))
  AND operator NOT IN ('DOLPHIN','UNINOR');
""")
log = []
for y in range(2018, 2025):
    f = os.path.join(DD, f"y{y}.parquet")
    if not os.path.exists(f):
        con.execute(f"""COPY (SELECT DISTINCT provider, operator_raw, technology, test_type, speed_kbps, speed_mbps, speed_capped,
                        signal_dbm, circle, category, month, year FROM clean WHERE year = {y}) TO '{f}' (FORMAT PARQUET)""")
    before = con.execute(f"SELECT count(*) FROM clean WHERE year = {y}").fetchone()[0]
    after = con.execute(f"SELECT count(*) FROM read_parquet('{f}')").fetchone()[0]
    log.append((y, before, after)); print("year", y, before, after, flush=True)
import pandas as pd
d = pd.DataFrame(log, columns=["year", "rows_before", "rows_after"]); d["duplicates_dropped"] = d.rows_before - d.rows_after
d["dup_rate"] = d.duplicates_dropped / d.rows_before; d.to_csv(os.path.join(OUT, "dedup_log.csv"), index=False); print(d)

con.execute(f"CREATE VIEW dd AS SELECT * FROM read_parquet('{DD}/y*.parquet')")
def save(name, sql):
    df = con.execute(sql).df(); df.to_csv(os.path.join(OUT, name + ".csv"), index=False); print(name, df.shape, flush=True); return df
save("pop_tests_circle_provider_year", "SELECT circle, category, provider, year, count(*) n FROM dd WHERE circle IS NOT NULL GROUP BY 1,2,3,4 ORDER BY 1,3,4")
save("pop_4g_dl_circle_provider_year", """SELECT circle, category, provider, year, count(*) n, median(speed_mbps) median_mbps
  FROM dd WHERE technology='4G' AND test_type='download' AND circle IS NOT NULL GROUP BY 1,2,3,4 ORDER BY 1,3,4""")
save("threshold", """
SELECT 'train 2018-2021' AS window, quantile_cont(speed_mbps, 0.2) p20, count(*) n FROM dd WHERE technology='4G' AND test_type='download' AND circle IS NOT NULL AND year <= 2021
UNION ALL SELECT 'all 2018-2024', quantile_cont(speed_mbps, 0.2), count(*) FROM dd WHERE technology='4G' AND test_type='download' AND circle IS NOT NULL
UNION ALL SELECT 'test 2023-2024', quantile_cont(speed_mbps, 0.2), count(*) FROM dd WHERE technology='4G' AND test_type='download' AND circle IS NOT NULL AND year >= 2023""")
save("dedup_counts_4g_dl", """SELECT count(*) n_4g_dl, count(circle) n_with_circle, count(CASE WHEN circle IS NOT NULL AND signal_dbm IS NOT NULL THEN 1 END) n_circle_signal,
  median(speed_mbps) median_mbps, avg(speed_mbps) mean_mbps FROM dd WHERE technology='4G' AND test_type='download'""")
con.execute("SELECT setseed(0.42)")
f = os.path.join(OUT, "analysis_sample_4g_download_dedup.csv")
con.execute(f"""
COPY (
  SELECT provider, category, circle, year, month, speed_mbps, speed_capped, signal_dbm
  FROM (SELECT *, row_number() OVER (PARTITION BY provider, category ORDER BY random()) rn
        FROM dd WHERE technology='4G' AND test_type='download' AND circle IS NOT NULL)
  WHERE rn <= 15000 ORDER BY provider, category, year, month
) TO '{f}' (HEADER, DELIMITER ',')""")
print("sample rows:", con.execute(f"SELECT count(*) FROM read_csv_auto('{f}')").fetchone(), flush=True)
print("DONE")
