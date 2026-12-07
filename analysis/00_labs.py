import duckdb

from ldh_config import BILI, DB, LDH, WORK

con = duckdb.connect(DB, read_only=True)
con.execute("SET enable_progress_bar=false")
con.execute(f"CREATE TEMP TABLE cohort AS SELECT * FROM '{WORK / 'cohort.parquet'}'")
con.execute(f"""
CREATE TEMP TABLE labs AS
SELECT le.labevent_id, c.stay_id, le.itemid, le.charttime, le.valuenum
FROM mimiciv_hosp.labevents le JOIN cohort c ON le.subject_id = c.subject_id
 AND le.charttime BETWEEN c.ecmo_start - INTERVAL 7 DAY AND greatest(c.ecmo_end, c.dischtime)
WHERE le.itemid IN ({LDH}, {BILI}) AND le.valuenum IS NOT NULL
ORDER BY c.stay_id, le.itemid, le.charttime, le.labevent_id""")
print(con.execute("""
SELECT l.itemid, d.label, count(*) n_rows, count(DISTINCT l.stay_id) stays,
  count(DISTINCT CASE WHEN l.charttime BETWEEN c.ecmo_start AND c.ecmo_end THEN l.stay_id END) stays_in_window,
  count(CASE WHEN l.charttime BETWEEN c.ecmo_start AND c.ecmo_end THEN 1 END) rows_in_window
FROM labs l JOIN cohort c USING(stay_id) JOIN mimiciv_hosp.d_labitems d USING(itemid) GROUP BY ALL ORDER BY 1""").df().to_string(index=False))
con.execute(f"COPY labs TO '{WORK / 'labs.parquet'}' (FORMAT parquet)")
