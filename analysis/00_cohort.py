import duckdb

from ldh_config import DB, WORK

WORK.mkdir(exist_ok=True)
OUT = WORK / "cohort.parquet"
con = duckdb.connect(DB, read_only=True)
con.execute("SET enable_progress_bar=false")

con.execute("""
CREATE TEMP TABLE ecmo_ce AS
SELECT ce.subject_id, ce.hadm_id, ce.stay_id, ce.charttime, ce.itemid, ce.value
FROM mimiciv_icu.chartevents ce JOIN mimiciv_icu.d_items d USING(itemid)
WHERE d.category='ECMO'""")
con.execute("""
CREATE TEMP TABLE cohort AS
WITH w AS (
  SELECT subject_id, hadm_id, stay_id, min(charttime) ecmo_start, max(charttime) ecmo_end
  FROM ecmo_ce GROUP BY ALL),
mode AS (
  SELECT stay_id, value, count(*) n FROM ecmo_ce WHERE itemid IN (229268, 229840) AND value IS NOT NULL GROUP BY ALL),
dom AS (
  SELECT stay_id, arg_max(value, n) dominant_mode FROM mode GROUP BY stay_id)
SELECT w.*, date_diff('minute', ecmo_start, ecmo_end)/60.0 AS ecmo_hours, dom.dominant_mode,
       p.anchor_age + (year(w.ecmo_start) - p.anchor_year) AS age_at_ecmo,
       p.gender, a.hospital_expire_flag, a.dischtime, a.deathtime, p.dod
FROM w LEFT JOIN dom USING(stay_id)
JOIN mimiciv_hosp.patients p USING(subject_id)
JOIN mimiciv_hosp.admissions a USING(hadm_id)
""")
print(con.execute("""SELECT count(*) stays, count(DISTINCT subject_id) patients, count(DISTINCT hadm_id) admissions
                     FROM cohort""").df().to_string(index=False))
con.execute(f"COPY cohort TO '{OUT}' (FORMAT parquet)")
