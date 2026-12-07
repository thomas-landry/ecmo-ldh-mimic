import pandas as pd

from ldh_core import con

LACTATE = 50813
ECMO_CODES = "('5A1522F', '5A1522G', '5A1522H', '5A15223', '5A15A2F', '5A15A2G', '5A15A2H')"


def use(tvb):
    con.register("tvb_", tvb[["stay_id", "subject_id", "hadm_id", "ecmo_start", "ecmo_hours"]])


def lactate_values(tvb):
    use(tvb)
    lac = con.execute(f"""
        SELECT t.stay_id, log2(le.valuenum) log2_lactate, date_diff('second', t.ecmo_start, le.charttime) / 3600.0 h
        FROM tvb_ t JOIN mimiciv_hosp.labevents le ON le.subject_id = t.subject_id
         AND le.charttime >= t.ecmo_start - INTERVAL 24 HOUR
         AND le.charttime <= t.ecmo_start + t.ecmo_hours * INTERVAL 1 HOUR
        WHERE le.itemid = {LACTATE} AND le.valuenum > 0""").df()
    return lac.groupby(["stay_id", "h"], as_index=False).log2_lactate.mean()


def draw_counts(draws, tvb):
    cnt = pd.concat([pd.DataFrame({"stay_id": draws.stay_id, "h": draws.h, "d": 1}),
                     pd.DataFrame({"stay_id": draws.stay_id, "h": draws.h + 48, "d": -1})])
    cnt = cnt.merge(tvb[["stay_id", "ecmo_hours"]], on="stay_id").query("h <= ecmo_hours")
    cnt = cnt.groupby(["stay_id", "h"], as_index=False).d.sum().sort_values(["stay_id", "h"])
    cnt["n48"] = cnt.groupby("stay_id").d.cumsum()
    return cnt


def sofa_steps(tvb):
    use(tvb)
    so = con.execute("""
        SELECT t.stay_id, date_diff('second', t.ecmo_start, s.endtime) / 3600.0 h, s.sofa_24hours sofa_tv
        FROM tvb_ t JOIN mimiciv_derived.sofa s USING (stay_id)
        WHERE s.endtime >= t.ecmo_start - INTERVAL 24 HOUR AND s.endtime <= t.ecmo_start + t.ecmo_hours * INTERVAL 1 HOUR
          AND s.sofa_24hours IS NOT NULL""").df().sort_values(["stay_id", "h"])
    return so[so.groupby("stay_id").sofa_tv.diff().ne(0)]


def covid_stays(tvb):
    use(tvb)
    return set(con.execute("""
        SELECT DISTINCT t.stay_id FROM tvb_ t JOIN mimiciv_hosp.diagnoses_icd d ON d.hadm_id = t.hadm_id
        WHERE d.icd_version = 10 AND d.icd_code = 'U071'""").df().stay_id)


def coded_stays(tvb):
    use(tvb)
    return set(con.execute(f"""
        SELECT DISTINCT t.stay_id FROM tvb_ t JOIN mimiciv_hosp.procedures_icd p ON p.hadm_id = t.hadm_id
        WHERE (p.icd_version = 9 AND p.icd_code = '3965') OR (p.icd_version = 10 AND p.icd_code IN {ECMO_CODES})""").df().stay_id)


def era_of(tvb):
    anchor = con.execute("SELECT subject_id, anchor_year_group FROM mimiciv_hosp.patients").df()
    return tvb.set_index("stay_id").subject_id.map(anchor.set_index("subject_id").anchor_year_group)
