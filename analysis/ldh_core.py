import duckdb
import numpy as np
import pandas as pd
from lifelines.utils import add_covariate_to_timeline

from ldh_config import BILI, DB, LDH, WORK

TV_COV = ["log2_ldh", "log2_peak", "sofa", "age_at_ecmo"]
BASE_COLS = ["stay_id", "mode", "log2_peak", "sofa", "age_at_ecmo", "ln_lactate", "ln_bili"]

con = duckdb.connect(DB, read_only=True)
con.execute("SET enable_progress_bar=false")
coh = con.execute(f"SELECT * FROM '{WORK / 'cohort.parquet'}'").df()
coh["mode"] = np.where(coh.dominant_mode == "VV", "VV", "VA/VAV")
labs = con.execute(f"SELECT stay_id, itemid, charttime, valuenum FROM '{WORK / 'labs.parquet'}' WHERE valuenum IS NOT NULL").df()
labs = labs.merge(coh[["stay_id", "ecmo_start"]], on="stay_id")
labs["h"] = (labs.charttime - labs.ecmo_start).dt.total_seconds() / 3600

con.register("coh_", coh[["stay_id", "hadm_id", "ecmo_start"]])
_sofa = con.execute("""
    SELECT c.stay_id, max(s.sofa_24hours) sofa FROM coh_ c JOIN mimiciv_derived.sofa s USING (stay_id)
    WHERE s.endtime > c.ecmo_start AND s.endtime <= c.ecmo_start + INTERVAL 24 HOUR GROUP BY 1""").df()
_lact = con.execute("""
    SELECT c.stay_id, max(b.lactate) lactate FROM coh_ c JOIN mimiciv_derived.bg b USING (hadm_id)
    WHERE b.lactate IS NOT NULL AND b.charttime >= c.ecmo_start - INTERVAL 24 HOUR
      AND b.charttime < c.ecmo_start + INTERVAL 24 HOUR GROUP BY 1""").df()
coh = coh.merge(_sofa, on="stay_id", how="left").merge(_lact, on="stay_id", how="left")

_death_t = coh.deathtime.fillna(pd.to_datetime(coh.dod) + pd.Timedelta(hours=12))
coh["death_d"] = (_death_t - coh.ecmo_start).dt.total_seconds() / 86400
coh["disch_d"] = (coh.dischtime - coh.ecmo_start).dt.total_seconds() / 86400


def window(item, lo, hi):
    return labs[(labs.itemid == item) & (labs.h >= lo) & (labs.h < hi)]


def tv_base():
    alive = coh.death_d.isna() | (coh.death_d > 1)
    d = coh[(coh.age_at_ecmo >= 18) & alive & (coh.ecmo_hours >= 24)]
    d = d.sort_values("ecmo_start").drop_duplicates("subject_id").copy()
    d["log2_peak"] = np.log2(d.stay_id.map(window(LDH, -24, 24).groupby("stay_id").valuenum.max()))
    d["ln_bili"] = np.log(d.stay_id.map(window(BILI, -24, 24).groupby("stay_id").valuenum.max()))
    d["ln_lactate"] = np.log(d.lactate)
    d["died_on_ecmo"] = (d.death_d * 24 <= d.ecmo_hours + 24).astype(int)
    return d[d.log2_peak.notna()]


def ldh_draws(base):
    d = labs[(labs.itemid == LDH) & (labs.valuenum > 0)].merge(base[["stay_id", "ecmo_hours"]], on="stay_id")
    return d[d.h <= d.ecmo_hours]


def add_series(rows, cv, lag=24, init=None):
    entry = rows.groupby("stay_id").start.min()
    out = add_covariate_to_timeline(rows.astype({"event": bool}), cv.copy(), id_col="stay_id", duration_col="t",
                                    event_col="event", delay=lag / 24)
    out = out[out.stop > out.stay_id.map(entry)].astype({"event": int})
    return out.fillna(init) if init else out


def tv_rows(base, H, lag=24, ecmo_only=True):
    if H == "hosp":
        died = base.hospital_expire_flag == 1
        end = base.death_d.where(died, base.disch_d)
    else:
        died = base.death_d <= H
        end = base.death_d.clip(upper=H).fillna(H)
    rows = pd.DataFrame({"stay_id": base.stay_id, "start": 1.0, "stop": end, "event": died.astype(int)})
    v = labs[(labs.itemid == LDH) & (labs.valuenum > 0) & (labs.h >= -24)].merge(base[["stay_id", "ecmo_hours"]], on="stay_id")
    if ecmo_only:
        v = v[v.h <= v.ecmo_hours]
    v = v.assign(t=v.h / 24, log2_ldh=np.log2(v.valuenum)).groupby(["stay_id", "t"], as_index=False).log2_ldh.last()
    out = add_series(rows, v, lag).dropna(subset=["log2_ldh"])
    return out.merge(base[BASE_COLS], on="stay_id")


def split_at_decannulation(rows, part, base):
    off = rows.stay_id.map(base.set_index("stay_id").ecmo_hours + 24) / 24
    r = rows.copy()
    if part == "on":
        keep = r.start < off
        r.loc[r.stop > off, "event"] = 0
        r["stop"] = np.minimum(r.stop, off)
    else:
        keep = r.stop > off
        r["start"] = np.maximum(r.start, off)
    return r[keep]


def on_ecmo_rows(base, lag=24):
    return split_at_decannulation(tv_rows(base, "hosp", lag=lag), "on", base)
