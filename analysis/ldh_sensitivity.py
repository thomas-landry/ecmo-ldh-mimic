import numpy as np
import pandas as pd
from scipy.stats import chi2

from ldh_core import TV_COV, add_series
from ldh_covariates import coded_stays, covid_stays, draw_counts, era_of, lactate_values, sofa_steps
from ldh_models import account, hr_str, lincom, tv_cox

LACT_MODEL = TV_COV + ["log2_lactate"]
SOFA_MODEL = TV_COV + ["sofa_tv"]
CHG_MODEL = TV_COV + ["d_ldh"]


def lr_p(fit, ref, df=1):
    return chi2.sf(2 * (fit.log_likelihood_ - ref.log_likelihood_), df)


def build_rows(tvb, rows, draws):
    cnt = draw_counts(draws, tvb)
    rx = add_series(rows, cnt.assign(t=cnt.h / 24)[["stay_id", "t", "n48"]], init={"n48": 0.0})
    rx["ln_n48"] = np.log1p(rx.n48)
    rx["covid"] = rx.stay_id.isin(covid_stays(tvb)).astype(int)
    rx["ldh_x_va"] = rx.log2_ldh * (rx["mode"] == "VA/VAV")
    return rx


def time_updated_lactate(rows, tvb, acc):
    print("\n-- 6. Time-updated lactate: labevents 50813 as log2, lagged 24 h, added to the primary model (complete case) --")
    lac = lactate_values(tvb)
    rl = add_series(rows, lac.assign(t=lac.h / 24)[["stay_id", "t", "log2_lactate"]])
    nol, dur = rl.log2_lactate.isna(), rl.stop - rl.start
    print(f"  lactate values used: {len(lac)} in {lac.stay_id.nunique()} patients; intervals with no lagged lactate (excluded): "
          f"{nol.sum()} of {len(rl)}, {rl[nol].stay_id.nunique()} patients, {rl[nol].event.sum()} deaths, "
          f"{dur[nol].sum():.2f} of {dur.sum():.0f} person-days")
    print(f"  parameters {len(LACT_MODEL)}; deaths per parameter {rl[~nol].event.sum() / len(LACT_MODEL):.1f} "
          f"(primary model {rows.event.sum() / len(TV_COV):.1f})")
    fit = tv_cox(rl, LACT_MODEL, "TV + time-updated lactate")
    print(f"  time-updated lactate per doubling: HR {hr_str(fit.summary.loc['log2_lactate'])}")
    account(acc, "time-updated lactate", rl, LACT_MODEL)
    return rl


def ordering(rx, acc):
    print("\n-- 7. Lab-ordering frequency: ln(1 + LDH draws in the 48 h ending at the lag time) --")
    tv_cox(rx, TV_COV + ["ln_n48"], "TV + ln(1 + LDH draws in 48 h)")
    account(acc, "lab-ordering, ln(1 + draws)", rx, TV_COV + ["ln_n48"])


def mode_heterogeneity(rx, fit0):
    print("\n-- 8. ECMO mode heterogeneity: log2 LDH x VA/VAV, stratified by mode --")
    for mode, g in rx.groupby("mode"):
        print(f"  {mode}: {g.stay_id.nunique()} patients, {g.event.sum()} deaths")
    fit = tv_cox(rx, TV_COV + ["ldh_x_va"], "TV + LDH x VA/VAV interaction")
    print(f"  HR per doubling, VV:     HR {hr_str(fit.summary.loc['log2_ldh'])}")
    print(f"  HR per doubling, VA/VAV: HR {hr_str(lincom(fit, log2_ldh=1, ldh_x_va=1))}")
    print(f"  interaction (ratio of VA/VAV to VV HR): HR {hr_str(fit.summary.loc['ldh_x_va'])} (Wald); "
          f"likelihood-ratio p={lr_p(fit, fit0):.3f}")


def covid(rx, acc):
    print("\n-- 9. COVID-19 era (ICD-10 U071 on the admission) --")
    cv = rx.drop_duplicates("stay_id")
    print(f"  U071 patients {cv.covid.sum()} of {len(cv)}; VV among them {((cv.covid == 1) & (cv['mode'] == 'VV')).sum()}; "
          f"deaths among them {rx[rx.covid == 1].event.sum()}; patients without U071: {(cv.covid == 0).sum()}, "
          f"deaths {rx[rx.covid == 0].event.sum()}")
    fit = tv_cox(rx, TV_COV + ["covid"], "TV + COVID-19 indicator")
    print(f"  COVID-19 indicator (within the VV stratum): HR {hr_str(fit.summary.loc['covid'])}")
    tv_cox(rx[rx.covid == 0], TV_COV, "TV, excluding COVID-19 patients")
    account(acc, "COVID-19 indicator", rx, TV_COV + ["covid"])


def ldh_change(rows, draws, fit0):
    print("\n-- 10. LDH change: latest minus previous log2 LDH, lagged 24 h with the exposure, 0 at the first draw --")
    dv = draws[draws.h >= -24].assign(t=lambda d: d.h / 24, log2_ldh=lambda d: np.log2(d.valuenum))
    dv = dv.groupby(["stay_id", "t"], as_index=False).log2_ldh.last()
    dv["d_prev"] = dv.groupby("stay_id").log2_ldh.diff()
    dv["d_ldh"], dv["first_draw"] = dv.d_prev.fillna(0.0), dv.d_prev.isna().astype(float)
    rchg = add_series(rows, dv[["stay_id", "t", "d_ldh", "first_draw"]])
    dur = rchg.stop - rchg.start
    print(f"  person-time with no previous draw (change set to 0): {100 * (dur * rchg.first_draw).sum() / dur.sum():.0f}%")
    fit = tv_cox(rchg, CHG_MODEL, "TV + LDH change since previous draw")
    print(f"  change per doubling since the previous draw: HR {hr_str(fit.summary.loc['d_ldh'])}; "
          f"likelihood-ratio p={lr_p(fit, fit0):.3f}")
    return rchg


def time_updated_sofa(rows, tvb, acc):
    print("\n-- 11. Time-updated SOFA: mimiciv_derived.sofa sofa_24hours lagged 24 h, added to the primary model "
          "(baseline SOFA kept) --")
    so = sofa_steps(tvb)
    rsofa = add_series(rows, pd.DataFrame({"stay_id": so.stay_id, "t": so.h / 24, "sofa_tv": so.sofa_tv.astype(float)}))
    nos, dur = rsofa.sofa_tv.isna(), rsofa.stop - rsofa.start
    print(f"  SOFA changes used: {len(so)} in {so.stay_id.nunique()} patients; intervals with no SOFA in effect (dropped): "
          f"{nos.sum()} of {len(rsofa)}, {rsofa[nos].stay_id.nunique()} patients, {rsofa[nos].event.sum()} deaths, "
          f"{dur[nos].sum():.2f} of {dur.sum():.0f} person-days")
    fit = tv_cox(rsofa, SOFA_MODEL, "TV + time-updated SOFA")
    print(f"  time-updated SOFA per point: HR {hr_str(fit.summary.loc['sofa_tv'])}")
    account(acc, "time-updated SOFA", rsofa, SOFA_MODEL)
    return rsofa


def procedure_code(rows, tvb):
    print("\n-- 12. ECMO procedure code on the admission (ICD-9 3965; ICD-10-PCS 5A1522F/G/H, 5A15223, 5A15A2F/G/H) --")
    rcode = rows[rows.stay_id.isin(coded_stays(tvb))]
    print(f"  patients with a code: {rcode.stay_id.nunique()} of {rows.stay_id.nunique()}; without a code: "
          f"{rows.stay_id.nunique() - rcode.stay_id.nunique()} patients, {rows.event.sum() - rcode.event.sum()} deaths")
    tv_cox(rcode, TV_COV, "TV, ECMO procedure code on the admission")
    return rcode


def calendar_era(rows, tvb, fit0):
    print("\n-- 13. Calendar era: anchor_year_group (3-year window), 2008-2010 and 2011-2013 merged, oldest group as reference --")
    era = era_of(tvb)
    rera = rows.assign(era=rows.stay_id.map(era.replace({"2008 - 2010": "2008 - 2013", "2011 - 2013": "2008 - 2013"})))
    eras = sorted(rera.era.unique())
    cov = [f"era_{L[:4]}" for L in eras[1:]]
    for L, c in zip(eras[1:], cov):
        rera[c] = (rera.era == L).astype(float)
    print("  before merging: " + ", ".join(f"{L} {era[era == L].size} patients" for L in sorted(era.unique())))
    for L in eras:
        print(f"  {L}: {rera[rera.era == L].stay_id.nunique()} patients, {rera[rera.era == L].event.sum()} deaths")
    fit = tv_cox(rera, TV_COV + cov, "TV + calendar era (categorical)")
    print("  " + "; ".join(f"{L} vs {eras[0]}: HR {hr_str(fit.summary.loc[c])}" for L, c in zip(eras[1:], cov))
          + f"; likelihood-ratio p for era={lr_p(fit, fit0, len(cov)):.3f}")
    return rera, TV_COV + cov


def split_at_event_times(rows):
    ev_t = np.sort(rows.loc[rows.event == 1, "stop"].unique())
    cuts = pd.DataFrame({"stay_id": np.repeat(rows.stay_id.unique(), len(ev_t)), "t": np.tile(ev_t, rows.stay_id.nunique())})
    return add_series(rows, cuts.assign(cut=cuts.t), lag=0).drop(columns="cut")


def proportional_hazards(rows):
    print("\n-- 14. Proportional hazards: log2 LDH x ln(days since 24 h) --")
    rp = split_at_event_times(rows)
    rp["ldh_x_lt"] = rp.log2_ldh * np.log(rp.stop - 1)
    print(f"  rows split at {rows.event.sum()} death times: {len(rp)}; deaths {rp.event.sum()}")
    fit = tv_cox(rp, TV_COV + ["ldh_x_lt"], "TV + LDH x ln(days since 24 h)")
    print(f"  interaction HR per ln-day {hr_str(fit.summary.loc['ldh_x_lt'])}")
    for d in (1, 7, 30):
        print(f"  HR per doubling {d} day(s) after 24 h: HR {hr_str(lincom(fit, log2_ldh=1, ldh_x_lt=np.log(d)))}")


def sensitivity(tvb, rows, fit0, draws):
    rx = build_rows(tvb, rows, draws)
    acc = []
    print("\n== SENSITIVITY, death on ECMO (6 to 17) ==")
    print(f"  start-stop rows: {len(rows)} primary, split at covariate changes to {len(rx)} (risk sets unchanged)")
    tv_cox(rx, TV_COV, "check: primary model on split rows")
    account(acc, "primary", rows, TV_COV)
    account(acc, "early lactate and bilirubin", rows, TV_COV + ["ln_lactate", "ln_bili"])
    rlact = time_updated_lactate(rows, tvb, acc)
    ordering(rx, acc)
    mode_heterogeneity(rx, fit0)
    covid(rx, acc)
    rchg = ldh_change(rows, draws, fit0)
    rsofa = time_updated_sofa(rows, tvb, acc)
    rcode = procedure_code(rows, tvb)
    rera, era_model = calendar_era(rows, tvb, fit0)
    proportional_hazards(rows)
    return dict(rx=rx, rlact=rlact, rchg=rchg, rsofa=rsofa, rcode=rcode, rera=rera, LACT_MODEL=LACT_MODEL,
                CHG_MODEL=CHG_MODEL, SOFA_MODEL=SOFA_MODEL, ERA_MODEL=era_model, acc=acc)
