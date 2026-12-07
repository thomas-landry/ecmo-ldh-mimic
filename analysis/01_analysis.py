from ldh_core import TV_COV, coh, ldh_draws, on_ecmo_rows, split_at_decannulation, tv_base, tv_rows
from ldh_models import print_summary, tv_cox
from ldh_sensitivity import sensitivity
from ldh_shape import accounting, e_value, shape
from ldh_shortterm import short_term

elig = coh[coh.age_at_ecmo >= 18]
print("== Flow ==")
print(f"  ECMO-charted ICU stays {len(coh)}; adults {len(elig)}; distinct patients {elig.subject_id.nunique()}")

print("\n== PRIMARY: death on ECMO, time-updated LDH from 24 h (log2 LDH lagged 24 h, HR per doubling; Cox stratified by mode) ==")
tvb = tv_base()
draws = ldh_draws(tvb)
r_hosp = tv_rows(tvb, "hosp")
r_ecmo = split_at_decannulation(r_hosp, "on", tvb)
used = draws[(draws.h >= -24) & draws.stay_id.isin(r_ecmo.stay_id)]
print(f"  alive and on ECMO at 24 h, first stay per patient, early peak: {len(tvb)}; with a lagged LDH: "
      f"{r_ecmo.stay_id.nunique()}; on-ECMO LDH values used: {len(used)}")
print(f"  LDH values used: {int((used.h >= 0).sum())} drawn on ECMO from t0, {int((used.h < 0).sum())} in the 24 h before t0; "
      f"patients entering the risk set after t0 + 24 h: {int((r_ecmo.groupby('stay_id').start.min() > 1).sum())}")
print(f"  deaths on ECMO in the analysis set: {int(r_ecmo.event.sum())}; died on ECMO among all {len(tvb)}: "
      f"{int(tvb.died_on_ecmo.sum())}")
tv_cox(r_ecmo, ["log2_ldh"], "TV unadjusted, death on ECMO (primary)")
fit0 = tv_cox(r_ecmo, TV_COV, "TV adjusted, death on ECMO (primary)")
print_summary(fit0)

risk = short_term(tvb, draws)

print("\n== SECONDARY outcomes (time-updated LDH, HR per doubling; discharge alive and decannulation alive are censoring) ==")
r_off = split_at_decannulation(r_hosp, "off", tvb)
for label, rows in (("in-hospital death", r_hosp), ("death after decannulation, in hospital", r_off),
                    ("30-day death", tv_rows(tvb, 30)), ("60-day death", tv_rows(tvb, 60)),
                    ("1-year death", tv_rows(tvb, 365))):
    tv_cox(rows, ["log2_ldh"], f"TV unadjusted, {label}")
    tv_cox(rows, TV_COV, f"TV adjusted, {label}")
print(f"  deaths between day 60 and day 90 after t0: {int(((tvb.death_d > 60) & (tvb.death_d <= 90)).sum())}")

print("\n== SENSITIVITY, death on ECMO (1 to 5) ==")
tv_cox(r_ecmo, TV_COV + ["ln_lactate", "ln_bili"], "1. TV + early lactate and bilirubin")
tv_cox(on_ecmo_rows(tvb, lag=0), TV_COV, "2. TV, no lag")
tv_cox(on_ecmo_rows(tvb, lag=48), TV_COV, "3. TV, 48 h lag")
tv_cox(r_ecmo, ["log2_ldh", "sofa", "age_at_ecmo"], "4. TV, without early peak")
rq = r_ecmo.assign(log2_ldh_sq=(r_ecmo.log2_ldh - r_ecmo.log2_ldh.mean()) ** 2)
fit = tv_cox(rq, TV_COV + ["log2_ldh_sq"], "5. TV, linearity check (adds squared term)")
print(f"  squared term HR {fit.summary.loc['log2_ldh_sq', 'exp(coef)']:.2f}, p={fit.summary.loc['log2_ldh_sq', 'p']:.3f}")

print("\n== SENSITIVITY, secondary outcomes (18 and 19) ==")
kept = tvb.assign(disch_d=tvb.disch_d.where(tvb.hospital_expire_flag == 1, tvb.disch_d.max()))
r_all = tv_rows(tvb, "hosp", ecmo_only=False)
tv_cox(tv_rows(kept, "hosp"), TV_COV, "18. in-hospital death, discharged alive stay at risk")
tv_cox(r_all, TV_COV, "19. in-hospital death, all in-hospital LDH values")

sens = sensitivity(tvb, r_ecmo, fit0, draws)
spline = shape(r_ecmo, fit0, draws)
accounting(sens["acc"])
e_value(r_ecmo, fit0)
