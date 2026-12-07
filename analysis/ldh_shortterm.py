import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrices
from scipy.stats import rankdata
from statsmodels.stats.proportion import proportion_confint

from ldh_core import con, ldh_draws, tv_rows

WINDOWS = ((24, 48), (0, 24), (0, 48), (48, 72))
BANDS = [0, 400, 800, 1600, np.inf]
BAND_LABELS = ["<400", "400-799", "800-1599", ">=1600"]
ADJ = "sofa_now + ecmo_day + age_at_ecmo + C(mode) + log2_peak"
MODELS = {"unadjusted": "log2_ldh", "adjusted": f"log2_ldh + {ADJ}"}
BOOT_REPS, BOOT_SEED = 500, 20261117


def day_rows(tvb):
    d = ldh_draws(tvb).merge(tvb[["stay_id", "death_d", "age_at_ecmo", "mode", "log2_peak"]], on="stay_id")
    d = d[d.h >= 24].sort_values(["stay_id", "h"], kind="stable").drop_duplicates(["stay_id", "h"], keep="last")
    d["log2_ldh"] = np.log2(d.valuenum)
    d["day"] = (d.h // 24).astype(int)
    d = d.groupby(["stay_id", "day"], as_index=False).tail(1)
    con.register("tvb_", tvb[["stay_id"]])
    so = con.execute("""SELECT stay_id, endtime, sofa_24hours sofa_now FROM mimiciv_derived.sofa
                        WHERE stay_id IN (SELECT stay_id FROM tvb_)""").df()
    t = "datetime64[us]"
    d = pd.merge_asof(d.astype({"charttime": t}).sort_values("charttime"), so.astype({"endtime": t}).sort_values("endtime"),
                      left_on="charttime", right_on="endtime", by="stay_id", direction="backward")
    d["ecmo_day"] = d.h / 24
    d["hrs_to_death"] = d.death_d * 24 - d.h
    d["ldh_band"] = pd.cut(d.valuenum, BANDS, right=False, labels=BAND_LABELS)
    return d


def window(d, lo, hi):
    r = d[d.hrs_to_death.isna() | (d.hrs_to_death > lo)]
    return r.assign(y=((r.hrs_to_death > lo) & (r.hrs_to_death <= hi)).astype(int))


def gee(rows, rhs):
    terms = [t.removeprefix("C(").removesuffix(")") for t in rhs.split(" + ")]
    m = rows.dropna(subset=["y"] + terms)
    res = smf.gee(f"y ~ {rhs}", groups="stay_id", data=m, family=sm.families.Binomial(),
                  cov_struct=sm.cov_struct.Independence()).fit()
    return m, res


def odds_ratio(res, term="log2_ldh"):
    lo, hi = res.conf_int().loc[term]
    return np.exp(res.params[term]), np.exp(lo), np.exp(hi), res.pvalues[term]


def bands(rows):
    g = rows.groupby("ldh_band", observed=False).y
    t = pd.DataFrame({"n": g.size(), "deaths": g.sum()})
    t["pct"] = 100 * t.deaths / t.n
    t["lo"], t["hi"] = (100 * x for x in proportion_confint(t.deaths, t.n, method="wilson"))
    return t


def auc(score, y):
    n1 = int(y.sum())
    return (rankdata(score)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def logit_scores(X, y):
    return sm.GLM(y, X, family=sm.families.Binomial()).fit().predict(X)


def discrimination(m):
    y, X = dmatrices(f"y ~ {MODELS['adjusted']}", m, return_type="dataframe")
    y, Xf, Xb = y["y"].to_numpy(), X.to_numpy(), X.drop(columns="log2_ldh").to_numpy()
    ldh, sofa = m.log2_ldh.to_numpy(), m.sofa_now.to_numpy()

    def aucs(i):
        return np.array([auc(ldh[i], y[i]), auc(sofa[i], y[i]), auc(logit_scores(Xb[i], y[i]), y[i]),
                         auc(logit_scores(Xf[i], y[i]), y[i])])

    full = aucs(np.arange(len(y)))
    pos = m.reset_index(drop=True).groupby("stay_id").indices
    keys, rng = list(pos), np.random.default_rng(BOOT_SEED)
    boot = np.array([aucs(np.concatenate([pos[k] for k in rng.choice(keys, len(keys))])) for _ in range(BOOT_REPS)])
    diff = boot[:, 3] - boot[:, 2]
    ci = np.percentile(boot, [2.5, 97.5], axis=0)
    return full, ci, full[3] - full[2], np.percentile(diff, [2.5, 97.5])


def death_lag_hours(tvb, draws):
    ev = tv_rows(tvb, "hosp").query("event == 1")[["stay_id", "stop"]].assign(death_h=lambda x: x.stop * 24)
    ev["t"] = ev.death_h - 24
    dr = draws[draws.h >= -24][["stay_id", "h"]].sort_values("h")
    m = pd.merge_asof(ev.sort_values("t"), dr, left_on="t", right_on="h", by="stay_id")
    m["gap"] = m.death_h - m.h
    return m.assign(on_ecmo=m.stay_id.map(tvb.set_index("stay_id").died_on_ecmo)).groupby("on_ecmo").gap


def short_term(tvb, draws):
    d = day_rows(tvb)
    print("\n== SHORT-TERM: death in the next 24 to 48 h after each ECMO day's last LDH (logistic GEE, patient clusters) ==")
    print(f"  patient-days {len(d)}; patients {d.stay_id.nunique()}; patient-days missing sofa_now {d.sofa_now.isna().sum()}")
    for lo, hi in WINDOWS:
        w = window(d, lo, hi)
        tag = "KEY SECONDARY" if (lo, hi) == (24, 48) else "sensitivity"
        print(f"  window {lo}-{hi} h after the draw ({tag}): patient-days at risk {len(w)}, event patient-days {w.y.sum()}, "
              f"patients with an event {w[w.y == 1].stay_id.nunique()}")
        for name, rhs in MODELS.items():
            m, res = gee(w, rhs)
            o, a, b, p = odds_ratio(res)
            print(f"    {name:<18} n={len(m):>5} events={m.y.sum():>3} patients={m.stay_id.nunique():>4}  "
                  f"OR per doubling {o:.2f} ({a:.2f} to {b:.2f}), p={p:.3f}")
    out = bands(window(d, 24, 48))
    print("  absolute risk of death 24 to 48 h after the draw by LDH band on the day of the draw (Wilson 95% CI):")
    for r in out.itertuples():
        print(f"    LDH {r.Index:<9} patient-days {r.n:>4}  deaths {r.deaths:>3}  {r.pct:5.1f}%  ({r.lo:.1f} to {r.hi:.1f})")
    w = window(d, 24, 48)
    m = w.dropna(subset=["y", "log2_ldh", "sofa_now", "ecmo_day", "age_at_ecmo", "mode", "log2_peak"])
    full, ci, diff, dci = discrimination(m)
    print(f"  discrimination, window 24-48 h (apparent AUC, n={len(m)} patient-days, {int(m.y.sum())} events; "
          f"{BOOT_REPS} patient-level bootstrap resamples, seed {BOOT_SEED}):")
    for name, a, lo, hi in zip(("LDH alone", "SOFA alone", "model without LDH", "model with LDH"), full, ci[0], ci[1]):
        print(f"    {name:<20} AUC {a:.3f} ({lo:.3f} to {hi:.3f})")
    print(f"    AUC difference (with minus without LDH) {diff:.3f}, bootstrap 95% CI {dci[0]:.3f} to {dci[1]:.3f}")
    g = death_lag_hours(tvb, draws)
    print("  in-hospital deaths: hours from the LDH draw in effect under the 24 h lag to death, median (IQR):")
    for k, name in ((1, "died on ECMO"), (0, "died after decannulation")):
        x = g.get_group(k)
        print(f"    {name:<26} n={len(x):>3}  {x.median():.0f} h ({x.quantile(0.25):.0f} to {x.quantile(0.75):.0f})")
    return out
