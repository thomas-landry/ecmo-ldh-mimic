import numpy as np
import pandas as pd
from scipy.stats import chi2

from ldh_core import TV_COV
from ldh_models import contrast, ctv_fit, evalue, pt_quantile


def spline_fit(rows, pct):
    knots = [float(k) for k in pt_quantile(rows, "log2_ldh", pct)]
    spl = f"cr(log2_ldh, knots={knots[1:-1]}, lower_bound={knots[0]}, upper_bound={knots[-1]}, constraints='center')"
    return np.array(knots), ctv_fit(rows, ["log2_ldh"] + TV_COV[1:], " + ".join([spl] + TV_COV[1:]))[1]


def curve(sfit, x, ref):
    pos = [i for i, c in enumerate(sfit.params_.index) if c.startswith("cr(")]
    names = list(sfit.params_.index[pos])

    def basis(v):
        return sfit.regressors.transform_df(pd.DataFrame({"log2_ldh": v, **dict.fromkeys(TV_COV[1:], 0.0)}))["beta_"][names].to_numpy()

    D = np.zeros((len(x), len(sfit.params_)))
    D[:, pos] = basis(x) - basis(np.array([ref]))
    return contrast(sfit, D)


def shape(rows, fit0, draws):
    print("\n-- 15. Shape: restricted cubic spline of log2 LDH in the primary adjusted model --")
    ref = float(pt_quantile(rows, "log2_ldh", 0.5))
    lo_x, hi_x = pt_quantile(rows, "log2_ldh", [0.025, 0.975])
    knots, sfit = spline_fit(rows, [0.05, 0.35, 0.65, 0.95])
    stat = 2 * (sfit.log_likelihood_ - fit0.log_likelihood_)
    print(f"  4 knots at person-time percentiles [5, 35, 65, 95] = {[round(float(2 ** x)) for x in knots]} IU/L; "
          f"reference LDH (person-time median) {2 ** ref:.0f} IU/L")
    print(f"  nonlinearity likelihood-ratio chi2 {stat:.2f} on 2 df, p={chi2.sf(stat, 2):.3f}")
    grid = np.linspace(lo_x, hi_x, 200)
    c = curve(sfit, grid, ref)
    out = {"grid_ldh": 2 ** grid, "hr": c["exp(coef)"].to_numpy(), "lo": c["exp(coef) lower 95%"].to_numpy(),
           "hi": c["exp(coef) upper 95%"].to_numpy(), "ref_ldh": float(2 ** ref), "knots_ldh": 2 ** knots,
           "ldh_values": draws.loc[draws.h >= -24, "valuenum"].to_numpy()}
    print(f"  curve plotted over the person-time 2.5th to 97.5th percentile ({2 ** lo_x:.0f} to {2 ** hi_x:.0f} IU/L); "
          f"histogram of {len(out['ldh_values'])} on-ECMO LDH values")
    return out


def accounting(acc):
    print("\n-- 16. Complete-case accounting: patients and deaths dropped for missing covariates --")
    print(f"  {'model':<42} {'patients':>8} {'deaths':>7} {'pts dropped':>12} {'deaths dropped':>15} {'intervals dropped':>18}")
    for label, pin, ein, pdrop, edrop, idrop in acc:
        print(f"  {label:<42} {pin:>8} {ein:>7} {pdrop:>12} {edrop:>15} {idrop:>18}")


def e_value(rows, fit0):
    print(f"\n-- 17. E-value for the primary HR per doubling (death is common: death on ECMO in "
          f"{rows.event.sum()} of {rows.stay_id.nunique()}) --")
    s = fit0.summary.loc["log2_ldh"]
    for name, hr in (("point estimate", s["exp(coef)"]), ("lower 95% bound", s["exp(coef) lower 95%"])):
        rr, e = evalue(hr)
        print(f"  {name:<16} HR {hr:.2f} -> RR {rr:.2f}; E-value {e:.2f}")
