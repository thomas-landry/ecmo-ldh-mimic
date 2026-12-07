import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter
from scipy.stats import norm

SUMMARY = ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]


def ctv_fit(rows, cols, formula=None):
    x = rows[["stay_id", "start", "stop", "event", "mode"] + list(cols)].dropna()
    return x, CoxTimeVaryingFitter().fit(x, id_col="stay_id", start_col="start", stop_col="stop", event_col="event",
                                         strata=["mode"], formula=formula)


def hr_str(s):
    return f"{s['exp(coef)']:.2f} ({s['exp(coef) lower 95%']:.2f} to {s['exp(coef) upper 95%']:.2f}), p={s['p']:.3f}"


def tv_cox(rows, cols, label):
    x, fit = ctv_fit(rows, cols)
    print(f"  {label:<44} n={x.stay_id.nunique():>4} events={x.event.sum():>4}  HR {hr_str(fit.summary.loc[cols[0]])}")
    return fit


def print_summary(fit):
    print(fit.summary[SUMMARY].round(3).to_string())


def contrast(fit, D):
    b = D @ fit.params_.to_numpy()
    se = np.sqrt(np.einsum("ij,jk,ik->i", D, np.asarray(fit.variance_matrix_), D))
    z = norm.ppf(1 - fit.alpha / 2)
    return pd.DataFrame({"exp(coef)": np.exp(b), "exp(coef) lower 95%": np.exp(b - z * se),
                         "exp(coef) upper 95%": np.exp(b + z * se), "p": 2 * norm.sf(np.abs(b / se))})


def lincom(fit, **w):
    D = np.zeros((1, len(fit.params_)))
    for k, v in w.items():
        D[0, fit.params_.index.get_loc(k)] = v
    return contrast(fit, D).iloc[0]


def pt_quantile(rows, col, q):
    return np.quantile(rows[col].to_numpy(), q, weights=(rows.stop - rows.start).to_numpy(), method="inverted_cdf")


def account(acc, label, rows, cols):
    x = rows.dropna(subset=list(cols))
    pin, ein, pout, eout = rows.stay_id.nunique(), int(rows.event.sum()), x.stay_id.nunique(), int(x.event.sum())
    acc.append((label, pin, ein, pin - pout, ein - eout, len(rows) - len(x)))


def evalue(hr):
    rr = (1 - 0.5 ** np.sqrt(hr)) / (1 - 0.5 ** np.sqrt(1 / hr))
    return rr, rr + np.sqrt(rr * (rr - 1))
