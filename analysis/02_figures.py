import contextlib
import io
import os
import runpy
import subprocess
import tempfile
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import graphviz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from equiflow import EquiFlow
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
from PIL import Image
from tableone import TableOne

from ldh_config import FIGURES
from ldh_core import LDH, TV_COV, coh, labs, on_ecmo_rows, split_at_decannulation, tv_rows
from ldh_models import lincom, tv_cox

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
HERE = Path(__file__).resolve().parent
DPI = 300
ALIVE, DIED = "#2b6a99", "#b8322a"
FIGURES.mkdir(parents=True, exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(HERE / "01_analysis.py"))
tvb, r_ecmo, r_hosp, spline, risk, sens = g["tvb"], g["r_ecmo"], g["r_hosp"], g["spline"], g["risk"], g["sens"]
GROUPS = ((0, ALIVE, "Alive at decannulation"), (1, DIED, "Died on ECMO"))


def flow():
    assert (coh.age_at_ecmo >= 18).all(), "the flow diagram omits an age step because no stay is pediatric"
    ef = EquiFlow(coh, initial_cohort_label="ICU stays with ECMO charted")
    ef.add_exclusion(keep=coh.death_d.isna() | (coh.death_d > 1), exclusion_reason="died within 24 h")
    c = ef._dfs[-1]
    ef.add_exclusion(keep=c.ecmo_hours >= 24, exclusion_reason="off ECMO before 24 h")
    c = ef._dfs[-1]
    ef.add_exclusion(keep=~c.sort_values("ecmo_start").duplicated("subject_id").reindex(c.index),
                     exclusion_reason="repeat ECMO stay")
    c = ef._dfs[-1]
    ef.add_exclusion(keep=c.stay_id.isin(tvb.stay_id), exclusion_reason="no early LDH")
    reasons = ["died within 24 h", "off ECMO before 24 h", "repeat ECMO stay", "no early LDH"]
    sizes = [len(c) for c in ef._dfs]
    print("== Flow (Figure 1) ==")
    print(f"  ICU stays with ECMO charted: {sizes[0]}")
    for reason, before, after in zip(reasons, sizes, sizes[1:]):
        print(f"  excluded, {reason}: {before - after}; remaining {after}")
    deaths = int(tvb.died_on_ecmo.sum())
    with tempfile.TemporaryDirectory() as tmp:
        ef.plot_flows(
            new_cohort_labels=[f"___ ICU stays with ECMO charted\n({coh.subject_id.nunique()} patients, MIMIC-IV v3.1)",
                               "___ stays alive at 24 h", "___ stays alive and on ECMO at 24 h",
                               "___ patients (first ECMO stay each)",
                               f"___ patients in the analysis cohort\n({deaths} deaths on ECMO)"],
            exclusion_labels=["___ died within 24 h of ECMO start", "___ came off ECMO before 24 h",
                              "___ repeat ECMO stays", "___ had no LDH within 24 h of ECMO start"],
            plot_dists=False, box_width=3.2, box_height=0.55, exclusion_node_color="#f2f2f2",
            output_folder=tmp, output_file="flow", display_flow_diagram=False)
        src = open(os.path.join(tmp, "flow")).read()
    last = f"IA{len(ef._dfs) - 1} "
    src = "\n".join(line for line in src.splitlines() if not line.strip().startswith(last))
    src = src.replace("digraph {", f"digraph {{\n\tgraph [dpi={DPI} ranksep=0.15 nodesep=0.25]", 1)
    graphviz.Source(src).render(outfile=f"{FIGURES}/fig1_flow.png", format="png", cleanup=True)
    Image.open(f"{FIGURES}/fig1_flow.png").save(f"{FIGURES}/fig1_flow.png", dpi=(DPI, DPI))


def trajectories():
    v = labs[(labs.itemid == LDH) & (labs.valuenum > 0) & (labs.h >= 0)].merge(
        tvb[["stay_id", "ecmo_hours", "died_on_ecmo"]], on="stay_id")
    v = v[v.h <= v.ecmo_hours].assign(day=lambda d: (d.h // 24).astype(int) + 1, l2=lambda d: np.log2(d.valuenum))
    daily = v[v.day <= 14].groupby(["stay_id", "day", "died_on_ecmo"]).l2.mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    at_risk = []
    for died, color, name in GROUPS:
        s = daily[daily.died_on_ecmo == died].groupby("day").l2
        q = pd.DataFrame({"n": s.size(), "lo": s.quantile(0.25), "md": s.median(), "hi": s.quantile(0.75)})
        ax.fill_between(q.index, 2 ** q.lo, 2 ** q.hi, color=color, alpha=0.15, lw=0)
        ax.plot(q.index, 2 ** q.md, "o-", color=color, ms=4, lw=1.6, label=name)
        at_risk.append((name, color, q.n))
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_locator(FixedLocator([250, 500, 1000, 2000, 4000]))
    ax.yaxis.set_major_formatter(FixedFormatter(["250", "500", "1000", "2000", "4000"]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.5, 14.5)
    ax.set_xticks(range(1, 15))
    ax.set_xlabel("Day on ECMO")
    ax.set_ylabel("LDH, IU/L")
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.3, -0.19, "Patients with a value", transform=ax.get_xaxis_transform(), ha="right", fontsize=8, weight="bold")
    for i, (name, color, n) in enumerate(at_risk):
        y = -0.25 - 0.06 * i
        ax.text(0.3, y, name.split(" ")[0], transform=ax.get_xaxis_transform(), ha="right", fontsize=8, color=color)
        for day, k in n.items():
            ax.text(day, y, str(k), transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color=color)
    fig.savefig(f"{FIGURES}/fig2_ldh_by_day.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def forest():
    rx = sens["rx"]
    mode_cov = TV_COV + ["ldh_x_va"]

    def ldh_term(fit):
        return fit.summary.loc["log2_ldh"]

    def va_vav_term(fit):
        return lincom(fit, log2_ldh=1, ldh_x_va=1)

    analyses = [
        ("Outcome definition", "Death on ECMO (primary)", r_ecmo, TV_COV),
        ("Outcome definition", "In-hospital death", r_hosp, TV_COV),
        ("Outcome definition", "30-day death", tv_rows(tvb, 30), TV_COV),
        ("Outcome definition", "60-day death", tv_rows(tvb, 60), TV_COV),
        ("Outcome definition", "1-year death", tv_rows(tvb, 365), TV_COV),
        ("Outcome definition", "Death after decannulation", split_at_decannulation(r_hosp, "off", tvb), TV_COV),
        ("Exposure definition", "No lag", on_ecmo_rows(tvb, lag=0), TV_COV),
        ("Exposure definition", "48-hour lag", on_ecmo_rows(tvb, lag=48), TV_COV),
        ("Adjustment", "Unadjusted", r_ecmo, ["log2_ldh"]),
        ("Adjustment", "Without early peak", r_ecmo, ["log2_ldh", "sofa", "age_at_ecmo"]),
        ("Adjustment", "+ early lactate and bilirubin", r_ecmo, TV_COV + ["ln_lactate", "ln_bili"]),
        ("Adjustment", "+ time-updated lactate", sens["rlact"], sens["LACT_MODEL"]),
        ("Adjustment", "+ LDH draws in prior 48 h", rx, TV_COV + ["ln_n48"]),
        ("Adjustment", "+ COVID-19", rx, TV_COV + ["covid"]),
        ("Adjustment", "+ time-updated SOFA", sens["rsofa"], sens["SOFA_MODEL"]),
        ("Adjustment", "+ LDH change since prior value", sens["rchg"], sens["CHG_MODEL"]),
        ("Adjustment", "+ calendar era", sens["rera"], sens["ERA_MODEL"]),
        ("Cohort", "COVID-19 excluded", rx[rx.covid == 0], TV_COV),
        ("Cohort", "VA or VAV ECMO", rx, mode_cov, va_vav_term, "VA/VAV"),
        ("Cohort", "VV ECMO", rx, mode_cov, ldh_term, "VV"),
        ("Cohort", "ECMO procedure code confirmed", sens["rcode"], TV_COV),
    ]
    rows = []
    for group, label, data, cols, *spec in analyses:
        term, mode = spec or (ldh_term, None)
        with contextlib.redirect_stdout(io.StringIO()):
            s = term(tv_cox(data, cols, label))
        x = data[["stay_id", "event", "mode"] + cols].dropna()
        x = x if mode is None else x[x["mode"] == mode]
        hr, lo, hi = s["exp(coef)"], s["exp(coef) lower 95%"], s["exp(coef) upper 95%"]
        rows.append(dict(group=group, label=label, hr=hr, lo=lo, hi=hi, n=str(x.stay_id.nunique()),
                         deaths=str(int(x.event.sum())), hr_ci=f"{hr:.2f} ({lo:.2f} to {hi:.2f})"))
    res = pd.DataFrame(rows)
    with tempfile.NamedTemporaryFile(suffix=".csv") as f:
        res.to_csv(f.name, index=False)
        subprocess.run(["Rscript", str(HERE / "03_forest.R"), f.name, f"{FIGURES}/fig4_forest.png"], check=True)
    return res


def risk_figure():
    t = risk
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    ax.errorbar(x, t.pct, yerr=[t.pct - t.lo, t.hi - t.pct], fmt="o", color=DIED, ms=6, lw=1.4, capsize=3)
    for xi, r in zip(x, t.itertuples()):
        ax.text(xi + 0.1, r.pct, f"{r.pct:.1f}%", ha="left", va="center", fontsize=8, color=DIED)
    ax.set_xlim(-0.5, len(t) - 0.5)
    ax.set_ylim(0, None)
    ax.set_xticks(x, ["<400", "400-799", "800-1599", "\u22651600"])
    ax.set_xlabel("LDH on the day of the draw, IU/L")
    ax.set_ylabel("Death 24 to 48 h after the draw, %")
    ax.text(-0.55, -0.2, "Deaths/patient-days", transform=ax.get_xaxis_transform(), ha="right", fontsize=8, weight="bold")
    for xi, r in zip(x, t.itertuples()):
        ax.text(xi, -0.2, f"{r.deaths}/{r.n}", transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
    fig.savefig(f"{FIGURES}/fig3_short_term_risk.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def spline_figure():
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(5.5, 4.8), sharex=True,
                                  gridspec_kw={"height_ratios": [4, 1], "hspace": 0.08})
    ax.fill_between(spline["grid_ldh"], spline["lo"], spline["hi"], color=DIED, alpha=0.15, lw=0)
    ax.plot(spline["grid_ldh"], spline["hr"], color=DIED, lw=1.6)
    ax.axhline(1, ls=(0, (4, 3)), color="#888", lw=0.8)
    for k in spline["knots_ldh"]:
        ax.axvline(k, color="#bbb", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4]))
    ax.yaxis.set_major_formatter(FixedFormatter(["0.25", "0.5", "1", "2", "4"]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("HR for death on ECMO")
    lo_x, hi_x = spline["grid_ldh"][0], spline["grid_ldh"][-1]
    axh.hist(spline["ldh_values"], bins=np.geomspace(lo_x, hi_x, 26), color="#999")
    axh.set_yticks([])
    axh.spines["left"].set_visible(False)
    axh.set_xlim(lo_x, hi_x)
    axh.xaxis.set_major_locator(FixedLocator([250, 500, 1000, 2000]))
    axh.xaxis.set_major_formatter(FixedFormatter(["250", "500", "1000", "2000"]))
    axh.xaxis.set_minor_formatter(NullFormatter())
    axh.set_xlabel("Most recent LDH, IU/L")
    fig.savefig(f"{FIGURES}/figS_spline.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def table1():
    draws = labs[(labs.itemid == LDH) & (labs.h >= 0)].merge(tvb[["stay_id", "ecmo_hours"]], on="stay_id")
    t = tvb.assign(
        n_ldh=tvb.stay_id.map(draws[draws.h <= draws.ecmo_hours].groupby("stay_id").size()).fillna(0),
        peak=2 ** tvb.log2_peak, lact=np.exp(tvb.ln_lactate), bili=np.exp(tvb.ln_bili), ecmo_days=tvb.ecmo_hours / 24,
        sex=tvb.gender.map({"F": "Female", "M": "Male"}), ecmo_mode=tvb["mode"].map({"VA/VAV": "VA or VAV", "VV": "VV"}),
        in_hosp=np.where(tvb.hospital_expire_flag == 1, "Yes", "No"),
        status=np.where(tvb.died_on_ecmo == 1, "Died on ECMO", "Alive at decannulation"))
    names = {"age_at_ecmo": "Age, years", "sex": "Sex", "ecmo_mode": "ECMO mode", "sofa": "SOFA score, first 24 h",
             "peak": "Early LDH peak, IU/L", "lact": "Early lactate, mmol/L", "bili": "Early total bilirubin, mg/dL",
             "ecmo_days": "ECMO duration, days", "n_ldh": "LDH values on ECMO", "in_hosp": "Died in hospital"}
    categorical = ["sex", "ecmo_mode", "in_hosp"]
    tab = TableOne(t, columns=list(names), categorical=categorical, nonnormal=[c for c in names if c not in categorical],
                   groupby="status", overall=True, missing=False, rename=names, limit={"in_hosp": 1},
                   order={"sex": ["Female", "Male"], "ecmo_mode": ["VA or VAV", "VV"], "in_hosp": ["Yes"]},
                   decimals={"age_at_ecmo": 0, "sofa": 0, "peak": 0, "n_ldh": 0, "lact": 1, "bili": 1, "ecmo_days": 1})
    df = tab.tableone.droplevel(0, axis=1)
    cols = ("Overall", "Alive at decannulation", "Died on ECMO")
    lines = ["| Characteristic | All | Alive at decannulation | Died on ECMO |", "|---" * 4 + "|"]
    for (var, level), r in df.iterrows():
        label = var.replace(", median [Q1,Q3]", ", median (IQR)")
        if level and var != "n":
            label = label.replace(", n (%)", f": {level}, n (%)") if not label.startswith("Died in hospital") else label
        cells = [str(r[c]).replace("[", "(").replace(",", " to ").replace("]", ")") if "[" in str(r[c]) else str(r[c])
                 for c in cols]
        lines.append(f"| {'Patients, n' if var == 'n' else label} | " + " | ".join(cells) + " |")
    missing = [f"{names[c].split(',')[0].lower()} in {n} patient{'s' * (n > 1)}"
               for c, n in t[list(names)].isna().sum().items() if n]
    if missing:
        lines.append("\nMissing: " + "; ".join(missing) + ".")
    open(f"{FIGURES}/table1.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


flow()
trajectories()
for r in forest().itertuples():
    print(f"  {r.label:<44} n={r.n} deaths={r.deaths} HR {r.hr_ci}")
risk_figure()
spline_figure()
table1()
