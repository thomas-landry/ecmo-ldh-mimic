# Serial Lactate Dehydrogenase and Short-Term Mortality in Adults Receiving ECMO

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24953190.svg)](https://doi.org/10.5281/zenodo.24953190)

Analysis code and statistical analysis plan for a single-center retrospective cohort study of serial lactate dehydrogenase (LDH) in adults receiving extracorporeal membrane oxygenation (ECMO), using MIMIC-IV v3.1 (Beth Israel Deaconess Medical Center, Boston, 2008 to 2022).

We hypothesized that a high or rising LDH on ECMO marks a patient at higher short-term risk of death. The study asks two main questions:

- **Primary:** Among adults alive and on ECMO 24 hours after cannulation, is the most recent LDH, drawn at least 24 hours earlier, associated with death on ECMO? A Cox model with time-updated log2 LDH, stratified by ECMO mode (VA or VAV vs VV) and adjusted for the early LDH peak, SOFA score, and age, gives hazard ratios per doubling of LDH.
- **Key secondary:** Is each ECMO day's last LDH associated with death in the next 24 to 48 hours? Logistic generalized estimating equations (GEE) clustered by patient give odds ratios per doubling, absolute risk by LDH band, and discrimination (AUC) with and without LDH.

The full plan, including secondary outcomes and sensitivity analyses 1 to 19, is in [`protocol/sap.md`](protocol/sap.md). All results are observational associations.

This repository contains no patient data. The scripts print aggregate counts and estimates only.

## Contents

| Path | Purpose |
| --- | --- |
| `analysis/00_cohort.py` | Builds the ECMO cohort: every ICU stay with a charted ECMO item, from first to last ECMO charting |
| `analysis/00_labs.py` | Extracts LDH and total bilirubin results for the cohort |
| `analysis/01_analysis.py` | Runs every model in the analysis plan and prints every reported estimate |
| `analysis/02_figures.py` | Draws Figures 1 to 4, Supplementary Figure S1, and Table 1 (calls `03_forest.R` for the forest plot) |
| `analysis/04_hemolysis.py` | Counts patients with plasma free hemoglobin, haptoglobin, methemoglobin, or carboxyhemoglobin results on ECMO |
| `analysis/ldh_*.py` | Modules imported by the scripts above: paths (`ldh_config`), cohort and follow-up rows (`ldh_core`), Cox helpers (`ldh_models`), time-updated covariates (`ldh_covariates`), daily analysis (`ldh_shortterm`), sensitivity analyses 6 to 14 (`ldh_sensitivity`), and analyses 15 to 17 (`ldh_shape`) |
| `protocol/sap.md` | Statistical analysis plan |

## Requirements

- Credentialed access to [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/) on PhysioNet. MIMIC-IV is distributed under the PhysioNet Credentialed Health Data License and cannot be shared here.
- [uv](https://docs.astral.sh/uv/) and Python 3.12 or later. Reported results used Python 3.14.7; exact package versions are pinned in `uv.lock`.
- For figures only: R 4.6.1 with `forestploter` (1.2.0) and `ggplot2`, Graphviz (`dot` on the `PATH`), and the Arial font.

## Setup

1. Download MIMIC-IV v3.1 and build a DuckDB database with MIT-LCP's [`build_mimic.sh`](https://github.com/MIT-LCP/mimic-code/tree/main/mimic-iv/buildmimic/duckdb). The script loads the `mimiciv_hosp` and `mimiciv_icu` schemas and derives the `mimiciv_derived` concept tables (this analysis uses `sofa` and `bg`).
2. Point the scripts at the database file. Every script opens it read-only.

   ```sh
   export MIMIC_IV_DUCKDB=/path/to/mimic4.db
   ```

3. Install the Python dependencies from the repository root.

   ```sh
   uv sync
   ```

4. For figures, install the R packages.

   ```sh
   Rscript -e 'install.packages(c("forestploter", "ggplot2"))'
   ```

## Running the analysis

Run the scripts in order from the repository root.

```sh
uv run python analysis/00_cohort.py
uv run python analysis/00_labs.py
uv run python analysis/01_analysis.py
uv run python analysis/02_figures.py
uv run python analysis/04_hemolysis.py
```

`00_cohort.py` and `00_labs.py` write patient-level work tables to `outputs/` (`cohort.parquet`, `labs.parquet`). `02_figures.py` writes PNG figures and `table1.md` to `outputs/figures/`. The `outputs/` folder is excluded from version control; keep it on the machine covered by your data use agreement.

`01_analysis.py` takes about 10 seconds. The bootstrap uses a fixed seed (20261117), so repeated runs print the same numbers.

## Where each result comes from

`01_analysis.py` prints its results in labeled blocks.

| Result | Source |
| --- | --- |
| Cohort and exclusions (Figure 1) | `02_figures.py`: `outputs/figures/fig1_flow.png` and the printed flow |
| Baseline characteristics (Table 1) | `02_figures.py`: `outputs/figures/table1.md` |
| Daily LDH by death on ECMO (Figure 2) | `02_figures.py`: `outputs/figures/fig2_ldh_by_day.png` |
| Primary Cox model | `01_analysis.py`: `PRIMARY` block |
| Daily analysis, absolute risk by LDH band, and AUC (Figure 3) | `01_analysis.py`: `SHORT-TERM` block; `outputs/figures/fig3_short_term_risk.png` |
| Secondary outcomes | `01_analysis.py`: `SECONDARY` block |
| Sensitivity analyses 1 to 19 (Figure 4) | `01_analysis.py`: `SENSITIVITY` blocks; `outputs/figures/fig4_forest.png` |
| Spline (Supplementary Figure S1) | `01_analysis.py`: analysis 15; `outputs/figures/figS_spline.png` |
| Hemolysis marker counts | `04_hemolysis.py` |

## Citation

Please cite the article and this repository. Citation metadata for the repository is in [`CITATION.cff`](CITATION.cff).

## License

MIT. See [`LICENSE`](LICENSE).
