# Statistical analysis plan: LDH over time and death in adults on ECMO

Version 1, 2026-11-18. Analysis scripts in `analysis/`: cohort and lab tables `00_cohort.py` and `00_labs.py`;
`01_analysis.py` (entry point; modules `ldh_config.py`, `ldh_core.py`, `ldh_models.py`, `ldh_covariates.py`,
`ldh_sensitivity.py`, `ldh_shape.py`, `ldh_shortterm.py`); figures and Table 1: `02_figures.py` with `03_forest.R`;
hemolysis marker counts: `04_hemolysis.py`.
Software: Python 3.14.7 (lifelines 0.30.0, statsmodels 0.15.0, formulaic 1.2.2, tableone 0.9.6, equiflow 0.1.10)
and R 4.6.1 (forestploter 1.2.0). Reporting: STROBE and RECORD.

## Question

Hypothesis: a high or rising LDH on ECMO marks a patient at higher short-term risk of death.

1. Primary: among adults alive and on ECMO 24 hours after cannulation, is the most recent LDH value, beyond the
   early LDH peak, associated with death on ECMO?
2. Key secondary: on a given ECMO day, is that day's last LDH value associated with death in the next 24 to
   48 hours, and how much does it add to SOFA in discriminating who dies?
3. Secondary: is the most recent LDH value associated with in-hospital death, death after decannulation in
   hospital, and death within 30 days, 60 days, and 1 year?

## Data and cohort

- MIMIC-IV v3.1 electronic health records, Beth Israel Deaconess Medical Center, 2008 to 2022; complete hospital
  and ICU modules.
- ECMO stays: ICU stays with charting of any `d_items.category = 'ECMO'` item. Time zero (t0) is the first ECMO
  charting; the ECMO window ends at the last ECMO charting.
- Analysis cohort: age 18 or older; first eligible stay per patient; alive at t0 + 24 h; last ECMO charting at
  or after t0 + 24 h; an early LDH peak available (an LDH value in [t0 - 24 h, t0 + 24 h)). A stay enters the
  risk set once its first lagged LDH value exists. All eligible patients are analyzed; there is no sample size
  calculation.

## Exposures

| Exposure | Definition | Analysis set |
|---|---|---|
| Time-updated LDH (primary and secondary outcomes) | log2 of the most recent LDH (labevents 50954, numeric value above 0; of two results at one charttime, the one with the higher `labevent_id` is kept) drawn at least 24 h before each moment of follow-up. Values from t0 - 24 h onward; only values drawn on ECMO (at or before the last ECMO charting), so after decannulation the last on-ECMO value carries forward. Modeled per doubling. | Analysis cohort |
| Daily last LDH (key secondary) | One row per patient per ECMO day: the last on-ECMO LDH of day floor(h / 24), where h is hours since t0, among draws from h = 24 through the last ECMO charting. Modeled per doubling and in bands (below 400, 400 to 799, 800 to 1599, 1600 or more IU/L; cut points are successive doublings from 400 IU/L). | Patient-days of the analysis cohort |

The 24 h lag in the time-updated analysis keeps an LDH drawn during a terminal crisis from predicting a death in
that same crisis. The daily analysis has no lag; its outcome starts a stated number of hours after the draw.

## Outcomes

Hierarchy, in order:

1. Primary: death on ECMO, defined as death within 24 h of the last ECMO charting. Follow-up starts at t0 + 24 h
   and ends at death on ECMO or 24 h after the last ECMO charting; decannulation alive is censoring at that
   point. In-hospital death after that point and discharge alive are not events.
2. Key secondary: death within 24 to 48 h after the daily last LDH draw (window (24, 48] h). Patient-days with
   death at or before the window start (within 24 h of the draw) are not at risk.
3. Secondary, each from t0 + 24 h:
   - In-hospital death; discharge alive is censoring (cause-specific hazard).
   - Death after decannulation in hospital: follow-up starts 24 h after the last ECMO charting (late entry);
     discharge alive is censoring.
   - Death within 30 days, within 60 days, and within 1 year of t0.
- Death time: `admissions.deathtime` for in-hospital deaths; otherwise `patients.dod` (date only, set to
  noon), which includes deaths from Massachusetts state vital records linked by the MIMIC-IV curators; no
  additional linkage. Patients without a recorded death are treated as alive through the horizon, so deaths
  outside Massachusetts may be missed; MIMIC-IV records out-of-hospital deaths for up to one year after
  hospital discharge (MIMIC-IV `patients` table documentation).

## Covariates

- Age at ECMO start; SOFA (maximum `mimiciv_derived.sofa.sofa_24hours` over the first 24 h of ECMO);
  ECMO mode (VA or VAV vs VV: the circuit configuration with the most chart entries over the run, items 229268
  and 229840), used as a stratum in the Cox models and as a covariate in the daily models.
- Early LDH peak: maximum LDH in [t0 - 24 h, t0 + 24 h), entered as log2.
- Daily models: SOFA in effect at the draw (latest `sofa_24hours` with `endtime` at or before the draw
  charttime, per stay), ECMO day (h / 24), age, mode, early LDH peak.
- Time-updated covariates (sensitivity analyses 6, 10, 11) follow the LDH rule: the value in effect at least
  24 h before each moment of follow-up, values from t0 - 24 h through the last ECMO charting, and the last
  on-ECMO value carried forward.
  - Lactate (`mimiciv_hosp.labevents` item 50813, blood, numeric value above 0), as log2 of the value. Repeat
    results at one charttime are averaged on the log2 scale.
  - Not-yet-drawn rule: person-time with no lactate at the lag time is excluded (complete case, no fill). The
    intervals and person-days excluded are reported.
  - Lab-ordering frequency: number of LDH draws in the 48 h ending at the lag time, on ECMO only, frozen at
    the last ECMO charting; entered as ln(1 + count).
- COVID-19: ICD-10 U071 in `mimiciv_hosp.diagnoses_icd` for the admission.

## Models

- Primary and secondary outcomes: Cox model with a time-varying covariate (counting-process data,
  `CoxTimeVaryingFitter`), stratified by mode: log2 lagged LDH, log2 early peak, SOFA, age. Report HR per
  doubling of LDH with 95% Wald confidence intervals, unadjusted and adjusted. Each outcome is cause-specific:
  the other ending (decannulation alive for death on ECMO; discharge alive for in-hospital death) is
  censoring.
- Key secondary: logistic generalized estimating equations (binomial family, independence working
  correlation, robust standard errors, clusters = patient) on patient-days:
  `y ~ log2_ldh + sofa_now + ecmo_day + age_at_ecmo + C(mode) + log2_peak`, with `y` death within the window.
  An unadjusted model (`log2_ldh` only) is also fit. Report odds ratio per doubling with 95% CI and p;
  patient-days, event patient-days, and distinct patients with an event.
- Absolute risk: for the 24 to 48 h window, deaths per patient-day by LDH band with Wilson 95% confidence
  intervals. Patient-days from one patient are not independent, so these intervals are descriptive.
- Discrimination for the 24 to 48 h window: AUC (Mann-Whitney) of LDH alone, of SOFA alone, and of the
  adjusted logistic model without and with log2 LDH (model without LDH: SOFA, ECMO day, age, mode, early peak).
  The AUCs are apparent (same data as the fit). Confidence intervals and the AUC difference use a patient-level
  cluster bootstrap: patients resampled with replacement, models refit in each resample, 500 resamples, seed
  20261117, percentile intervals.
- Missing covariates: complete-case analysis, except the first-draw LDH change (analysis 10); the number dropped
  is reported. Tests are two-sided, p < 0.05, with no adjustment for multiple comparisons. Deaths per model
  parameter are reported for the primary model.
- Models that add covariates split each start-stop row at the covariate changes; risk sets are unchanged.
  Analysis 16 reports the patients and deaths in each.
- Hours between death and the LDH draw in effect under the 24 h lag are reported for in-hospital deaths, on
  ECMO and after decannulation, as median (IQR).

## Sensitivity analyses (death on ECMO, unless noted)

Time-updated LDH on the primary outcome:

1. Adding early lactate (`mimiciv_derived.bg`) and early bilirubin (labevents 50885), maxima in
   [t0 - 24 h, t0 + 24 h), entered as ln.
2. No lag (most recent value at each moment).
3. 48 h lag.
4. Without the early peak as an adjuster.
5. Linearity: adding a squared, centered log2 LDH term.
6. Time-updated lactate added to the primary model by the rules under Covariates. HR per doubling of lactate
   and of LDH; the ratio of deaths to model parameters is reported.
7. Lab-ordering frequency: ln(1 + number of LDH draws in the 48 h ending at the lag time) added to the
   primary model.
8. ECMO mode heterogeneity: log2 LDH x VA/VAV interaction in the model stratified by mode. HR per doubling
   in each mode; Wald and likelihood-ratio p for the interaction.
9. COVID-19 era: a COVID-19 indicator added to the primary model; the primary model refit without COVID-19
   patients.
10. LDH change: latest minus previous log2 LDH, lagged with the exposure and set to 0 at the first draw, added
    to the primary model; HR and p for the change term.
11. Time-updated SOFA (`sofa_24hours` in effect at the lag time) added to the primary model, with early SOFA
    kept; intervals without a SOFA value dropped.
12. ECMO procedure code: the primary model restricted to stays with an ECMO procedure code
    (ICD-9 3965; ICD-10-PCS 5A1522F, 5A1522G, 5A1522H, 5A15223, 5A15A2F, 5A15A2G, 5A15A2H) on the admission.
13. Calendar era: `anchor_year_group` (3-year window assigned per patient by MIMIC-IV) added to the primary
    model in four periods (2008 to 2013, 2014 to 2016, 2017 to 2019, 2020 to 2022; the 2008 to 2010 and 2011
    to 2013 groups merged).
14. Proportional hazards: log2 LDH x ln(days since the start of follow-up, t0 + 24 h) added to the primary
    model, with rows split at every death time so the term is exact at each risk set. Wald p for the
    interaction; LDH HR at 1, 7, and 30 days after the start of follow-up.
15. Shape: restricted cubic spline of log2 LDH in the primary model, 4 knots at the 5th, 35th, 65th, and 95th
    percentiles of the person-time-weighted exposure; likelihood-ratio test against the linear term. Figure:
    HR versus LDH relative to the person-time median, over the person-time 2.5th to 97.5th percentile range,
    with a histogram of LDH values.
16. Complete-case accounting: patients and deaths in the primary model and every model that adds a covariate.
17. E-value for the primary HR per doubling and for the confidence limit nearer the null (VanderWeele and
    Ding, Ann Intern Med 2017, PMID 28693043, DOI 10.7326/M16-2607). Death on ECMO is common, so the HR is
    first converted to a risk ratio, RR = (1 - 0.5^sqrt(HR)) / (1 - 0.5^sqrt(1/HR)) (VanderWeele, Biometrics
    2020, PMID 31808145, DOI 10.1111/biom.13197), and then E = RR + sqrt(RR x (RR - 1)).

Secondary outcomes:

18. In-hospital death with patients discharged alive kept in the risk set to the end of follow-up
    (subdistribution-style): discharge time set to the latest discharge in the cohort for survivors.
19. In-hospital death with all in-hospital LDH values, including those drawn after decannulation, updating the
    exposure.

Key secondary (daily analysis):

- Windows of 0 to 24 h, 0 to 48 h, and 48 to 72 h after the draw, in place of 24 to 48 h; patient-days with
  death at or before the window start are not at risk.

## Reporting

Counts and estimates are reported as aggregates, unmasked. Continuous variables are summarized as median (IQR)
and categorical variables as n (%); missing values are reported for each Table 1 variable. A flow diagram
reports each exclusion step. The text also counts the LDH values used (drawn on ECMO from t0 and in the 24 h
before t0), the patients entering the risk set after t0 + 24 h, and the deaths between day 60 and day 90. Table 1
groups patients by death on ECMO. Figures: flow (1), daily LDH over the first 14 days of ECMO by death on ECMO
(2), absolute risk of death 24 to 48 h after the draw by LDH band (3), forest of primary, secondary, and
sensitivity estimates with patients and deaths per model (4), and the spline curve (supplement). Results are
framed as associations. Hemolysis markers are described, not modeled: the number of analyzed patients with at
least one result row (including non-numeric results such as '<10') from t0 through the last ECMO charting for
plasma free hemoglobin (labevents 52157), haptoglobin (50935), methemoglobin (50814), and carboxyhemoglobin
(50805).
