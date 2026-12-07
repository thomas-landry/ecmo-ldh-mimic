from ldh_core import con, tv_base

MARKERS = {52157: "Plasma free hemoglobin", 50935: "Haptoglobin", 50814: "Methemoglobin", 50805: "Carboxyhemoglobin"}

tvb = tv_base()
con.register("tvb_", tvb[["stay_id", "subject_id", "ecmo_start", "ecmo_hours"]])
res = con.execute(f"""
    SELECT le.itemid, d.label, count(DISTINCT t.stay_id) patients, count(*) result_rows,
           count(DISTINCT CASE WHEN le.valuenum IS NOT NULL THEN t.stay_id END) patients_numeric
    FROM tvb_ t JOIN mimiciv_hosp.labevents le ON le.subject_id = t.subject_id
     AND le.charttime >= t.ecmo_start AND le.charttime <= t.ecmo_start + t.ecmo_hours * INTERVAL 1 HOUR
    JOIN mimiciv_hosp.d_labitems d USING (itemid)
    WHERE le.itemid IN {tuple(MARKERS)} GROUP BY ALL""").df().set_index("itemid")

print("== Hemolysis markers measured from time zero to the last ECMO charting ==")
print(f"  analysis set: {len(tvb)} patients")
for item, name in MARKERS.items():
    row = res.loc[item] if item in res.index else None
    n, rows, num = (int(row.patients), int(row.result_rows), int(row.patients_numeric)) if row is not None else (0, 0, 0)
    print(f"  {name} (item {item}): {n} patients with a result; {rows} result rows; {num} patients with a numeric result")
