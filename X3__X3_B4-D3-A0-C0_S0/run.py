"""Run this fixed model using inputs.py."""
from pathlib import Path
from dataclasses import fields, asdict
import csv, json
import inputs as cfg
from hollow_cathode import Inputs, solve
from hollow_cathode.temperature_inputs import temperature_sources


def main():
    requested = {f.name: getattr(cfg, f.name) for f in fields(Inputs)}
    a = Inputs(**requested)
    sources = temperature_sources(requested)
    for key, source in sources.items():
        print(f"{key}: {getattr(a, key):.2f} K ({source})")
    if any(v != "prescribed" for v in sources.values()):
        print("Automatic temperatures are initial estimates/assumptions, not thermal-equilibrium predictions.")
    result = solve(a)
    dst = Path(__file__).resolve().parent / "results"
    dst.mkdir(exist_ok=True)
    def write_csv(name, rows):
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (dst / name).open("w", newline="", encoding="utf-8") as f:
            if keys:
                w=csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    roots=result["roots"]
    meta={k:v for k,v in result.items() if k != "roots"}
    write_csv("plasma.csv", [{**meta, "root_id": i, **{k:v for k,v in q.items() if k not in ("surfaces", "state")}} for i,q in enumerate(roots,1)] or [meta])
    write_csv("surface_loads.csv", [{"root_id":i, **s} for i,q in enumerate(roots,1) for s in q["surfaces"]])
    (dst / "results.json").write_text(json.dumps({"inputs":asdict(a), "requested_inputs":requested, "temperature_sources":sources, **result}, indent=2, allow_nan=False), encoding="utf-8")
    print(result["configuration"], "CONVERGED" if result["converged"] else "NO CONVERGED ROOT")
    if not roots and result.get("reason"):
        print(result["reason"])
    if a.gas=="Bi":
        print("WARNING: Bi kinetics and molecular momentum closure incomplete; not independently validated.")
    if roots:
        q=roots[0]
        if not q["orifice_density_above_insert"]:
            print("WARNING: density ordering diagnostic failed (ne_orifice <= ne_insert); do not use as a validated thermal load.")
        print("Te insert (eV):", q["Te_insert_eV"], "ne insert (m^-3):", q["ne_insert_m3"])
        print("Internal power metric (W):", q["legacy_internal_power_metric_W"])
        print("Gross surface kinetic load (W):", q["gross_kinetic_surface_total_W"])
    return 0 if roots else 1

if __name__ == "__main__":
    raise SystemExit(main())
