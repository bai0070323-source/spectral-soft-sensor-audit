"""Audit the BOF archive's reported gas-flow / oxygen-volume consistency.

Run from any directory with:
    python scripts/audit_raw_oxygen_balance.py
The calculation is diagnostic only; it does not establish a complete BOF material balance.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
# The workspace keeps a CPython 3.14-compatible python-calamine build here.
# Put it first because .stage03-deps contains a CPython 3.11 binary.
sys.path.insert(0, str(ROOT / ".stage03-deps-py314"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import common

DT_S = 0.5
OUT_DIR = ROOT / "results"
CSV_PATH = OUT_DIR / "audit_raw_oxygen_balance.csv"
REPORT_PATH = OUT_DIR / "audit_raw_oxygen_balance.md"


def main() -> None:
    heats = common.load_heats()
    rows: list[dict[str, object]] = []
    for key, heat in heats.items():
        o2 = np.asarray(heat.o, dtype=float)
        co = np.asarray(heat.gas["CO"], dtype=float)
        co2 = np.asarray(heat.gas["CO2"], dtype=float)
        if not (len(o2) == len(co) == len(co2)):
            raise ValueError(f"Unequal series lengths for {key}")
        if not (np.isfinite(o2).all() and np.isfinite(co).all() and np.isfinite(co2).all()):
            raise ValueError(f"Non-finite values for {key}")
        if np.any(np.diff(o2) < 0):
            raise ValueError(f"Cumulative oxygen decreases for {key}")

        duration_s = (len(o2) - 1) * DT_S
        o2_in_m3 = float(o2[-1] - o2[0])
        # One mole O2 supplies one O atom pair: CO consumes 0.5 mol O2/mol CO;
        # CO2 consumes 1 mol O2/mol CO2. This requires a common volume reference.
        o2eq_rate = 0.5 * co + co2
        gas_o2eq_m3 = float(np.trapezoid(o2eq_rate, dx=DT_S))
        ratio = gas_o2eq_m3 / o2_in_m3 if o2_in_m3 > 0 else float("nan")
        rows.append({
            "heat": key,
            "workbook": heat.path.name,
            "frames": len(o2),
            "duration_s": duration_s,
            "oxygen_input_m3": o2_in_m3,
            "mean_oxygen_input_m3_s": o2_in_m3 / duration_s,
            "mean_CO_archive_units": float(np.trapezoid(co, dx=DT_S) / duration_s),
            "mean_CO2_archive_units": float(np.trapezoid(co2, dx=DT_S) / duration_s),
            "gas_oxygen_equivalent_m3_assuming_common_reference": gas_o2eq_m3,
            "gas_O2eq_to_lance_O2_ratio_assuming_common_reference": ratio,
            "regular_heat": key != "h05",
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    reg = [float(r["gas_O2eq_to_lance_O2_ratio_assuming_common_reference"])
           for r in rows if r["regular_heat"]]
    all_ratios = [float(r["gas_O2eq_to_lance_O2_ratio_assuming_common_reference"])
                  for r in rows]
    mean_reg = float(np.mean(reg))
    med_reg = float(np.median(reg))
    lo_reg, hi_reg = float(np.min(reg)), float(np.max(reg))
    mean_all = float(np.mean(all_ratios))

    report = f"""# Raw BOF data: oxygen-equivalent audit

## Scope and method

This audit reads the ten original `.xlsb` workbooks using the project's frozen loader. It verifies equal CO, CO₂ and cumulative-O₂ record lengths, finite values, and non-decreasing cumulative O₂. The sampling step is 0.5 s. Per heat, it compares the recorded O₂-volume increment with the time-integral of the gas oxygen-equivalent rate:

`V_O2,eq = integral(0.5 * Q_CO + Q_CO2) dt`

The factor 0.5 follows the stoichiometry CO + 0.5 O₂ → CO₂; the CO₂ term follows CO₂ formation consuming 1 O₂ per CO₂. This comparison assumes both gas-volume signals and lance O₂ use the same pressure/temperature reference. It is a diagnostic ratio, **not** a complete BOF material balance.

## Source definition caveat

The accompanying source documentation describes the Raman channels as “concentration” in the table, then says they mean instantaneous volumetric flow rates in m³/s; it gives cumulative lance oxygen in m³. The provided materials do not specify a common reference temperature/pressure, sensor calibration, total off-gas flow, or the oxygen inventory from charge/slag/iron oxides. Therefore the numeric ratio cannot identify the cause of any discrepancy by itself.

## Result

- Raw workbooks loaded: **{len(rows)}**; every workbook passed the structural checks above.
- Regular heats h01–h04 and h06–h10: equal-heat mean ratio **{mean_reg:.3f}**, median **{med_reg:.3f}**, range **{lo_reg:.3f}–{hi_reg:.3f}**.
- h05 ratio: **{all_ratios[4]:.3f}**.
- All-heat equal-heat mean ratio: **{mean_all:.3f}**.

Under a shared volume reference and a complete oxygen inventory consisting only of lance O₂, ratios substantially above 1 would not close. Those assumptions are not verified in the released data. The regular heats show a similar order of discrepancy, while h05 is notably different; this does not support simply treating the whole archive as one known constant unit conversion.

## Usability decision

**Usable with restrictions** for reproducible, within-archive prediction-method comparisons that treat the CO/CO₂ columns as the dataset's recorded targets and report metrics in *archive-reported units*. Structural checks pass, and the same signals can be compared under matched rows and heat-level validation.

**Not physically validated** for absolute off-gas flow claims in m³/s, carbon/oxygen closure, mechanistic interpretation, engineering tolerances stated in physical units, or deployment decisions. Those claims require the provider to clarify the signal units/reference conditions and provide enough process/sensor metadata to close or explain the balance. Until then, do not describe this ratio as a confirmed calibration factor or use it to “correct” the data.

## Per-heat values

See [`audit_raw_oxygen_balance.csv`](./audit_raw_oxygen_balance.csv) for row counts, durations, O₂ input, integrated gas oxygen-equivalent, and ratios for all heats.

## Reproduction

From the project root: `python scripts/audit_raw_oxygen_balance.py`.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote {CSV_PATH.relative_to(ROOT)}")
    print(f"Wrote {REPORT_PATH.relative_to(ROOT)}")
    for r in rows:
        print(f"{r['heat']}: O2={r['oxygen_input_m3']:.2f} m3; "
              f"gas O2-equivalent={r['gas_oxygen_equivalent_m3_assuming_common_reference']:.2f}; "
              f"ratio={r['gas_O2eq_to_lance_O2_ratio_assuming_common_reference']:.3f}")


if __name__ == "__main__":
    main()
