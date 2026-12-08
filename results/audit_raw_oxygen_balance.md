# Raw BOF data: oxygen-equivalent audit

## Scope and method

This audit reads the ten original `.xlsb` workbooks using the project's frozen loader. It verifies equal CO, CO₂ and cumulative-O₂ record lengths, finite values, and non-decreasing cumulative O₂. The sampling step is 0.5 s. Per heat, it compares the recorded O₂-volume increment with the time-integral of the gas oxygen-equivalent rate:

`V_O2,eq = integral(0.5 * Q_CO + Q_CO2) dt`

The factor 0.5 follows the stoichiometry CO + 0.5 O₂ → CO₂; the CO₂ term follows CO₂ formation consuming 1 O₂ per CO₂. This comparison assumes both gas-volume signals and lance O₂ use the same pressure/temperature reference. It is a diagnostic ratio, **not** a complete BOF material balance.

## Source definition caveat

The accompanying source documentation describes the Raman channels as “concentration” in the table, then says they mean instantaneous volumetric flow rates in m³/s; it gives cumulative lance oxygen in m³. The provided materials do not specify a common reference temperature/pressure, sensor calibration, total off-gas flow, or the oxygen inventory from charge/slag/iron oxides. Therefore the numeric ratio cannot identify the cause of any discrepancy by itself.

## Result

- Raw workbooks loaded: **10**; every workbook passed the structural checks above.
- Regular heats h01–h04 and h06–h10: equal-heat mean ratio **5.933**, median **5.794**, range **5.461–6.526**.
- h05 ratio: **2.929**.
- All-heat equal-heat mean ratio: **5.632**.

Under a shared volume reference and a complete oxygen inventory consisting only of lance O₂, ratios substantially above 1 would not close. Those assumptions are not verified in the released data. The regular heats show a similar order of discrepancy, while h05 is notably different; this does not support simply treating the whole archive as one known constant unit conversion.

## Usability decision

**Usable with restrictions** for reproducible, within-archive prediction-method comparisons that treat the CO/CO₂ columns as the dataset's recorded targets and report metrics in *archive-reported units*. Structural checks pass, and the same signals can be compared under matched rows and heat-level validation.

**Not physically validated** for absolute off-gas flow claims in m³/s, carbon/oxygen closure, mechanistic interpretation, engineering tolerances stated in physical units, or deployment decisions. Those claims require the provider to clarify the signal units/reference conditions and provide enough process/sensor metadata to close or explain the balance. Until then, do not describe this ratio as a confirmed calibration factor or use it to “correct” the data.

## Per-heat values

See [`audit_raw_oxygen_balance.csv`](./audit_raw_oxygen_balance.csv) for row counts, durations, O₂ input, integrated gas oxygen-equivalent, and ratios for all heats.

## Reproduction

From the project root: `python scripts/audit_raw_oxygen_balance.py`.
