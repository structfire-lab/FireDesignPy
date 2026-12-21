# Optional low-temperature steel table

`code_table(steel, ambient_lower_C=0, ambient_extension="steel_polynomial")`
continues the existing first branches to a user-declared lower limit in [0, 20) °C
for research. This range is an extrapolation. See the steel law in
`materials/steel_eurocode.py` for BS EN 1993-1-2:2024 §5.2.1.2–4 and the
parallel expressions in BS EN 1994-1-2:2026, equations (5.1)–(5.7).

The table uses conductivity in W/(m K) and volumetric heat capacity in J/(m³ K).
Integrating capacity backward from 20 °C gives negative enthalpy below that
datum in J/m³. The entries at and above 20 °C remain byte-identical. Record
both ambient arguments, step size and table digest with each study.

Omitting the lower limit retains the original range. Providing only the lower
limit keeps constant 20 °C properties below the datum. The steel function
itself still rejects temperatures below 20 °C. Neither mechanical thermal
elongation nor the validity range of other materials changes.
