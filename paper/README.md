# Temperature fields and steel beam response in fire

These examples show how the temperature distribution across a steel beam affects its predicted response in fire. The reference measurements remain with their publishers. No design acceptance or product certification is implied.

## Reproduce from a checkout

Run from the repository root in a new Python 3.12 environment with assertions enabled. The source revision for the installed engine is `cbbffe0475030fc2c06fddcf9da7cdf6610c37d7`. Use the example files from `67629feaa0d2ee517f504ac6d7400f03d29adcde`. Use a new sibling directory for each run. The installer requires access to the package index or an equivalent local wheel cache.

```sh
python -m pip install firedesignpy==0.1.0rc3 structdesignpy==0.1.0rc7 numpy==2.3.5 scipy==1.18.1 shapely==2.1.2
python -m pip check
python -B paper/scripts/mesh_transfer.py
python -B paper/scripts/transfer_check.py ../run
python -B paper/scripts/time_steps.py ../run/steps.csv
python -B paper/scripts/bench.py ../run/bench
```

The first group needs no measurements. For the remaining commands, copy the **blank** files in `inputs` to a separate, untracked sibling folder `../data`. Complete them from the sources listed below. Keep measurement files and intermediate output outside the repository. Leave `factors.csv` absent in that folder so the factor generator can create it. Supply only the two model scripts from this checkout to the beam driver. They execute as Python code.

```sh
python -B paper/scripts/sections.py ../data/section.csv ../run/sections.csv
python -B paper/scripts/heat.py ../data ../run/thermal
python -B paper/scripts/furnace_beams.py --cases ../data/cases.json --model paper/scripts/wk_steel_span.py --model-short paper/scripts/wk_steel_span_4m.py --temperatures ../run/thermal --out ../run/beam --workers 6
python -B paper/scripts/factors.py ../data
python -B paper/scripts/strength.py ../data ../run/thermal ../run/coupon
python -B paper/scripts/summary.py ../data ../run/coupon
```

The strength driver creates a separate scratch copy of the installed firestructpy package. It admits the example material class at three type checks in sections/fiber2d.py. It never writes to the installed package. Rate 0 is the reference-law control. Keep the scratch copy separate from import paths and from distributed outputs. Section and furnace calculations can take several minutes.

Run `python -B paper/scripts/compare.py ../run --open-only` after the first group. Drop `--open-only` after the complete run including the additional furnace checks below. This checks table structure and reports the largest absolute differences by column. Check the printed mesh tests separately against results/mesh_transfer.txt. Machine differences in floating-point results do not define validation limits.

## Additional furnace checks

These commands require the completed private inputs described below. They use the original 18 beam histories, eight strength histories and thermal fields from the preceding commands. Keep sensitivity runs separate from the baseline histories. For a repeat run use fresh output paths.

```sh
python -B paper/scripts/temperature_summary.py ../data ../run/thermal ../run/beam ../run/coupon ../run
python -B paper/scripts/furnace_beams.py --cases ../data/cases.json --model paper/scripts/wk_steel_span.py --model-short paper/scripts/wk_steel_span_4m.py --temperatures ../run/thermal --out ../run/sensitivity --workers 2 --wk09-sensitivity
python -B paper/scripts/thermocouple_errors.py ../data ../data/WK09_thermocouples.csv ../run/thermocouple_errors.csv
python -B paper/scripts/compare.py ../run --extra-only
```

To run only the two-way subdivision, use `--wk09-sensitivity elements12`. Use `--wk09-sensitivity heated4m` for the shorter exposure alone. The comparison expects both cases in the same run.

The thermocouple driver repeats three heat solves to sample the nodal fields. It writes aggregate errors only. The three region averages saved by the first heat run cannot recover local temperatures. The full comparison includes these additional files. The open-only comparison requires no external data.

## Calculation files and results

All paths below are relative to this directory. Experimental traces and reference tables are excluded. The CSV files contain calculated results or aggregate errors. Each temperature CSV under results/thermal contains calculated temperatures only. In beam file names, observed denotes the input to a calculation.

| Calculation | Driver and scope | Computed output |
|---|---|---|
| Mesh transfer | scripts/mesh_transfer.py, common subdivision and expected rejections | results/mesh_transfer.txt |
| Time stepping | scripts/transfer_check.py and time_steps.py, release example | results/transfer.csv and steps.csv |
| Section profiles | scripts/sections.py, twelve stations, two profiles, three step counts | results/sections.csv, 72 rows |
| Beam geometry | templates, scripts/mesh.py and wk_steel_span.py | geometry from source, mesh counts printed by heat.py |
| Beam response | scripts/heat.py and furnace_beams.py, release engines with example scripts | results/beam/summary.csv and histories |
| Heat transfer | heat.py, mesh.py and open_heating.py, research exchange boundary | results/thermal/ |
| Heated length and yield strength | furnace_beams.py and both span scripts, numerical contrasts | results/beam/ including heated4m and fy cases |
| Steel strength | factors.py, coupon.py, strength.py and summary.py, research substitution | results/coupon/summary.csv and eight tail histories |
| Thermocouple errors | thermocouple_errors.py, 11 positions at nine times per exposure model | results/thermocouple_errors.csv |
| Exposure and mesh sensitivity | furnace_beams.py --wk09-sensitivity, central 4.0 m heating and a separate full-span mesh refinement | results/sensitivity/ |
| Temperature at the displacement limit | temperature_summary.py, steel temperatures at the first downward 150 mm crossing | results/limit_temperatures.csv |
| Benchmarks | scripts/bench.py, thermal.py and beam_and_bar.py | results/bench/ including rejected steps |

## Measurement inputs

Use decimal points, UTF-8 and the supplied column order. The sources and equation definitions are in [Methods](METHODS_AND_VERIFICATION.md).

* Cooke [9], Appendix 2, Table 1, printed pp. 378–380, whole-length exposure at 24 min. Enter 12 stations × five readings at 100, 75, 50, 25 and 9 mm from the heated side in section.csv. Use each station exactly once at each depth.
* Wainman and Kirby [14], sheets 9a–b and 12a–b. In cases.json use the 4,500 mm span, steel depth D, width B, web and flange thicknesses tw and tf, cover dimensions, regional yield strengths in MPa, and initial temperature in °C. Give the four load positions and four positive downward forces as semicolon-delimited strings, in mm and N. Dead load is in kN/m. Enter samples as [minutes, positive downward mm] at 3, 6, 9, 12, 15, 18 and 21 min. Use the first four for beam errors.
* In each temperature CSV enter the initial state at zero and subsequent time rows through the test end. Use measured mean furnace gas, lower flange, web and upper flange temperatures in °C. The unused standard-fire column stays blank. Keep a monotone time grid in minutes. The gas history need not be monotone.
* In WK09_thermocouples.csv enter one reading per time and sensor from Wainman and Kirby [14], Sheets 9a and 9b. Use F1 through F7 and W1 through W4 at 3, 6, 9, 12, 15, 18, 21, 24 and 24.5 min, in °C. Do not include the initial state in this file.
* In WK84_2pct.csv use Sheet 84, elevated-temperature anisothermal tensile properties, column 2.0% elastic plus plastic strain. Enter nominal heating rate in °C/min, temperature at this strain and applied stress in MPa. The optional ratio column is ignored. The factor generator normalizes stress by the room-temperature lower yield stress. The resulting factors are local inputs only.

## Checks

The 200-cell beam has a negative midspan displacement. Reversing its sign changes the interpretation. The five Example 2 stops should occur at 180, 110, 270, 270 and 280 s in job order. Compare numerical results by specimen, time, station and input definition. Retain first rejections and missing entries. No reference table, furnace history or coupon table is licensed by this directory.
