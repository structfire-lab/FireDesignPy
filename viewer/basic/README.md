# FDPy Viewer Basic

Heated beam input and one temperature history. Run in this directory with Python 3.12 or later.

```shell
python -m pip install .
python -m structfire_view_basic examples/heated.json input.html
python -m structfire_view_basic --series examples/temperature.json series.html
python -m unittest discover -s tests
```

Use explicit ISO 834 exposure and a supplied temperature series in degC or K.
The example beam uses +X to the right and +Y upwards. Supply explicit units.
Enter one time series in seconds or minutes with strictly increasing times.
Keep the input sign. No resampling, analysis, approval or external data access is performed.
Use a new output path. A marked beam returns 1 and rejected input returns 2.
Use .svg for a plot only. PNG requires the optional png extra.
