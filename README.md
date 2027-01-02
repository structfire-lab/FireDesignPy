# FireDesignPy

Compute section temperatures from convection and radiation, then use the temperature field to calculate the linear thermoelastic response of a beam.

[Examples](https://structfire-lab.github.io/FireDesignPy/overview.html) · [User manual](https://structfire-lab.github.io/FireDesignPy/) · [Theory](https://structfire-lab.github.io/FireDesignPy/theory.html)

[해석 예제](https://structfire-lab.github.io/FireDesignPy/ko/overview.html) · [사용 매뉴얼](https://structfire-lab.github.io/FireDesignPy/ko/) · [이론 매뉴얼](https://structfire-lab.github.io/FireDesignPy/ko/theory.html)

## Install 0.1.0rc8

Use Python 3.12 in a clean virtual environment. Installing FireDesignPy also installs StructDesignPy 0.1.0rc11.

~~~sh
python -m pip install "firedesignpy==0.1.0rc8"
python -m pip check
~~~

## Run examples from the source tree

Run the following commands from the root of the matching source checkout.

~~~sh
python -m pip install ".[test]"
python examples/section.py
python examples/coated_section.py
python -m examples.beam solve beam_run
python -m pytest -q verification
python -I verification/check_docs.py
~~~

Compare mean steel temperatures for two one-sided exposures with and without an insulating layer.

The examples are synthetic. They provide no design or fire resistance approval.

## Offline viewer

Heated beam inputs and one temperature series. For calculated output, open beam_run/beam.html after running the example above.
[Viewer Basic](viewer/README.md) installs separately from its own source directory.
It reads the supplied values and does not solve a model. PNG export requires Pillow.
