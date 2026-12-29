# FireDesignPy

T3 section conduction, convection, radiation and one-way coupling to a planar elastic beam.

## Install

This release requires StructDesignPy 0.1.0rc11. Use Python 3.12 in a clean virtual environment. Nonlinear members and advanced thermal boundary networks are outside this release. Keep existing projects in their original environment.

~~~sh
python -m pip install "firedesignpy==0.1.0rc8"
python -m pip check
~~~

## Run examples from the source tree

Run the following commands from the root of the matching source checkout.

~~~sh
python -m pip install ".[test]"
python examples/section.py
python -m examples.beam solve beam_run
python -m pytest -q verification
python -I verification/check_docs.py
~~~

[User manual](docs/index.html) · [Theory](docs/theory.html) · [한국어 매뉴얼](docs/ko/index.html)

The examples are synthetic. They provide no design or fire resistance approval.

## Offline viewer

Heated beam inputs and one temperature series. For calculated output, open beam_run/beam.html after running the example above.
[Viewer Basic](viewer/basic/README.md) installs separately from its own source directory.
It reads the supplied values and does not solve a model. PNG export requires Pillow.
