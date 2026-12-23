# ORCA NICS Analyzer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21731440.svg)](https://doi.org/10.5281/zenodo.21731440)
[![Tests](https://github.com/HiroYokoyama/moleditpy_orca_nics_analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/HiroYokoyama/moleditpy_orca_nics_analyzer/actions/workflows/tests.yml)
![coverage](https://img.shields.io/badge/coverage-%3E90%25-brightgreen)
[![GitHub tag](https://img.shields.io/github/v/tag/HiroYokoyama/moleditpy_orca_nics_analyzer?label=version)](https://github.com/HiroYokoyama/moleditpy_orca_nics_analyzer/tags)
[![GitHub Downloads](https://img.shields.io/github/downloads/HiroYokoyama/moleditpy_orca_nics_analyzer/total)](https://github.com/HiroYokoyama/moleditpy_orca_nics_analyzer/releases)

Repo: [https://github.com/HiroYokoyama/moleditpy_orca_nics_analyzer/](https://github.com/HiroYokoyama/moleditpy_orca_nics_analyzer/)

A [MoleditPy](https://github.com/HiroYokoyama/python_molecular_editor) plugin that
reads NICS data out of an ORCA output file and turns it into numbers, maps and
isosurfaces.

It is the read side of a NICS study: place ghost probes (with
[NICS Placer](https://github.com/HiroYokoyama/moleditpy_nics_placer) or any other
means), run the ORCA NMR job, then open the `.out` here.

| Probe layout | What you get |
|---|---|
| One or a few probes | **Probes** table: NICS(0)/NICS(1), NICS_zz, distance from the ring plane, aromatic / antiaromatic character |
| A line of probes | **1D Scan**: the NICS profile against height above the ring, with the extremum marked |
| A plane of probes | **2D Map**: filled NICS contours with the molecule projected on top |
| A 3D box of probes | **3D ICSS**: ± isosurfaces drawn in MoleditPy's own 3D viewer |

![1D Scan](img/1d.png)
![2D Map](img/2d.png)
![3D ICSS](img/3d.png)

Everything is exportable: probe CSV, scan CSV, map grid CSV, plot images
(PNG/PDF/SVG), Gaussian `.cube` files and a text summary — individually per tab,
or all at once with **Export all...**.

## Install

Plugin Manager → install from
`https://github.com/HiroYokoyama/moleditpy_orca_nics_analyzer`, or drop the
`orca_nics_analyzer` folder into your MoleditPy plugins directory.

Requires `PySide6`, `numpy`, `matplotlib` and `pyvista`. The last two are optional at
runtime — without them the tabs that need them explain what is missing and
everything else keeps working.

## Use

**Extensions → ORCA NICS Analyzer...**, then pick the ORCA `.out`. The window opens
on the tab that matches how the probes were arranged.

### Preparing the ORCA job

Ghost centres carry basis functions but no nucleus, written with a trailing colon,
and they have to be named in the NMR nucleus selection:

```
! B3LYP def2-TZVP NMR

* xyz 0 1
  C   1.397000   0.000000   0.000000
  ...
  H:  0.000000   0.000000   1.000000     # the NICS(1) probe
*
```

For a regular 3D probe grid, the volume opens directly on the 3D ICSS tab; the initial
surface render also auto-saves the selected field as a cube beside the output. The plugin
identifies probes by their zero nuclear charge in ORCA's
`CARTESIAN COORDINATES (A.U.)` block, so it does not matter how the input was
produced or what element the ghosts borrow.

## What it computes

With `NICS = -sigma` throughout, so negative is diatropic (aromatic) and positive
paratropic (antiaromatic):

- **NICS(iso)** — from the isotropic shielding.
- **NICS_zz** — the shielding tensor projected onto a chosen axis, `-n·sigma·n`.
  ORCA prints the total tensor unsymmetrized; only the symmetric part is
  observable, so it is symmetrized before projection.
- The **axis** is selectable: the grid normal (the ICSS convention), the nearest
  ring's normal (usual for single probes), or a lab axis. When the axis of a probe
  line or plane does not follow the ring normal (one probe per ring, a scan parallel
  to the ring, a map standing on the ring), the grid normal is replaced by the normal
  of the ring nearest to each probe, and the summary says so. Rings are perceived
  from the real atoms only, so a cloud of ghosts never invents one.

Outputs with no shielding tensors still work — the isotropic values are shown and
the NICS_zz controls are disabled rather than guessing.

### Cube files

Cubes are written automatically to `<output>_nics_cubes/` beside the ORCA file and reused on the
next open when the stamped grid still matches; **Regenerate** overwrites. They are
ordinary Gaussian cubes in ppm, stamped with the MoleditPy plugin name, version, component, grid, axis and source generation conditions. They are readable by Cube File Viewer, Orbital Comparator,
VMD and the rest. A ring-frame grid is not axis-aligned, and its voxel vectors are
carried through as-is rather than resampled onto a lab box.

## Development

Install the development/test dependencies in a virtual environment:

```bash
python -m pip install pytest pytest-cov numpy matplotlib PySide6 pyvista
```

`PySide6`, `matplotlib` and `pyvista` are required for the complete GUI suite; the
parser, analysis and cube I/O tests also run in a minimal environment with only
`pytest` and `numpy`. On Linux CI, the Qt/VTK runtime additionally needs the
standard X11/EGL libraries listed in `.github/workflows/tests.yml`.

Run the full suite and coverage report with the same command used by CI:

```bash
python -m pytest tests/ -v --tb=short --cov=orca_nics_analyzer --cov-report=term-missing
```

For a quick dependency-free check:

```bash
python -m pytest tests/test_parser.py tests/test_nics_math.py tests/test_cube_io.py tests/test_analysis.py tests/test_metadata.py -v --tb=short
```

Formatting and lint checks (when Ruff is installed):

```bash
ruff format --check .
ruff check .
```

Regenerate the sample outputs with:

```bash
python tests/make_fixtures.py
```

Test fixtures are synthetic ORCA outputs in exact ORCA 5 layout whose shieldings
come from an analytic ring-current point-dipole model, so the expected NICS values
are known independently of the parser. A genuine ORCA 5.0.4 benzene NMR output is
included too, and the tensor-derived anisotropy is checked against ORCA's own
printed values.

`tests/test_api.py` statically validates every `context.*` and `mw.*` access
against the main application when both repos are checked out side by side.

## License

GNU Lesser General Public License v3.0 or later — see [LICENSE](LICENSE).

## Licensing scope

First-party code in this migration is LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING) and [dependency/provenance terms](LICENSING.md). Third-party components and historical releases retain their own terms.
