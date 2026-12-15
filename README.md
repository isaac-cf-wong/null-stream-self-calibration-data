# Data and figures: Bayesian Calibration of Gravitational-Wave Detectors Using Null Streams Without Waveform Assumptions

[![DOI](https://zenodo.org/badge/github/938888536.svg)](https://doi.org/10.5281/zenodo.25243447)

This repository downloads the data products of the paper from Zenodo and produces the paper's
figures from them.

## Requirements

- [uv](https://docs.astral.sh/uv/), which installs the pinned Python environment of `uv.lock`.
- A LaTeX installation, since the figures typeset their labels with LaTeX.
- About 1.5 GB of disk space for the archive and its extracted files.

## Usage

```bash
make figures
```

This runs the two steps below and writes the figures to `figures/`, together with the values
plotted in Figs. 1 and 2 as text files.

1. `uv run python scripts/fetch_data.py` downloads the archive of data products from Zenodo
   (400 MB), checks its SHA-256, extracts it to `data/`, and checks the SHA-256 of every
   extracted file.
2. `uv run python scripts/make_bbh_figures.py` and `uv run python scripts/make_ccsn_figure.py`
   produce the figures.

| Figure | File | Script |
|---|---|---|
| 1 | `average_standard_deviation_vs_network_snr_total.pdf` | `make_bbh_figures.py` |
| 2 | `average_standard_deviation_vs_number_of_signals_total.pdf` | `make_bbh_figures.py` |
| 3 | `corner_relative_calibration_ET2_ET1_32_Hz.pdf`, `corner_relative_calibration_ET3_ET1_32_Hz.pdf` | `make_bbh_figures.py` |
| 4 | `ccsn_relative_calibration.pdf` | `make_ccsn_figure.py` |
| 5 | `injection_calibration_error.pdf` | `make_bbh_figures.py` |
| 6 | `calibration_envelope_ET2_ET1_3_signals.pdf`, `calibration_envelope_ET3_ET1_3_signals.pdf` | `make_bbh_figures.py` |

The `README.md` of the archive describes its contents and the code versions that produced them.

## LIGO and Virgo calibration uncertainties

`LIGO_Virgo_calibration_uncertainty_O1O2O3/` holds a `Makefile` that downloads the public
calibration uncertainties of LIGO and Virgo in O1, O2 and O3 from
<https://dcc.ligo.org/T2100313/public>.
