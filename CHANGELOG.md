# Changelog

## [0.3.0] - 2026-12-12

### Added
- `annstat.explain`: `partial_dependence` (PD and ICE), `neuron_mutual_information`, `calibration_report`
  (ECE, Brier, reliability table), `conformal_predict` (split-conformal sets and intervals),
  `linear_cka`, `compare_models` (paired bootstrap and McNemar).
- Documentation site (MkDocs Material, English and Arabic with a language switcher) with a user guide, methods table and API reference.
- Test suite grows from 23 to 31 tests; CI on Linux, macOS and Windows; trusted publishing workflow.
- `tools/make_doc_figures.py` regenerates the documentation figures.

### Changed
- Python 3.10 or newer; SPDX licence metadata.

## [0.2.0]
- `annstat.compare` (Friedman, Nemenyi, Wilcoxon–Holm), baselines, PyTorch adapter checks.
