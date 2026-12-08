# MSA-GraphNet: cross-center breast ultrasound classification

Code and result files for the manuscript *MSA-GraphNet* (submitted to MDPI
*BioMedInformatics*). The study trains an EfficientNet-B0/GATv2 fusion model on
the merged BUS\_UC + BUSI cohort (Center A), evaluates it zero-shot on BUS-BRA,
and verifies a two-center model on BUS-UCLM.

## Contents

| Folder | What it holds |
|---|---|
| `notebook/` | The complete Colab notebook (`JournalPaperNew.ipynb`, with outputs) and a plain-Python export. Every reported result comes from a cell in this notebook. |
| `colab/` | Follow-up Colab cells 66b–71 (model definitions, like-for-like comparison, sample and error gallery export, subject-level paired inference, synchronized-view retraining and external re-evaluation), with their output CSVs. |
| `figure_code/` | Scripts that draw the manuscript figures, and the data files they read (ROC points, reliability bins, attention overlays, sample and error images). |

## Datasets

All cohorts are public. They are not redistributed here; download them from
the original sources:

- BUSI: https://doi.org/10.1016/j.dib.2019.104863
- BUS\_UC: https://doi.org/10.17632/3ksd7w7jkx.1
- BUS-BRA: https://doi.org/10.1002/mp.16812
- BUS-UCLM: https://doi.org/10.1038/s41597-025-04562-3

The notebook expects the data under a Google Drive root (`DRIVE_ROOT` in the
first cells); change that path to run it elsewhere.

## Still to be added

The split assignments, near-duplicate group identifiers and exclusion lists
(`manifests/manifest_split.csv`, `manifests/manifest_grouped.csv`,
`manifests/external_manifest.csv`, `exclusion_log.json`) are written by the
notebook to the Drive root and will be added to this repository.
