# SNP-array prenatal risk stratification analysis code

This repository contains the scripts used for the manuscript revision analyses:
training-OOF median thresholds, classification and calibration summaries,
NIPT-only comparisons, and decision-curve analysis.

The repository is code-only. It does not contain the patient-level source data,
feature matrices, train/test predictions, fitted models, bootstrap indices, or
analysis outputs.

## Data source

The source dataset is available from the public OSF project:

- Project page: https://osf.io/u4ztd/
- Source workbook (`Karyotyping-.xlsx`): https://osf.io/download/zvw6k/

The source workbook is not redistributed here. Follow the source project's
access terms and the ethics/data-governance requirements applicable to your use.

## Reproducing revision analyses

Use Python 3.12 and install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

The revision-analysis entry point reuses frozen model-development artifacts.
Before running it, place the authorized artifacts in
`results/jbi_revision_20261003/`:

- `features.csv`
- `patient_split.csv`
- `test_predictions.csv`
- `train_predictions.csv`
- `bootstrap_indices.npy`
- `selected_models.json`
- `SET4.joblib`
- `RF.joblib`
- `LR_26.joblib`

These files contain patient-level or fitted-model information and are
intentionally excluded from this repository. They must not be committed or
uploaded. The analysis writes derived outputs to
`results/jbhi_major_revision_20261017/` and refuses to overwrite an existing
output directory.

Run from the repository root:

```bash
python code/run_jbhi_major_revision_20261017.py
python code/render_jbhi_major_revision_20261017.py
```

The standalone method tests can be run without the excluded artifacts:

```bash
python -m unittest discover -s code -p "test_*.py" -v
```

Artifact-dependent tests are skipped when the local analysis outputs are not
present.

## Scope and limitations

The scripts document the revision analyses and their statistical calculations.
They do not, by themselves, rebuild every frozen input artifact from the raw
workbook. The raw-to-feature/model-development workflow and patient-level
intermediate files are not part of this code-only release. Contact the
corresponding author regarding access to any additional materials, subject to
the applicable data-governance requirements.

The analyses are retrospective and internally evaluated. The code does not
establish clinical utility, external validity, or readiness for clinical
deployment.

## License

Released under the MIT License. See `LICENSE`.
