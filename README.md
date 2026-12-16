# SNP-array prenatal risk stratification analysis code

This repository contains the full runnable research pipeline: source-workbook
cleaning, construction of 26 pretest features, model development, training-only
out-of-fold (OOF) thresholds, calibration, held-out evaluation, ablation,
NIPT-only comparisons, bootstrap intervals, and decision-curve analysis (DCA).

The repository is code-only. It does not contain the patient-level source data,
feature matrices, train/test predictions, fitted models, bootstrap indices, or
analysis outputs.

## Data source

The source data file is available from the public OSF project:

- Project page: https://osf.io/u4ztd/
- Source workbook: `Karyotyping and SNP-.xlsx`
- Download: https://osf.io/download/cajh7/
- Records: 4,057
- SHA-256: 8603e8fb3b55682465f9071a2c153724bf6009aab9f75b506422a3ab6ef8d7ba

The source workbook is not redistributed here. Follow the source project's
access terms and the ethics/data-governance requirements applicable to your use.

## Run from the source workbook

Use Python 3.12. Download the OSF workbook to a local directory, then install:

```bash
python -m pip install -r requirements.txt
```

Run from the repository root, substituting the local workbook path:

```bash
python code/train.py --workbook "/path/to/Karyotyping and SNP-.xlsx"
python code/run_jbhi_major_revision_20261017.py
python code/render_jbhi_major_revision_20261017.py
python -m unittest discover -s code -p "test_*.py" -v
```

The default reuses the documented, selected RF/LR hyperparameters; it *refits*
all models and calibration from the workbook. To also repeat the original
hyperparameter selection (30 randomized RF candidates, 30 TPE trials, and
3-fold LR grids), run `python code/train.py --workbook "/path/to/Karyotyping and SNP-.xlsx" --search`
instead as the **first** command. Search is computationally expensive.
Both modes select each operational classification threshold as the median of
training-only, uncalibrated 3-fold OOF scores. Calibration and DCA use
calibrated probabilities instead. Paired confidence intervals use 2000 fixed
patient-index bootstrap draws without refitting.

Outputs are created only under ignored `results/` directories. The scripts
refuse to overwrite prior runs. To repeat an analysis, use a clean working copy
or move your own local output directory first. Do not publish the resulting
features, split, predictions, fitted models, or other patient-level artifacts.

The workbook contains 4026 records with valid identifiers and outcome labels.
One referral explicitly describes the outcome of the current invasive test; a
content-based exclusion rule removes that record before modeling, yielding
4025 cases (892 abnormal reports). Its identifier and report text are not
included here. The workbook-derived case order, outcomes, and all 26 feature
columns were checked against the original locally saved analysis input.

## Scope and limitations

The model-development script recreates the local intermediate artifacts used by
the evaluation script; it does not require private historical prediction files.
The fixed-parameter default repeats the *selected-model* analysis, not the
hyperparameter-search history. Exact numerical replication may depend on
the pinned software versions and source-workbook revision. Source data are
controlled by their original publisher, not by this repository's MIT license.

The analyses are retrospective and internally evaluated. The code does not
establish clinical utility, external validity, or readiness for clinical
deployment.

## License

Released under the MIT License. See `LICENSE`.
