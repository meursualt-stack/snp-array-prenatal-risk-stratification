"""Rebuild local model-development artifacts from the public source workbook."""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_predict,
    cross_val_score, train_test_split,
)

from analysis_utils import ABLATION_PARAMS, GROUPS, pipeline
from features import BASE, FEATURES, build_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "jbi_revision_20261003"
CV = StratifiedKFold(3, shuffle=True, random_state=42)
JOBS = min(6, os.cpu_count() or 1)
RF_PARAMS = dict(n_estimators=200, max_depth=4, min_samples_split=8,
                 min_samples_leaf=8, max_features=.5,
                 class_weight="balanced_subsample")
LR_PARAMS = {"model__C": 1., "model__l1_ratio": .5}
LR_NIPT_PARAMS = {"model__C": 10., "model__l1_ratio": .1}
RF_SPACE = {
    "n_estimators": [200, 300, 400, 500, 600, 700, 800],
    "max_depth": [4, 6, 8, 10, 12, 14, 16, None],
    "min_samples_split": [2, 4, 6, 8, 10, 12, 16, 20],
    "min_samples_leaf": [1, 2, 3, 4, 5, 6, 8, 10, 12],
    "max_features": ["sqrt", "log2", .5, .7, .9],
    "class_weight": [None, "balanced", "balanced_subsample"],
}
LR_SPACE = {"model__C": [.01, .1, 1., 10., 100.],
            "model__l1_ratio": [.1, .5, .9]}


def select_models(x, y, search):
    if not search:
        return {
            "RF": {"params": RF_PARAMS},
            "LR_26": {"params": LR_PARAMS},
            "LR_NIPT": {"params": LR_NIPT_PARAMS},
        }
    import optuna
    randomized = RandomizedSearchCV(
        pipeline(FEATURES), {"model__" + k: v for k, v in RF_SPACE.items()},
        n_iter=30, scoring="average_precision", cv=CV, n_jobs=JOBS,
        random_state=42, error_score="raise")
    randomized.fit(x, y)
    pd.DataFrame(randomized.cv_results_).to_csv(OUT / "rf_random_search.csv", index=False)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "max_depth": trial.suggest_categorical("max_depth", RF_SPACE["max_depth"]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20, step=2),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 12),
            "max_features": trial.suggest_categorical("max_features", RF_SPACE["max_features"]),
            "class_weight": trial.suggest_categorical("class_weight", RF_SPACE["class_weight"]),
        }
        return float(cross_val_score(
            pipeline(FEATURES, params=params), x, y, cv=CV,
            scoring="average_precision", n_jobs=JOBS, error_score="raise").mean())

    study.optimize(objective, n_trials=30,
                   callbacks=[lambda _, trial: print(
                       f"RF TPE {trial.number + 1}/30: AP={trial.value:.6f}", flush=True)])
    study.trials_dataframe().to_csv(OUT / "rf_tpe_trials.csv", index=False)
    random_params = {k.removeprefix("model__"): v for k, v in randomized.best_params_.items()}
    params = study.best_params if study.best_value > randomized.best_score_ else random_params
    selected = {"RF": dict(params=params, random_ap=float(randomized.best_score_),
                           tpe_ap=float(study.best_value))}
    for name, columns in [("LR_26", FEATURES), ("LR_NIPT", GROUPS["NIPT"])]:
        grid = GridSearchCV(pipeline(columns, "LR"), LR_SPACE, cv=CV,
                            scoring="average_precision", n_jobs=JOBS, error_score="raise")
        grid.fit(x[columns], y)
        pd.DataFrame(grid.cv_results_).to_csv(OUT / f"{name}_search.csv", index=False)
        selected[name] = dict(params=grid.best_params_, cv_ap=float(grid.best_score_))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True, help="Downloaded OSF xlsx workbook")
    parser.add_argument("--search", action="store_true",
                        help="Rerun original randomized/TPE RF and LR grid search (slow)")
    args = parser.parse_args()
    if OUT.exists():
        raise FileExistsError(f"Output already exists: {OUT}")
    data, columns = build_features(args.workbook)
    x, y = data[columns], data.snp_label.astype(int).to_numpy()
    tr, te = train_test_split(np.arange(len(y)), test_size=.3,
                              random_state=42, stratify=y)
    if len(tr) != 2817 or len(te) != 1208 or y[te].sum() != 268:
        raise AssertionError("Unexpected split")
    OUT.mkdir(parents=True)
    protocol = {
        "endpoint": "Original normal/abnormal SNP-array report label",
        "cohort": "4025 records after excluding one outcome-containing referral text",
        "validation": "Retrospective internal holdout, historically inspected",
        "split": "7:3 stratified random split, seed 42",
        "search": "30 randomized RF candidates plus 30 TPE trials; LR grid" if args.search
                  else "Reuse published selected parameters without rerunning search",
        "selection": "Mean AP across 3 training folds",
        "threshold": "Median uncalibrated OOF score on the training partition",
        "calibration": "3-fold sigmoid ensemble on the training partition",
        "feature_count": len(columns),
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    split = data[["record_id", "snp_label"]].copy()
    split["partition"] = "train"
    split.loc[te, "partition"] = "test"
    split["cv_fold"] = -1
    for fold, (_, va) in enumerate(CV.split(x.iloc[tr], y[tr]), 1):
        split.loc[tr[va], "cv_fold"] = fold
    split.to_csv(OUT / "patient_split.csv", index=False)
    data[["record_id"] + columns].to_csv(OUT / "features.csv", index=False)
    selected = select_models(x.iloc[tr], y[tr], args.search)
    estimators = {
        "RF": pipeline(columns, params=selected["RF"]["params"]),
        "LR_26": pipeline(columns, "LR").set_params(**selected["LR_26"]["params"]),
        "LR_NIPT": pipeline(GROUPS["NIPT"], "LR").set_params(**selected["LR_NIPT"]["params"]),
    }
    if not args.search:
        selected["RF"]["tpe_ap"] = float(cross_val_score(
            clone(estimators["RF"]), x.iloc[tr], y[tr], cv=CV,
            scoring="average_precision", n_jobs=JOBS).mean())
        selected["RF"]["random_ap"] = selected["RF"]["tpe_ap"]
        for name in ["LR_26", "LR_NIPT"]:
            selected[name]["cv_ap"] = float(cross_val_score(
                clone(estimators[name]), x.iloc[tr], y[tr], cv=CV,
                scoring="average_precision", n_jobs=JOBS).mean())
    predictions, train_predictions = [], []
    for name, model in estimators.items():
        cols = GROUPS["NIPT"] if name == "LR_NIPT" else columns
        xtr, xte = x.iloc[tr][cols], x.iloc[te][cols]
        print(f"Fitting {name}, OOF scores and sigmoid calibration...", flush=True)
        oof = cross_val_predict(model, xtr, y[tr], cv=CV,
                                method="predict_proba", n_jobs=JOBS)[:, 1]
        threshold = float(np.median(oof))
        model.fit(xtr, y[tr])
        calibrated = CalibratedClassifierCV(
            clone(model), method="sigmoid", cv=CV, ensemble=True, n_jobs=JOBS)
        calibrated.fit(xtr, y[tr])
        raw = model.predict_proba(xte)[:, 1]
        probability = calibrated.predict_proba(xte)[:, 1]
        predictions.append(pd.DataFrame(dict(
            record_id=data.iloc[te].record_id.to_numpy(), y_true=y[te], model=name,
            raw=raw, probability=probability, threshold=threshold)))
        train_predictions.append(pd.DataFrame(dict(
            record_id=data.iloc[tr].record_id.to_numpy(), y_true=y[tr], model=name,
            apparent_raw=model.predict_proba(xtr)[:, 1], oof_raw=oof)))
        selected[name].update(threshold=threshold, oof_raw_ap=float(
            average_precision_score(y[tr], oof)))
        joblib.dump(dict(raw=model, calibrated=calibrated, threshold=threshold),
                    OUT / f"{name}.joblib")
        if name == "RF":
            from analysis_utils import NUMERIC
            order = [c for c in columns if c in NUMERIC] + [
                c for c in columns if c not in NUMERIC]
            pd.DataFrame(dict(feature=order, importance=model["model"].feature_importances_)
                         ).sort_values("importance", ascending=False).to_csv(OUT / "mdi.csv", index=False)
    s2 = BASE + ["ind_history_abnormal_preg", "ind_history_loss", "ind_parental",
                 "ind_ivf", "history_loss_count"]
    s3 = s2 + ["ind_ama", "ind_t21_screen", "ind_t18_screen", "ind_t13_screen",
               "ind_nt", "nt_value", "t21_risk_denominator", "ind_us_nasal_bone",
               "ind_us_cystic_hygroma", "ind_us_other", "indication_count"]
    for index, cols in enumerate([BASE, s2, s3, s3 + GROUPS["NIPT"]], 1):
        name = f"SET{index}"
        model = pipeline(cols, params=ABLATION_PARAMS)
        model.fit(x.iloc[tr][cols], y[tr])
        raw = model.predict_proba(x.iloc[te][cols])[:, 1]
        predictions.append(pd.DataFrame(dict(
            record_id=data.iloc[te].record_id.to_numpy(), y_true=y[te], model=name,
            raw=raw, probability=raw, threshold=.5)))
        joblib.dump(model, OUT / f"{name}.joblib")
    pd.concat(predictions).to_csv(OUT / "test_predictions.csv", index=False)
    pd.concat(train_predictions).to_csv(OUT / "train_predictions.csv", index=False)
    np.save(OUT / "bootstrap_indices.npy",
            np.random.default_rng(20261003).integers(0, len(te), (2000, len(te))))
    (OUT / "selected_models.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8")
    print("Finished. Patient-level outputs stay local:", OUT, flush=True)


if __name__ == "__main__":
    main()
