"""Shared model and metric utilities for the manuscript revision analyses."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC = [
    "maternal_age",
    "paternal_age",
    "gravidity",
    "parity",
    "puncture_gestational_week",
    "nt_value",
    "t21_risk_denominator",
    "history_loss_count",
    "indication_count",
]

ABLATION_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "min_samples_split": 8,
    "min_samples_leaf": 8,
    "max_features": "sqrt",
    "class_weight": "balanced",
}

GROUPS = {
    "NIPT": [
        "ind_nipt_general",
        "ind_nipt_sca",
        "ind_nipt_gain",
        "ind_nipt_loss",
        "ind_nipt_extended_chr",
    ],
    "AMA": ["ind_ama"],
    "Serum": ["ind_t21_screen", "ind_t18_screen", "ind_t13_screen"],
    "NT_ultrasound": [
        "ind_nt",
        "ind_us_nasal_bone",
        "ind_us_cystic_hygroma",
        "ind_us_other",
    ],
    "History_family_IVF": [
        "ind_history_abnormal_preg",
        "ind_history_loss",
        "ind_parental",
        "ind_ivf",
    ],
}


def pipeline(cols, kind="RF", params=None):
    numeric = [column for column in cols if column in NUMERIC]
    flags = [column for column in cols if column not in NUMERIC]
    numeric_steps = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if kind == "LR":
        numeric_steps.append(("scale", StandardScaler()))
    transforms = []
    if numeric:
        transforms.append(("numeric", Pipeline(numeric_steps), numeric))
    if flags:
        transforms.append(("flags", "passthrough", flags))
    if kind == "RF":
        model = RandomForestClassifier(random_state=42, n_jobs=1, **(params or {}))
    elif kind == "LR":
        model = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            max_iter=20000,
            tol=1e-5,
            random_state=42,
            **(params or {}),
        )
    else:
        raise ValueError("kind must be 'RF' or 'LR'")
    return Pipeline(
        [("preprocess", ColumnTransformer(transforms)), ("model", model)]
    )


def score(y, probability, raw_score, threshold):
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    raw_score = np.asarray(raw_score, dtype=float)
    predicted = raw_score >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))
    bins = np.minimum((probability * 10).astype(int), 9)
    counts = np.bincount(bins, minlength=10)
    gap = np.bincount(bins, weights=probability - y, minlength=10)
    return {
        "auc": float(roc_auc_score(y, probability)),
        "ap": float(average_precision_score(y, probability)),
        "brier": float(np.mean((probability - y) ** 2)),
        "ece": float(abs(gap).sum() / len(y)),
        "accuracy": float((tp + tn) / len(y)),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "npv": float(tn / max(tn + fn, 1)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def calibration_coefficients(y, probability):
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    z = logit(np.clip(probability, 1e-8, 1 - 1e-8))

    def offset_loss(offset):
        eta = z + offset[0]
        loss = np.mean(np.logaddexp(0, eta) - y * eta)
        gradient = np.array([np.mean(expit(eta) - y)])
        return loss, gradient

    offset = minimize(offset_loss, [0.0], jac=True, method="BFGS")
    design = np.column_stack([np.ones(len(z)), z])

    def joint_loss(coefficients):
        eta = design @ coefficients
        loss = np.mean(np.logaddexp(0, eta) - y * eta)
        gradient = design.T @ (expit(eta) - y) / len(y)
        return loss, gradient

    joint = minimize(joint_loss, [0.0, 1.0], jac=True, method="BFGS")
    if not np.isfinite(offset.x).all() or not np.isfinite(joint.x).all():
        raise ValueError("Non-finite calibration estimate")
    return {
        "citl": float(offset.x[0]),
        "joint_intercept": float(joint.x[0]),
        "slope": float(joint.x[1]),
    }
