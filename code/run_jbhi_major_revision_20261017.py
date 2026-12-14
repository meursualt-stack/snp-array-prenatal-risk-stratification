"""Classification, NIPT-only comparison, and decision curves on local fitted models."""

import hashlib
import json
import platform
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from analysis_utils import (
    ABLATION_PARAMS,
    GROUPS,
    calibration_coefficients,
    pipeline,
    score,
)

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results" / "jbi_revision_20261003"
OUT = ROOT / "results" / "jbhi_major_revision_20261017"
CLASS_METRICS = ["precision", "recall", "f1", "specificity", "npv", "accuracy"]


def median_threshold(scores):
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Finite, nonempty one-dimensional OOF scores required")
    return float(np.median(values))


def net_benefit(y, decisions, thresholds):
    """Decisions are binary actions, not outcome probabilities for a rule."""
    y = np.asarray(y, dtype=int)
    actions = np.asarray(decisions, dtype=bool)
    thresholds = np.asarray(thresholds, dtype=float)
    if np.any((thresholds <= 0) | (thresholds >= 1)):
        raise ValueError("DCA thresholds must be strictly between zero and one")
    tp = (actions & (y[:, None] == 1)).mean(axis=0)
    fp = (actions & (y[:, None] == 0)).mean(axis=0)
    return tp - fp * thresholds / (1 - thresholds)


def interval_row(model, metric, value, samples):
    low, high = np.quantile(samples, [.025, .975])
    return dict(model=model, metric=metric, value=float(value),
                low=float(low), high=float(high))


def ranges(grid, mask):
    selected = np.flatnonzero(mask)
    if not len(selected):
        return []
    groups = np.split(selected, np.flatnonzero(np.diff(selected) > 1) + 1)
    return [[float(grid[g[0]]), float(grid[g[-1]])] for g in groups]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError("Separate run already exists; do not overwrite inspected results")
    source_names = ["features.csv", "patient_split.csv", "test_predictions.csv",
                    "train_predictions.csv", "bootstrap_indices.npy", "selected_models.json",
                    "SET4.joblib", "RF.joblib", "LR_26.joblib"]
    source_hashes = {name: digest(FROZEN / name) for name in source_names}
    features = pd.read_csv(FROZEN / "features.csv").set_index("record_id")
    split = pd.read_csv(FROZEN / "patient_split.csv").set_index("record_id")
    test = pd.read_csv(FROZEN / "test_predictions.csv")
    train = pd.read_csv(FROZEN / "train_predictions.csv")
    selected = json.loads((FROZEN / "selected_models.json").read_text())
    parts = {name: frame.set_index("record_id") for name, frame in test.groupby("model")}
    ids = parts["RF"].index
    train_rf = train[train.model == "RF"].set_index("record_id")
    train_ids = train_rf.index
    y = parts["RF"].y_true.to_numpy(dtype=int)
    ytr = train_rf.y_true.to_numpy(dtype=int)
    assert len(features) == 4025 and len(train_ids) == 2817 and len(ids) == 1208
    assert not set(ids) & set(train_ids) and y.sum() == 268 and ytr.sum() == 624
    assert features.index.is_unique and split.index.is_unique
    assert (split.loc[ids, "partition"] == "test").all()
    assert (split.loc[train_ids, "partition"] == "train").all()
    assert np.array_equal(split.loc[ids, "snp_label"], y)
    assert np.array_equal(split.loc[train_ids, "snp_label"], ytr)
    tr, te = train_test_split(np.arange(len(split)), test_size=.3, random_state=42,
                             stratify=split.snp_label.to_numpy())
    assert np.array_equal(split.index[tr], train_ids)
    assert np.array_equal(split.index[te], ids)
    for name in ["RF", "LR_26", "SET4"]:
        assert parts[name].index.equals(ids)
        assert np.array_equal(parts[name].y_true, y)
    draws = np.load(FROZEN / "bootstrap_indices.npy")
    assert draws.shape == (2000, len(y))
    assert np.array_equal(draws, np.random.default_rng(20261003).integers(0, len(y), draws.shape))
    xtr, xte = features.loc[train_ids], features.loc[ids]
    # Confirm that the saved feature matrix reproduces the frozen predictions.
    for name in ["RF", "LR_26"]:
        saved = joblib.load(FROZEN / f"{name}.joblib")
        for key, field in [("raw", "raw"), ("calibrated", "probability")]:
            actual = saved[key].predict_proba(xte)[:, 1]
            np.testing.assert_allclose(actual, parts[name][field], rtol=0, atol=1e-12)
    set4 = joblib.load(FROZEN / "SET4.joblib")
    np.testing.assert_allclose(set4.predict_proba(xte)[:, 1], parts["SET4"].raw,
                               rtol=0, atol=1e-12)
    nipt = GROUPS["NIPT"]
    assert features[nipt].isin([0, 1]).all().all()
    OUT.mkdir()
    protocol = dict(
        status="Revision analyses on an already inspected internal holdout",
        threshold="Each model's median of 2817 saved uncalibrated training OOF scores",
        reporting="Training mean fold AP reported separately from pooled OOF AP; no retrospective preregistration claim",
        nipt_comparison=dict(features=nipt, params=ABLATION_PARAMS, seed=42,
                calibration=False, tuning=False, comparison="SET4 minus NIPT-only RF",
                subgroup="ind_nipt_general == 1 versus 0, not NIPT tested versus untested"),
        decision_curve=dict(action="Hypothetical priority counseling and review, not amniocentesis selection",
                thresholds="0.01 to 0.60 inclusive, step 0.01; interpret 0.05 to 0.50",
                predictions="Frozen calibrated RF and LR probabilities",
                rule="Fixed binary ind_nipt_general action, not a calibrated probability",
                inference="Paired patient bootstrap pointwise intervals, not simultaneous bands",
                clinical_range="Sensitivity range, not externally established utility thresholds"),
        bootstrap="Frozen 2000 draws, seed 20261003, no retraining in bootstrap",
        versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                      numpy=np.__version__, pandas=pd.__version__),
        input_sha256=source_hashes,
        script_sha256=digest(Path(__file__)),
    )
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    summary = {"training_ap": {
        "RF_mean_fold": max(selected["RF"]["random_ap"], selected["RF"]["tpe_ap"]),
        "LR_mean_fold": selected["LR_26"]["cv_ap"],
        "RF_pooled_oof": selected["RF"]["oof_raw_ap"],
        "LR_pooled_oof": selected["LR_26"]["oof_raw_ap"],
    }}
    classification, calibration = [], []
    thresholds, predictions = {}, []
    for name in ["RF", "LR_26"]:
        frame = parts[name]
        oof = train[train.model == name].set_index("record_id").loc[train_ids]
        assert np.array_equal(oof.y_true, ytr)
        t = median_threshold(oof.oof_raw)
        thresholds[name] = t
        p, raw = frame.probability.to_numpy(), frame.raw.to_numpy()
        point = score(y, p, raw, t)
        boot = [score(y[ix], p[ix], raw[ix], t) for ix in draws]
        for metric in CLASS_METRICS:
            classification.append(interval_row(name, metric, point[metric],
                                               [b[metric] for b in boot]))
        summary[name] = dict(threshold=t, **point)
        predictions.append(pd.DataFrame(dict(record_id=ids, y_true=y, model=name,
                                             raw=raw, probability=p, threshold=t,
                                             predicted=(raw >= t).astype(int))))
        for label, probabilities in [("raw", raw), ("calibrated", p)]:
            point = score(y, probabilities, raw, t)
            coeff = calibration_coefficients(y, probabilities)
            samples = {k: [] for k in ["brier", "ece", "citl", "slope"]}
            for ix in draws:
                val = score(y[ix], probabilities[ix], raw[ix], t)
                co = calibration_coefficients(y[ix], probabilities[ix])
                for metric in samples:
                    samples[metric].append(val[metric] if metric in val else co[metric])
            for metric, values in samples.items():
                calibration.append(interval_row(name + "_" + label, metric,
                                                 {**point, **coeff}[metric], values))
        print(f"Classification report completed: {name}, median={t:.16f}", flush=True)
    pd.DataFrame(classification).to_csv(OUT / "classification_ci.csv", index=False)
    pd.DataFrame(calibration).to_csv(OUT / "calibration_ci.csv", index=False)
    pd.concat(predictions).to_csv(OUT / "median_test_predictions.csv", index=False)
    (OUT / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    print("Fitting one fixed 5-feature NIPT-only RF", flush=True)
    model = pipeline(nipt, params=ABLATION_PARAMS)
    model.fit(xtr, ytr)
    nipt_scores = model.predict_proba(xte)[:, 1]
    joblib.dump(model, OUT / "NIPT_only_RF.joblib")
    rule = xte.ind_nipt_general.to_numpy(dtype=int)
    pd.DataFrame(dict(record_id=ids, y_true=y, nipt_only_raw=nipt_scores,
                      nipt_rule=rule, set4_raw=parts["SET4"].raw.to_numpy())).to_csv(
                          OUT / "nipt_predictions.csv", index=False)
    counts = []
    for partition, ix in [("all", features.index), ("train", train_ids), ("test", ids)]:
        for value in [0, 1]:
            group = ix[features.loc[ix, "ind_nipt_general"].to_numpy() == value]
            positives = int(split.loc[group, "snp_label"].sum())
            counts.append(dict(partition=partition, nipt_general=value, n=len(group),
                               positives=positives, prevalence=positives / len(group)))
    pd.DataFrame(counts).to_csv(OUT / "nipt_distribution.csv", index=False)
    ranking, rank_samples, rank_points = [], {}, {}
    for name, p in [("SET4", parts["SET4"].raw.to_numpy()),
                    ("NIPT_only_RF", nipt_scores), ("NIPT_rule", rule)]:
        rank_points[name] = dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p))
        rank_samples[name] = np.array([[roc_auc_score(y[ix], p[ix]),
                                       average_precision_score(y[ix], p[ix])] for ix in draws])
        for j, metric in enumerate(["auc", "ap"]):
            ranking.append(interval_row(name, metric, rank_points[name][metric],
                                        rank_samples[name][:, j]))
    pd.DataFrame(ranking).to_csv(OUT / "nipt_ranking_ci.csv", index=False)
    differences = []
    for j, metric in enumerate(["auc", "ap"]):
        point = rank_points["SET4"][metric] - rank_points["NIPT_only_RF"][metric]
        values = rank_samples["SET4"][:, j] - rank_samples["NIPT_only_RF"][:, j]
        differences.append(interval_row("SET4_minus_NIPT_only_RF", metric, point, values))
    pd.DataFrame(differences).to_csv(OUT / "nipt_paired_differences.csv", index=False)
    rule_point = score(y, rule, rule, .5)
    rule_boot = [score(y[ix], rule[ix], rule[ix], .5) for ix in draws]
    pd.DataFrame([interval_row("NIPT_rule", m, rule_point[m], [b[m] for b in rule_boot])
                  for m in CLASS_METRICS]).to_csv(OUT / "rule_classification_ci.csv", index=False)
    summary["nipt_rule"] = rule_point
    subgroup_rows = []
    p = parts["SET4"].raw.to_numpy()
    for value in [0, 1]:
        mask = rule == value
        vals = []
        for ix in draws:
            subset = ix[mask[ix]]
            if len(np.unique(y[subset])) == 2:
                vals.append(average_precision_score(y[subset], p[subset]))
        row = interval_row(f"SET4_nipt_general_{value}", "ap",
                           average_precision_score(y[mask], p[mask]), vals)
        row.update(n=int(mask.sum()), positives=int(y[mask].sum()),
                   prevalence=float(y[mask].mean()), valid_bootstrap=len(vals))
        subgroup_rows.append(row)
    pd.DataFrame(subgroup_rows).to_csv(OUT / "nipt_subgroup_ap.csv", index=False)
    summary["nipt_differences"] = differences
    print(pd.DataFrame(ranking).to_string(index=False), flush=True)
    print(pd.DataFrame(differences).to_string(index=False), flush=True)

    grid = np.arange(1, 61) / 100
    actions = {
        "RF": parts["RF"].probability.to_numpy()[:, None] >= grid,
        "LR": parts["LR_26"].probability.to_numpy()[:, None] >= grid,
        "NIPT_rule": np.repeat(rule[:, None].astype(bool), len(grid), axis=1),
        "All": np.ones((len(y), len(grid)), dtype=bool),
        "None": np.zeros((len(y), len(grid)), dtype=bool),
    }
    nb, nb_boot, dca_rows = {}, {}, []
    for name, decisions in actions.items():
        nb[name] = net_benefit(y, decisions, grid)
        nb_boot[name] = np.array([net_benefit(y[ix], decisions[ix], grid) for ix in draws])
        low, high = np.quantile(nb_boot[name], [.025, .975], axis=0)
        for j, pt in enumerate(grid):
            dca_rows.append(dict(strategy=name, threshold=pt, net_benefit=nb[name][j],
                                 low=low[j], high=high[j]))
    pd.DataFrame(dca_rows).to_csv(OUT / "dca.csv", index=False)
    dca_differences = []
    summary["dca_ranges"] = {}
    for name in ["RF", "LR"]:
        positive = np.ones(len(grid), dtype=bool)
        positive_low = np.ones(len(grid), dtype=bool)
        for reference in ["NIPT_rule", "All", "None"]:
            delta = nb[name] - nb[reference]
            low, high = np.quantile(nb_boot[name] - nb_boot[reference], [.025, .975], axis=0)
            positive &= delta > 0
            positive_low &= low > 0
            for j, pt in enumerate(grid):
                dca_differences.append(dict(model=name, reference=reference, threshold=pt,
                                            difference=delta[j], low=low[j], high=high[j]))
        summary["dca_ranges"][name] = {
            "point_above_all_three": ranges(grid, positive),
            "pointwise_lower_bounds_above_all_three": ranges(grid, positive_low),
        }
    pd.DataFrame(dca_differences).to_csv(OUT / "dca_paired_differences.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 5))
    colors = {"RF": "#0072B2", "LR": "#D55E00", "NIPT_rule": "#009E73",
              "All": "#777777", "None": "#222222"}
    labels = {"RF": "RF (calibrated)", "LR": "LR (calibrated)",
              "NIPT_rule": "NIPT indication rule", "All": "Mark all", "None": "Mark none"}
    for name in actions:
        ax.plot(grid, nb[name], color=colors[name], label=labels[name],
                linestyle="--" if name in ["All", "None"] else "-", linewidth=1.8)
    ax.set(xlim=(0, .6), ylim=(-.08, .23), xlabel="Threshold probability", ylabel="Net benefit")
    ax.tick_params(labelsize=11)
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    ax.legend(fontsize=10, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "dca.pdf")
    fig.savefig(OUT / "dca.png", dpi=200)
    plt.close(fig)
    for name, sha in source_hashes.items():
        assert digest(FROZEN / name) == sha, f"Frozen input changed: {name}"
    summary["frozen_inputs_unchanged"] = True
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary["dca_ranges"], indent=2), flush=True)
    print(f"Completed. Outputs: {OUT}", flush=True)


if __name__ == "__main__":
    main()
