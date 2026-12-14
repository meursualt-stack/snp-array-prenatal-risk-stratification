"""Render revision tables directly from the separately saved numerical reports."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "jbhi_major_revision_20261017"


def value(frame, model, metric, ci=True):
    row = frame.loc[(model, metric)]
    point = f"{row.value:.4f}"
    if ci:
        return r"\shortstack{" + point + r"\\{" + f"[{row.low:.4f},{row.high:.4f}]" + "}}"
    return point


def red(text):
    return r"\wordchange{" + text + "}"


def save_table(filename, caption, label, columns, rows, colored=True, footnote=None):
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{" + red(caption) + "}", r"\label{" + label + "}",
             r"\small", r"\setlength{\tabcolsep}{3pt}"]
    if colored:
        lines.append(r"\color{revision-red}")
    lines += [r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l" + "c" * (len(columns)-1) + "}",
              r"\toprule", " & ".join(columns) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}}"]
    if footnote:
        lines += [r"\par\smallskip", r"\parbox{\linewidth}{\footnotesize " + footnote + "}"]
    lines.append(r"\end{table}")
    (OUT / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    classification = pd.read_csv(OUT / "classification_ci.csv").set_index(["model", "metric"])
    rows = []
    for metric, label in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
                          ("specificity", "Specificity"), ("npv", "NPV"), ("accuracy", "Accuracy")]:
        rows.append([label] + [value(classification, model, metric) for model in ["RF", "LR_26"]])
    save_table("table_classification.tex", "Classification at model-specific OOF median thresholds (95\\% CI)",
               "tab:median_classification", ["Metric", "RF", "LR"], rows)
    calibration = pd.read_csv(OUT / "calibration_ci.csv").set_index(["model", "metric"])
    rows = []
    for metric, label in [("brier", "Brier score"), ("ece", "ECE"), ("citl", "CITL"),
                          ("slope", "Calibration slope")]:
        row = [red(label) if metric != "ece" else label]
        for model in ["RF_raw", "RF_calibrated", "LR_26_raw", "LR_26_calibrated"]:
            cell = value(calibration, model, metric, ci=False)
            unchanged = model.startswith("RF") and metric in ["brier", "ece"]
            row.append(cell if unchanged else red(cell))
        rows.append(row)
    save_table("table_calibration.tex", "Probability quality before and after calibration",
               "tab:calibration", [red(c) for c in ["Metric", "RF raw", "RF Platt", "LR raw", "LR Platt"]],
               rows, colored=False)
    ranking = pd.read_csv(OUT / "nipt_ranking_ci.csv").set_index(["model", "metric"])
    rule = pd.read_csv(OUT / "rule_classification_ci.csv").set_index(["model", "metric"])
    rows = [[name, value(ranking, model, "auc"), value(ranking, model, "ap")]
            for model, name in [("SET4", "SET4 (26D)"), ("NIPT_only_RF", "NIPT-only RF (5D)"),
                                ("NIPT_rule", "NIPT indication rule")]]
    save_table("table_nipt_comparison.tex", "NIPT-only and full-feature comparisons (95\\% CI)",
               "tab:nipt_comparison", ["Model or rule", "AUC", "AP"], rows,
               footnote="The binary rule has two score levels. SET4 and NIPT-only RF use matched fixed parameters and uncalibrated scores.")
    (OUT / "table_rule_metrics.tex").write_text(
        "% Rule classification metrics are reported in prose.\n" +
        "\n".join(f"% {m}: {value(rule, 'NIPT_rule', m)}" for m in ["precision", "recall"]) + "\n",
        encoding="utf-8")
    print("Rendered classification, calibration, and NIPT comparison tables.")


if __name__ == "__main__":
    main()
