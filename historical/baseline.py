"""Chronological, company-disjoint logistic regression using released samples."""

import uuid
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from psycopg.types.json import Jsonb
from sklearn import __version__ as sklearn_version
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .database import benchmark_training_frame
from .dataset import WINDOW_FEATURES, validate_benchmark_partitions
from .sources import BENCHMARK_SOURCE, MANIFEST, ROOT, environment_metadata, pipeline_hash, sha256, write_json


def signed_log1p(values):
    """Compress financial scale while preserving losses and negative equity-related values."""
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.log1p(np.abs(values))


def make_estimator():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("signed_log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=5000, random_state=42)),
    ])


def choose_threshold(y_validation, scores):
    precision, recall, thresholds = precision_recall_curve(y_validation, scores)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator, out=np.zeros_like(denominator), where=denominator > 0)
    # Break equal-F1 ties in favor of the higher threshold; never inspect test labels here.
    best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]
    return float(thresholds[best])


def evaluate(y, probabilities, threshold):
    prediction = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "rows": len(y), "positives": int(np.sum(y)), "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc_average_precision": float(average_precision_score(y, probabilities)),
        "brier_score": float(brier_score_loss(y, probabilities)),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp), "false_negative": int(fn), "true_positive": int(tp)},
    }


def _plots(y, probabilities, threshold, directory):
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    fpr, tpr, _ = roc_curve(y, probabilities)
    precision, recall, _ = precision_recall_curve(y, probabilities)
    axes[0].plot(fpr, tpr, label=f"Logistic regression (AUC {roc_auc_score(y, probabilities):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="No ranking skill")
    axes[0].set(xlabel="False positive rate", ylabel="Recall", title="Held-out test ROC")
    axes[0].legend(fontsize=8)
    axes[1].plot(recall, precision, label=f"Logistic regression (AP {average_precision_score(y, probabilities):.3f})")
    axes[1].axhline(np.mean(y), linestyle="--", color="gray", label=f"Test positive prevalence {np.mean(y):.3f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Held-out test precision and recall", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    fig.savefig(directory / "test_roc_pr.png", dpi=180)
    plt.close(fig)

    matrix = confusion_matrix(y, probabilities >= threshold, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.4, 4.4), constrained_layout=True)
    ax.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            ax.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=16,
                    color="white" if matrix[row, column] > matrix.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Alive", "Failed"], yticklabels=["Alive", "Failed"],
           xlabel="Predicted source outcome", ylabel="Actual source outcome",
           title=f"Test confusion matrix\nValidation-selected threshold {threshold:.3f}")
    fig.savefig(directory / "test_confusion_matrix.png", dpi=180)
    plt.close(fig)


def train_baseline(conn, output_dir, artifact_dir=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path(artifact_dir) if artifact_dir else ROOT / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    frame = benchmark_training_frame(conn).sort_values(["anchor_year", "company_key"]).reset_index(drop=True)
    validate_benchmark_partitions(frame)
    splits = {name: frame.loc[frame.source_split.eq(name)].copy() for name in ["train", "validation", "test"]}
    x = {name: rows[WINDOW_FEATURES] for name, rows in splits.items()}
    y = {name: rows.source_status.eq("failed").astype(int).to_numpy() for name, rows in splits.items()}
    estimator = make_estimator()
    estimator.fit(x["train"], y["train"])
    if estimator.named_steps["classifier"].n_iter_[0] >= 5000:
        raise RuntimeError("Logistic regression did not converge; no completed model run will be recorded.")
    dummy = DummyClassifier(strategy="prior").fit(np.zeros((len(y["train"]), 1)), y["train"])
    probabilities = {name: estimator.predict_proba(x[name])[:, 1] for name in ["validation", "test"]}
    threshold = choose_threshold(y["validation"], probabilities["validation"])
    metrics, metric_rows, predictions = {}, [], []
    for split in ["validation", "test"]:
        prior = dummy.predict_proba(np.zeros((len(y[split]), 1)))[:, 1]
        metrics[split] = {}
        for name, scores, cutoff in [
            ("dummy_prior", prior, 0.5),
            ("logistic_default", probabilities[split], 0.5),
            ("logistic_validation_f1", probabilities[split], threshold),
        ]:
            result = evaluate(y[split], scores, cutoff)
            metrics[split][name] = result
            metric_rows.append({"split": split, "model": name, **{k: v for k, v in result.items() if k != "confusion_matrix"}, **result["confusion_matrix"]})
        for row, probability, actual in zip(splits[split].itertuples(), probabilities[split], y[split]):
            predictions.append({"sample_id": int(row.sample_id), "company_key": row.company_key, "anchor_year": int(row.anchor_year),
                                "split": split, "actual_failed": int(actual), "probability": float(probability),
                                "threshold": threshold, "predicted_failed": bool(probability >= threshold)})
    split_policy = {
        name: {"rows": len(rows), "first_year": int(rows.anchor_year.min()), "last_year": int(rows.anchor_year.max()),
               "failed_samples": int(rows.source_status.eq("failed").sum())}
        for name, rows in splits.items()
    }
    source = conn.execute("SELECT sha256 FROM historical.data_sources WHERE source_key = %s", (BENCHMARK_SOURCE,)).fetchone()
    expected_hash = MANIFEST["artifacts"]["dataset_paper.zip"]["sha256"]
    if source["sha256"] != expected_hash:
        raise ValueError("The registered benchmark source does not match the pinned manifest.")
    model_run_id = uuid.uuid4()
    code_hash = pipeline_hash()
    parameters = {"features": WINDOW_FEATURES, "preprocessing": "train-only median imputation, signed log1p, standard scaling",
                  "class_weight": "balanced", "C": 1.0, "random_state": 42, "max_iter": 5000,
                  "threshold_selection": "maximum validation F1; test labels are not used", "threshold": threshold,
                  "sklearn_version": sklearn_version, "probabilities_calibrated": False}
    result = {
        "model_run_id": str(model_run_id), "source_key": BENCHMARK_SOURCE, "source_sha256": source["sha256"],
        "pipeline_sha256": code_hash, "split_policy": split_policy, "parameters": parameters, "metrics": metrics,
        "environment": environment_metadata(conn),
        "company_overlap_between_splits": 0,
        "limitations": [
            "Predicts released benchmark outcome labels; filing dates and filing-time feature availability are not independently verified.",
            "Chronological partitions are those actually present in the released files, not the different dates described in the 2022 paper.",
            "Class-weighted probabilities are not calibrated bankruptcy probabilities.",
            "Only 27 validation positives and 72 test positives; threshold and metrics are uncertain and sample-selection dependent.",
            "Company keys and the fiscal year are excluded from features. The annual CSV is not used to train this baseline.",
        ],
    }
    model_path = artifact_dir / "historical_logistic.joblib"
    joblib.dump({"pipeline": estimator, "threshold": threshold, "feature_names": WINDOW_FEATURES, "metadata": result}, model_path)
    result["model_artifact_sha256"] = sha256(model_path)
    with conn.transaction():
        conn.execute("""INSERT INTO historical.model_runs
            (model_run_id, source_key, model_name, parameters, split_policy, metrics, source_sha256, pipeline_sha256)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
            (model_run_id, BENCHMARK_SOURCE, "chronological_logistic_regression", Jsonb(parameters), Jsonb(split_policy), Jsonb(metrics), source["sha256"], code_hash))
        with conn.cursor() as cursor:
            cursor.executemany("""INSERT INTO historical.model_predictions
                (model_run_id, sample_id, split, probability, threshold) VALUES (%s, %s, %s, %s, %s)""",
                [(model_run_id, p["sample_id"], p["split"], p["probability"], p["threshold"]) for p in predictions])
    pd.DataFrame(metric_rows).to_csv(output_dir / "baseline_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(output_dir / "predictions.csv", index=False)
    coefficients = pd.DataFrame({"feature": WINDOW_FEATURES, "coefficient_after_scaling": estimator.named_steps["classifier"].coef_[0]})
    coefficients["absolute_coefficient"] = coefficients.coefficient_after_scaling.abs()
    coefficients.sort_values("absolute_coefficient", ascending=False).to_csv(output_dir / "baseline_coefficients.csv", index=False)
    _plots(y["test"], probabilities["test"], threshold, output_dir / "figures")
    write_json(output_dir / "baseline_results.json", result)
    return result
