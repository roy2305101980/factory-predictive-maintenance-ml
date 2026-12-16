"""End-to-end training, 11-model benchmarking across 6 families, 3-model tuning, and SHAP export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.explain import build_explainer, get_shap_space
from src.features import (
    FEATURE_DISPLAY_NAMES,
    LEAKAGE_COLUMNS,
    MODEL_FEATURES,
    TARGET_COLUMN,
    engineer_features,
    validate_no_leakage,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "ai4i2020.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

MODEL_FAMILIES: dict[str, str] = {
    "Logistic Regression": "Linear Models",
    "SGD Logistic": "Linear Models",
    "SVC (RBF)": "Kernel / SVM",
    "K-Nearest Neighbors": "Instance-Based (Neighbors)",
    "Gaussian Naive Bayes": "Probabilistic (Bayesian)",
    "Decision Tree": "Tree-Based",
    "Random Forest": "Ensemble (Bagging)",
    "Extra Trees": "Ensemble (Randomized Bagging)",
    "HistGradientBoosting": "Ensemble (Boosting)",
    "XGBoost": "Ensemble (Regularized Boosting)",
    "MLP Neural Network": "Neural Network",
}


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute imbalanced classification metrics and confusion matrix."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find probability threshold maximizing F1 score on out-of-fold validation predictions."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def evaluate_candidate(
    name: str,
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    skf: StratifiedKFold,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Evaluate a model via 5-fold OOF threshold tuning and held-out test metrics."""
    est = clone(estimator)
    oof_probs = cross_val_predict(
        est, X_train, y_train, cv=skf, method="predict_proba", n_jobs=-1
    )[:, 1]
    opt_threshold = find_optimal_f1_threshold(y_train.to_numpy(), oof_probs)
    cv_metrics = compute_metrics(y_train.to_numpy(), oof_probs, threshold=opt_threshold)

    est.fit(X_train, y_train)
    test_prob = est.predict_proba(X_test)[:, 1]
    test_metrics_opt = compute_metrics(y_test.to_numpy(), test_prob, threshold=opt_threshold)
    test_metrics_050 = compute_metrics(y_test.to_numpy(), test_prob, threshold=0.5)

    return (
        est,
        test_prob,
        {
            "family": MODEL_FAMILIES[name],
            "cv_oof_metrics": cv_metrics,
            "test_metrics_tuned": test_metrics_opt,
            "test_metrics_050": test_metrics_050,
            "tuned_threshold": float(opt_threshold),
        },
    )


def run_leakage_experiment(
    df: pd.DataFrame,
    X_clean: pd.DataFrame,
    y: pd.Series,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, Any]:
    """Prove the impact of dropping TWF/HDF/PWF/OSF/RNF by comparing leaked vs clean models."""
    X_leaked = pd.concat([X_clean, df[list(LEAKAGE_COLUMNS)].astype(float)], axis=1)

    leaked_clf = XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.08,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )
    leaked_clf.fit(X_leaked.iloc[train_idx], y.iloc[train_idx])
    leaked_prob = leaked_clf.predict_proba(X_leaked.iloc[test_idx])[:, 1]
    leaked_metrics = compute_metrics(y.iloc[test_idx].to_numpy(), leaked_prob, threshold=0.5)

    importances = {
        col: float(val)
        for col, val in zip(X_leaked.columns, leaked_clf.feature_importances_)
    }
    leaked_flag_importance_share = sum(importances[c] for c in LEAKAGE_COLUMNS)

    return {
        "leaked_columns": list(LEAKAGE_COLUMNS),
        "leaked_model_test_metrics": leaked_metrics,
        "leaked_flag_importance_share": float(leaked_flag_importance_share),
        "top_leaked_importances": dict(
            sorted(importances.items(), key=lambda item: item[1], reverse=True)[:6]
        ),
    }


def save_diagnostic_plots(
    y_test: np.ndarray,
    model_results: dict[str, Any],
    model_probs: dict[str, np.ndarray],
    tuning_results: dict[str, Any],
    best_model_name: str,
    best_threshold: float,
    shap_values: np.ndarray,
    X_test: pd.DataFrame,
) -> None:
    """Generate evaluation plots for reports and the Streamlit dashboard."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. All-Model Benchmark Bar Chart (PR-AUC, ROC-AUC, F1)
    bench_rows = [
        {
            "Model": name,
            "PR-AUC": info["test_metrics_tuned"]["pr_auc"],
            "ROC-AUC": info["test_metrics_tuned"]["roc_auc"],
            "F1": info["test_metrics_tuned"]["f1"],
        }
        for name, info in model_results.items()
    ]
    bench_df = pd.DataFrame(bench_rows).sort_values("PR-AUC", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    y_pos = np.arange(len(bench_df))
    h = 0.26
    ax.barh(y_pos - h, bench_df["PR-AUC"], height=h, label="PR-AUC (AP)", color="#dc2626")
    ax.barh(y_pos, bench_df["F1"], height=h, label="F1-Score", color="#2563eb")
    ax.barh(y_pos + h, bench_df["ROC-AUC"], height=h, label="ROC-AUC", color="#16a34a")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(bench_df["Model"])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score on Held-Out Test Set (2,000 unseen cycles)")
    ax.set_title("Benchmark Across 6 Algorithm Families (Leakage-Free)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Before vs After Hyperparameter Tuning Chart (3 Tuned Models)
    tune_names = list(tuning_results.keys())
    before_pr = [tuning_results[m]["before_test_metrics"]["pr_auc"] for m in tune_names]
    after_pr = [tuning_results[m]["after_test_metrics"]["pr_auc"] for m in tune_names]
    before_f1 = [tuning_results[m]["before_test_metrics"]["f1"] for m in tune_names]
    after_f1 = [tuning_results[m]["after_test_metrics"]["f1"] for m in tune_names]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    x = np.arange(len(tune_names))
    w = 0.34
    axes[0].bar(x - w / 2, before_pr, width=w, label="Before Tuning", color="#94a3b8")
    axes[0].bar(x + w / 2, after_pr, width=w, label="After Tuning", color="#2563eb")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tune_names, rotation=12)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Hyperparameter Tuning Impact: PR-AUC")
    axes[0].legend()

    axes[1].bar(x - w / 2, before_f1, width=w, label="Before Tuning", color="#94a3b8")
    axes[1].bar(x + w / 2, after_f1, width=w, label="After Tuning", color="#16a34a")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(tune_names, rotation=12)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Hyperparameter Tuning Impact: F1-Score")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "tuning_comparison.png", dpi=150)
    plt.close(fig)

    # 3. ROC & Precision-Recall Curves for Top Representative Models
    top_models = sorted(
        model_results.keys(),
        key=lambda m: model_results[m]["test_metrics_tuned"]["pr_auc"],
        reverse=True,
    )[:5]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name in top_models:
        probs = model_probs[name]
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_val = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_val = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, lw=2, label=f"{name} (AP = {pr_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (0.500)")
    axes[0].set_title("ROC Curve — Top 5 Models (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    baseline_rate = float(y_test.mean())
    axes[1].axhline(baseline_rate, color="k", linestyle="--", alpha=0.5, label=f"No-Skill ({baseline_rate:.3f})")
    axes[1].set_title("Precision-Recall Curve — Top 5 Models")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_pr_curves.png", dpi=160)
    plt.close(fig)

    # 4. Confusion Matrix for Best Model
    best_probs = model_probs[best_model_name]
    cm = confusion_matrix(y_test, (best_probs >= best_threshold).astype(int))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Normal (0)", "Predicted Failure (1)"],
        yticklabels=["Actual Normal (0)", "Actual Failure (1)"],
        ax=ax,
    )
    ax.set_title(f"{best_model_name} Confusion Matrix (Threshold = {best_threshold:.3f})")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # 5. Global SHAP Feature Importance
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs_shap)
    labels = [FEATURE_DISPLAY_NAMES.get(col, col) for col in X_test.columns[order]]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.barh(labels, mean_abs_shap[order], color="#2563eb")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Global SHAP Sensor Drivers ({best_model_name})")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "shap_global_importance.png", dpi=160)
    plt.close(fig)


def train_and_evaluate(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Execute full leakage-free training, 11-model benchmark, 3-model tuning, and export."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    y = df[TARGET_COLUMN].astype(int)
    X = engineer_features(df)
    validate_no_leakage(X.columns)

    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=42, stratify=y
    )

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    baseline_candidates: dict[str, Any] = {
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))]
        ),
        "SGD Logistic": Pipeline(
            [("scaler", StandardScaler()), ("clf", SGDClassifier(loss="log_loss", class_weight="balanced", max_iter=1000, random_state=42))]
        ),
        "SVC (RBF)": Pipeline(
            [("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42))]
        ),
        "K-Nearest Neighbors": Pipeline(
            [("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=11, weights="distance"))]
        ),
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.3,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1,
        ),
        "MLP Neural Network": Pipeline(
            [("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, early_stopping=True, random_state=42))]
        ),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_results: dict[str, Any] = {}
    test_probabilities: dict[str, np.ndarray] = {}
    fitted_models: dict[str, Any] = {}

    for name, estimator in baseline_candidates.items():
        est, test_prob, res = evaluate_candidate(
            name, estimator, X_train, y_train, X_test, y_test, skf
        )
        fitted_models[name] = est
        test_probabilities[name] = test_prob
        model_results[name] = res

    # Hyperparameter Tuning on 3 Selected Models (XGBoost, Random Forest, MLP Neural Network)
    tuning_specs: dict[str, tuple[Any, dict[str, list[Any]], int]] = {
        "XGBoost": (
            XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                random_state=42,
                n_jobs=-1,
            ),
            {
                "n_estimators": [200, 300, 420],
                "max_depth": [3, 4, 5, 6],
                "learning_rate": [0.03, 0.05, 0.08],
                "subsample": [0.8, 0.9, 1.0],
                "colsample_bytree": [0.8, 0.9, 1.0],
                "min_child_weight": [1, 2, 4],
            },
            16,
        ),
        "Random Forest": (
            RandomForestClassifier(
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
            {
                "n_estimators": [200, 350, 500],
                "max_depth": [8, 12, 16, None],
                "min_samples_split": [2, 4, 6],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", 0.7, 0.9],
            },
            14,
        ),
        "MLP Neural Network": (
            Pipeline(
                [("scaler", StandardScaler()), ("clf", MLPClassifier(max_iter=400, early_stopping=True, random_state=42))]
            ),
            {
                "clf__hidden_layer_sizes": [(64, 32), (128, 64), (128, 64, 32)],
                "clf__alpha": [1e-4, 1e-3, 1e-2],
                "clf__learning_rate_init": [5e-4, 1e-3, 3e-3],
                "clf__activation": ["relu", "tanh"],
            },
            12,
        ),
    }

    tuning_results: dict[str, Any] = {}
    for base_name, (base_est, param_dist, n_iter) in tuning_specs.items():
        search = RandomizedSearchCV(
            estimator=base_est,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="average_precision",
            cv=skf,
            random_state=42,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        tuned_est = search.best_estimator_

        tuned_name = f"{base_name} (Tuned)"
        MODEL_FAMILIES[tuned_name] = MODEL_FAMILIES[base_name]
        est_fitted, tuned_test_prob, tuned_res = evaluate_candidate(
            tuned_name, tuned_est, X_train, y_train, X_test, y_test, skf
        )

        tuning_results[base_name] = {
            "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in search.best_params_.items()},
            "before_cv_pr_auc": model_results[base_name]["cv_oof_metrics"]["pr_auc"],
            "after_cv_pr_auc": tuned_res["cv_oof_metrics"]["pr_auc"],
            "before_test_metrics": model_results[base_name]["test_metrics_tuned"],
            "after_test_metrics": tuned_res["test_metrics_tuned"],
        }

        fitted_models[tuned_name] = est_fitted
        test_probabilities[tuned_name] = tuned_test_prob
        model_results[tuned_name] = tuned_res

    # Select final winner across all models strictly by 5-fold CV PR-AUC
    best_model_name = max(
        model_results,
        key=lambda m: model_results[m]["cv_oof_metrics"]["pr_auc"],
    )
    best_model = fitted_models[best_model_name]
    best_threshold = model_results[best_model_name]["tuned_threshold"]

    # Compute SHAP values on test set for the winning model
    explainer = build_explainer(best_model, best_model_name, background_df=X_train)
    if best_model_name in {"Logistic Regression", "SGD Logistic"}:
        scaler = best_model.named_steps["scaler"]
        shap_exp = explainer(scaler.transform(X_test))
        shap_vals = np.asarray(shap_exp.values)
    else:
        shap_exp = explainer(X_test)
        shap_vals = np.asarray(shap_exp.values)
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]

    mean_abs_shap = {
        col: float(val)
        for col, val in zip(X_test.columns, np.abs(shap_vals).mean(axis=0))
    }

    leakage_report = run_leakage_experiment(df, X, y, train_idx, test_idx)
    naive_prob = np.zeros(len(y_test), dtype=float)
    naive_baseline = compute_metrics(y_test.to_numpy(), naive_prob, threshold=0.5)

    save_diagnostic_plots(
        y_test=y_test.to_numpy(),
        model_results=model_results,
        model_probs=test_probabilities,
        tuning_results=tuning_results,
        best_model_name=best_model_name,
        best_threshold=best_threshold,
        shap_values=shap_vals,
        X_test=X_test,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    feature_ranges = {
        col: {
            "min": float(X[col].min()),
            "max": float(X[col].max()),
            "mean": float(X[col].mean()),
            "median": float(X[col].median()),
        }
        for col in MODEL_FEATURES
    }

    artifact_payload = {
        "model": best_model,
        "model_name": best_model_name,
        "shap_space": get_shap_space(best_model_name),
        "feature_names": list(MODEL_FEATURES),
        "threshold": float(best_threshold),
        "feature_ranges": feature_ranges,
        "test_indices": test_idx.tolist(),
        "shap_global_importance": dict(
            sorted(mean_abs_shap.items(), key=lambda kv: kv[1], reverse=True)
        ),
    }
    joblib.dump(artifact_payload, ARTIFACTS_DIR / "best_model.joblib")

    summary = {
        "dataset": {
            "rows": int(len(df)),
            "raw_columns": int(df.shape[1]),
            "engineered_features": int(X.shape[1]),
            "failure_count": int(y.sum()),
            "failure_rate": float(y.mean()),
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
            "scale_pos_weight": float(scale_pos_weight),
        },
        "naive_majority_baseline": naive_baseline,
        "leakage_experiment": leakage_report,
        "best_model_name": best_model_name,
        "best_threshold": float(best_threshold),
        "shap_space": artifact_payload["shap_space"],
        "models": model_results,
        "tuning_comparison": tuning_results,
        "shap_global_importance": artifact_payload["shap_global_importance"],
    }

    with open(ARTIFACTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    results = train_and_evaluate()
    print(f"Best model (by 5-fold CV PR-AUC): {results['best_model_name']}")
    print(f"Optimal decision threshold: {results['best_threshold']:.4f}\n")
    print("--- Held-Out Test Set Benchmark (All Models) ---")
    for m_name, info in results["models"].items():
        m = info["test_metrics_tuned"]
        print(
            f"{m_name:24s} | {info['family']:30s} | PR-AUC={m['pr_auc']:.3f} | "
            f"ROC-AUC={m['roc_auc']:.3f} | F1={m['f1']:.3f} | Recall={m['recall']:.3f}"
        )
    print("\n--- Hyperparameter Tuning (Before -> After Test PR-AUC / F1) ---")
    for m_name, t_info in results["tuning_comparison"].items():
        b, a = t_info["before_test_metrics"], t_info["after_test_metrics"]
        print(
            f"{m_name:20s} | PR-AUC: {b['pr_auc']:.3f} -> {a['pr_auc']:.3f} | "
            f"F1: {b['f1']:.3f} -> {a['f1']:.3f}"
        )
