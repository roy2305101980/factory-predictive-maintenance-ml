"""Automated tests for leakage prevention, physics features, benchmark, tuning, and advisor."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import joblib
import pandas as pd

from src.explain import build_explainer, explain_single_prediction, get_shap_space
from src.features import (
    LEAKAGE_COLUMNS,
    MODEL_FEATURES,
    TARGET_COLUMN,
    build_single_reading_df,
    engineer_features,
    validate_no_leakage,
)
from src.maintenance_advisor import evaluate_maintenance_plan

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "ai4i2020.csv"
MODEL_PATH = ROOT_DIR / "artifacts" / "best_model.joblib"
METRICS_PATH = ROOT_DIR / "artifacts" / "metrics_summary.json"
EDA_PATH = ROOT_DIR / "artifacts" / "eda_summary.json"


class TestPredictiveMaintenancePipeline(unittest.TestCase):
    def test_leakage_columns_stripped_and_validated(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "UDI": 1,
                    "Product ID": "L47181",
                    "Type": "L",
                    "Air temperature [K]": 298.2,
                    "Process temperature [K]": 308.7,
                    "Rotational speed [rpm]": 1408,
                    "Torque [Nm]": 46.3,
                    "Tool wear [min]": 3,
                    "Machine failure": 0,
                    "TWF": 0,
                    "HDF": 0,
                    "PWF": 0,
                    "OSF": 0,
                    "RNF": 0,
                }
            ]
        )
        feats = engineer_features(raw)
        self.assertEqual(tuple(feats.columns), MODEL_FEATURES)
        for col in (*LEAKAGE_COLUMNS, "UDI", "Product ID", TARGET_COLUMN):
            self.assertNotIn(col, feats.columns)

        with self.assertRaises(ValueError):
            validate_no_leakage(["Air_Temp_K", "HDF"])

    def test_physics_feature_formulas(self) -> None:
        df = build_single_reading_df(
            machine_type="H",
            air_temp_k=300.0,
            process_temp_k=310.5,
            rotational_speed_rpm=1500.0,
            torque_nm=40.0,
            tool_wear_min=100.0,
        )
        expected_power = 40.0 * (1500.0 * 2.0 * math.pi / 60.0)
        self.assertEqual(int(df["Type_Quality"].iloc[0]), 2)
        self.assertAlmostEqual(float(df["Temp_Diff_K"].iloc[0]), 10.5, places=6)
        self.assertAlmostEqual(float(df["Mechanical_Power_W"].iloc[0]), expected_power, places=4)
        self.assertAlmostEqual(float(df["Tool_Strain_Nm_min"].iloc[0]), 4000.0, places=6)

    def test_eda_and_benchmark_requirements(self) -> None:
        self.assertTrue(EDA_PATH.exists(), "Run `python -m src.eda` before tests.")
        self.assertTrue(METRICS_PATH.exists(), "Run `python -m src.train` before tests.")

        with open(EDA_PATH, "r", encoding="utf-8") as f:
            eda = json.load(f)
        self.assertEqual(eda["rows"], 10000)
        self.assertEqual(eda["missing_values_total"], 0)
        self.assertGreaterEqual(len(eda["iqr_outliers"]), 8)

        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        models = metrics["models"]
        families = {info["family"] for info in models.values()}
        self.assertGreaterEqual(len(models), 8)
        self.assertGreaterEqual(len(families), 5)
        self.assertTrue(any("Ensemble" in fam for fam in families))
        self.assertTrue(any("Neural Network" in fam for fam in families))
        self.assertGreaterEqual(len(metrics["tuning_comparison"]), 3)

    def test_trained_model_and_shap_consistency(self) -> None:
        self.assertTrue(MODEL_PATH.exists(), "Run `python -m src.train` before tests.")
        bundle = joblib.load(MODEL_PATH)
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        self.assertEqual(tuple(bundle["feature_names"]), MODEL_FEATURES)
        validate_no_leakage(bundle["feature_names"])

        best_name = metrics["best_model_name"]
        best_test = metrics["models"][best_name]["test_metrics_tuned"]
        self.assertGreater(best_test["roc_auc"], 0.90)
        self.assertGreater(best_test["recall"], 0.70)
        self.assertGreater(best_test["pr_auc"], 0.70)

        raw_df = pd.read_csv(DATA_PATH)
        bg = engineer_features(raw_df.sample(200, random_state=42))
        explainer = build_explainer(bundle["model"], best_name, background_df=bg)

        sample = build_single_reading_df("L", 303.2, 311.0, 1320, 46.0, 110)
        prob, base_val, contrib = explain_single_prediction(
            explainer, bundle["model"], best_name, sample
        )
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        self.assertEqual(set(contrib.keys()), set(MODEL_FEATURES))

        shap_space = bundle.get("shap_space") or get_shap_space(best_name)
        margin = base_val + sum(contrib.values())
        reconstructed_prob = (
            1.0 / (1.0 + math.exp(-margin)) if shap_space == "log_odds" else margin
        )
        self.assertAlmostEqual(prob, reconstructed_prob, delta=0.05)

    def test_maintenance_advisor_triggers_physics_actions(self) -> None:
        hazard_feats = build_single_reading_df("L", 303.2, 311.0, 1320, 65.0, 215)
        row = {col: float(hazard_feats[col].iloc[0]) for col in hazard_feats.columns}
        assessment = evaluate_maintenance_plan(
            failure_prob=0.85,
            threshold=0.40,
            machine_type="L",
            features=row,
            shap_contributions={"Tool_Wear_min": 1.8, "Temp_Diff_K": 1.2},
        )
        codes = {a.code for a in assessment.actions}
        self.assertEqual(assessment.risk_tier, "CRITICAL")
        self.assertTrue(assessment.action_recommended)
        self.assertIn("HDF-COOL", codes)
        self.assertIn("TWF-TOOL", codes)
        self.assertIn("OSF-LOAD", codes)
        self.assertGreater(assessment.expected_cost_at_risk, assessment.preventive_maintenance_cost)


if __name__ == "__main__":
    unittest.main()
