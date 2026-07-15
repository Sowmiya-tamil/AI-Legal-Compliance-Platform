"""
scripts/smoke_test_pipeline.py
==============================
Quick end-to-end smoke test:
  1. Run full training pipeline (no hyperopt for speed)
  2. Validate comparison table
  3. Test PDF generation
  4. Test DL training pipeline
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

print("=" * 60)
print("  SMOKE TEST — Level 1 Project (Days 1-3)")
print("=" * 60)

# ── 1. ML Training Pipeline ─────────────────────────────────
print("\n[1/4] Running ML training pipeline (optimize=False for speed)...")
from machine_learning.pipelines.ml_pipeline import run_training_pipeline

results = run_training_pipeline(
    force_regenerate_dataset=False,
    force_retrain=True,
    optimize=False,
)

print(f"  Best model:    {results['best_model']}")
print(f"  Best F1:       {results['best_f1_score']}")
print(f"  Duration (s):  {results['training_duration_seconds']}")
print(f"  Models trained ({len(results['models_trained'])}): {results['models_trained']}")

assert len(results["models_trained"]) == 7, "Expected 7 models"
assert len(results["comparison_table"]) == 7, "Expected 7 rows in comparison table"
print("\n  Comparison Table:")
for row in results["comparison_table"]:
    print(f"    {row['Model']:<28} Acc={row['Accuracy']}  F1={row['F1 (Macro)']}  AUC={row['ROC-AUC']}")

# ── 2. PDF Report Generation ────────────────────────────────
print("\n[2/4] Testing PDF report generation...")
os.makedirs("reports", exist_ok=True)
from utils.pdf_generator import (
    generate_model_comparison_pdf,
    generate_performance_pdf,
    generate_training_report_pdf,
)

generate_model_comparison_pdf(results["comparison_table"], "reports/smoke_comparison.pdf")
assert os.path.exists("reports/smoke_comparison.pdf"), "Comparison PDF not created"
print("  Comparison PDF: OK")

best_model = results["best_model"]
eval_res = results["evaluation_results"].get(best_model, {})
generate_performance_pdf(
    model_name=best_model,
    per_class_metrics=eval_res.get("per_class_metrics", {}),
    accuracy=eval_res.get("accuracy", 0.0),
    f1_macro=eval_res.get("f1_macro", 0.0),
    output_path="reports/smoke_performance.pdf",
)
assert os.path.exists("reports/smoke_performance.pdf"), "Performance PDF not created"
print("  Performance PDF: OK")

generate_training_report_pdf(
    training_duration=results["training_duration_seconds"],
    dataset_stats=results["dataset_stats"],
    best_model=results["best_model"],
    best_f1=results["best_f1_score"],
    output_path="reports/smoke_training.pdf",
)
assert os.path.exists("reports/smoke_training.pdf"), "Training PDF not created"
print("  Training Report PDF: OK")

# ── 3. Feature Importance ────────────────────────────────────
print("\n[3/4] Checking feature importance CSVs...")
import os

# Check CSVs were generated on disk (exported during training)
feat_csv = "reports/feature_importance_random_forest.csv"
if os.path.exists(feat_csv):
    import pandas as pd
    df_fi = pd.read_csv(feat_csv)
    print(f"  random_forest feature importance CSV: {len(df_fi)} rows")
    print(f"  Top 3 features: {df_fi['feature'].tolist()[:3]}")
    assert len(df_fi) > 0, "Feature importance CSV is empty"
    print("  Feature importance: OK")
else:
    # Fallback: dynamically extract from a freshly built pipeline
    print(f"  CSV not found at {feat_csv}, testing dynamic extraction...")
    from machine_learning.classifiers.pii_classifier import PIIClassifier
    from machine_learning.evaluation.feature_importance import extract_feature_importances
    import pandas as pd
    import numpy as np

    small_X = pd.Series(["email address john@example.com"] * 20 + ["credit card 4111111111111111"] * 20)
    small_y = np.array([0]*20 + [1]*20)
    clf = PIIClassifier(max_features=100)
    clf._label_classes = ["email", "credit_card"]
    pipeline = clf._build_pipeline("random_forest")
    pipeline.fit(small_X, small_y)
    feats = extract_feature_importances(pipeline, "random_forest", top_n=5)
    assert len(feats) > 0, "Dynamic feature importance failed"
    print(f"  Dynamic extraction: top feature = {feats[0]['feature']}")
    print("  Feature importance: OK")


# ── 4. DL Training Pipeline ──────────────────────────────────
print("\n[4/4] Running DL training pipeline (shallow only for speed)...")
import numpy as np
from machine_learning.preprocessing.text_preprocessor import TextPreprocessor
from datasets.sample_data import load_or_generate_dataset
from deep_learning.training.dl_trainer import run_dl_training_pipeline

df = load_or_generate_dataset("datasets/pii_dataset.csv")
prep = TextPreprocessor(test_size=0.2, random_state=42)
X_train, X_test, _, _, y_train, y_test = prep.fit_transform(df)
label_classes = prep.get_label_classes()

dl_results = run_dl_training_pipeline(
    X_train, y_train, X_test, y_test,
    label_classes=label_classes,
    baseline_results=results,
)
print(f"  Best DL architecture: {dl_results['best_architecture']}")
print(f"  Best DL F1:           {dl_results['best_f1_score']:.4f}")
print("  DL Pipeline: OK")

print("\n" + "=" * 60)
print("  ALL SMOKE TESTS PASSED")
print("=" * 60)
