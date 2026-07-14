from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

root = Path(os.environ.get("TRUSTLIFT_ROOT", "/home/tahiti/TrustLift"))
out = root / "outputs_v2"

print("=" * 88)
print("TRUSTLIFT V2 RESULT CHECK")
print("=" * 88)

counts_path = out / "logical_run_counts.json"
sanity_path = out / "sanity_report.json"

if not counts_path.exists():
    print(f"[FAIL] Missing: {counts_path}")
else:
    counts = json.loads(counts_path.read_text(encoding="utf-8"))
    print("Logical runs:", counts)

if not sanity_path.exists():
    print(f"[FAIL] Missing: {sanity_path}")
else:
    sanity = json.loads(sanity_path.read_text(encoding="utf-8"))
    print("Leakage-free folds:", sanity.get("all_split_overlaps_zero"))
    print("CLIP recomputed:", sanity.get("clip_recomputed"))
    print("Gate target:", sanity.get("gate_target"))


def show(title: str, filename: str, columns: list[str]) -> None:
    path = out / filename
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)
    if not path.exists():
        print(f"[MISSING] {path}")
        return
    df = pd.read_csv(path)
    selected = [c for c in columns if c in df.columns]
    print(df[selected].to_string(index=False))


show(
    "COUNTERFACTUAL AUGMENTATION",
    "cf_augmentation_summary.csv",
    [
        "task",
        "config",
        "macro_f1_mean",
        "balanced_accuracy_mean",
        "ece_mean",
        "false_reassurance_rate_mean",
        "hard_swap_detection_rate_mean",
        "random_swap_detection_rate_mean",
    ],
)

show(
    "RISK BASELINES",
    "risk_baseline_summary.csv",
    [
        "task",
        "config",
        "harmful_auroc_mean",
        "harmful_auprc_mean",
        "aurc_mean",
        "coverage_90_mean",
        "false_reassurance_rate_90_mean",
        "harmful_capture_90_mean",
    ],
)

show(
    "HARM-AWARE GATE MODELS",
    "gate_model_summary.csv",
    [
        "task",
        "config",
        "harmful_auroc_mean",
        "harmful_auprc_mean",
        "error_detection_auroc_mean",
        "aurc_mean",
        "coverage_90_mean",
        "false_reassurance_rate_90_mean",
        "harmful_capture_90_mean",
    ],
)

show(
    "GATE FEATURE ABLATIONS",
    "gate_ablation_summary.csv",
    [
        "task",
        "config",
        "feature_count_mean",
        "harmful_auroc_mean",
        "harmful_auprc_mean",
        "aurc_mean",
        "false_reassurance_rate_90_mean",
        "harmful_capture_90_mean",
    ],
)

show(
    "AVERIMATEC REFUTED AUDIT",
    "averimatec_audit_summary.csv",
    [
        "config",
        "macro_f1_mean",
        "harmful_auroc_mean",
        "harmful_auprc_mean",
        "aurc_mean",
        "false_reassurance_rate_mean",
        "false_reassurance_rate_90_mean",
        "harmful_capture_90_mean",
    ],
)

# Show which CF configuration the training-only selection chose in each VERITE fold.
fold_path = out / "gate_model_fold_metrics.csv"
if fold_path.exists():
    fold_df = pd.read_csv(fold_path)
    if "selected_cf_config" in fold_df.columns:
        chosen = (
            fold_df[["task", "fold", "selected_cf_config"]]
            .drop_duplicates()
            .sort_values(["task", "fold"])
        )
        print("\n" + "=" * 88)
        print("TRAINING-ONLY CF SELECTION")
        print("=" * 88)
        print(chosen.to_string(index=False))
