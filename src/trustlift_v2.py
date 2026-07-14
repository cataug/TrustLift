from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# CPU controls must be set before NumPy/sklearn imports.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# The corrected pipeline is bundled with V2 and supplies the audited loaders,
# leakage-safe folds, frozen-feature construction, and calibrated LR utilities.
try:
    import trustlift_pipeline_corrected as base
except ImportError as exc:
    raise RuntimeError(
        "trustlift_pipeline_corrected.py must be in the same src directory"
    ) from exc

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


# =============================================================================
# Configuration
# =============================================================================


@dataclass(frozen=True)
class V2Config(base.CorrectedConfig):
    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs_v2"

    @property
    def predictions_dir(self) -> Path:
        return self.outputs_dir / "predictions"

    @property
    def splits_dir(self) -> Path:
        return self.outputs_dir / "splits"

    @property
    def logs_dir(self) -> Path:
        return self.outputs_dir / "logs"

    @property
    def run_plan(self) -> Path:
        return self.outputs_dir / "run_plan_180.csv"


CFG = V2Config()

CF_CONFIGS = ("none", "random", "hard", "random_hard")
RISK_BASELINES = (
    "confidence",
    "entropy",
    "margin",
    "image_text_dissimilarity",
    "swap_sensitivity",
)
GATE_MODELS = ("logistic", "hist_gradient_boosting", "random_forest")
GATE_ABLATIONS = (
    "no_lift",
    "no_counterfactual",
    "no_similarity",
    "probabilities_only",
)
AVERI_AUDIT_CONFIGS = (
    "confidence",
    "entropy",
    "swap_sensitivity",
    "hist_gradient_boosting",
)


# =============================================================================
# Utilities
# =============================================================================


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def ensure_dirs(cfg: V2Config = CFG) -> None:
    for path in (
        cfg.outputs_dir,
        cfg.predictions_dir,
        cfg.splits_dir,
        cfg.logs_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def save_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def probability_margin(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    sorted_probs = np.sort(probs, axis=1)
    if probs.shape[1] == 2:
        return np.abs(probs[:, 1] - probs[:, 0])
    return sorted_probs[:, -1] - sorted_probs[:, -2]


def labels_from_probs(
    probs: np.ndarray,
    task: base.TaskSpec,
    threshold: float | None,
) -> np.ndarray:
    if task.n_classes == 2:
        use_threshold = 0.5 if threshold is None else float(threshold)
        return (probs[:, 1] >= use_threshold).astype(np.int64)
    return probs.argmax(axis=1).astype(np.int64)


def safe_roc(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y, scores))
    except Exception:
        return float("nan")


def safe_ap(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    try:
        return float(average_precision_score(y, scores))
    except Exception:
        return float("nan")


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    confidence = probs.max(axis=1)
    prediction = probs.argmax(axis=1)
    correct = (prediction == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    value = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        if right == 1.0:
            mask = (confidence >= left) & (confidence <= right)
        else:
            mask = (confidence >= left) & (confidence < right)
        if not np.any(mask):
            continue
        value += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(value)


def aurc(y_true: np.ndarray, y_pred: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(np.asarray(risk, dtype=float))
    errors = (np.asarray(y_pred)[order] != np.asarray(y_true)[order]).astype(float)
    cumulative = np.cumsum(errors) / np.arange(1, len(errors) + 1)
    return float(np.mean(cumulative))


def optimize_binary_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    scores = np.asarray(probs[:, 1], dtype=float)
    candidates = np.unique(
        np.concatenate(
            [
                np.linspace(0.02, 0.98, 97),
                np.quantile(scores, np.linspace(0.0, 1.0, 101)),
                np.array([0.5]),
            ]
        )
    )
    best_threshold = 0.5
    best_score = -np.inf
    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        score = f1_score(y_true, pred, average="macro", zero_division=0)
        if score > best_score + 1e-12:
            best_score = score
            best_threshold = float(threshold)
        elif abs(score - best_score) <= 1e-12:
            if abs(float(threshold) - 0.5) < abs(best_threshold - 0.5):
                best_threshold = float(threshold)
    return best_threshold


def harmful_error_target(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: base.TaskSpec,
) -> np.ndarray:
    """False reassurance: harmful/misleading truth predicted as trusted."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if task.name in {"verite_binary", "verite_3way"}:
        return ((y_true != 0) & (y_pred == 0)).astype(np.int64)
    if task.name == "averimatec_binary":
        return ((y_true == 0) & (y_pred == 1)).astype(np.int64)
    raise KeyError(task.name)


def harmful_eligible_mask(y_true: np.ndarray, task: base.TaskSpec) -> np.ndarray:
    if task.name in {"verite_binary", "verite_3way"}:
        return np.asarray(y_true) != 0
    if task.name == "averimatec_binary":
        return np.asarray(y_true) == 0
    raise KeyError(task.name)


def classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    task: base.TaskSpec,
    threshold: float | None,
) -> dict[str, float]:
    pred = labels_from_probs(probs, task, threshold)
    result = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "ece": expected_calibration_error(y_true, probs),
        "log_loss": float(log_loss(y_true, probs, labels=np.arange(task.n_classes))),
    }
    if task.n_classes == 2:
        result.update(
            {
                "pr_auc_positive": safe_ap(y_true, probs[:, 1]),
                "roc_auc_positive": safe_roc(y_true, probs[:, 1]),
                "brier": float(brier_score_loss(y_true, probs[:, 1])),
            }
        )
    else:
        result.update(
            {
                "pr_auc_positive": float("nan"),
                "roc_auc_positive": float("nan"),
                "brier": float("nan"),
            }
        )
    eligible = harmful_eligible_mask(y_true, task)
    harmful = harmful_error_target(y_true, pred, task)
    result["false_reassurance_rate"] = (
        float(harmful[eligible].mean()) if np.any(eligible) else float("nan")
    )
    return result


def threshold_for_coverage(train_risk: np.ndarray, coverage: float) -> float:
    train_risk = np.asarray(train_risk, dtype=float)
    try:
        return float(np.quantile(train_risk, coverage, method="higher"))
    except TypeError:  # NumPy < 1.22 compatibility
        return float(np.quantile(train_risk, coverage, interpolation="higher"))


def selective_metrics(
    y_train: np.ndarray,
    pred_train: np.ndarray,
    risk_train: np.ndarray,
    y_test: np.ndarray,
    pred_test: np.ndarray,
    risk_test: np.ndarray,
    task: base.TaskSpec,
) -> dict[str, float]:
    harmful_train = harmful_error_target(y_train, pred_train, task)
    harmful_test = harmful_error_target(y_test, pred_test, task)
    error_test = (pred_test != y_test).astype(np.int64)
    result: dict[str, float] = {
        "harmful_auroc": safe_roc(harmful_test, risk_test),
        "harmful_auprc": safe_ap(harmful_test, risk_test),
        "error_detection_auroc": safe_roc(error_test, risk_test),
        "aurc": aurc(y_test, pred_test, risk_test),
        "harmful_count_train": int(harmful_train.sum()),
        "harmful_count_test": int(harmful_test.sum()),
        "risk_mean_harmful": (
            float(np.mean(risk_test[harmful_test == 1]))
            if np.any(harmful_test == 1)
            else float("nan")
        ),
        "risk_mean_nonharmful": (
            float(np.mean(risk_test[harmful_test == 0]))
            if np.any(harmful_test == 0)
            else float("nan")
        ),
    }

    eligible_test = harmful_eligible_mask(y_test, task)
    for coverage in (0.80, 0.90):
        key = int(round(coverage * 100))
        threshold = threshold_for_coverage(risk_train, coverage)
        accepted = risk_test <= threshold
        actual_coverage = float(accepted.mean())
        result[f"risk_threshold_{key}"] = threshold
        result[f"coverage_{key}"] = actual_coverage
        result[f"selective_error_{key}"] = (
            float(np.mean(pred_test[accepted] != y_test[accepted]))
            if np.any(accepted)
            else float("nan")
        )
        accepted_eligible = accepted & eligible_test
        accepted_harmful = accepted & (harmful_test == 1)
        result[f"false_reassurance_rate_{key}"] = (
            float(accepted_harmful.sum() / accepted_eligible.sum())
            if np.any(accepted_eligible)
            else float("nan")
        )
        result[f"harmful_capture_{key}"] = (
            float(((~accepted) & (harmful_test == 1)).sum() / harmful_test.sum())
            if harmful_test.sum() > 0
            else float("nan")
        )
    return result


def summarize_fold_file(path: Path, group_cols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    numeric = [c for c in df.columns if c not in group_cols and pd.api.types.is_numeric_dtype(df[c])]
    grouped = df.groupby(group_cols, dropna=False)
    rows: list[dict[str, Any]] = []
    for keys, part in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {name: value for name, value in zip(group_cols, keys)}
        for col in numeric:
            row[f"{col}_mean"] = float(part[col].mean())
            row[f"{col}_std"] = float(part[col].std(ddof=1)) if len(part) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# Run plan and preflight
# =============================================================================


def build_run_plan(cfg: V2Config = CFG) -> pd.DataFrame:
    ensure_dirs(cfg)
    rows: list[dict[str, Any]] = []
    run_id = 0
    for task in ("verite_3way", "verite_binary"):
        for config in CF_CONFIGS:
            for fold in range(cfg.folds):
                rows.append(
                    {
                        "run_id": run_id,
                        "stage": "cf_augmentation",
                        "dataset": "VERITE",
                        "task": task,
                        "config": config,
                        "fold": fold,
                    }
                )
                run_id += 1
        for config in RISK_BASELINES:
            for fold in range(cfg.folds):
                rows.append(
                    {
                        "run_id": run_id,
                        "stage": "risk_baseline",
                        "dataset": "VERITE",
                        "task": task,
                        "config": config,
                        "fold": fold,
                    }
                )
                run_id += 1
        for config in GATE_MODELS:
            for fold in range(cfg.folds):
                rows.append(
                    {
                        "run_id": run_id,
                        "stage": "gate_model",
                        "dataset": "VERITE",
                        "task": task,
                        "config": config,
                        "fold": fold,
                    }
                )
                run_id += 1
        for config in GATE_ABLATIONS:
            for fold in range(cfg.folds):
                rows.append(
                    {
                        "run_id": run_id,
                        "stage": "gate_ablation",
                        "dataset": "VERITE",
                        "task": task,
                        "config": config,
                        "fold": fold,
                    }
                )
                run_id += 1

    for config in AVERI_AUDIT_CONFIGS:
        for fold in range(cfg.folds):
            rows.append(
                {
                    "run_id": run_id,
                    "stage": "averimatec_audit",
                    "dataset": "AVerImaTeC",
                    "task": "averimatec_binary",
                    "config": config,
                    "fold": fold,
                }
            )
            run_id += 1

    plan = pd.DataFrame(rows)
    save_df(plan, cfg.run_plan)
    expected = 36 * cfg.folds
    if len(plan) != expected:
        raise RuntimeError(f"Run-plan mismatch: expected {expected}, got {len(plan)}")
    if cfg.folds == 5 and len(plan) != 180:
        raise RuntimeError(f"Default V2 plan must contain 180 runs, got {len(plan)}")
    return plan


def preflight(cfg: V2Config = CFG) -> bool:
    ensure_dirs(cfg)
    checks = [
        ("Project root", cfg.root.exists(), cfg.root),
        ("AVerImaTeC manifest", cfg.averi_manifest.exists(), cfg.averi_manifest),
        ("VERITE manifest", cfg.verite_manifest.exists(), cfg.verite_manifest),
        ("AVerImaTeC CLIP cache", cfg.averi_cache.exists(), cfg.averi_cache),
        (
            "VERITE image embeddings",
            (cfg.verite_dir / "VERITE_clip_image_embeddings_ViTL14.npy").exists(),
            cfg.verite_dir / "VERITE_clip_image_embeddings_ViTL14.npy",
        ),
        (
            "VERITE text embeddings",
            (cfg.verite_dir / "VERITE_clip_text_embeddings_ViTL14.npy").exists(),
            cfg.verite_dir / "VERITE_clip_text_embeddings_ViTL14.npy",
        ),
        (
            "Corrected dependency",
            Path(base.__file__).exists(),
            Path(base.__file__),
        ),
    ]
    print("=" * 78)
    print("TRUSTLIFT V2 PREFLIGHT")
    print("=" * 78)
    for name, ok, path in checks:
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {path}")
    print("\nProtocol:")
    print("  CLIP extraction: reused from existing cache")
    print("  Device: CPU only")
    print(f"  Threads: {cfg.cpu_threads}")
    print(f"  Outer folds: {cfg.folds}")
    print(f"  Inner folds: {cfg.inner_folds}")
    print("  Gate target: false reassurance only")
    print("  Selection thresholds: training OOF only")
    ok = all(item[1] for item in checks)
    print(f"\nFinal preflight status: {'OK' if ok else 'FAIL'}")
    return ok


# =============================================================================
# Augmented classifier artifacts
# =============================================================================


@dataclass
class AugmentedArtifact:
    model: Any
    calibrator: Any
    threshold: float | None
    p_oof: np.ndarray
    raw_oof: np.ndarray
    p_hard_oof: np.ndarray
    p_random_oof: np.ndarray
    raw_hard_oof: np.ndarray
    raw_random_oof: np.ndarray


def synthetic_target_class(task: base.TaskSpec) -> int:
    if task.name == "verite_binary":
        return 1
    if task.name == "verite_3way":
        return 2  # swapped image is treated as out-of-context
    raise ValueError(f"Counterfactual augmentation is not defined for {task.name}")


def augment_training_data(
    bundle: base.DatasetBundle,
    original_features: np.ndarray,
    global_train_idx: np.ndarray,
    y_global: np.ndarray,
    task: base.TaskSpec,
    config: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    x_parts = [original_features[global_train_idx]]
    y_parts = [y_global[global_train_idx]]
    if config == "none":
        return x_parts[0], y_parts[0]

    true_idx = global_train_idx[y_global[global_train_idx] == 0]
    if len(true_idx) == 0:
        return x_parts[0], y_parts[0]

    modes: list[str] = []
    if config in {"random", "random_hard"}:
        modes.append("random")
    if config in {"hard", "random_hard"}:
        modes.append("hard")
    if not modes:
        raise ValueError(config)

    synthetic_label = synthetic_target_class(task)
    for mode_offset, mode in enumerate(modes):
        donors = base.donor_indices_for_targets(
            bundle,
            true_idx,
            global_train_idx,
            mode=mode,
            seed=seed + 1009 * mode_offset,
        )
        x_cf = base.multi_features_for_targets(
            bundle,
            true_idx,
            donors,
            use_evidence=True,
        )
        y_cf = np.full(len(true_idx), synthetic_label, dtype=np.int64)
        x_parts.append(x_cf)
        y_parts.append(y_cf)

    return np.vstack(x_parts).astype(np.float32), np.concatenate(y_parts)


def train_augmented_artifact(
    bundle: base.DatasetBundle,
    original_multi: np.ndarray,
    y_global: np.ndarray,
    outer_train_idx: np.ndarray,
    task: base.TaskSpec,
    config: str,
    seed: int,
    cfg: V2Config,
) -> AugmentedArtifact:
    y_train = y_global[outer_train_idx]
    groups_train = bundle.groups[outer_train_idx]
    score_dim = 1 if task.n_classes == 2 else task.n_classes
    raw_oof = np.zeros((len(outer_train_idx), score_dim), dtype=np.float64)
    raw_hard_oof = np.zeros_like(raw_oof)
    raw_random_oof = np.zeros_like(raw_oof)

    inner_splits = base.make_inner_group_splits_v2(
        y_train,
        groups_train,
        seed=seed,
        requested=cfg.inner_folds,
    )
    for inner_fold, (inner_train_local, inner_val_local) in enumerate(inner_splits):
        inner_train_global = outer_train_idx[inner_train_local]
        inner_val_global = outer_train_idx[inner_val_local]
        x_fit, y_fit = augment_training_data(
            bundle,
            original_multi,
            inner_train_global,
            y_global,
            task,
            config,
            seed + inner_fold * 101,
        )
        model = base.make_base_model(seed + inner_fold)
        model.fit(x_fit, y_fit)
        raw_oof[inner_val_local] = base.decision_scores(
            model,
            original_multi[inner_val_global],
            task.n_classes,
        )

        hard_donors = base.donor_indices_for_targets(
            bundle,
            inner_val_global,
            inner_train_global,
            mode="hard",
            seed=seed + 2000 + inner_fold,
        )
        random_donors = base.donor_indices_for_targets(
            bundle,
            inner_val_global,
            inner_train_global,
            mode="random",
            seed=seed + 3000 + inner_fold,
        )
        x_hard = base.multi_features_for_targets(bundle, inner_val_global, hard_donors)
        x_random = base.multi_features_for_targets(bundle, inner_val_global, random_donors)
        raw_hard_oof[inner_val_local] = base.decision_scores(model, x_hard, task.n_classes)
        raw_random_oof[inner_val_local] = base.decision_scores(model, x_random, task.n_classes)

    calibrator = base.ScoreCalibrator(task.n_classes, seed + 500).fit(raw_oof, y_train)
    p_oof = calibrator.predict_proba(raw_oof)
    p_hard_oof = calibrator.predict_proba(raw_hard_oof)
    p_random_oof = calibrator.predict_proba(raw_random_oof)
    threshold = optimize_binary_threshold(y_train, p_oof) if task.n_classes == 2 else None

    x_full, y_full = augment_training_data(
        bundle,
        original_multi,
        outer_train_idx,
        y_global,
        task,
        config,
        seed + 9000,
    )
    model_full = base.make_base_model(seed + 9500)
    model_full.fit(x_full, y_full)
    return AugmentedArtifact(
        model=model_full,
        calibrator=calibrator,
        threshold=threshold,
        p_oof=p_oof,
        raw_oof=raw_oof,
        p_hard_oof=p_hard_oof,
        p_random_oof=p_random_oof,
        raw_hard_oof=raw_hard_oof,
        raw_random_oof=raw_random_oof,
    )


def predict_augmented(
    artifact: AugmentedArtifact,
    x: np.ndarray,
    task: base.TaskSpec,
) -> np.ndarray:
    raw = base.decision_scores(artifact.model, x, task.n_classes)
    return artifact.calibrator.predict_proba(raw)


def train_text_artifact(
    x_text: np.ndarray,
    y_global: np.ndarray,
    groups_global: np.ndarray,
    outer_train_idx: np.ndarray,
    task: base.TaskSpec,
    seed: int,
    cfg: V2Config,
) -> base.SimpleArtifactV2:
    return base.train_simple_artifact_v2(
        x_text[outer_train_idx],
        y_global[outer_train_idx],
        groups_global[outer_train_idx],
        task,
        seed,
    )


# =============================================================================
# Gate features and models
# =============================================================================


def geometry_features(
    bundle: base.DatasetBundle,
    indices: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    text = base.normalize_rows(bundle.text_emb[indices])
    image = base.normalize_rows(bundle.image_emb[indices])
    diff = text - image
    columns = [
        "sim_cosine",
        "sim_l1",
        "sim_l2",
        "sim_dot",
    ]
    parts = [
        base.cosine_rows(text, image),
        np.mean(np.abs(diff), axis=1, keepdims=True),
        np.linalg.norm(diff, axis=1, keepdims=True),
        np.sum(text * image, axis=1, keepdims=True),
    ]
    if bundle.evidence_emb is not None:
        evidence = base.normalize_rows(bundle.evidence_emb[indices])
        parts.extend(
            [
                base.cosine_rows(text, evidence),
                base.cosine_rows(image, evidence),
                bundle.evidence_present[indices].reshape(-1, 1).astype(np.float32),
            ]
        )
        columns.extend(
            [
                "sim_claim_evidence",
                "sim_image_evidence",
                "sim_evidence_present",
            ]
        )
    return np.hstack(parts).astype(np.float32), columns


def build_harm_gate_features(
    p_text: np.ndarray,
    p_multi: np.ndarray,
    p_hard: np.ndarray,
    p_random: np.ndarray,
    geometry: np.ndarray,
    geometry_names: list[str],
) -> tuple[np.ndarray, list[str]]:
    n_classes = p_multi.shape[1]
    parts: list[np.ndarray] = []
    names: list[str] = []

    parts.extend([p_multi, p_text])
    names.extend([f"p_multi_{i}" for i in range(n_classes)])
    names.extend([f"p_text_{i}" for i in range(n_classes)])

    basic = np.column_stack(
        [
            p_multi.max(axis=1),
            p_text.max(axis=1),
            probability_margin(p_multi),
            probability_margin(p_text),
            base.entropy(p_multi),
            base.entropy(p_text),
            (p_multi.argmax(axis=1) != p_text.argmax(axis=1)).astype(float),
        ]
    )
    parts.append(basic.astype(np.float32))
    names.extend(
        [
            "unc_max_multi",
            "unc_max_text",
            "unc_margin_multi",
            "unc_margin_text",
            "unc_entropy_multi",
            "unc_entropy_text",
            "unc_disagreement",
        ]
    )

    lift = p_multi - p_text
    lift_extra = np.column_stack(
        [
            np.mean(np.abs(lift), axis=1),
            np.max(np.abs(lift), axis=1),
            np.max(lift, axis=1),
            np.min(lift, axis=1),
        ]
    )
    parts.extend([lift.astype(np.float32), lift_extra.astype(np.float32)])
    names.extend([f"lift_class_{i}" for i in range(n_classes)])
    names.extend(["lift_l1_mean", "lift_abs_max", "lift_max", "lift_min"])

    hard_delta = np.abs(p_multi - p_hard)
    random_delta = np.abs(p_multi - p_random)
    cf_extra = np.column_stack(
        [
            np.mean(hard_delta, axis=1),
            np.max(hard_delta, axis=1),
            np.mean(random_delta, axis=1),
            np.max(random_delta, axis=1),
            (p_multi.argmax(axis=1) != p_hard.argmax(axis=1)).astype(float),
            (p_multi.argmax(axis=1) != p_random.argmax(axis=1)).astype(float),
        ]
    )
    parts.extend(
        [
            hard_delta.astype(np.float32),
            random_delta.astype(np.float32),
            cf_extra.astype(np.float32),
        ]
    )
    names.extend([f"cf_hard_class_{i}" for i in range(n_classes)])
    names.extend([f"cf_random_class_{i}" for i in range(n_classes)])
    names.extend(
        [
            "cf_hard_mean",
            "cf_hard_max",
            "cf_random_mean",
            "cf_random_max",
            "cf_hard_pred_change",
            "cf_random_pred_change",
        ]
    )

    parts.append(geometry.astype(np.float32))
    names.extend(geometry_names)
    return np.hstack(parts).astype(np.float32), names


def select_feature_variant(
    x: np.ndarray,
    names: list[str],
    variant: str,
) -> tuple[np.ndarray, list[str]]:
    if variant == "full":
        mask = np.ones(len(names), dtype=bool)
    elif variant == "no_lift":
        mask = np.array([not name.startswith("lift_") for name in names])
    elif variant == "no_counterfactual":
        mask = np.array([not name.startswith("cf_") for name in names])
    elif variant == "no_similarity":
        mask = np.array([not name.startswith("sim_") for name in names])
    elif variant == "probabilities_only":
        mask = np.array(
            [
                name.startswith("p_multi_")
                or name.startswith("p_text_")
                or name.startswith("unc_")
                for name in names
            ]
        )
    else:
        raise ValueError(variant)
    selected_names = [name for name, keep in zip(names, mask) if keep]
    return x[:, mask], selected_names


class HarmGate:
    def __init__(self, model_name: str, seed: int):
        self.model_name = model_name
        self.seed = seed
        self.model: Any | None = None
        self.constant: float | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "HarmGate":
        y = np.asarray(y, dtype=int)
        unique = np.unique(y)
        if len(unique) < 2:
            self.constant = float(unique[0])
            return self

        if self.model_name == "logistic":
            self.model = Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            C=1.0,
                            class_weight="balanced",
                            solver="lbfgs",
                            max_iter=1000,
                            random_state=self.seed,
                        ),
                    ),
                ]
            )
            self.model.fit(x, y)
        elif self.model_name == "hist_gradient_boosting":
            self.model = HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=120,
                max_depth=3,
                min_samples_leaf=10,
                l2_regularization=1.0,
                random_state=self.seed,
            )
            counts = np.bincount(y, minlength=2).astype(float)
            weights = len(y) / np.maximum(2.0 * counts[y], 1.0)
            self.model.fit(x, y, sample_weight=weights)
        elif self.model_name == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=3,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                n_jobs=1,
                random_state=self.seed,
            )
            self.model.fit(x, y)
        else:
            raise ValueError(self.model_name)
        return self

    def predict_risk(self, x: np.ndarray) -> np.ndarray:
        if self.constant is not None:
            return np.full(len(x), self.constant, dtype=float)
        if self.model is None:
            raise RuntimeError("Gate is not fitted")
        probs = self.model.predict_proba(x)
        classes = self.model.classes_
        if hasattr(self.model, "named_steps"):
            classes = self.model.named_steps["model"].classes_
        if 1 not in classes:
            return np.zeros(len(x), dtype=float)
        col = int(np.flatnonzero(classes == 1)[0])
        return np.asarray(probs[:, col], dtype=float)


def baseline_risk(
    name: str,
    p_multi: np.ndarray,
    p_hard: np.ndarray,
    p_random: np.ndarray,
    geometry: np.ndarray,
    geometry_names: list[str],
) -> np.ndarray:
    if name == "confidence":
        return 1.0 - p_multi.max(axis=1)
    if name == "entropy":
        return base.entropy(p_multi)
    if name == "margin":
        return 1.0 - probability_margin(p_multi)
    if name == "image_text_dissimilarity":
        cosine_col = geometry_names.index("sim_cosine")
        return 1.0 - geometry[:, cosine_col]
    if name == "swap_sensitivity":
        hard = np.mean(np.abs(p_multi - p_hard), axis=1)
        random_part = np.mean(np.abs(p_multi - p_random), axis=1)
        return np.maximum(hard, random_part)
    raise ValueError(name)


# =============================================================================
# Fold preparation
# =============================================================================


@dataclass
class PreparedFold:
    task: base.TaskSpec
    bundle: base.DatasetBundle
    y: np.ndarray
    train_idx: np.ndarray
    test_idx: np.ndarray
    text_artifact: base.SimpleArtifactV2
    multi_artifacts: dict[str, AugmentedArtifact]
    p_text_train: np.ndarray
    p_text_test: np.ndarray
    p_multi_train: np.ndarray
    p_multi_test: np.ndarray
    p_hard_train: np.ndarray
    p_hard_test: np.ndarray
    p_random_train: np.ndarray
    p_random_test: np.ndarray
    selected_cf_config: str
    pred_train: np.ndarray
    pred_test: np.ndarray
    geometry_train: np.ndarray
    geometry_test: np.ndarray
    geometry_names: list[str]
    gate_features_train: np.ndarray
    gate_features_test: np.ndarray
    gate_feature_names: list[str]
    hard_test_probs_by_config: dict[str, np.ndarray]
    random_test_probs_by_config: dict[str, np.ndarray]


def prepare_verite_fold(
    bundle: base.DatasetBundle,
    task: base.TaskSpec,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fold: int,
    cfg: V2Config,
) -> PreparedFold:
    features = base.build_original_feature_sets(bundle, use_evidence=True)
    x_text = features["text"]
    x_multi = features["multi"]
    text_artifact = train_text_artifact(
        x_text,
        y,
        bundle.groups,
        train_idx,
        task,
        seed=cfg.seed + fold * 10000 + 7,
        cfg=cfg,
    )
    p_text_train = text_artifact.p_oof
    p_text_test = base.predict_simple_artifact_v2(
        text_artifact,
        x_text[test_idx],
        task,
    )

    multi_artifacts: dict[str, AugmentedArtifact] = {}
    hard_test_probs_by_config: dict[str, np.ndarray] = {}
    random_test_probs_by_config: dict[str, np.ndarray] = {}
    for offset, config in enumerate(CF_CONFIGS):
        artifact = train_augmented_artifact(
            bundle,
            x_multi,
            y,
            train_idx,
            task,
            config,
            seed=cfg.seed + fold * 10000 + 1000 * (offset + 1),
            cfg=cfg,
        )
        multi_artifacts[config] = artifact
        hard_donors = base.donor_indices_for_targets(
            bundle,
            test_idx,
            train_idx,
            mode="hard",
            seed=cfg.seed + fold * 10000 + 6000 + offset,
        )
        random_donors = base.donor_indices_for_targets(
            bundle,
            test_idx,
            train_idx,
            mode="random",
            seed=cfg.seed + fold * 10000 + 7000 + offset,
        )
        x_hard_test = base.multi_features_for_targets(bundle, test_idx, hard_donors)
        x_random_test = base.multi_features_for_targets(bundle, test_idx, random_donors)
        hard_test_probs_by_config[config] = predict_augmented(artifact, x_hard_test, task)
        random_test_probs_by_config[config] = predict_augmented(artifact, x_random_test, task)

    configured_base = os.environ.get("TRUSTLIFT_V2_BASE_CONFIG", "auto").strip().lower()
    if configured_base == "auto":
        oof_scores: dict[str, float] = {}
        for name, candidate in multi_artifacts.items():
            candidate_pred = labels_from_probs(candidate.p_oof, task, candidate.threshold)
            oof_scores[name] = float(
                f1_score(y[train_idx], candidate_pred, average="macro", zero_division=0)
            )
        selected_cf_config = max(
            CF_CONFIGS,
            key=lambda name: (oof_scores[name], -CF_CONFIGS.index(name)),
        )
    elif configured_base in CF_CONFIGS:
        selected_cf_config = configured_base
    else:
        raise ValueError(
            "TRUSTLIFT_V2_BASE_CONFIG must be auto, none, random, hard, or random_hard"
        )
    proposed = multi_artifacts[selected_cf_config]
    p_multi_train = proposed.p_oof
    p_multi_test = predict_augmented(proposed, x_multi[test_idx], task)
    p_hard_train = proposed.p_hard_oof
    p_random_train = proposed.p_random_oof
    p_hard_test = hard_test_probs_by_config[selected_cf_config]
    p_random_test = random_test_probs_by_config[selected_cf_config]
    pred_train = labels_from_probs(p_multi_train, task, proposed.threshold)
    pred_test = labels_from_probs(p_multi_test, task, proposed.threshold)

    geometry_train, geometry_names = geometry_features(bundle, train_idx)
    geometry_test, geometry_names_test = geometry_features(bundle, test_idx)
    if geometry_names != geometry_names_test:
        raise RuntimeError("Geometry columns differ between train and test")
    gate_features_train, gate_feature_names = build_harm_gate_features(
        p_text_train,
        p_multi_train,
        p_hard_train,
        p_random_train,
        geometry_train,
        geometry_names,
    )
    gate_features_test, gate_feature_names_test = build_harm_gate_features(
        p_text_test,
        p_multi_test,
        p_hard_test,
        p_random_test,
        geometry_test,
        geometry_names,
    )
    if gate_feature_names != gate_feature_names_test:
        raise RuntimeError("Gate feature columns differ between train and test")

    return PreparedFold(
        task=task,
        bundle=bundle,
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
        text_artifact=text_artifact,
        multi_artifacts=multi_artifacts,
        p_text_train=p_text_train,
        p_text_test=p_text_test,
        p_multi_train=p_multi_train,
        p_multi_test=p_multi_test,
        p_hard_train=p_hard_train,
        p_hard_test=p_hard_test,
        p_random_train=p_random_train,
        p_random_test=p_random_test,
        selected_cf_config=selected_cf_config,
        pred_train=pred_train,
        pred_test=pred_test,
        geometry_train=geometry_train,
        geometry_test=geometry_test,
        geometry_names=geometry_names,
        gate_features_train=gate_features_train,
        gate_features_test=gate_features_test,
        gate_feature_names=gate_feature_names,
        hard_test_probs_by_config=hard_test_probs_by_config,
        random_test_probs_by_config=random_test_probs_by_config,
    )


def prepare_averi_fold(
    bundle: base.DatasetBundle,
    task: base.TaskSpec,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fold: int,
    cfg: V2Config,
) -> PreparedFold:
    features = base.build_original_feature_sets(bundle, use_evidence=True)
    x_text = features["text"]
    x_multi = features["multi"]
    text_artifact = train_text_artifact(
        x_text,
        y,
        bundle.groups,
        train_idx,
        task,
        seed=cfg.seed + fold * 10000 + 17,
        cfg=cfg,
    )
    p_text_train = text_artifact.p_oof
    p_text_test = base.predict_simple_artifact_v2(text_artifact, x_text[test_idx], task)

    # No synthetic-label augmentation on AVerImaTeC; the benchmark is used as audit only.
    artifact = train_augmented_artifact_no_cf(
        bundle,
        x_multi,
        y,
        train_idx,
        task,
        seed=cfg.seed + fold * 10000 + 1017,
        cfg=cfg,
    )
    p_multi_train = artifact.p_oof
    p_multi_test = predict_augmented(artifact, x_multi[test_idx], task)

    hard_donors = base.donor_indices_for_targets(
        bundle,
        test_idx,
        train_idx,
        mode="hard",
        seed=cfg.seed + fold * 10000 + 2017,
    )
    random_donors = base.donor_indices_for_targets(
        bundle,
        test_idx,
        train_idx,
        mode="random",
        seed=cfg.seed + fold * 10000 + 3017,
    )
    x_hard_test = base.multi_features_for_targets(bundle, test_idx, hard_donors)
    x_random_test = base.multi_features_for_targets(bundle, test_idx, random_donors)
    p_hard_test = predict_augmented(artifact, x_hard_test, task)
    p_random_test = predict_augmented(artifact, x_random_test, task)
    p_hard_train = artifact.p_hard_oof
    p_random_train = artifact.p_random_oof
    pred_train = labels_from_probs(p_multi_train, task, artifact.threshold)
    pred_test = labels_from_probs(p_multi_test, task, artifact.threshold)

    geometry_train, geometry_names = geometry_features(bundle, train_idx)
    geometry_test, geometry_names_test = geometry_features(bundle, test_idx)
    if geometry_names != geometry_names_test:
        raise RuntimeError("Geometry columns differ")
    gate_features_train, gate_feature_names = build_harm_gate_features(
        p_text_train,
        p_multi_train,
        p_hard_train,
        p_random_train,
        geometry_train,
        geometry_names,
    )
    gate_features_test, gate_feature_names_test = build_harm_gate_features(
        p_text_test,
        p_multi_test,
        p_hard_test,
        p_random_test,
        geometry_test,
        geometry_names,
    )
    if gate_feature_names != gate_feature_names_test:
        raise RuntimeError("Gate feature columns differ")

    return PreparedFold(
        task=task,
        bundle=bundle,
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
        text_artifact=text_artifact,
        multi_artifacts={"none": artifact},
        p_text_train=p_text_train,
        p_text_test=p_text_test,
        p_multi_train=p_multi_train,
        p_multi_test=p_multi_test,
        p_hard_train=p_hard_train,
        p_hard_test=p_hard_test,
        p_random_train=p_random_train,
        p_random_test=p_random_test,
        selected_cf_config="none",
        pred_train=pred_train,
        pred_test=pred_test,
        geometry_train=geometry_train,
        geometry_test=geometry_test,
        geometry_names=geometry_names,
        gate_features_train=gate_features_train,
        gate_features_test=gate_features_test,
        gate_feature_names=gate_feature_names,
        hard_test_probs_by_config={"none": p_hard_test},
        random_test_probs_by_config={"none": p_random_test},
    )


def train_augmented_artifact_no_cf(
    bundle: base.DatasetBundle,
    original_multi: np.ndarray,
    y_global: np.ndarray,
    outer_train_idx: np.ndarray,
    task: base.TaskSpec,
    seed: int,
    cfg: V2Config,
) -> AugmentedArtifact:
    """Same nested artifact as above, without synthetic label assumptions."""
    y_train = y_global[outer_train_idx]
    groups_train = bundle.groups[outer_train_idx]
    score_dim = 1 if task.n_classes == 2 else task.n_classes
    raw_oof = np.zeros((len(outer_train_idx), score_dim), dtype=np.float64)
    raw_hard_oof = np.zeros_like(raw_oof)
    raw_random_oof = np.zeros_like(raw_oof)
    inner_splits = base.make_inner_group_splits_v2(
        y_train, groups_train, seed, cfg.inner_folds
    )
    for inner_fold, (inner_train_local, inner_val_local) in enumerate(inner_splits):
        inner_train_global = outer_train_idx[inner_train_local]
        inner_val_global = outer_train_idx[inner_val_local]
        model = base.make_base_model(seed + inner_fold)
        model.fit(original_multi[inner_train_global], y_global[inner_train_global])
        raw_oof[inner_val_local] = base.decision_scores(
            model, original_multi[inner_val_global], task.n_classes
        )
        hard_donors = base.donor_indices_for_targets(
            bundle,
            inner_val_global,
            inner_train_global,
            "hard",
            seed + 2000 + inner_fold,
        )
        random_donors = base.donor_indices_for_targets(
            bundle,
            inner_val_global,
            inner_train_global,
            "random",
            seed + 3000 + inner_fold,
        )
        raw_hard_oof[inner_val_local] = base.decision_scores(
            model,
            base.multi_features_for_targets(bundle, inner_val_global, hard_donors),
            task.n_classes,
        )
        raw_random_oof[inner_val_local] = base.decision_scores(
            model,
            base.multi_features_for_targets(bundle, inner_val_global, random_donors),
            task.n_classes,
        )
    calibrator = base.ScoreCalibrator(task.n_classes, seed + 500).fit(raw_oof, y_train)
    p_oof = calibrator.predict_proba(raw_oof)
    p_hard_oof = calibrator.predict_proba(raw_hard_oof)
    p_random_oof = calibrator.predict_proba(raw_random_oof)
    threshold = optimize_binary_threshold(y_train, p_oof) if task.n_classes == 2 else None
    model_full = base.make_base_model(seed + 9000)
    model_full.fit(original_multi[outer_train_idx], y_train)
    return AugmentedArtifact(
        model_full,
        calibrator,
        threshold,
        p_oof,
        raw_oof,
        p_hard_oof,
        p_random_oof,
        raw_hard_oof,
        raw_random_oof,
    )


# =============================================================================
# Evaluations
# =============================================================================


def cf_augmentation_rows(prepared: PreparedFold, fold: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    y_test = prepared.y[prepared.test_idx]
    for config in CF_CONFIGS:
        artifact = prepared.multi_artifacts[config]
        x_multi = base.build_original_feature_sets(prepared.bundle)["multi"]
        p_test = predict_augmented(artifact, x_multi[prepared.test_idx], prepared.task)
        metrics = classification_metrics(y_test, p_test, prepared.task, artifact.threshold)
        p_hard = prepared.hard_test_probs_by_config[config]
        p_random = prepared.random_test_probs_by_config[config]
        synthetic_class = synthetic_target_class(prepared.task)
        hard_pred = labels_from_probs(p_hard, prepared.task, artifact.threshold)
        random_pred = labels_from_probs(p_random, prepared.task, artifact.threshold)
        row = {
            "dataset": "VERITE",
            "task": prepared.task.name,
            "config": config,
            "fold": fold,
            **metrics,
            "hard_swap_detection_rate": float(np.mean(hard_pred == synthetic_class)),
            "random_swap_detection_rate": float(np.mean(random_pred == synthetic_class)),
            "hard_swap_target_probability": float(np.mean(p_hard[:, synthetic_class])),
            "random_swap_target_probability": float(np.mean(p_random[:, synthetic_class])),
            "train_rows_original": int(len(prepared.train_idx)),
        }
        true_train = int(np.sum(prepared.y[prepared.train_idx] == 0))
        multiplier = {"none": 0, "random": 1, "hard": 1, "random_hard": 2}[config]
        row["train_rows_synthetic"] = int(true_train * multiplier)
        rows.append(row)
    return rows


def risk_baseline_rows(prepared: PreparedFold, fold: int) -> list[dict[str, Any]]:
    y_train = prepared.y[prepared.train_idx]
    y_test = prepared.y[prepared.test_idx]
    rows: list[dict[str, Any]] = []
    class_metrics = classification_metrics(
        y_test,
        prepared.p_multi_test,
        prepared.task,
        prepared.multi_artifacts[prepared.selected_cf_config].threshold,
    )
    for name in RISK_BASELINES:
        risk_train = baseline_risk(
            name,
            prepared.p_multi_train,
            prepared.p_hard_train,
            prepared.p_random_train,
            prepared.geometry_train,
            prepared.geometry_names,
        )
        risk_test = baseline_risk(
            name,
            prepared.p_multi_test,
            prepared.p_hard_test,
            prepared.p_random_test,
            prepared.geometry_test,
            prepared.geometry_names,
        )
        metrics = selective_metrics(
            y_train,
            prepared.pred_train,
            risk_train,
            y_test,
            prepared.pred_test,
            risk_test,
            prepared.task,
        )
        rows.append(
            {
                "dataset": "VERITE",
                "task": prepared.task.name,
                "config": name,
                "fold": fold,
                "selected_cf_config": prepared.selected_cf_config,
                **class_metrics,
                **metrics,
            }
        )
    return rows


def gate_model_rows(prepared: PreparedFold, fold: int) -> list[dict[str, Any]]:
    y_train = prepared.y[prepared.train_idx]
    y_test = prepared.y[prepared.test_idx]
    target_train = harmful_error_target(y_train, prepared.pred_train, prepared.task)
    rows: list[dict[str, Any]] = []
    class_metrics = classification_metrics(
        y_test,
        prepared.p_multi_test,
        prepared.task,
        prepared.multi_artifacts[prepared.selected_cf_config].threshold,
    )
    for model_name in GATE_MODELS:
        x_train, selected_names = select_feature_variant(
            prepared.gate_features_train,
            prepared.gate_feature_names,
            "full",
        )
        x_test, _ = select_feature_variant(
            prepared.gate_features_test,
            prepared.gate_feature_names,
            "full",
        )
        gate = HarmGate(model_name, CFG.seed + fold * 100 + len(rows)).fit(x_train, target_train)
        risk_train = gate.predict_risk(x_train)
        risk_test = gate.predict_risk(x_test)
        metrics = selective_metrics(
            y_train,
            prepared.pred_train,
            risk_train,
            y_test,
            prepared.pred_test,
            risk_test,
            prepared.task,
        )
        rows.append(
            {
                "dataset": "VERITE",
                "task": prepared.task.name,
                "config": model_name,
                "fold": fold,
                "selected_cf_config": prepared.selected_cf_config,
                "feature_count": len(selected_names),
                **class_metrics,
                **metrics,
            }
        )
    return rows


def gate_ablation_rows(prepared: PreparedFold, fold: int) -> list[dict[str, Any]]:
    y_train = prepared.y[prepared.train_idx]
    y_test = prepared.y[prepared.test_idx]
    target_train = harmful_error_target(y_train, prepared.pred_train, prepared.task)
    rows: list[dict[str, Any]] = []
    class_metrics = classification_metrics(
        y_test,
        prepared.p_multi_test,
        prepared.task,
        prepared.multi_artifacts[prepared.selected_cf_config].threshold,
    )
    for variant in GATE_ABLATIONS:
        x_train, selected_names = select_feature_variant(
            prepared.gate_features_train,
            prepared.gate_feature_names,
            variant,
        )
        x_test, _ = select_feature_variant(
            prepared.gate_features_test,
            prepared.gate_feature_names,
            variant,
        )
        gate = HarmGate(
            "hist_gradient_boosting",
            CFG.seed + fold * 1000 + len(rows),
        ).fit(x_train, target_train)
        risk_train = gate.predict_risk(x_train)
        risk_test = gate.predict_risk(x_test)
        metrics = selective_metrics(
            y_train,
            prepared.pred_train,
            risk_train,
            y_test,
            prepared.pred_test,
            risk_test,
            prepared.task,
        )
        rows.append(
            {
                "dataset": "VERITE",
                "task": prepared.task.name,
                "config": variant,
                "fold": fold,
                "selected_cf_config": prepared.selected_cf_config,
                "feature_count": len(selected_names),
                **class_metrics,
                **metrics,
            }
        )
    return rows


def averimatec_audit_rows(prepared: PreparedFold, fold: int) -> list[dict[str, Any]]:
    y_train = prepared.y[prepared.train_idx]
    y_test = prepared.y[prepared.test_idx]
    target_train = harmful_error_target(y_train, prepared.pred_train, prepared.task)
    rows: list[dict[str, Any]] = []
    class_metrics = classification_metrics(
        y_test,
        prepared.p_multi_test,
        prepared.task,
        prepared.multi_artifacts["none"].threshold,
    )
    for name in AVERI_AUDIT_CONFIGS:
        if name == "hist_gradient_boosting":
            x_train, selected_names = select_feature_variant(
                prepared.gate_features_train,
                prepared.gate_feature_names,
                "full",
            )
            x_test, _ = select_feature_variant(
                prepared.gate_features_test,
                prepared.gate_feature_names,
                "full",
            )
            gate = HarmGate(
                "hist_gradient_boosting",
                CFG.seed + fold * 1000 + 77,
            ).fit(x_train, target_train)
            risk_train = gate.predict_risk(x_train)
            risk_test = gate.predict_risk(x_test)
            feature_count = len(selected_names)
        else:
            risk_train = baseline_risk(
                name,
                prepared.p_multi_train,
                prepared.p_hard_train,
                prepared.p_random_train,
                prepared.geometry_train,
                prepared.geometry_names,
            )
            risk_test = baseline_risk(
                name,
                prepared.p_multi_test,
                prepared.p_hard_test,
                prepared.p_random_test,
                prepared.geometry_test,
                prepared.geometry_names,
            )
            feature_count = 1
        metrics = selective_metrics(
            y_train,
            prepared.pred_train,
            risk_train,
            y_test,
            prepared.pred_test,
            risk_test,
            prepared.task,
        )
        rows.append(
            {
                "dataset": "AVerImaTeC",
                "task": prepared.task.name,
                "config": name,
                "fold": fold,
                "feature_count": feature_count,
                "refuted_test_count": int(np.sum(y_test == 0)),
                **class_metrics,
                **metrics,
            }
        )
    return rows


# =============================================================================
# Main experiment runner
# =============================================================================


def run_experiments(cfg: V2Config = CFG) -> None:
    ensure_dirs(cfg)
    set_seed(cfg.seed)
    plan = build_run_plan(cfg)

    verite = base.load_verite_bundle(cfg)
    averi = base.load_averimatec_bundle(cfg, image_aggregation="first")
    y_v3 = base.encode_task_labels(verite, base.TASKS["verite_3way"])
    y_vb = base.encode_task_labels(verite, base.TASKS["verite_binary"])
    y_av = base.encode_task_labels(averi, base.TASKS["averimatec_binary"])

    verite_splits, verite_strategy = base.make_outer_splits(
        y_v3,
        verite.groups,
        "verite_shared_v2",
        cfg,
    )
    averi_splits, averi_strategy = base.make_outer_splits(
        y_av,
        averi.groups,
        "averimatec_audit_v2",
        cfg,
    )
    verite_audit = base.save_split_audit(
        verite,
        verite_splits,
        "verite_shared_v2",
        cfg,
    )
    averi_audit = base.save_split_audit(
        averi,
        averi_splits,
        "averimatec_audit_v2",
        cfg,
    )

    cf_rows: list[dict[str, Any]] = []
    risk_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    averi_rows: list[dict[str, Any]] = []

    for task_name, y in (("verite_3way", y_v3), ("verite_binary", y_vb)):
        task = base.TASKS[task_name]
        log(f"Preparing {task_name}")
        for fold, (train_idx, test_idx) in enumerate(verite_splits):
            log(
                f"Task={task_name} fold={fold + 1}/{cfg.folds} "
                f"train={len(train_idx)} test={len(test_idx)}"
            )
            prepared = prepare_verite_fold(
                verite,
                task,
                y,
                train_idx,
                test_idx,
                fold,
                cfg,
            )
            cf_rows.extend(cf_augmentation_rows(prepared, fold))
            risk_rows.extend(risk_baseline_rows(prepared, fold))
            model_rows.extend(gate_model_rows(prepared, fold))
            ablation_rows.extend(gate_ablation_rows(prepared, fold))

    task_av = base.TASKS["averimatec_binary"]
    log("Preparing AVerImaTeC audit")
    for fold, (train_idx, test_idx) in enumerate(averi_splits):
        log(
            f"Task=averimatec_binary fold={fold + 1}/{cfg.folds} "
            f"train={len(train_idx)} test={len(test_idx)}"
        )
        prepared = prepare_averi_fold(
            averi,
            task_av,
            y_av,
            train_idx,
            test_idx,
            fold,
            cfg,
        )
        averi_rows.extend(averimatec_audit_rows(prepared, fold))

    outputs = {
        "cf_augmentation": pd.DataFrame(cf_rows),
        "risk_baseline": pd.DataFrame(risk_rows),
        "gate_model": pd.DataFrame(model_rows),
        "gate_ablation": pd.DataFrame(ablation_rows),
        "averimatec_audit": pd.DataFrame(averi_rows),
    }
    expected_counts = {
        "cf_augmentation": 8 * cfg.folds,
        "risk_baseline": 10 * cfg.folds,
        "gate_model": 6 * cfg.folds,
        "gate_ablation": 8 * cfg.folds,
        "averimatec_audit": 4 * cfg.folds,
    }
    for stage, df in outputs.items():
        if len(df) != expected_counts[stage]:
            raise RuntimeError(
                f"{stage} count mismatch: expected {expected_counts[stage]}, got {len(df)}"
            )
        save_df(df, cfg.outputs_dir / f"{stage}_fold_metrics.csv")

    logical_counts = {stage: int(len(df)) for stage, df in outputs.items()}
    logical_counts["total"] = int(sum(logical_counts.values()))
    if cfg.folds == 5 and logical_counts["total"] != 180:
        raise RuntimeError(f"Expected 180 logical runs, got {logical_counts}")
    save_json(logical_counts, cfg.outputs_dir / "logical_run_counts.json")

    sanity = {
        "created_at": now(),
        "protocol": "TrustLift-CF-Select-v2",
        "device": "cpu",
        "threads": cfg.cpu_threads,
        "clip_recomputed": False,
        "run_plan_rows": int(len(plan)),
        "logical_counts": logical_counts,
        "verite_split_strategy": verite_strategy,
        "averimatec_split_strategy": averi_strategy,
        "verite_leakage_audit": verite_audit,
        "averimatec_leakage_audit": averi_audit,
        "all_split_overlaps_zero": bool(
            max(verite_audit.values()) == 0 and max(averi_audit.values()) == 0
        ),
        "gate_target": "false reassurance",
        "gate_training": "outer-train OOF predictions only",
        "selection_thresholds": "outer-train OOF risk quantiles only",
        "counterfactual_donors": "outer-training fold only",
    }
    save_json(sanity, cfg.outputs_dir / "sanity_report.json")
    summarize_results(cfg)
    log(f"V2 logical run counts: {logical_counts}")
    log(f"V2 outputs: {cfg.outputs_dir}")


def summarize_results(cfg: V2Config = CFG) -> None:
    ensure_dirs(cfg)
    specs = {
        "cf_augmentation": ["dataset", "task", "config"],
        "risk_baseline": ["dataset", "task", "config"],
        "gate_model": ["dataset", "task", "config"],
        "gate_ablation": ["dataset", "task", "config"],
        "averimatec_audit": ["dataset", "task", "config"],
    }
    summaries: dict[str, pd.DataFrame] = {}
    for stage, group_cols in specs.items():
        path = cfg.outputs_dir / f"{stage}_fold_metrics.csv"
        if not path.exists():
            continue
        summary = summarize_fold_file(path, group_cols)
        summaries[stage] = summary
        save_df(summary, cfg.outputs_dir / f"{stage}_summary.csv")

    key_rows: list[dict[str, Any]] = []
    if "cf_augmentation" in summaries:
        df = summaries["cf_augmentation"]
        for _, row in df.iterrows():
            key_rows.append(
                {
                    "section": "classification",
                    "dataset": row["dataset"],
                    "task": row["task"],
                    "method": row["config"],
                    "macro_f1": row.get("macro_f1_mean", np.nan),
                    "harmful_auroc": np.nan,
                    "aurc": np.nan,
                    "frr_90": np.nan,
                    "hard_swap_detection": row.get("hard_swap_detection_rate_mean", np.nan),
                    "random_swap_detection": row.get("random_swap_detection_rate_mean", np.nan),
                }
            )
    for stage in ("risk_baseline", "gate_model", "gate_ablation", "averimatec_audit"):
        if stage not in summaries:
            continue
        df = summaries[stage]
        for _, row in df.iterrows():
            key_rows.append(
                {
                    "section": stage,
                    "dataset": row["dataset"],
                    "task": row["task"],
                    "method": row["config"],
                    "macro_f1": row.get("macro_f1_mean", np.nan),
                    "harmful_auroc": row.get("harmful_auroc_mean", np.nan),
                    "aurc": row.get("aurc_mean", np.nan),
                    "frr_90": row.get("false_reassurance_rate_90_mean", np.nan),
                    "hard_swap_detection": np.nan,
                    "random_swap_detection": np.nan,
                }
            )
    if key_rows:
        save_df(pd.DataFrame(key_rows), cfg.outputs_dir / "v2_key_results.csv")

    # Compact paper-oriented comparisons.
    if "cf_augmentation" in summaries:
        cf = summaries["cf_augmentation"]
        preferred = [
            "dataset",
            "task",
            "config",
            "macro_f1_mean",
            "macro_f1_std",
            "balanced_accuracy_mean",
            "ece_mean",
            "false_reassurance_rate_mean",
            "hard_swap_detection_rate_mean",
            "random_swap_detection_rate_mean",
        ]
        save_df(cf[[c for c in preferred if c in cf.columns]], cfg.outputs_dir / "table_cf_compact.csv")
    if "gate_model" in summaries:
        gm = summaries["gate_model"]
        preferred = [
            "dataset",
            "task",
            "config",
            "harmful_auroc_mean",
            "harmful_auprc_mean",
            "error_detection_auroc_mean",
            "aurc_mean",
            "coverage_90_mean",
            "selective_error_90_mean",
            "false_reassurance_rate_90_mean",
            "harmful_capture_90_mean",
        ]
        save_df(gm[[c for c in preferred if c in gm.columns]], cfg.outputs_dir / "table_gate_models_compact.csv")
    if "risk_baseline" in summaries:
        rb = summaries["risk_baseline"]
        preferred = [
            "dataset",
            "task",
            "config",
            "harmful_auroc_mean",
            "harmful_auprc_mean",
            "aurc_mean",
            "false_reassurance_rate_90_mean",
            "harmful_capture_90_mean",
        ]
        save_df(rb[[c for c in preferred if c in rb.columns]], cfg.outputs_dir / "table_risk_baselines_compact.csv")
    if "gate_ablation" in summaries:
        ga = summaries["gate_ablation"]
        preferred = [
            "dataset",
            "task",
            "config",
            "feature_count_mean",
            "harmful_auroc_mean",
            "harmful_auprc_mean",
            "aurc_mean",
            "false_reassurance_rate_90_mean",
            "harmful_capture_90_mean",
        ]
        save_df(ga[[c for c in preferred if c in ga.columns]], cfg.outputs_dir / "table_gate_ablation_compact.csv")
    if "averimatec_audit" in summaries:
        av = summaries["averimatec_audit"]
        preferred = [
            "dataset",
            "task",
            "config",
            "macro_f1_mean",
            "harmful_auroc_mean",
            "aurc_mean",
            "false_reassurance_rate_mean",
            "false_reassurance_rate_90_mean",
            "harmful_capture_90_mean",
        ]
        save_df(av[[c for c in preferred if c in av.columns]], cfg.outputs_dir / "table_averimatec_audit_compact.csv")


# =============================================================================
# CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TrustLift-CF-Select V2 CPU-only rescue pipeline"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    sub.add_parser("plan")
    sub.add_parser("run")
    sub.add_parser("summarize")
    sub.add_parser("all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs(CFG)
    log(
        f"Command={args.command} root={CFG.root} device=CPU "
        f"threads={CFG.cpu_threads} protocol=TrustLift-CF-Select-v2"
    )
    if args.command == "preflight":
        if not preflight(CFG):
            raise SystemExit(1)
    elif args.command == "plan":
        plan = build_run_plan(CFG)
        print(plan.groupby("stage").size().to_string())
        print(f"\nTotal: {len(plan)}")
    elif args.command == "run":
        run_experiments(CFG)
    elif args.command == "summarize":
        summarize_results(CFG)
    elif args.command == "all":
        if preflight(CFG):
            plan = build_run_plan(CFG)
            print("\nRun plan:")
            print(plan.groupby("stage").size().to_string())
            print(f"Total: {len(plan)}")
            run_experiments(CFG)
        else:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
