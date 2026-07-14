from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

# CPU limits must be set before importing NumPy / sklearn / torch.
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

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler

try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:  # older sklearn
    StratifiedGroupKFold = None

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    root: Path = Path(os.environ.get("TRUSTLIFT_ROOT", "/home/tahiti/TrustLift"))
    python_env: Path = Path(
        os.environ.get(
            "TRUSTLIFT_PYTHON",
            "/home/tahiti/Malashin_Projects/.venv_a100/bin/python",
        )
    )
    clip_model: Path = Path(
        os.environ.get(
            "TRUSTLIFT_CLIP",
            "/home/tahiti/Forensics/models/clip_vit_base_patch32",
        )
    )
    seed: int = int(os.environ.get("TRUSTLIFT_SEED", "42"))
    folds: int = int(os.environ.get("TRUSTLIFT_FOLDS", "5"))
    inner_folds: int = int(os.environ.get("TRUSTLIFT_INNER_FOLDS", "3"))
    cpu_threads: int = int(os.environ.get("TRUSTLIFT_CPU_THREADS", "4"))
    batch_size: int = int(os.environ.get("TRUSTLIFT_BATCH_SIZE", "8"))

    @property
    def manifests_dir(self) -> Path:
        return self.root / "manifests"

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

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
    def averi_manifest(self) -> Path:
        return self.manifests_dir / "averimatec_manifest.csv"

    @property
    def verite_manifest(self) -> Path:
        return self.manifests_dir / "verite_manifest.csv"

    @property
    def verite_dir(self) -> Path:
        return self.root / "external" / "image-text-verification" / "VERITE"

    @property
    def averi_cache(self) -> Path:
        return self.cache_dir / "averimatec_clip_vitb32_cpu.npz"

    @property
    def run_plan(self) -> Path:
        return self.outputs_dir / "run_plan_181.csv"


CFG = Config()


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def ensure_dirs(cfg: Config = CFG) -> None:
    for path in (
        cfg.cache_dir,
        cfg.outputs_dir,
        cfg.predictions_dir,
        cfg.splits_dir,
        cfg.logs_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def stable_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8", errors="ignore")).hexdigest()[:16]


def normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(normalize_rows(a) * normalize_rows(b), axis=1, keepdims=True)


def entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(probs, eps, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def raw_scores_to_probs(scores: np.ndarray, n_classes: int) -> np.ndarray:
    scores = np.asarray(scores)
    if n_classes == 2:
        p1 = sigmoid(scores.reshape(-1))
        return np.column_stack([1.0 - p1, p1])
    return softmax(scores)


def parse_pipe_paths(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [item for item in text.split("|") if item]


def text_or_empty(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def safe_json_dump(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def class_distribution(y: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(y, return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(values, counts)}


# -----------------------------------------------------------------------------
# Preflight and run plan
# -----------------------------------------------------------------------------


def preflight(cfg: Config = CFG) -> bool:
    ensure_dirs(cfg)
    checks: list[tuple[str, bool, str]] = []

    checks.append(("Project root", cfg.root.exists(), str(cfg.root)))
    checks.append(("AVerImaTeC manifest", cfg.averi_manifest.exists(), str(cfg.averi_manifest)))
    checks.append(("VERITE manifest", cfg.verite_manifest.exists(), str(cfg.verite_manifest)))
    checks.append(("CLIP model", cfg.clip_model.exists(), str(cfg.clip_model)))
    checks.append(("Configured Python", cfg.python_env.exists(), str(cfg.python_env)))

    verite_files = [
        cfg.verite_dir / "VERITE_clip_image_embeddings_ViTL14.npy",
        cfg.verite_dir / "VERITE_clip_text_embeddings_ViTL14.npy",
        cfg.verite_dir / "VERITE.csv",
    ]
    for path in verite_files:
        checks.append((f"VERITE {path.name}", path.exists(), str(path)))

    print("=" * 78)
    print("TRUSTLIFT PREFLIGHT")
    print("=" * 78)
    for name, ok, detail in checks:
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")

    package_status: dict[str, str] = {}
    for package in ("numpy", "pandas", "sklearn", "torch", "transformers", "PIL"):
        try:
            module = __import__(package)
            package_status[package] = getattr(module, "__version__", "available")
        except Exception as exc:
            package_status[package] = f"MISSING/ERROR: {type(exc).__name__}: {exc}"

    print("\nPackages in active Python:")
    for package, status in package_status.items():
        print(f"  {package}: {status}")

    print("\nCPU controls:")
    for key in (
        "CUDA_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        print(f"  {key}={os.environ.get(key, '')}")

    all_files_ok = all(ok for _, ok, _ in checks)
    imports_ok = not any(value.startswith("MISSING/ERROR") for value in package_status.values())
    final_ok = all_files_ok and imports_ok
    print(f"\nFinal preflight status: {'OK' if final_ok else 'CHECK REQUIRED'}")
    return final_ok


def build_run_plan(cfg: Config = CFG) -> pd.DataFrame:
    ensure_dirs(cfg)
    rows: list[dict[str, Any]] = []
    run_id = 1

    rows.append(
        {
            "run_id": run_id,
            "stage": "feature_extraction",
            "dataset": "AVerImaTeC",
            "task": "clip_cache",
            "fold": "all",
            "method": "CLIP-ViT-B-32",
            "condition": "first_and_mean_claim_images",
        }
    )
    run_id += 1

    tasks = ["verite_3way", "verite_binary", "averimatec_binary"]
    methods = [
        "majority",
        "text_only",
        "image_only",
        "similarity_only",
        "early_fusion",
        "trustlift",
    ]
    for task in tasks:
        dataset = "VERITE" if task.startswith("verite") else "AVerImaTeC"
        for fold in range(cfg.folds):
            for method in methods:
                rows.append(
                    {
                        "run_id": run_id,
                        "stage": "main",
                        "dataset": dataset,
                        "task": task,
                        "fold": fold,
                        "method": method,
                        "condition": "original",
                    }
                )
                run_id += 1

    generic_ablations = ["no_lift", "no_counterfactual", "no_calibration"]
    for task in tasks:
        dataset = "VERITE" if task.startswith("verite") else "AVerImaTeC"
        for fold in range(cfg.folds):
            for ablation in generic_ablations:
                rows.append(
                    {
                        "run_id": run_id,
                        "stage": "ablation",
                        "dataset": dataset,
                        "task": task,
                        "fold": fold,
                        "method": "trustlift",
                        "condition": ablation,
                    }
                )
                run_id += 1

    for fold in range(cfg.folds):
        rows.append(
            {
                "run_id": run_id,
                "stage": "ablation",
                "dataset": "AVerImaTeC",
                "task": "averimatec_binary",
                "fold": fold,
                "method": "trustlift",
                "condition": "no_evidence",
            }
        )
        run_id += 1

    for task in ("verite_binary", "averimatec_binary"):
        dataset = "VERITE" if task.startswith("verite") else "AVerImaTeC"
        for fold in range(cfg.folds):
            for method in ("early_fusion", "trustlift"):
                for condition in ("random_swap", "hard_swap"):
                    rows.append(
                        {
                            "run_id": run_id,
                            "stage": "counterfactual",
                            "dataset": dataset,
                            "task": task,
                            "fold": fold,
                            "method": method,
                            "condition": condition,
                        }
                    )
                    run_id += 1

    plan = pd.DataFrame(rows)
    if len(plan) != 181:
        raise RuntimeError(f"Expected 181 logical runs, built {len(plan)}")
    save_dataframe(plan, cfg.run_plan)
    log(f"Saved 181-run plan to {cfg.run_plan}")
    return plan


# -----------------------------------------------------------------------------
# AVerImaTeC CLIP feature extraction
# -----------------------------------------------------------------------------


def _load_image(path: str):
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def _encode_texts_cpu(model, processor, texts: list[str], batch_size: int) -> np.ndarray:
    import torch

    outputs: list[np.ndarray] = []
    total = len(texts)
    with torch.inference_mode():
        for start in range(0, total, batch_size):
            batch = texts[start : start + batch_size]
            inputs = processor(
                text=batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            features = model.get_text_features(**inputs)
            features = torch.nn.functional.normalize(features, dim=1)
            outputs.append(features.cpu().numpy().astype(np.float32))
            log(f"Text embeddings: {min(start + batch_size, total)}/{total}")
    return np.vstack(outputs)


def _encode_images_cpu(
    model,
    processor,
    paths: list[str],
    batch_size: int,
) -> tuple[np.ndarray, list[str]]:
    import torch

    vectors: list[np.ndarray] = []
    failed: list[str] = []
    total = len(paths)

    with torch.inference_mode():
        for start in range(0, total, batch_size):
            batch_paths = paths[start : start + batch_size]
            images = []
            valid_positions = []
            batch_vectors = np.zeros((len(batch_paths), model.config.projection_dim), dtype=np.float32)

            for pos, path in enumerate(batch_paths):
                try:
                    images.append(_load_image(path))
                    valid_positions.append(pos)
                except Exception as exc:
                    failed.append(path)
                    log(f"Image read failed: {path} | {type(exc).__name__}: {exc}")

            if images:
                inputs = processor(images=images, return_tensors="pt")
                features = model.get_image_features(**inputs)
                features = torch.nn.functional.normalize(features, dim=1)
                feature_np = features.cpu().numpy().astype(np.float32)
                for source_pos, target_pos in enumerate(valid_positions):
                    batch_vectors[target_pos] = feature_np[source_pos]

            vectors.append(batch_vectors)
            log(f"Image embeddings: {min(start + batch_size, total)}/{total}")

    return np.vstack(vectors), failed


def extract_averimatec_features(cfg: Config = CFG, force: bool = False) -> None:
    ensure_dirs(cfg)
    if cfg.averi_cache.exists() and not force:
        log(f"Cache already exists: {cfg.averi_cache}")
        log("Use --force to rebuild it.")
        return

    import torch
    from transformers import CLIPModel, CLIPProcessor

    torch.set_num_threads(cfg.cpu_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    log(f"Loading AVerImaTeC manifest: {cfg.averi_manifest}")
    manifest = pd.read_csv(cfg.averi_manifest)
    subset = manifest[
        manifest["split"].isin(["train", "val"])
        & manifest["label"].fillna("").astype(str).str.len().gt(0)
        & manifest["claim_image_count"].fillna(0).astype(int).gt(0)
    ].copy()
    subset = subset.reset_index(drop=True)

    if subset.empty:
        raise RuntimeError("No labeled AVerImaTeC train/val rows with claim images were found.")

    claim_texts = [text_or_empty(value) for value in subset["claim_text"].tolist()]
    evidence_texts = [text_or_empty(value) for value in subset["justification"].tolist()]
    evidence_present = np.array([1 if value else 0 for value in evidence_texts], dtype=np.int8)
    evidence_texts_for_clip = [value if value else "No evidence provided." for value in evidence_texts]

    row_image_lists = [parse_pipe_paths(value) for value in subset["claim_image_paths"].tolist()]
    unique_paths = sorted({path for paths in row_image_lists for path in paths})
    log(f"Labeled multimodal rows: {len(subset)}")
    log(f"Unique claim-image files to encode: {len(unique_paths)}")

    log(f"Loading local CLIP from {cfg.clip_model} on CPU")
    processor = CLIPProcessor.from_pretrained(cfg.clip_model, local_files_only=True)
    model = CLIPModel.from_pretrained(cfg.clip_model, local_files_only=True)
    model.eval()
    model.to("cpu")

    claim_emb = _encode_texts_cpu(model, processor, claim_texts, cfg.batch_size)
    evidence_emb = _encode_texts_cpu(model, processor, evidence_texts_for_clip, cfg.batch_size)
    image_emb_unique, failed_images = _encode_images_cpu(
        model,
        processor,
        unique_paths,
        cfg.batch_size,
    )

    image_map = {path: image_emb_unique[idx] for idx, path in enumerate(unique_paths)}
    first_emb = np.zeros((len(subset), model.config.projection_dim), dtype=np.float32)
    mean_emb = np.zeros_like(first_emb)
    valid_image = np.zeros(len(subset), dtype=np.int8)
    valid_image_count = np.zeros(len(subset), dtype=np.int16)

    failed_set = set(failed_images)
    for idx, paths in enumerate(row_image_lists):
        vectors = [image_map[path] for path in paths if path in image_map and path not in failed_set]
        vectors = [vec for vec in vectors if np.linalg.norm(vec) > 0]
        if not vectors:
            continue
        stacked = np.vstack(vectors)
        first_emb[idx] = stacked[0]
        mean_vector = stacked.mean(axis=0, keepdims=True)
        mean_emb[idx] = normalize_rows(mean_vector)[0]
        valid_image[idx] = 1
        valid_image_count[idx] = len(vectors)

    claim_emb = normalize_rows(claim_emb)
    evidence_emb = normalize_rows(evidence_emb)

    row_ids = np.array(
        [f"{split}:{int(row)}" for split, row in zip(subset["split"], subset["row_index"])],
        dtype="U64",
    )
    labels = subset["label"].fillna("").astype(str).to_numpy(dtype="U64")
    splits = subset["split"].astype(str).to_numpy(dtype="U16")
    manifest_rows = subset.index.to_numpy(dtype=np.int32)
    source_row_indices = subset["row_index"].astype(int).to_numpy(dtype=np.int32)
    first_image_paths = np.array(
        [paths[0] if paths else "" for paths in row_image_lists],
        dtype="U1024",
    )
    article_strings = subset["article"].fillna("").astype(str).tolist()
    group_ids = np.array(
        [
            stable_hash(article if article else first_path if first_path else row_id)
            for article, first_path, row_id in zip(article_strings, first_image_paths, row_ids)
        ],
        dtype="U32",
    )

    np.savez_compressed(
        cfg.averi_cache,
        row_ids=row_ids,
        splits=splits,
        source_row_indices=source_row_indices,
        manifest_rows=manifest_rows,
        labels=labels,
        claim_text_emb=claim_emb.astype(np.float32),
        evidence_text_emb=evidence_emb.astype(np.float32),
        image_first_emb=first_emb.astype(np.float32),
        image_mean_emb=mean_emb.astype(np.float32),
        evidence_present=evidence_present,
        valid_image=valid_image,
        valid_image_count=valid_image_count,
        first_image_paths=first_image_paths,
        group_ids=group_ids,
    )

    metadata = {
        "created_at": now(),
        "model": str(cfg.clip_model),
        "device": "cpu",
        "rows_before_valid_filter": int(len(subset)),
        "rows_with_valid_image": int(valid_image.sum()),
        "unique_claim_images": int(len(unique_paths)),
        "failed_image_count": int(len(failed_images)),
        "failed_images": failed_images,
        "projection_dim": int(model.config.projection_dim),
        "image_size": int(model.config.vision_config.image_size),
        "batch_size": cfg.batch_size,
        "cpu_threads": cfg.cpu_threads,
    }
    safe_json_dump(metadata, cfg.cache_dir / "averimatec_clip_vitb32_cpu_metadata.json")
    log(f"Saved AVerImaTeC CLIP cache: {cfg.averi_cache}")
    log(f"Valid multimodal rows: {int(valid_image.sum())}/{len(valid_image)}")


# -----------------------------------------------------------------------------
# Dataset preparation and feature builders
# -----------------------------------------------------------------------------


@dataclass
class DatasetBundle:
    dataset: str
    row_ids: np.ndarray
    y_source: np.ndarray
    labels_source: np.ndarray
    text_emb: np.ndarray
    image_emb: np.ndarray
    evidence_emb: np.ndarray | None
    evidence_present: np.ndarray | None
    groups: np.ndarray
    image_groups: np.ndarray
    metadata: pd.DataFrame


@dataclass(frozen=True)
class TaskSpec:
    name: str
    dataset: str
    class_names: tuple[str, ...]
    n_classes: int
    positive_class_index: int | None
    trusted_class_index: int | None
    harmful_class_index: int | None


TASKS: dict[str, TaskSpec] = {
    "verite_3way": TaskSpec(
        name="verite_3way",
        dataset="VERITE",
        class_names=("true", "miscaptioned", "out-of-context"),
        n_classes=3,
        positive_class_index=None,
        trusted_class_index=None,
        harmful_class_index=None,
    ),
    "verite_binary": TaskSpec(
        name="verite_binary",
        dataset="VERITE",
        class_names=("true", "misleading"),
        n_classes=2,
        positive_class_index=1,
        trusted_class_index=0,
        harmful_class_index=1,
    ),
    "averimatec_binary": TaskSpec(
        name="averimatec_binary",
        dataset="AVerImaTeC",
        class_names=("refuted", "other"),
        n_classes=2,
        positive_class_index=1,
        trusted_class_index=1,
        harmful_class_index=0,
    ),
}


def load_verite_bundle(cfg: Config = CFG) -> DatasetBundle:
    manifest = pd.read_csv(cfg.verite_manifest)
    image_emb = np.load(cfg.verite_dir / "VERITE_clip_image_embeddings_ViTL14.npy", mmap_mode="r")
    text_emb = np.load(cfg.verite_dir / "VERITE_clip_text_embeddings_ViTL14.npy", mmap_mode="r")
    image_emb = normalize_rows(np.asarray(image_emb, dtype=np.float32))
    text_emb = normalize_rows(np.asarray(text_emb, dtype=np.float32))

    if len(manifest) != len(image_emb) or len(manifest) != len(text_emb):
        raise RuntimeError(
            f"VERITE row mismatch: manifest={len(manifest)}, image={len(image_emb)}, text={len(text_emb)}"
        )

    row_ids = manifest["row_index"].astype(int).astype(str).to_numpy(dtype="U32")
    labels = manifest["label"].astype(str).to_numpy(dtype="U32")
    image_paths = manifest["image_path"].fillna("").astype(str).to_numpy(dtype="U1024")
    groups = np.array(
        [stable_hash(path if path else row_id) for path, row_id in zip(image_paths, row_ids)],
        dtype="U32",
    )

    return DatasetBundle(
        dataset="VERITE",
        row_ids=row_ids,
        y_source=labels.copy(),
        labels_source=labels,
        text_emb=text_emb,
        image_emb=image_emb,
        evidence_emb=None,
        evidence_present=None,
        groups=groups,
        image_groups=groups.copy(),
        metadata=manifest,
    )


def load_averimatec_bundle(cfg: Config = CFG, image_aggregation: str = "first") -> DatasetBundle:
    if not cfg.averi_cache.exists():
        raise RuntimeError(
            f"Missing AVerImaTeC cache: {cfg.averi_cache}. Run the extract stage first."
        )
    data = np.load(cfg.averi_cache, allow_pickle=False)
    valid = data["valid_image"].astype(bool)
    image_key = "image_first_emb" if image_aggregation == "first" else "image_mean_emb"

    row_ids = data["row_ids"][valid]
    labels = data["labels"][valid]
    claim_emb = normalize_rows(data["claim_text_emb"][valid])
    evidence_emb = normalize_rows(data["evidence_text_emb"][valid])
    image_emb = normalize_rows(data[image_key][valid])
    evidence_present = data["evidence_present"][valid].astype(np.float32)
    groups = data["group_ids"][valid]
    first_image_paths = data["first_image_paths"][valid]
    image_groups = np.array(
        [stable_hash(path if path else row_id) for path, row_id in zip(first_image_paths, row_ids)],
        dtype="U32",
    )

    metadata = pd.DataFrame(
        {
            "row_id": row_ids,
            "label": labels,
            "first_image_path": first_image_paths,
            "group": groups,
        }
    )

    return DatasetBundle(
        dataset="AVerImaTeC",
        row_ids=row_ids,
        y_source=labels.copy(),
        labels_source=labels,
        text_emb=claim_emb,
        image_emb=image_emb,
        evidence_emb=evidence_emb,
        evidence_present=evidence_present,
        groups=groups,
        image_groups=image_groups,
        metadata=metadata,
    )


def encode_task_labels(bundle: DatasetBundle, task: TaskSpec) -> np.ndarray:
    labels = np.asarray(bundle.labels_source).astype(str)
    if task.name == "verite_3way":
        mapping = {"true": 0, "miscaptioned": 1, "out-of-context": 2}
    elif task.name == "verite_binary":
        mapping = {"true": 0, "miscaptioned": 1, "out-of-context": 1}
    elif task.name == "averimatec_binary":
        mapping = {
            "Refuted": 0,
            "Not Enough Evidence": 1,
            "Supported": 1,
            "Conflicting Evidence/Cherrypicking": 1,
        }
    else:
        raise KeyError(task.name)

    unknown = sorted(set(labels) - set(mapping))
    if unknown:
        raise RuntimeError(f"Unknown labels for {task.name}: {unknown}")
    return np.array([mapping[label] for label in labels], dtype=np.int64)


def build_text_features(bundle: DatasetBundle, use_evidence: bool = True) -> np.ndarray:
    text = normalize_rows(bundle.text_emb)
    if bundle.evidence_emb is None or not use_evidence:
        return text.astype(np.float32)

    evidence = normalize_rows(bundle.evidence_emb)
    similarity = cosine_rows(text, evidence)
    present = bundle.evidence_present.reshape(-1, 1).astype(np.float32)
    return np.hstack(
        [
            text,
            evidence,
            np.abs(text - evidence),
            text * evidence,
            similarity,
            present,
        ]
    ).astype(np.float32)


def build_image_features(bundle: DatasetBundle, image_emb: np.ndarray | None = None) -> np.ndarray:
    return normalize_rows(bundle.image_emb if image_emb is None else image_emb).astype(np.float32)


def build_similarity_features(
    bundle: DatasetBundle,
    image_emb: np.ndarray | None = None,
    use_evidence: bool = True,
) -> np.ndarray:
    text = normalize_rows(bundle.text_emb)
    image = normalize_rows(bundle.image_emb if image_emb is None else image_emb)
    diff = text - image
    features = [
        cosine_rows(text, image),
        np.mean(np.abs(diff), axis=1, keepdims=True),
        np.linalg.norm(diff, axis=1, keepdims=True),
        np.sum(text * image, axis=1, keepdims=True),
    ]
    if bundle.evidence_emb is not None and use_evidence:
        evidence = normalize_rows(bundle.evidence_emb)
        features.extend(
            [
                cosine_rows(evidence, image),
                cosine_rows(text, evidence),
            ]
        )
    return np.hstack(features).astype(np.float32)


def build_multi_features(
    bundle: DatasetBundle,
    image_emb: np.ndarray | None = None,
    use_evidence: bool = True,
) -> np.ndarray:
    text = normalize_rows(bundle.text_emb)
    image = normalize_rows(bundle.image_emb if image_emb is None else image_emb)
    parts = [
        build_text_features(bundle, use_evidence=use_evidence),
        image,
        np.abs(text - image),
        text * image,
        cosine_rows(text, image),
    ]
    if bundle.evidence_emb is not None and use_evidence:
        evidence = normalize_rows(bundle.evidence_emb)
        parts.extend(
            [
                np.abs(evidence - image),
                evidence * image,
                cosine_rows(evidence, image),
            ]
        )
    return np.hstack(parts).astype(np.float32)


def build_feature_sets(
    bundle: DatasetBundle,
    use_evidence: bool = True,
    random_seed: int = 123,
) -> dict[str, Any]:
    hard_idx = make_hard_swap_indices(bundle.text_emb, bundle.image_groups)
    random_idx = make_random_swap_indices(bundle.image_groups, random_seed)
    image_hard = bundle.image_emb[hard_idx]
    image_random = bundle.image_emb[random_idx]

    return {
        "text": build_text_features(bundle, use_evidence=use_evidence),
        "image": build_image_features(bundle),
        "similarity": build_similarity_features(bundle, use_evidence=use_evidence),
        "multi": build_multi_features(bundle, use_evidence=use_evidence),
        "multi_hard": build_multi_features(bundle, image_hard, use_evidence=use_evidence),
        "multi_random": build_multi_features(bundle, image_random, use_evidence=use_evidence),
        "cosine": cosine_rows(bundle.text_emb, bundle.image_emb).reshape(-1),
        "hard_idx": hard_idx,
        "random_idx": random_idx,
    }


# -----------------------------------------------------------------------------
# Counterfactual indices
# -----------------------------------------------------------------------------


def make_random_swap_indices(groups: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(groups)
    result = np.empty(n, dtype=np.int64)
    all_indices = np.arange(n)
    for idx in range(n):
        candidates = all_indices[(all_indices != idx) & (groups != groups[idx])]
        if len(candidates) == 0:
            candidates = all_indices[all_indices != idx]
        result[idx] = int(rng.choice(candidates))
    return result


def make_hard_swap_indices(text_emb: np.ndarray, groups: np.ndarray) -> np.ndarray:
    text = normalize_rows(text_emb)
    similarity = text @ text.T
    np.fill_diagonal(similarity, -np.inf)
    n = len(groups)
    result = np.empty(n, dtype=np.int64)
    for idx in range(n):
        order = np.argsort(-similarity[idx])
        chosen = None
        for candidate in order:
            if candidate != idx and groups[candidate] != groups[idx]:
                chosen = int(candidate)
                break
        if chosen is None:
            chosen = int(order[0])
        result[idx] = chosen
    return result


# -----------------------------------------------------------------------------
# Splits
# -----------------------------------------------------------------------------


def make_outer_splits(
    y: np.ndarray,
    groups: np.ndarray,
    task_name: str,
    cfg: Config = CFG,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    strategy = "StratifiedKFold"
    splits: list[tuple[np.ndarray, np.ndarray]] = []

    if StratifiedGroupKFold is not None and len(np.unique(groups)) >= cfg.folds:
        try:
            splitter = StratifiedGroupKFold(
                n_splits=cfg.folds,
                shuffle=True,
                random_state=cfg.seed,
            )
            candidate = list(splitter.split(np.zeros(len(y)), y, groups))
            valid = all(len(np.unique(y[test])) == len(np.unique(y)) for _, test in candidate)
            if valid:
                splits = candidate
                strategy = "StratifiedGroupKFold"
        except Exception as exc:
            log(f"Grouped split failed for {task_name}: {type(exc).__name__}: {exc}")

    if not splits:
        splitter = StratifiedKFold(
            n_splits=cfg.folds,
            shuffle=True,
            random_state=cfg.seed,
        )
        splits = list(splitter.split(np.zeros(len(y)), y))

    rows = []
    for fold, (_, test_idx) in enumerate(splits):
        for idx in test_idx:
            rows.append(
                {
                    "task": task_name,
                    "row_index": int(idx),
                    "fold": fold,
                    "label": int(y[idx]),
                    "group": str(groups[idx]),
                    "strategy": strategy,
                }
            )
    save_dataframe(pd.DataFrame(rows), cfg.splits_dir / f"{task_name}_folds.csv")
    return splits, strategy


def make_inner_splits(y: np.ndarray, seed: int, requested: int) -> list[tuple[np.ndarray, np.ndarray]]:
    _, counts = np.unique(y, return_counts=True)
    max_splits = int(counts.min())
    n_splits = max(2, min(requested, max_splits))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y))


# -----------------------------------------------------------------------------
# Models, calibration, gate
# -----------------------------------------------------------------------------


def make_base_model(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("scale", MaxAbsScaler()),
            (
                "lr",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )


def decision_scores(model: Pipeline, x: np.ndarray, n_classes: int) -> np.ndarray:
    scores = model.decision_function(x)
    scores = np.asarray(scores)
    if n_classes == 2:
        return scores.reshape(-1, 1)
    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)
    return scores


class ScoreCalibrator:
    def __init__(self, n_classes: int, seed: int):
        self.n_classes = n_classes
        self.seed = seed
        self.model: LogisticRegression | None = None
        self.constant_probs: np.ndarray | None = None

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "ScoreCalibrator":
        unique = np.unique(y)
        if len(unique) < 2:
            probs = np.zeros(self.n_classes, dtype=np.float64)
            probs[int(unique[0])] = 1.0
            self.constant_probs = probs
            return self

        self.model = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            random_state=self.seed,
        )
        self.model.fit(scores, y)
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        if self.constant_probs is not None:
            return np.repeat(self.constant_probs.reshape(1, -1), len(scores), axis=0)
        if self.model is None:
            raise RuntimeError("Calibrator was not fitted")
        raw = self.model.predict_proba(scores)
        aligned = np.zeros((len(scores), self.n_classes), dtype=np.float64)
        for source_col, cls in enumerate(self.model.classes_):
            aligned[:, int(cls)] = raw[:, source_col]
        aligned /= np.maximum(aligned.sum(axis=1, keepdims=True), 1e-12)
        return aligned


class RiskGate:
    def __init__(self, seed: int):
        self.seed = seed
        self.model: Pipeline | None = None
        self.constant: float | None = None

    def fit(self, features: np.ndarray, target: np.ndarray) -> "RiskGate":
        unique = np.unique(target)
        if len(unique) < 2:
            self.constant = float(unique[0])
            return self
        self.model = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "lr",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        solver="liblinear",
                        max_iter=1000,
                        random_state=self.seed,
                    ),
                ),
            ]
        )
        self.model.fit(features, target)
        return self

    def predict_risk(self, features: np.ndarray) -> np.ndarray:
        if self.constant is not None:
            return np.full(len(features), self.constant, dtype=np.float64)
        if self.model is None:
            raise RuntimeError("Gate was not fitted")
        return self.model.predict_proba(features)[:, 1]


def build_gate_features(
    p_text: np.ndarray,
    p_multi: np.ndarray,
    p_hard: np.ndarray,
    cosine: np.ndarray,
    include_lift: bool = True,
    include_counterfactual: bool = True,
) -> np.ndarray:
    parts = [
        p_text,
        p_multi,
        p_text.max(axis=1, keepdims=True),
        p_multi.max(axis=1, keepdims=True),
        entropy(p_text).reshape(-1, 1),
        entropy(p_multi).reshape(-1, 1),
        (p_text.argmax(axis=1) != p_multi.argmax(axis=1)).astype(np.float32).reshape(-1, 1),
        cosine.reshape(-1, 1),
    ]
    if include_lift:
        parts.append(p_multi - p_text)
    if include_counterfactual:
        parts.append(np.mean(np.abs(p_multi - p_hard), axis=1, keepdims=True))
    return np.hstack(parts).astype(np.float32)


def optimize_fallback_threshold(
    risk: np.ndarray,
    y: np.ndarray,
    pred_text: np.ndarray,
    pred_multi: np.ndarray,
) -> float:
    candidates = np.unique(
        np.concatenate(
            [
                np.quantile(risk, np.linspace(0.0, 1.0, 101)),
                np.array([risk.min() - 1e-9, risk.max() + 1e-9]),
            ]
        )
    )
    best_threshold = float(risk.max() + 1e-9)
    best_score = -np.inf
    for threshold in candidates:
        pred = np.where(risk >= threshold, pred_text, pred_multi)
        score = f1_score(y, pred, average="macro", zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    bins: int = 10,
) -> float:
    confidence = probs.max(axis=1)
    prediction = probs.argmax(axis=1)
    correct = (prediction == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for idx in range(bins):
        if idx == bins - 1:
            mask = (confidence >= edges[idx]) & (confidence <= edges[idx + 1])
        else:
            mask = (confidence >= edges[idx]) & (confidence < edges[idx + 1])
        if not np.any(mask):
            continue
        ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def aurc(y_true: np.ndarray, y_pred: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(risk)
    errors = (y_pred[order] != y_true[order]).astype(np.float64)
    cumulative_errors = np.cumsum(errors)
    coverage = np.arange(1, len(y_true) + 1) / len(y_true)
    selective_risk = cumulative_errors / np.arange(1, len(y_true) + 1)
    return float(np.trapz(selective_risk, coverage))


def selective_error_at_coverage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    risk: np.ndarray,
    coverage: float,
) -> float:
    keep = max(1, int(round(len(y_true) * coverage)))
    order = np.argsort(risk)[:keep]
    return float(np.mean(y_pred[order] != y_true[order]))


def safe_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def safe_average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, scores))


def compute_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    task: TaskSpec,
    risk: np.ndarray | None = None,
    p_text: np.ndarray | None = None,
    p_multi: np.ndarray | None = None,
) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    precision, recall, f1_per_class, support = precision_recall_fscore_support(
        y_true,
        pred,
        labels=np.arange(task.n_classes),
        zero_division=0,
    )
    result: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "ece": expected_calibration_error(y_true, probs),
        "log_loss": float(log_loss(y_true, probs, labels=np.arange(task.n_classes))),
    }
    for idx, name in enumerate(task.class_names):
        safe_name = name.replace("-", "_").replace(" ", "_")
        result[f"precision_{safe_name}"] = float(precision[idx])
        result[f"recall_{safe_name}"] = float(recall[idx])
        result[f"f1_{safe_name}"] = float(f1_per_class[idx])
        result[f"support_{safe_name}"] = float(support[idx])

    if task.n_classes == 2 and task.positive_class_index is not None:
        positive = task.positive_class_index
        result["pr_auc_positive"] = safe_average_precision(y_true == positive, probs[:, positive])
        result["roc_auc_positive"] = safe_roc_auc(y_true == positive, probs[:, positive])
        result["brier"] = float(brier_score_loss((y_true == positive).astype(int), probs[:, positive]))

    if risk is None:
        risk = 1.0 - probs.max(axis=1)
    error_target = (pred != y_true).astype(int)
    result["error_detection_auroc"] = safe_roc_auc(error_target, risk)
    result["aurc"] = aurc(y_true, pred, risk)
    result["selective_error_80"] = selective_error_at_coverage(y_true, pred, risk, 0.80)
    result["selective_error_90"] = selective_error_at_coverage(y_true, pred, risk, 0.90)

    if (
        task.n_classes == 2
        and task.trusted_class_index is not None
        and task.harmful_class_index is not None
        and p_text is not None
        and p_multi is not None
    ):
        lift = p_multi[:, task.trusted_class_index] - p_text[:, task.trusted_class_index]
        harmful_mask = y_true == task.harmful_class_index
        if np.any(harmful_mask):
            harmful_lift = lift[harmful_mask]
            result["mean_harmful_lift"] = float(np.mean(harmful_lift))
            result["median_harmful_lift"] = float(np.median(harmful_lift))
            result["false_reassurance_rate_gt_0"] = float(np.mean(harmful_lift > 0.0))
            result["false_reassurance_rate_gt_0_1"] = float(np.mean(harmful_lift > 0.1))
        else:
            result["mean_harmful_lift"] = float("nan")
            result["median_harmful_lift"] = float("nan")
            result["false_reassurance_rate_gt_0"] = float("nan")
            result["false_reassurance_rate_gt_0_1"] = float("nan")

    return result


def prediction_rows(
    task: TaskSpec,
    fold: int,
    method: str,
    condition: str,
    row_ids: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    risk: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    pred = probs.argmax(axis=1)
    rows = []
    for idx in range(len(y_true)):
        row = {
            "task": task.name,
            "dataset": task.dataset,
            "fold": fold,
            "method": method,
            "condition": condition,
            "row_id": str(row_ids[idx]),
            "y_true": int(y_true[idx]),
            "y_pred": int(pred[idx]),
            "risk": float(risk[idx]) if risk is not None else float(1.0 - probs[idx].max()),
        }
        for cls_idx, cls_name in enumerate(task.class_names):
            row[f"p_{cls_name}"] = float(probs[idx, cls_idx])
        rows.append(row)
    return rows


# -----------------------------------------------------------------------------
# Fold execution
# -----------------------------------------------------------------------------


@dataclass
class FoldArtifacts:
    text_model: Pipeline
    multi_model: Pipeline
    text_calibrator: ScoreCalibrator
    multi_calibrator: ScoreCalibrator
    gate: RiskGate
    gate_threshold: float
    p_text_oof: np.ndarray
    p_multi_oof: np.ndarray
    p_hard_oof: np.ndarray
    risk_oof: np.ndarray
    raw_text_oof: np.ndarray
    raw_multi_oof: np.ndarray
    raw_hard_oof: np.ndarray


def train_fold_artifacts(
    x_text_train: np.ndarray,
    x_multi_train: np.ndarray,
    x_hard_train: np.ndarray,
    cosine_train: np.ndarray,
    y_train: np.ndarray,
    task: TaskSpec,
    seed: int,
    include_lift: bool = True,
    include_counterfactual: bool = True,
    calibrated: bool = True,
) -> FoldArtifacts:
    n = len(y_train)
    score_dim = 1 if task.n_classes == 2 else task.n_classes
    raw_text_oof = np.zeros((n, score_dim), dtype=np.float64)
    raw_multi_oof = np.zeros((n, score_dim), dtype=np.float64)
    raw_hard_oof = np.zeros((n, score_dim), dtype=np.float64)

    inner_splits = make_inner_splits(y_train, seed, CFG.inner_folds)
    for inner_fold, (inner_train, inner_val) in enumerate(inner_splits):
        text_model = make_base_model(seed + inner_fold)
        multi_model = make_base_model(seed + 100 + inner_fold)
        text_model.fit(x_text_train[inner_train], y_train[inner_train])
        multi_model.fit(x_multi_train[inner_train], y_train[inner_train])
        raw_text_oof[inner_val] = decision_scores(text_model, x_text_train[inner_val], task.n_classes)
        raw_multi_oof[inner_val] = decision_scores(multi_model, x_multi_train[inner_val], task.n_classes)
        raw_hard_oof[inner_val] = decision_scores(multi_model, x_hard_train[inner_val], task.n_classes)

    text_calibrator = ScoreCalibrator(task.n_classes, seed + 200).fit(raw_text_oof, y_train)
    multi_calibrator = ScoreCalibrator(task.n_classes, seed + 300).fit(raw_multi_oof, y_train)

    if calibrated:
        p_text_oof = text_calibrator.predict_proba(raw_text_oof)
        p_multi_oof = multi_calibrator.predict_proba(raw_multi_oof)
        p_hard_oof = multi_calibrator.predict_proba(raw_hard_oof)
    else:
        p_text_oof = raw_scores_to_probs(raw_text_oof, task.n_classes)
        p_multi_oof = raw_scores_to_probs(raw_multi_oof, task.n_classes)
        p_hard_oof = raw_scores_to_probs(raw_hard_oof, task.n_classes)

    gate_features = build_gate_features(
        p_text_oof,
        p_multi_oof,
        p_hard_oof,
        cosine_train,
        include_lift=include_lift,
        include_counterfactual=include_counterfactual,
    )
    risk_target = (p_multi_oof.argmax(axis=1) != y_train).astype(int)
    gate = RiskGate(seed + 400).fit(gate_features, risk_target)
    risk_oof = gate.predict_risk(gate_features)
    threshold = optimize_fallback_threshold(
        risk_oof,
        y_train,
        p_text_oof.argmax(axis=1),
        p_multi_oof.argmax(axis=1),
    )

    text_model_full = make_base_model(seed + 500)
    multi_model_full = make_base_model(seed + 600)
    text_model_full.fit(x_text_train, y_train)
    multi_model_full.fit(x_multi_train, y_train)

    return FoldArtifacts(
        text_model=text_model_full,
        multi_model=multi_model_full,
        text_calibrator=text_calibrator,
        multi_calibrator=multi_calibrator,
        gate=gate,
        gate_threshold=threshold,
        p_text_oof=p_text_oof,
        p_multi_oof=p_multi_oof,
        p_hard_oof=p_hard_oof,
        risk_oof=risk_oof,
        raw_text_oof=raw_text_oof,
        raw_multi_oof=raw_multi_oof,
        raw_hard_oof=raw_hard_oof,
    )


def predict_with_artifacts(
    artifacts: FoldArtifacts,
    x_text: np.ndarray,
    x_multi: np.ndarray,
    x_hard_for_gate: np.ndarray,
    cosine: np.ndarray,
    task: TaskSpec,
    include_lift: bool = True,
    include_counterfactual: bool = True,
    calibrated: bool = True,
) -> dict[str, np.ndarray]:
    raw_text = decision_scores(artifacts.text_model, x_text, task.n_classes)
    raw_multi = decision_scores(artifacts.multi_model, x_multi, task.n_classes)
    raw_hard = decision_scores(artifacts.multi_model, x_hard_for_gate, task.n_classes)

    if calibrated:
        p_text = artifacts.text_calibrator.predict_proba(raw_text)
        p_multi = artifacts.multi_calibrator.predict_proba(raw_multi)
        p_hard = artifacts.multi_calibrator.predict_proba(raw_hard)
    else:
        p_text = raw_scores_to_probs(raw_text, task.n_classes)
        p_multi = raw_scores_to_probs(raw_multi, task.n_classes)
        p_hard = raw_scores_to_probs(raw_hard, task.n_classes)

    gate_features = build_gate_features(
        p_text,
        p_multi,
        p_hard,
        cosine,
        include_lift=include_lift,
        include_counterfactual=include_counterfactual,
    )
    risk = artifacts.gate.predict_risk(gate_features)
    fallback_mask = risk >= artifacts.gate_threshold
    p_trust = p_multi.copy()
    p_trust[fallback_mask] = p_text[fallback_mask]

    return {
        "raw_text": raw_text,
        "raw_multi": raw_multi,
        "raw_hard": raw_hard,
        "p_text": p_text,
        "p_multi": p_multi,
        "p_hard": p_hard,
        "risk": risk,
        "p_trust": p_trust,
        "fallback_mask": fallback_mask.astype(np.int8),
    }


def fit_predict_simple(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    task: TaskSpec,
    seed: int,
) -> np.ndarray:
    model = make_base_model(seed)
    model.fit(x_train, y_train)
    raw = decision_scores(model, x_test, task.n_classes)
    return raw_scores_to_probs(raw, task.n_classes)


def majority_probs(y_train: np.ndarray, n_test: int, n_classes: int) -> np.ndarray:
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    probs = counts / np.maximum(counts.sum(), 1.0)
    return np.repeat(probs.reshape(1, -1), n_test, axis=0)


def evaluate_task(
    bundle: DatasetBundle,
    task: TaskSpec,
    cfg: Config,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    y = encode_task_labels(bundle, task)
    feature_sets = build_feature_sets(bundle, use_evidence=True, random_seed=cfg.seed + 777)
    splits, split_strategy = make_outer_splits(y, bundle.groups, task.name, cfg)

    main_metrics: list[dict[str, Any]] = []
    ablation_metrics: list[dict[str, Any]] = []
    counterfactual_metrics: list[dict[str, Any]] = []
    main_predictions: list[dict[str, Any]] = []
    ablation_predictions: list[dict[str, Any]] = []

    task_metadata = {
        "task": task.name,
        "dataset": task.dataset,
        "rows": int(len(y)),
        "class_distribution": class_distribution(y),
        "split_strategy": split_strategy,
        "feature_dimensions": {
            key: int(value.shape[1])
            for key, value in feature_sets.items()
            if isinstance(value, np.ndarray) and value.ndim == 2 and key not in {"hard_idx", "random_idx"}
        },
    }

    for fold, (train_idx, test_idx) in enumerate(splits):
        fold_seed = cfg.seed + fold * 1000 + sum(ord(ch) for ch in task.name)
        log(
            f"Task={task.name} fold={fold + 1}/{cfg.folds} "
            f"train={len(train_idx)} test={len(test_idx)}"
        )

        y_train = y[train_idx]
        y_test = y[test_idx]

        artifacts = train_fold_artifacts(
            feature_sets["text"][train_idx],
            feature_sets["multi"][train_idx],
            feature_sets["multi_hard"][train_idx],
            feature_sets["cosine"][train_idx],
            y_train,
            task,
            fold_seed,
            include_lift=True,
            include_counterfactual=True,
            calibrated=True,
        )

        pred = predict_with_artifacts(
            artifacts,
            feature_sets["text"][test_idx],
            feature_sets["multi"][test_idx],
            feature_sets["multi_hard"][test_idx],
            feature_sets["cosine"][test_idx],
            task,
            include_lift=True,
            include_counterfactual=True,
            calibrated=True,
        )

        p_majority = majority_probs(y_train, len(test_idx), task.n_classes)
        p_image = fit_predict_simple(
            feature_sets["image"][train_idx],
            y_train,
            feature_sets["image"][test_idx],
            task,
            fold_seed + 10,
        )
        p_similarity = fit_predict_simple(
            feature_sets["similarity"][train_idx],
            y_train,
            feature_sets["similarity"][test_idx],
            task,
            fold_seed + 20,
        )

        method_payloads = {
            "majority": (p_majority, None),
            "text_only": (pred["p_text"], None),
            "image_only": (p_image, None),
            "similarity_only": (p_similarity, None),
            "early_fusion": (pred["p_multi"], 1.0 - pred["p_multi"].max(axis=1)),
            "trustlift": (pred["p_trust"], pred["risk"]),
        }

        for method, (probs, risk) in method_payloads.items():
            metrics = compute_metrics(
                y_test,
                probs,
                task,
                risk=risk,
                p_text=pred["p_text"],
                p_multi=pred["p_multi"],
            )
            metrics.update(
                {
                    "dataset": task.dataset,
                    "task": task.name,
                    "fold": fold,
                    "method": method,
                    "condition": "original",
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "gate_threshold": artifacts.gate_threshold if method == "trustlift" else float("nan"),
                    "fallback_rate": float(pred["fallback_mask"].mean()) if method == "trustlift" else float("nan"),
                }
            )
            main_metrics.append(metrics)
            main_predictions.extend(
                prediction_rows(
                    task,
                    fold,
                    method,
                    "original",
                    bundle.row_ids[test_idx],
                    y_test,
                    probs,
                    risk,
                )
            )

        # Generic TrustLift ablations. Base-model scores are reused.
        generic_variants = {
            "no_lift": (False, True, True),
            "no_counterfactual": (True, False, True),
            "no_calibration": (True, True, False),
        }
        for condition, (include_lift, include_cf, calibrated) in generic_variants.items():
            if calibrated:
                p_text_oof = artifacts.text_calibrator.predict_proba(artifacts.raw_text_oof)
                p_multi_oof = artifacts.multi_calibrator.predict_proba(artifacts.raw_multi_oof)
                p_hard_oof = artifacts.multi_calibrator.predict_proba(artifacts.raw_hard_oof)
            else:
                p_text_oof = raw_scores_to_probs(artifacts.raw_text_oof, task.n_classes)
                p_multi_oof = raw_scores_to_probs(artifacts.raw_multi_oof, task.n_classes)
                p_hard_oof = raw_scores_to_probs(artifacts.raw_hard_oof, task.n_classes)

            gate_train_features = build_gate_features(
                p_text_oof,
                p_multi_oof,
                p_hard_oof,
                feature_sets["cosine"][train_idx],
                include_lift=include_lift,
                include_counterfactual=include_cf,
            )
            risk_target = (p_multi_oof.argmax(axis=1) != y_train).astype(int)
            gate = RiskGate(fold_seed + 700).fit(gate_train_features, risk_target)
            risk_oof = gate.predict_risk(gate_train_features)
            threshold = optimize_fallback_threshold(
                risk_oof,
                y_train,
                p_text_oof.argmax(axis=1),
                p_multi_oof.argmax(axis=1),
            )

            raw_text_test = decision_scores(artifacts.text_model, feature_sets["text"][test_idx], task.n_classes)
            raw_multi_test = decision_scores(artifacts.multi_model, feature_sets["multi"][test_idx], task.n_classes)
            raw_hard_test = decision_scores(artifacts.multi_model, feature_sets["multi_hard"][test_idx], task.n_classes)
            if calibrated:
                p_text_test = artifacts.text_calibrator.predict_proba(raw_text_test)
                p_multi_test = artifacts.multi_calibrator.predict_proba(raw_multi_test)
                p_hard_test = artifacts.multi_calibrator.predict_proba(raw_hard_test)
            else:
                p_text_test = raw_scores_to_probs(raw_text_test, task.n_classes)
                p_multi_test = raw_scores_to_probs(raw_multi_test, task.n_classes)
                p_hard_test = raw_scores_to_probs(raw_hard_test, task.n_classes)

            gate_test_features = build_gate_features(
                p_text_test,
                p_multi_test,
                p_hard_test,
                feature_sets["cosine"][test_idx],
                include_lift=include_lift,
                include_counterfactual=include_cf,
            )
            risk_test = gate.predict_risk(gate_test_features)
            fallback = risk_test >= threshold
            p_variant = p_multi_test.copy()
            p_variant[fallback] = p_text_test[fallback]

            metrics = compute_metrics(
                y_test,
                p_variant,
                task,
                risk=risk_test,
                p_text=p_text_test,
                p_multi=p_multi_test,
            )
            metrics.update(
                {
                    "dataset": task.dataset,
                    "task": task.name,
                    "fold": fold,
                    "method": "trustlift",
                    "condition": condition,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "gate_threshold": threshold,
                    "fallback_rate": float(fallback.mean()),
                }
            )
            ablation_metrics.append(metrics)
            ablation_predictions.extend(
                prediction_rows(
                    task,
                    fold,
                    "trustlift",
                    condition,
                    bundle.row_ids[test_idx],
                    y_test,
                    p_variant,
                    risk_test,
                )
            )

        # Counterfactual evaluation only for binary tasks.
        if task.name in {"verite_binary", "averimatec_binary"}:
            for condition, matrix in (
                ("random_swap", feature_sets["multi_random"]),
                ("hard_swap", feature_sets["multi_hard"]),
            ):
                raw_cf = decision_scores(artifacts.multi_model, matrix[test_idx], task.n_classes)
                p_cf = artifacts.multi_calibrator.predict_proba(raw_cf)
                # For a counterfactual input, sensitivity is measured against the original prediction.
                gate_cf_features = build_gate_features(
                    pred["p_text"],
                    p_cf,
                    pred["p_multi"],
                    feature_sets["cosine"][test_idx],
                    include_lift=True,
                    include_counterfactual=True,
                )
                risk_cf = artifacts.gate.predict_risk(gate_cf_features)
                fallback_cf = risk_cf >= artifacts.gate_threshold
                p_cf_trust = p_cf.copy()
                p_cf_trust[fallback_cf] = pred["p_text"][fallback_cf]

                for method, probs_cf, risk_method in (
                    ("early_fusion", p_cf, 1.0 - p_cf.max(axis=1)),
                    ("trustlift", p_cf_trust, risk_cf),
                ):
                    metrics = compute_metrics(
                        y_test,
                        probs_cf,
                        task,
                        risk=risk_method,
                        p_text=pred["p_text"],
                        p_multi=p_cf,
                    )
                    metrics.update(
                        {
                            "dataset": task.dataset,
                            "task": task.name,
                            "fold": fold,
                            "method": method,
                            "condition": condition,
                            "n_train": len(train_idx),
                            "n_test": len(test_idx),
                            "gate_threshold": artifacts.gate_threshold if method == "trustlift" else float("nan"),
                            "fallback_rate": float(fallback_cf.mean()) if method == "trustlift" else float("nan"),
                        }
                    )
                    counterfactual_metrics.append(metrics)

    return (
        main_metrics,
        ablation_metrics,
        counterfactual_metrics,
        main_predictions,
        ablation_predictions,
        task_metadata,
    )


def evaluate_no_evidence_ablation(
    bundle: DatasetBundle,
    task: TaskSpec,
    cfg: Config,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if task.name != "averimatec_binary":
        return [], []

    y = encode_task_labels(bundle, task)
    feature_sets = build_feature_sets(bundle, use_evidence=False, random_seed=cfg.seed + 777)
    splits, _ = make_outer_splits(y, bundle.groups, task.name, cfg)
    metrics_rows: list[dict[str, Any]] = []
    prediction_output: list[dict[str, Any]] = []

    for fold, (train_idx, test_idx) in enumerate(splits):
        fold_seed = cfg.seed + fold * 1000 + 9000
        y_train = y[train_idx]
        y_test = y[test_idx]
        artifacts = train_fold_artifacts(
            feature_sets["text"][train_idx],
            feature_sets["multi"][train_idx],
            feature_sets["multi_hard"][train_idx],
            feature_sets["cosine"][train_idx],
            y_train,
            task,
            fold_seed,
            include_lift=True,
            include_counterfactual=True,
            calibrated=True,
        )
        pred = predict_with_artifacts(
            artifacts,
            feature_sets["text"][test_idx],
            feature_sets["multi"][test_idx],
            feature_sets["multi_hard"][test_idx],
            feature_sets["cosine"][test_idx],
            task,
            include_lift=True,
            include_counterfactual=True,
            calibrated=True,
        )
        metrics = compute_metrics(
            y_test,
            pred["p_trust"],
            task,
            risk=pred["risk"],
            p_text=pred["p_text"],
            p_multi=pred["p_multi"],
        )
        metrics.update(
            {
                "dataset": task.dataset,
                "task": task.name,
                "fold": fold,
                "method": "trustlift",
                "condition": "no_evidence",
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "gate_threshold": artifacts.gate_threshold,
                "fallback_rate": float(pred["fallback_mask"].mean()),
            }
        )
        metrics_rows.append(metrics)
        prediction_output.extend(
            prediction_rows(
                task,
                fold,
                "trustlift",
                "no_evidence",
                bundle.row_ids[test_idx],
                y_test,
                pred["p_trust"],
                pred["risk"],
            )
        )
    return metrics_rows, prediction_output


# -----------------------------------------------------------------------------
# Full experiment runner and summaries
# -----------------------------------------------------------------------------


def run_experiments(cfg: Config = CFG) -> None:
    ensure_dirs(cfg)
    set_global_seed(cfg.seed)
    build_run_plan(cfg)

    if not cfg.averi_cache.exists():
        raise RuntimeError(
            f"Missing {cfg.averi_cache}. Run: {cfg.python_env} src/trustlift_pipeline.py extract"
        )

    bundles = {
        "VERITE": load_verite_bundle(cfg),
        "AVerImaTeC": load_averimatec_bundle(cfg, image_aggregation="first"),
    }

    all_main_metrics: list[dict[str, Any]] = []
    all_ablation_metrics: list[dict[str, Any]] = []
    all_counterfactual_metrics: list[dict[str, Any]] = []
    all_main_predictions: list[dict[str, Any]] = []
    all_ablation_predictions: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {
        "created_at": now(),
        "seed": cfg.seed,
        "folds": cfg.folds,
        "inner_folds": cfg.inner_folds,
        "device": "cpu",
        "tasks": {},
    }

    for task_name in ("verite_3way", "verite_binary", "averimatec_binary"):
        task = TASKS[task_name]
        bundle = bundles[task.dataset]
        (
            main_metrics,
            ablation_metrics,
            counterfactual_metrics,
            main_predictions,
            ablation_predictions,
            task_metadata,
        ) = evaluate_task(bundle, task, cfg)
        all_main_metrics.extend(main_metrics)
        all_ablation_metrics.extend(ablation_metrics)
        all_counterfactual_metrics.extend(counterfactual_metrics)
        all_main_predictions.extend(main_predictions)
        all_ablation_predictions.extend(ablation_predictions)
        metadata["tasks"][task_name] = task_metadata

    no_evidence_metrics, no_evidence_predictions = evaluate_no_evidence_ablation(
        bundles["AVerImaTeC"],
        TASKS["averimatec_binary"],
        cfg,
    )
    all_ablation_metrics.extend(no_evidence_metrics)
    all_ablation_predictions.extend(no_evidence_predictions)

    main_df = pd.DataFrame(all_main_metrics)
    ablation_df = pd.DataFrame(all_ablation_metrics)
    counterfactual_df = pd.DataFrame(all_counterfactual_metrics)
    main_pred_df = pd.DataFrame(all_main_predictions)
    ablation_pred_df = pd.DataFrame(all_ablation_predictions)

    save_dataframe(main_df, cfg.outputs_dir / "main_fold_metrics.csv")
    save_dataframe(ablation_df, cfg.outputs_dir / "ablation_fold_metrics.csv")
    save_dataframe(counterfactual_df, cfg.outputs_dir / "counterfactual_fold_metrics.csv")
    save_dataframe(main_pred_df, cfg.predictions_dir / "main_predictions.csv")
    save_dataframe(ablation_pred_df, cfg.predictions_dir / "ablation_predictions.csv")
    safe_json_dump(metadata, cfg.outputs_dir / "experiment_metadata.json")

    logical_counts = {
        "feature_extraction": 1,
        "main": int(len(main_df)),
        "ablation": int(len(ablation_df)),
        "counterfactual": int(len(counterfactual_df)),
        "total": 1 + int(len(main_df)) + int(len(ablation_df)) + int(len(counterfactual_df)),
    }
    safe_json_dump(logical_counts, cfg.outputs_dir / "logical_run_counts.json")
    log(f"Logical run counts: {logical_counts}")
    if logical_counts["total"] != 181:
        log("WARNING: logical total differs from 181; inspect output counts.")

    summarize_results(cfg)


def summarize_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    id_cols = set(group_cols)
    numeric_cols = [
        column
        for column in df.select_dtypes(include=[np.number]).columns
        if column not in {"fold", "n_train", "n_test"}
    ]
    grouped = df.groupby(group_cols, dropna=False)[numeric_cols].agg(["mean", "std"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


def bootstrap_ci(values: np.ndarray, seed: int, repetitions: int = 2000) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(repetitions, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def add_fold_bootstrap_ci(summary: pd.DataFrame, raw: pd.DataFrame, group_cols: list[str], cfg: Config) -> pd.DataFrame:
    output = summary.copy()
    metrics = ["macro_f1", "balanced_accuracy", "ece", "aurc", "error_detection_auroc"]
    lookup: dict[tuple[Any, ...], dict[str, tuple[float, float]]] = {}
    for key, group in raw.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        lookup[key] = {}
        for metric in metrics:
            if metric in group:
                lookup[key][metric] = bootstrap_ci(group[metric].to_numpy(), cfg.seed + len(lookup))

    for metric in metrics:
        lows = []
        highs = []
        for _, row in output.iterrows():
            key = tuple(row[column] for column in group_cols)
            low, high = lookup.get(key, {}).get(metric, (float("nan"), float("nan")))
            lows.append(low)
            highs.append(high)
        output[f"{metric}_ci95_low"] = lows
        output[f"{metric}_ci95_high"] = highs
    return output


def summarize_results(cfg: Config = CFG) -> None:
    ensure_dirs(cfg)
    paths = {
        "main": cfg.outputs_dir / "main_fold_metrics.csv",
        "ablation": cfg.outputs_dir / "ablation_fold_metrics.csv",
        "counterfactual": cfg.outputs_dir / "counterfactual_fold_metrics.csv",
    }
    for name, path in paths.items():
        if not path.exists():
            log(f"Skipping missing summary input: {path}")
            continue
        df = pd.read_csv(path)
        if df.empty:
            log(f"Skipping empty summary input: {path}")
            continue
        group_cols = ["dataset", "task", "method", "condition"]
        summary = summarize_group(df, group_cols)
        summary = add_fold_bootstrap_ci(summary, df, group_cols, cfg)
        save_dataframe(summary, cfg.outputs_dir / f"{name}_summary.csv")
        log(f"Saved {name} summary: {cfg.outputs_dir / f'{name}_summary.csv'}")

    # Paper-oriented compact tables.
    main_path = cfg.outputs_dir / "main_summary.csv"
    if main_path.exists():
        main = pd.read_csv(main_path)
        preferred = [
            "dataset",
            "task",
            "method",
            "macro_f1_mean",
            "macro_f1_std",
            "balanced_accuracy_mean",
            "ece_mean",
            "error_detection_auroc_mean",
            "aurc_mean",
            "pr_auc_positive_mean",
            "false_reassurance_rate_gt_0_1_mean",
        ]
        compact = main[[column for column in preferred if column in main.columns]]
        save_dataframe(compact, cfg.outputs_dir / "table_main_compact.csv")

    ablation_path = cfg.outputs_dir / "ablation_summary.csv"
    if ablation_path.exists():
        ablation = pd.read_csv(ablation_path)
        preferred = [
            "dataset",
            "task",
            "condition",
            "macro_f1_mean",
            "balanced_accuracy_mean",
            "ece_mean",
            "error_detection_auroc_mean",
            "aurc_mean",
            "false_reassurance_rate_gt_0_1_mean",
        ]
        compact = ablation[[column for column in preferred if column in ablation.columns]]
        save_dataframe(compact, cfg.outputs_dir / "table_ablation_compact.csv")

    cf_path = cfg.outputs_dir / "counterfactual_summary.csv"
    if cf_path.exists():
        cf = pd.read_csv(cf_path)
        preferred = [
            "dataset",
            "task",
            "method",
            "condition",
            "macro_f1_mean",
            "balanced_accuracy_mean",
            "mean_harmful_lift_mean",
            "false_reassurance_rate_gt_0_1_mean",
            "aurc_mean",
        ]
        compact = cf[[column for column in preferred if column in cf.columns]]
        save_dataframe(compact, cfg.outputs_dir / "table_counterfactual_compact.csv")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TrustLift CPU-only experimental pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("preflight", help="Check paths and active Python dependencies")
    sub.add_parser("plan", help="Create the exact 181-run logical plan")

    extract_parser = sub.add_parser("extract", help="Cache AVerImaTeC CLIP features on CPU")
    extract_parser.add_argument("--force", action="store_true", help="Rebuild an existing cache")

    sub.add_parser("run", help="Run main experiments, ablations, and counterfactual tests")
    sub.add_parser("summarize", help="Rebuild summary CSV files from fold metrics")
    sub.add_parser("all", help="Run preflight, plan, extract if needed, experiments, summaries")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs(CFG)
    log(f"Command={args.command} root={CFG.root} device=CPU threads={CFG.cpu_threads}")

    if args.command == "preflight":
        preflight(CFG)
    elif args.command == "plan":
        plan = build_run_plan(CFG)
        print(plan.groupby(["stage"]).size().to_string())
        print(f"\nTotal: {len(plan)}")
    elif args.command == "extract":
        extract_averimatec_features(CFG, force=args.force)
    elif args.command == "run":
        run_experiments(CFG)
    elif args.command == "summarize":
        summarize_results(CFG)
    elif args.command == "all":
        ok = preflight(CFG)
        build_run_plan(CFG)
        if ok:
            extract_averimatec_features(CFG, force=False)
            run_experiments(CFG)
        else:
            log("Preflight did not pass; no extraction or experiments were started.")


# =============================================================================
# Corrected v2 protocol
# =============================================================================

import re
import unicodedata
from collections import defaultdict, Counter


@dataclass(frozen=True)
class CorrectedConfig(Config):
    """Uses the same datasets/cache but writes all corrected results separately."""

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs_corrected"

    @property
    def run_plan(self) -> Path:
        return self.outputs_dir / "run_plan_181_corrected.csv"


CFG2 = CorrectedConfig()


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def normalize_identity_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", text_or_empty(value)).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def embedding_identity(vector: np.ndarray, decimals: int = 6) -> str:
    rounded = np.round(np.asarray(vector, dtype=np.float32), decimals=decimals)
    return hashlib.sha1(rounded.tobytes()).hexdigest()[:20]


def connected_component_groups(
    captions: np.ndarray,
    image_paths: np.ndarray,
    text_emb: np.ndarray,
    image_emb: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Connect rows sharing a caption OR image, including exact embedding duplicates."""

    n = len(captions)
    uf = UnionFind(n)
    first_seen: dict[str, int] = {}

    norm_captions = np.array([normalize_identity_text(x) for x in captions], dtype=object)
    norm_images = np.array(
        [normalize_identity_text(str(x).replace("\\", "/")) for x in image_paths],
        dtype=object,
    )

    for idx in range(n):
        keys = []
        if norm_captions[idx]:
            keys.append(f"caption:{norm_captions[idx]}")
        if norm_images[idx]:
            keys.append(f"image:{norm_images[idx]}")
        keys.append(f"text_emb:{embedding_identity(text_emb[idx])}")
        keys.append(f"image_emb:{embedding_identity(image_emb[idx])}")

        for key in keys:
            if key in first_seen:
                uf.union(idx, first_seen[key])
            else:
                first_seen[key] = idx

    roots = [uf.find(i) for i in range(n)]
    root_to_id: dict[int, str] = {}
    groups = []
    for root in roots:
        if root not in root_to_id:
            root_to_id[root] = f"cc_{len(root_to_id):04d}"
        groups.append(root_to_id[root])

    sizes = Counter(groups)
    metadata = {
        "rows": n,
        "components": len(sizes),
        "largest_component": int(max(sizes.values()) if sizes else 0),
        "singleton_components": int(sum(v == 1 for v in sizes.values())),
        "duplicate_caption_rows": int(n - len(set(norm_captions.tolist()))),
        "duplicate_image_rows": int(n - len(set(norm_images.tolist()))),
    }
    return np.asarray(groups, dtype="U32"), metadata


def load_verite_bundle(cfg: Config = CFG2) -> DatasetBundle:
    manifest = pd.read_csv(cfg.verite_manifest)
    image_emb = normalize_rows(
        np.asarray(
            np.load(cfg.verite_dir / "VERITE_clip_image_embeddings_ViTL14.npy", mmap_mode="r"),
            dtype=np.float32,
        )
    )
    text_emb = normalize_rows(
        np.asarray(
            np.load(cfg.verite_dir / "VERITE_clip_text_embeddings_ViTL14.npy", mmap_mode="r"),
            dtype=np.float32,
        )
    )

    if len(manifest) != len(image_emb) or len(manifest) != len(text_emb):
        raise RuntimeError(
            f"VERITE row mismatch: manifest={len(manifest)}, image={len(image_emb)}, text={len(text_emb)}"
        )

    row_ids = manifest["row_index"].astype(int).astype(str).to_numpy(dtype="U32")
    labels = manifest["label"].astype(str).to_numpy(dtype="U32")
    captions = manifest["caption"].fillna("").astype(str).to_numpy(dtype=object)
    image_paths = manifest["image_path"].fillna("").astype(str).to_numpy(dtype=object)
    groups, component_metadata = connected_component_groups(
        captions, image_paths, text_emb, image_emb
    )

    metadata = manifest.copy()
    metadata["normalized_caption"] = [normalize_identity_text(x) for x in captions]
    metadata["normalized_image_path"] = [
        normalize_identity_text(str(x).replace("\\", "/")) for x in image_paths
    ]
    metadata["component_group"] = groups
    metadata.attrs["component_metadata"] = component_metadata

    return DatasetBundle(
        dataset="VERITE",
        row_ids=row_ids,
        y_source=labels.copy(),
        labels_source=labels,
        text_emb=text_emb,
        image_emb=image_emb,
        evidence_emb=None,
        evidence_present=None,
        groups=groups,
        image_groups=groups.copy(),
        metadata=metadata,
    )


def _greedy_group_assignment(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
    attempts: int = 300,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Leakage-safe group split with approximate class stratification."""

    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups).astype(str)
    classes = np.unique(y)
    n_classes = int(classes.max()) + 1
    unique_groups = np.unique(groups)
    if len(unique_groups) < n_splits:
        raise RuntimeError(
            f"Only {len(unique_groups)} groups are available for {n_splits} folds"
        )

    group_indices: dict[str, np.ndarray] = {
        group: np.flatnonzero(groups == group) for group in unique_groups
    }
    group_counts = {
        group: np.bincount(y[idx], minlength=n_classes).astype(float)
        for group, idx in group_indices.items()
    }
    total_counts = np.bincount(y, minlength=n_classes).astype(float)
    target_counts = total_counts / n_splits
    target_size = len(y) / n_splits

    best_assignment: dict[str, int] | None = None
    best_score = float("inf")

    for attempt in range(attempts):
        rng = np.random.default_rng(seed + attempt * 7919)
        jitter = {g: float(rng.random()) for g in unique_groups}
        order = sorted(
            unique_groups,
            key=lambda g: (
                -len(group_indices[g]),
                -float(np.max(group_counts[g])),
                jitter[g],
            ),
        )

        fold_counts = np.zeros((n_splits, n_classes), dtype=float)
        fold_sizes = np.zeros(n_splits, dtype=float)
        assignment: dict[str, int] = {}

        # Seed every fold to avoid empty folds.
        for fold, group in enumerate(order[:n_splits]):
            assignment[group] = fold
            fold_counts[fold] += group_counts[group]
            fold_sizes[fold] += len(group_indices[group])

        for group in order[n_splits:]:
            candidate_scores = []
            for fold in range(n_splits):
                new_counts = fold_counts.copy()
                new_sizes = fold_sizes.copy()
                new_counts[fold] += group_counts[group]
                new_sizes[fold] += len(group_indices[group])

                class_cost = np.mean(
                    ((new_counts - target_counts[None, :]) / np.maximum(target_counts[None, :], 1.0)) ** 2
                )
                size_cost = np.mean(
                    ((new_sizes - target_size) / max(target_size, 1.0)) ** 2
                )
                candidate_scores.append(class_cost + 0.15 * size_cost)

            min_score = min(candidate_scores)
            tied = [i for i, value in enumerate(candidate_scores) if abs(value - min_score) < 1e-12]
            chosen = int(rng.choice(tied))
            assignment[group] = chosen
            fold_counts[chosen] += group_counts[group]
            fold_sizes[chosen] += len(group_indices[group])

        missing_penalty = 0.0
        for fold in range(n_splits):
            missing_penalty += 1000.0 * np.sum(fold_counts[fold] == 0)
        class_cost = np.mean(
            ((fold_counts - target_counts[None, :]) / np.maximum(target_counts[None, :], 1.0)) ** 2
        )
        size_cost = np.mean(
            ((fold_sizes - target_size) / max(target_size, 1.0)) ** 2
        )
        score = missing_penalty + class_cost + 0.15 * size_cost

        if score < best_score:
            best_score = score
            best_assignment = assignment

    if best_assignment is None:
        raise RuntimeError("Could not construct grouped folds")

    splits = []
    all_idx = np.arange(len(y))
    for fold in range(n_splits):
        test_groups = {g for g, assigned in best_assignment.items() if assigned == fold}
        test_mask = np.array([g in test_groups for g in groups], dtype=bool)
        test_idx = all_idx[test_mask]
        train_idx = all_idx[~test_mask]
        if len(test_idx) == 0 or len(train_idx) == 0:
            raise RuntimeError(f"Empty train/test fold {fold}")
        splits.append((train_idx, test_idx))
    return splits


def make_outer_splits(
    y: np.ndarray,
    groups: np.ndarray,
    task_name: str,
    cfg: Config = CFG2,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    splits = _greedy_group_assignment(y, groups, cfg.folds, cfg.seed)
    strategy = "ConnectedComponentGroupedGreedyCV"

    rows = []
    for fold, (train_idx, test_idx) in enumerate(splits):
        train_groups = set(groups[train_idx].astype(str))
        test_groups = set(groups[test_idx].astype(str))
        overlap = train_groups & test_groups
        if overlap:
            raise RuntimeError(f"Group leakage in fold {fold}: {len(overlap)} groups")
        for idx in test_idx:
            rows.append(
                {
                    "task": task_name,
                    "row_index": int(idx),
                    "fold": fold,
                    "label": int(y[idx]),
                    "group": str(groups[idx]),
                    "strategy": strategy,
                }
            )
    save_dataframe(pd.DataFrame(rows), cfg.splits_dir / f"{task_name}_folds.csv")
    return splits, strategy


def save_split_audit(
    bundle: DatasetBundle,
    splits: list[tuple[np.ndarray, np.ndarray]],
    task_name: str,
    cfg: Config,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for fold, (train_idx, test_idx) in enumerate(splits):
        train_groups = set(bundle.groups[train_idx].astype(str))
        test_groups = set(bundle.groups[test_idx].astype(str))
        row = {
            "task": task_name,
            "fold": fold,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "group_overlap": len(train_groups & test_groups),
        }
        if bundle.dataset == "VERITE":
            captions = bundle.metadata["normalized_caption"].astype(str).to_numpy()
            images = bundle.metadata["normalized_image_path"].astype(str).to_numpy()
            row["caption_overlap"] = len(set(captions[train_idx]) & set(captions[test_idx]))
            row["image_overlap"] = len(set(images[train_idx]) & set(images[test_idx]))
        rows.append(row)

    audit = pd.DataFrame(rows)
    save_dataframe(audit, cfg.splits_dir / f"{task_name}_leakage_audit.csv")
    return {
        "max_group_overlap": int(audit["group_overlap"].max()),
        "max_caption_overlap": int(audit.get("caption_overlap", pd.Series([0])).max()),
        "max_image_overlap": int(audit.get("image_overlap", pd.Series([0])).max()),
    }


def build_original_feature_sets(
    bundle: DatasetBundle,
    use_evidence: bool = True,
) -> dict[str, np.ndarray]:
    return {
        "text": build_text_features(bundle, use_evidence=use_evidence),
        "image": build_image_features(bundle),
        "similarity": build_similarity_features(bundle, use_evidence=use_evidence),
        "multi": build_multi_features(bundle, use_evidence=use_evidence),
        "cosine": cosine_rows(bundle.text_emb, bundle.image_emb).reshape(-1),
    }


def multi_features_for_targets(
    bundle: DatasetBundle,
    target_idx: np.ndarray,
    donor_idx: np.ndarray,
    use_evidence: bool = True,
) -> np.ndarray:
    text = normalize_rows(bundle.text_emb[target_idx])
    image = normalize_rows(bundle.image_emb[donor_idx])
    parts = [
        text,
    ]
    if bundle.evidence_emb is not None and use_evidence:
        evidence = normalize_rows(bundle.evidence_emb[target_idx])
        present = bundle.evidence_present[target_idx].reshape(-1, 1).astype(np.float32)
        parts = [
            text,
            evidence,
            np.abs(text - evidence),
            text * evidence,
            cosine_rows(text, evidence),
            present,
        ]
    parts.extend(
        [
            image,
            np.abs(text - image),
            text * image,
            cosine_rows(text, image),
        ]
    )
    if bundle.evidence_emb is not None and use_evidence:
        evidence = normalize_rows(bundle.evidence_emb[target_idx])
        parts.extend(
            [
                np.abs(evidence - image),
                evidence * image,
                cosine_rows(evidence, image),
            ]
        )
    return np.hstack(parts).astype(np.float32)


def similarity_for_targets(
    bundle: DatasetBundle,
    target_idx: np.ndarray,
    donor_idx: np.ndarray,
    use_evidence: bool = True,
) -> np.ndarray:
    text = normalize_rows(bundle.text_emb[target_idx])
    image = normalize_rows(bundle.image_emb[donor_idx])
    diff = text - image
    features = [
        cosine_rows(text, image),
        np.mean(np.abs(diff), axis=1, keepdims=True),
        np.linalg.norm(diff, axis=1, keepdims=True),
        np.sum(text * image, axis=1, keepdims=True),
    ]
    if bundle.evidence_emb is not None and use_evidence:
        evidence = normalize_rows(bundle.evidence_emb[target_idx])
        features.extend([cosine_rows(evidence, image), cosine_rows(text, evidence)])
    return np.hstack(features).astype(np.float32)


def donor_indices_for_targets(
    bundle: DatasetBundle,
    target_idx: np.ndarray,
    donor_pool: np.ndarray,
    mode: str,
    seed: int,
) -> np.ndarray:
    target_idx = np.asarray(target_idx, dtype=int)
    donor_pool = np.asarray(donor_pool, dtype=int)
    rng = np.random.default_rng(seed)
    result = np.empty(len(target_idx), dtype=int)
    donor_text = normalize_rows(bundle.text_emb[donor_pool])

    for pos, target in enumerate(target_idx):
        valid_mask = (
            (bundle.groups[donor_pool] != bundle.groups[target])
            & (bundle.image_groups[donor_pool] != bundle.image_groups[target])
            & (donor_pool != target)
        )
        candidates = donor_pool[valid_mask]
        if len(candidates) == 0:
            candidates = donor_pool[donor_pool != target]
        if len(candidates) == 0:
            candidates = donor_pool

        if mode == "random":
            result[pos] = int(rng.choice(candidates))
        elif mode == "hard":
            target_vec = normalize_rows(bundle.text_emb[target].reshape(1, -1))[0]
            candidate_positions = np.flatnonzero(np.isin(donor_pool, candidates))
            scores = donor_text[candidate_positions] @ target_vec
            result[pos] = int(donor_pool[candidate_positions[int(np.argmax(scores))]])
        else:
            raise ValueError(f"Unknown donor mode: {mode}")
    return result


def probability_margin(probs: np.ndarray) -> np.ndarray:
    if probs.shape[1] == 2:
        return np.abs(probs[:, 1] - probs[:, 0])
    sorted_probs = np.sort(probs, axis=1)
    return sorted_probs[:, -1] - sorted_probs[:, -2]


def optimize_binary_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    positive_index: int = 1,
) -> float:
    scores = np.asarray(probs[:, positive_index], dtype=float)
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
        elif abs(score - best_score) <= 1e-12 and abs(threshold - 0.5) < abs(best_threshold - 0.5):
            best_threshold = float(threshold)
    return best_threshold


def labels_from_probs(
    probs: np.ndarray,
    task: TaskSpec,
    decision_threshold: float | None = None,
) -> np.ndarray:
    if task.n_classes == 2:
        threshold = 0.5 if decision_threshold is None else float(decision_threshold)
        positive = 1 if task.positive_class_index is None else task.positive_class_index
        if positive != 1:
            raise RuntimeError("Corrected pipeline expects binary positive class index 1")
        return (probs[:, positive] >= threshold).astype(int)
    return probs.argmax(axis=1)


def build_gate_features(
    p_text: np.ndarray,
    p_multi: np.ndarray,
    p_hard: np.ndarray,
    cosine: np.ndarray,
    include_lift: bool = True,
    include_counterfactual: bool = True,
) -> np.ndarray:
    """Non-redundant gate features so the lift ablation is meaningful."""

    n_classes = p_text.shape[1]
    text_pred = p_text.argmax(axis=1)
    multi_pred = p_multi.argmax(axis=1)
    text_one_hot = np.eye(n_classes, dtype=np.float32)[text_pred]
    multi_one_hot = np.eye(n_classes, dtype=np.float32)[multi_pred]

    parts = [
        p_text.max(axis=1, keepdims=True),
        p_multi.max(axis=1, keepdims=True),
        probability_margin(p_text).reshape(-1, 1),
        probability_margin(p_multi).reshape(-1, 1),
        entropy(p_text).reshape(-1, 1),
        entropy(p_multi).reshape(-1, 1),
        (text_pred != multi_pred).astype(np.float32).reshape(-1, 1),
        cosine.reshape(-1, 1),
        text_one_hot,
        multi_one_hot,
    ]
    if include_lift:
        lift = p_multi - p_text
        parts.extend(
            [
                lift,
                np.mean(np.abs(lift), axis=1, keepdims=True),
                np.max(lift, axis=1, keepdims=True),
            ]
        )
    if include_counterfactual:
        sensitivity = np.abs(p_multi - p_hard)
        parts.extend(
            [
                sensitivity,
                np.mean(sensitivity, axis=1, keepdims=True),
                np.max(sensitivity, axis=1, keepdims=True),
            ]
        )
    return np.hstack(parts).astype(np.float32)


def optimize_fallback_threshold_v2(
    risk: np.ndarray,
    y: np.ndarray,
    pred_text: np.ndarray,
    pred_multi: np.ndarray,
) -> float:
    candidates = np.unique(
        np.concatenate(
            [
                np.quantile(risk, np.linspace(0.0, 1.0, 101)),
                np.array([risk.min() - 1e-9, risk.max() + 1e-9]),
            ]
        )
    )
    best_threshold = float(risk.max() + 1e-9)
    best_score = -np.inf
    for threshold in candidates:
        pred = np.where(risk >= threshold, pred_text, pred_multi)
        score = f1_score(y, pred, average="macro", zero_division=0)
        if score > best_score + 1e-12:
            best_score = score
            best_threshold = float(threshold)
        elif abs(score - best_score) <= 1e-12 and threshold > best_threshold:
            # Conservative tie break: less fallback.
            best_threshold = float(threshold)
    return best_threshold


@dataclass
class SimpleArtifactV2:
    model: Pipeline
    calibrator: ScoreCalibrator
    decision_threshold: float | None
    p_oof: np.ndarray


@dataclass
class FoldArtifactsV2:
    text_model: Pipeline
    multi_model: Pipeline
    text_calibrator: ScoreCalibrator
    multi_calibrator: ScoreCalibrator
    gate: RiskGate
    fallback_threshold: float
    text_decision_threshold: float | None
    multi_decision_threshold: float | None
    trust_decision_threshold: float | None
    p_text_oof: np.ndarray
    p_multi_oof: np.ndarray
    p_hard_oof: np.ndarray
    raw_text_oof: np.ndarray
    raw_multi_oof: np.ndarray
    raw_hard_oof: np.ndarray
    risk_oof: np.ndarray


def make_inner_group_splits_v2(
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    requested: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_groups = np.unique(groups)
    n_splits = min(requested, len(unique_groups))
    if n_splits < 2:
        return make_inner_splits(y, seed, requested)
    try:
        return _greedy_group_assignment(y, groups, n_splits, seed, attempts=120)
    except Exception:
        return make_inner_splits(y, seed, requested)


def _oof_raw_scores(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    task: TaskSpec,
    seed: int,
) -> np.ndarray:
    score_dim = 1 if task.n_classes == 2 else task.n_classes
    raw_oof = np.zeros((len(y), score_dim), dtype=np.float64)
    for inner_fold, (inner_train, inner_val) in enumerate(
        make_inner_group_splits_v2(y, groups, seed, CFG2.inner_folds)
    ):
        model = make_base_model(seed + inner_fold)
        model.fit(x[inner_train], y[inner_train])
        raw_oof[inner_val] = decision_scores(model, x[inner_val], task.n_classes)
    return raw_oof


def train_simple_artifact_v2(
    x_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    task: TaskSpec,
    seed: int,
) -> SimpleArtifactV2:
    raw_oof = _oof_raw_scores(x_train, y_train, groups_train, task, seed)
    calibrator = ScoreCalibrator(task.n_classes, seed + 100).fit(raw_oof, y_train)
    p_oof = calibrator.predict_proba(raw_oof)
    threshold = (
        optimize_binary_threshold(y_train, p_oof, task.positive_class_index or 1)
        if task.n_classes == 2
        else None
    )
    model = make_base_model(seed + 200)
    model.fit(x_train, y_train)
    return SimpleArtifactV2(model, calibrator, threshold, p_oof)


def predict_simple_artifact_v2(
    artifact: SimpleArtifactV2,
    x_test: np.ndarray,
    task: TaskSpec,
) -> np.ndarray:
    raw = decision_scores(artifact.model, x_test, task.n_classes)
    return artifact.calibrator.predict_proba(raw)


def train_fold_artifacts_v2(
    x_text_train: np.ndarray,
    x_multi_train: np.ndarray,
    x_hard_train: np.ndarray,
    cosine_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    task: TaskSpec,
    seed: int,
    include_lift: bool = True,
    include_counterfactual: bool = True,
    calibrated: bool = True,
) -> FoldArtifactsV2:
    n = len(y_train)
    score_dim = 1 if task.n_classes == 2 else task.n_classes
    raw_text_oof = np.zeros((n, score_dim), dtype=np.float64)
    raw_multi_oof = np.zeros((n, score_dim), dtype=np.float64)
    raw_hard_oof = np.zeros((n, score_dim), dtype=np.float64)

    for inner_fold, (inner_train, inner_val) in enumerate(
        make_inner_group_splits_v2(y_train, groups_train, seed, CFG2.inner_folds)
    ):
        text_model = make_base_model(seed + inner_fold)
        multi_model = make_base_model(seed + 100 + inner_fold)
        text_model.fit(x_text_train[inner_train], y_train[inner_train])
        multi_model.fit(x_multi_train[inner_train], y_train[inner_train])
        raw_text_oof[inner_val] = decision_scores(
            text_model, x_text_train[inner_val], task.n_classes
        )
        raw_multi_oof[inner_val] = decision_scores(
            multi_model, x_multi_train[inner_val], task.n_classes
        )
        raw_hard_oof[inner_val] = decision_scores(
            multi_model, x_hard_train[inner_val], task.n_classes
        )

    text_calibrator = ScoreCalibrator(task.n_classes, seed + 200).fit(
        raw_text_oof, y_train
    )
    multi_calibrator = ScoreCalibrator(task.n_classes, seed + 300).fit(
        raw_multi_oof, y_train
    )

    if calibrated:
        p_text_oof = text_calibrator.predict_proba(raw_text_oof)
        p_multi_oof = multi_calibrator.predict_proba(raw_multi_oof)
        p_hard_oof = multi_calibrator.predict_proba(raw_hard_oof)
    else:
        p_text_oof = raw_scores_to_probs(raw_text_oof, task.n_classes)
        p_multi_oof = raw_scores_to_probs(raw_multi_oof, task.n_classes)
        p_hard_oof = raw_scores_to_probs(raw_hard_oof, task.n_classes)

    text_threshold = (
        optimize_binary_threshold(y_train, p_text_oof, task.positive_class_index or 1)
        if task.n_classes == 2
        else None
    )
    multi_threshold = (
        optimize_binary_threshold(y_train, p_multi_oof, task.positive_class_index or 1)
        if task.n_classes == 2
        else None
    )
    pred_text_oof = labels_from_probs(p_text_oof, task, text_threshold)
    pred_multi_oof = labels_from_probs(p_multi_oof, task, multi_threshold)

    gate_features = build_gate_features(
        p_text_oof,
        p_multi_oof,
        p_hard_oof,
        cosine_train,
        include_lift=include_lift,
        include_counterfactual=include_counterfactual,
    )
    # Gate learns whether falling back to text is beneficial, not merely whether multimodal is wrong.
    fallback_benefit = (
        (pred_multi_oof != y_train) & (pred_text_oof == y_train)
    ).astype(int)
    gate = RiskGate(seed + 400).fit(gate_features, fallback_benefit)
    risk_oof = gate.predict_risk(gate_features)
    fallback_threshold = optimize_fallback_threshold_v2(
        risk_oof, y_train, pred_text_oof, pred_multi_oof
    )
    fallback_oof = risk_oof >= fallback_threshold
    p_trust_oof = p_multi_oof.copy()
    p_trust_oof[fallback_oof] = p_text_oof[fallback_oof]
    trust_threshold = (
        optimize_binary_threshold(y_train, p_trust_oof, task.positive_class_index or 1)
        if task.n_classes == 2
        else None
    )

    text_model_full = make_base_model(seed + 500)
    multi_model_full = make_base_model(seed + 600)
    text_model_full.fit(x_text_train, y_train)
    multi_model_full.fit(x_multi_train, y_train)

    return FoldArtifactsV2(
        text_model=text_model_full,
        multi_model=multi_model_full,
        text_calibrator=text_calibrator,
        multi_calibrator=multi_calibrator,
        gate=gate,
        fallback_threshold=fallback_threshold,
        text_decision_threshold=text_threshold,
        multi_decision_threshold=multi_threshold,
        trust_decision_threshold=trust_threshold,
        p_text_oof=p_text_oof,
        p_multi_oof=p_multi_oof,
        p_hard_oof=p_hard_oof,
        raw_text_oof=raw_text_oof,
        raw_multi_oof=raw_multi_oof,
        raw_hard_oof=raw_hard_oof,
        risk_oof=risk_oof,
    )


def predict_with_artifacts_v2(
    artifacts: FoldArtifactsV2,
    x_text: np.ndarray,
    x_multi: np.ndarray,
    x_hard_for_gate: np.ndarray,
    cosine: np.ndarray,
    task: TaskSpec,
    include_lift: bool = True,
    include_counterfactual: bool = True,
    calibrated: bool = True,
) -> dict[str, np.ndarray]:
    raw_text = decision_scores(artifacts.text_model, x_text, task.n_classes)
    raw_multi = decision_scores(artifacts.multi_model, x_multi, task.n_classes)
    raw_hard = decision_scores(artifacts.multi_model, x_hard_for_gate, task.n_classes)

    if calibrated:
        p_text = artifacts.text_calibrator.predict_proba(raw_text)
        p_multi = artifacts.multi_calibrator.predict_proba(raw_multi)
        p_hard = artifacts.multi_calibrator.predict_proba(raw_hard)
    else:
        p_text = raw_scores_to_probs(raw_text, task.n_classes)
        p_multi = raw_scores_to_probs(raw_multi, task.n_classes)
        p_hard = raw_scores_to_probs(raw_hard, task.n_classes)

    gate_features = build_gate_features(
        p_text,
        p_multi,
        p_hard,
        cosine,
        include_lift=include_lift,
        include_counterfactual=include_counterfactual,
    )
    risk = artifacts.gate.predict_risk(gate_features)
    fallback = risk >= artifacts.fallback_threshold
    p_trust = p_multi.copy()
    p_trust[fallback] = p_text[fallback]
    return {
        "raw_text": raw_text,
        "raw_multi": raw_multi,
        "raw_hard": raw_hard,
        "p_text": p_text,
        "p_multi": p_multi,
        "p_hard": p_hard,
        "risk": risk,
        "p_trust": p_trust,
        "fallback_mask": fallback.astype(np.int8),
    }


def compute_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    task: TaskSpec,
    risk: np.ndarray | None = None,
    p_text: np.ndarray | None = None,
    p_multi: np.ndarray | None = None,
    decision_threshold: float | None = None,
    include_lift_metrics: bool = False,
) -> dict[str, float]:
    pred = labels_from_probs(probs, task, decision_threshold)
    precision, recall, f1_per_class, support = precision_recall_fscore_support(
        y_true,
        pred,
        labels=np.arange(task.n_classes),
        zero_division=0,
    )
    result: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "ece": expected_calibration_error(y_true, probs),
        "log_loss": float(log_loss(y_true, probs, labels=np.arange(task.n_classes))),
        "decision_threshold": float(decision_threshold) if decision_threshold is not None else float("nan"),
    }
    for idx, name in enumerate(task.class_names):
        safe_name = name.replace("-", "_").replace(" ", "_")
        result[f"precision_{safe_name}"] = float(precision[idx])
        result[f"recall_{safe_name}"] = float(recall[idx])
        result[f"f1_{safe_name}"] = float(f1_per_class[idx])
        result[f"support_{safe_name}"] = float(support[idx])

    if task.n_classes == 2 and task.positive_class_index is not None:
        positive = task.positive_class_index
        target = (y_true == positive).astype(int)
        result["pr_auc_positive"] = safe_average_precision(target, probs[:, positive])
        result["roc_auc_positive"] = safe_roc_auc(target, probs[:, positive])
        result["brier"] = float(brier_score_loss(target, probs[:, positive]))

    if risk is None:
        risk = 1.0 - probs.max(axis=1)
    error_target = (pred != y_true).astype(int)
    result["error_detection_auroc"] = safe_roc_auc(error_target, risk)
    result["aurc"] = aurc(y_true, pred, risk)
    result["selective_error_80"] = selective_error_at_coverage(y_true, pred, risk, 0.80)
    result["selective_error_90"] = selective_error_at_coverage(y_true, pred, risk, 0.90)

    if (
        include_lift_metrics
        and task.n_classes == 2
        and task.trusted_class_index is not None
        and task.harmful_class_index is not None
        and p_text is not None
    ):
        lift = probs[:, task.trusted_class_index] - p_text[:, task.trusted_class_index]
        harmful_mask = y_true == task.harmful_class_index
        if np.any(harmful_mask):
            harmful_lift = lift[harmful_mask]
            result["mean_harmful_lift"] = float(np.mean(harmful_lift))
            result["median_harmful_lift"] = float(np.median(harmful_lift))
            result["false_reassurance_rate_gt_0"] = float(np.mean(harmful_lift > 0.0))
            result["false_reassurance_rate_gt_0_1"] = float(np.mean(harmful_lift > 0.1))
    return result


def prediction_rows(
    task: TaskSpec,
    fold: int,
    method: str,
    condition: str,
    row_ids: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
    risk: np.ndarray | None = None,
    decision_threshold: float | None = None,
    p_text: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    pred = labels_from_probs(probs, task, decision_threshold)
    rows = []
    for idx in range(len(y_true)):
        row = {
            "task": task.name,
            "dataset": task.dataset,
            "fold": fold,
            "method": method,
            "condition": condition,
            "row_id": str(row_ids[idx]),
            "y_true": int(y_true[idx]),
            "y_pred": int(pred[idx]),
            "risk": float(risk[idx]) if risk is not None else float(1.0 - probs[idx].max()),
            "decision_threshold": float(decision_threshold) if decision_threshold is not None else float("nan"),
        }
        for cls_idx, cls_name in enumerate(task.class_names):
            row[f"p_{cls_name}"] = float(probs[idx, cls_idx])
        if p_text is not None and task.trusted_class_index is not None:
            row["trusted_class_lift"] = float(
                probs[idx, task.trusted_class_index] - p_text[idx, task.trusted_class_index]
            )
        rows.append(row)
    return rows


def fit_gate_variant_v2(
    artifacts: FoldArtifactsV2,
    y_train: np.ndarray,
    cosine_train: np.ndarray,
    x_text_test: np.ndarray,
    x_multi_test: np.ndarray,
    x_hard_test: np.ndarray,
    cosine_test: np.ndarray,
    task: TaskSpec,
    seed: int,
    include_lift: bool,
    include_counterfactual: bool,
    calibrated: bool,
) -> dict[str, Any]:
    if calibrated:
        p_text_oof = artifacts.text_calibrator.predict_proba(artifacts.raw_text_oof)
        p_multi_oof = artifacts.multi_calibrator.predict_proba(artifacts.raw_multi_oof)
        p_hard_oof = artifacts.multi_calibrator.predict_proba(artifacts.raw_hard_oof)
    else:
        p_text_oof = raw_scores_to_probs(artifacts.raw_text_oof, task.n_classes)
        p_multi_oof = raw_scores_to_probs(artifacts.raw_multi_oof, task.n_classes)
        p_hard_oof = raw_scores_to_probs(artifacts.raw_hard_oof, task.n_classes)

    text_threshold = (
        optimize_binary_threshold(y_train, p_text_oof, task.positive_class_index or 1)
        if task.n_classes == 2
        else None
    )
    multi_threshold = (
        optimize_binary_threshold(y_train, p_multi_oof, task.positive_class_index or 1)
        if task.n_classes == 2
        else None
    )
    pred_text_oof = labels_from_probs(p_text_oof, task, text_threshold)
    pred_multi_oof = labels_from_probs(p_multi_oof, task, multi_threshold)

    train_gate_features = build_gate_features(
        p_text_oof,
        p_multi_oof,
        p_hard_oof,
        cosine_train,
        include_lift=include_lift,
        include_counterfactual=include_counterfactual,
    )
    fallback_benefit = (
        (pred_multi_oof != y_train) & (pred_text_oof == y_train)
    ).astype(int)
    gate = RiskGate(seed).fit(train_gate_features, fallback_benefit)
    risk_oof = gate.predict_risk(train_gate_features)
    fallback_threshold = optimize_fallback_threshold_v2(
        risk_oof, y_train, pred_text_oof, pred_multi_oof
    )
    fallback_oof = risk_oof >= fallback_threshold
    p_trust_oof = p_multi_oof.copy()
    p_trust_oof[fallback_oof] = p_text_oof[fallback_oof]
    trust_threshold = (
        optimize_binary_threshold(y_train, p_trust_oof, task.positive_class_index or 1)
        if task.n_classes == 2
        else None
    )

    raw_text_test = decision_scores(artifacts.text_model, x_text_test, task.n_classes)
    raw_multi_test = decision_scores(artifacts.multi_model, x_multi_test, task.n_classes)
    raw_hard_test = decision_scores(artifacts.multi_model, x_hard_test, task.n_classes)
    if calibrated:
        p_text_test = artifacts.text_calibrator.predict_proba(raw_text_test)
        p_multi_test = artifacts.multi_calibrator.predict_proba(raw_multi_test)
        p_hard_test = artifacts.multi_calibrator.predict_proba(raw_hard_test)
    else:
        p_text_test = raw_scores_to_probs(raw_text_test, task.n_classes)
        p_multi_test = raw_scores_to_probs(raw_multi_test, task.n_classes)
        p_hard_test = raw_scores_to_probs(raw_hard_test, task.n_classes)

    test_gate_features = build_gate_features(
        p_text_test,
        p_multi_test,
        p_hard_test,
        cosine_test,
        include_lift=include_lift,
        include_counterfactual=include_counterfactual,
    )
    risk_test = gate.predict_risk(test_gate_features)
    fallback = risk_test >= fallback_threshold
    p_trust_test = p_multi_test.copy()
    p_trust_test[fallback] = p_text_test[fallback]

    return {
        "p_text": p_text_test,
        "p_multi": p_multi_test,
        "p_hard": p_hard_test,
        "p_trust": p_trust_test,
        "risk": risk_test,
        "fallback": fallback,
        "fallback_threshold": fallback_threshold,
        "decision_threshold": trust_threshold,
    }


def _metric_row(
    task: TaskSpec,
    fold: int,
    method: str,
    condition: str,
    y_test: np.ndarray,
    probs: np.ndarray,
    n_train: int,
    risk: np.ndarray | None,
    decision_threshold: float | None,
    p_text: np.ndarray | None = None,
    include_lift_metrics: bool = False,
    fallback_threshold: float | None = None,
    fallback_rate: float | None = None,
) -> dict[str, Any]:
    metrics = compute_metrics(
        y_test,
        probs,
        task,
        risk=risk,
        p_text=p_text,
        decision_threshold=decision_threshold,
        include_lift_metrics=include_lift_metrics,
    )
    metrics.update(
        {
            "dataset": task.dataset,
            "task": task.name,
            "fold": fold,
            "method": method,
            "condition": condition,
            "n_train": n_train,
            "n_test": len(y_test),
            "gate_threshold": float(fallback_threshold) if fallback_threshold is not None else float("nan"),
            "fallback_rate": float(fallback_rate) if fallback_rate is not None else float("nan"),
        }
    )
    return metrics


def evaluate_task_v2(
    bundle: DatasetBundle,
    task: TaskSpec,
    cfg: Config,
    splits: list[tuple[np.ndarray, np.ndarray]],
    split_strategy: str,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    y = encode_task_labels(bundle, task)
    features = build_original_feature_sets(bundle, use_evidence=True)
    leakage_audit = save_split_audit(bundle, splits, task.name, cfg)

    main_metrics: list[dict[str, Any]] = []
    ablation_metrics: list[dict[str, Any]] = []
    counterfactual_metrics: list[dict[str, Any]] = []
    main_predictions: list[dict[str, Any]] = []
    ablation_predictions: list[dict[str, Any]] = []
    counterfactual_predictions: list[dict[str, Any]] = []

    task_metadata = {
        "task": task.name,
        "dataset": task.dataset,
        "rows": int(len(y)),
        "class_distribution": class_distribution(y),
        "split_strategy": split_strategy,
        "leakage_audit": leakage_audit,
        "feature_dimensions": {
            key: int(value.shape[1])
            for key, value in features.items()
            if isinstance(value, np.ndarray) and value.ndim == 2
        },
    }
    if bundle.dataset == "VERITE":
        task_metadata["connected_components"] = bundle.metadata.attrs.get(
            "component_metadata", {}
        )

    for fold, (train_idx, test_idx) in enumerate(splits):
        fold_seed = cfg.seed + fold * 1000 + sum(ord(ch) for ch in task.name)
        log(
            f"CORRECTED Task={task.name} fold={fold + 1}/{cfg.folds} "
            f"train={len(train_idx)} test={len(test_idx)}"
        )
        y_train, y_test = y[train_idx], y[test_idx]

        # Counterfactual donors for the training gate stay inside outer-train.
        hard_train_donors = donor_indices_for_targets(
            bundle, train_idx, train_idx, "hard", fold_seed + 11
        )
        x_hard_train = multi_features_for_targets(
            bundle, train_idx, hard_train_donors, use_evidence=True
        )

        # Test swaps use only images from outer-train, preventing test-set transduction.
        hard_test_donors = donor_indices_for_targets(
            bundle, test_idx, train_idx, "hard", fold_seed + 12
        )
        random_test_donors = donor_indices_for_targets(
            bundle, test_idx, train_idx, "random", fold_seed + 13
        )
        x_hard_test = multi_features_for_targets(
            bundle, test_idx, hard_test_donors, use_evidence=True
        )
        x_random_test = multi_features_for_targets(
            bundle, test_idx, random_test_donors, use_evidence=True
        )
        cosine_hard_test = cosine_rows(
            bundle.text_emb[test_idx], bundle.image_emb[hard_test_donors]
        ).reshape(-1)
        cosine_random_test = cosine_rows(
            bundle.text_emb[test_idx], bundle.image_emb[random_test_donors]
        ).reshape(-1)

        artifacts = train_fold_artifacts_v2(
            features["text"][train_idx],
            features["multi"][train_idx],
            x_hard_train,
            features["cosine"][train_idx],
            y_train,
            bundle.groups[train_idx],
            task,
            fold_seed,
            include_lift=True,
            include_counterfactual=True,
            calibrated=True,
        )
        pred = predict_with_artifacts_v2(
            artifacts,
            features["text"][test_idx],
            features["multi"][test_idx],
            x_hard_test,
            features["cosine"][test_idx],
            task,
            include_lift=True,
            include_counterfactual=True,
            calibrated=True,
        )

        image_artifact = train_simple_artifact_v2(
            features["image"][train_idx], y_train, bundle.groups[train_idx], task, fold_seed + 20
        )
        similarity_artifact = train_simple_artifact_v2(
            features["similarity"][train_idx], y_train, bundle.groups[train_idx], task, fold_seed + 30
        )
        p_image = predict_simple_artifact_v2(
            image_artifact, features["image"][test_idx], task
        )
        p_similarity = predict_simple_artifact_v2(
            similarity_artifact, features["similarity"][test_idx], task
        )
        p_majority = majority_probs(y_train, len(test_idx), task.n_classes)

        method_payloads = {
            "majority": (p_majority, None, None, False),
            "text_only": (
                pred["p_text"],
                None,
                artifacts.text_decision_threshold,
                False,
            ),
            "image_only": (
                p_image,
                None,
                image_artifact.decision_threshold,
                False,
            ),
            "similarity_only": (
                p_similarity,
                None,
                similarity_artifact.decision_threshold,
                False,
            ),
            "early_fusion": (
                pred["p_multi"],
                1.0 - pred["p_multi"].max(axis=1),
                artifacts.multi_decision_threshold,
                task.n_classes == 2,
            ),
            "trustlift": (
                pred["p_trust"],
                pred["risk"],
                artifacts.trust_decision_threshold,
                task.n_classes == 2,
            ),
        }

        for method, (probs, risk, threshold, lift_metrics) in method_payloads.items():
            fallback_rate = (
                float(pred["fallback_mask"].mean()) if method == "trustlift" else None
            )
            row = _metric_row(
                task,
                fold,
                method,
                "original",
                y_test,
                probs,
                len(train_idx),
                risk,
                threshold,
                p_text=pred["p_text"] if lift_metrics else None,
                include_lift_metrics=lift_metrics,
                fallback_threshold=(
                    artifacts.fallback_threshold if method == "trustlift" else None
                ),
                fallback_rate=fallback_rate,
            )
            main_metrics.append(row)
            main_predictions.extend(
                prediction_rows(
                    task,
                    fold,
                    method,
                    "original",
                    bundle.row_ids[test_idx],
                    y_test,
                    probs,
                    risk,
                    threshold,
                    p_text=pred["p_text"] if lift_metrics else None,
                )
            )

        for condition, include_lift, include_cf, calibrated in (
            ("no_lift", False, True, True),
            ("no_counterfactual", True, False, True),
            ("no_calibration", True, True, False),
        ):
            variant = fit_gate_variant_v2(
                artifacts,
                y_train,
                features["cosine"][train_idx],
                features["text"][test_idx],
                features["multi"][test_idx],
                x_hard_test,
                features["cosine"][test_idx],
                task,
                fold_seed + 700 + len(ablation_metrics),
                include_lift,
                include_cf,
                calibrated,
            )
            row = _metric_row(
                task,
                fold,
                "trustlift",
                condition,
                y_test,
                variant["p_trust"],
                len(train_idx),
                variant["risk"],
                variant["decision_threshold"],
                p_text=variant["p_text"] if task.n_classes == 2 else None,
                include_lift_metrics=task.n_classes == 2,
                fallback_threshold=variant["fallback_threshold"],
                fallback_rate=float(variant["fallback"].mean()),
            )
            ablation_metrics.append(row)
            ablation_predictions.extend(
                prediction_rows(
                    task,
                    fold,
                    "trustlift",
                    condition,
                    bundle.row_ids[test_idx],
                    y_test,
                    variant["p_trust"],
                    variant["risk"],
                    variant["decision_threshold"],
                    p_text=variant["p_text"] if task.n_classes == 2 else None,
                )
            )

        if task.name in {"verite_binary", "averimatec_binary"}:
            for condition, x_cf, cosine_cf in (
                ("random_swap", x_random_test, cosine_random_test),
                ("hard_swap", x_hard_test, cosine_hard_test),
            ):
                raw_cf = decision_scores(artifacts.multi_model, x_cf, task.n_classes)
                p_cf = artifacts.multi_calibrator.predict_proba(raw_cf)
                # Counterfactual sensitivity compares the perturbed pair with its original pair.
                gate_cf = build_gate_features(
                    pred["p_text"],
                    p_cf,
                    pred["p_multi"],
                    cosine_cf,
                    include_lift=True,
                    include_counterfactual=True,
                )
                risk_cf = artifacts.gate.predict_risk(gate_cf)
                fallback_cf = risk_cf >= artifacts.fallback_threshold
                p_cf_trust = p_cf.copy()
                p_cf_trust[fallback_cf] = pred["p_text"][fallback_cf]

                cf_payloads = (
                    (
                        "early_fusion",
                        p_cf,
                        1.0 - p_cf.max(axis=1),
                        artifacts.multi_decision_threshold,
                        None,
                    ),
                    (
                        "trustlift",
                        p_cf_trust,
                        risk_cf,
                        artifacts.trust_decision_threshold,
                        float(fallback_cf.mean()),
                    ),
                )
                for method, probs_cf, risk_method, threshold, fallback_rate in cf_payloads:
                    row = _metric_row(
                        task,
                        fold,
                        method,
                        condition,
                        y_test,
                        probs_cf,
                        len(train_idx),
                        risk_method,
                        threshold,
                        p_text=pred["p_text"],
                        include_lift_metrics=True,
                        fallback_threshold=(
                            artifacts.fallback_threshold if method == "trustlift" else None
                        ),
                        fallback_rate=fallback_rate,
                    )
                    counterfactual_metrics.append(row)
                    counterfactual_predictions.extend(
                        prediction_rows(
                            task,
                            fold,
                            method,
                            condition,
                            bundle.row_ids[test_idx],
                            y_test,
                            probs_cf,
                            risk_method,
                            threshold,
                            p_text=pred["p_text"],
                        )
                    )

    return (
        main_metrics,
        ablation_metrics,
        counterfactual_metrics,
        main_predictions,
        ablation_predictions,
        counterfactual_predictions,
        task_metadata,
    )


def evaluate_no_evidence_ablation_v2(
    bundle: DatasetBundle,
    task: TaskSpec,
    cfg: Config,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    y = encode_task_labels(bundle, task)
    features = build_original_feature_sets(bundle, use_evidence=False)
    metrics_rows: list[dict[str, Any]] = []
    prediction_output: list[dict[str, Any]] = []

    for fold, (train_idx, test_idx) in enumerate(splits):
        log(f"CORRECTED no_evidence fold={fold + 1}/{cfg.folds} train={len(train_idx)} test={len(test_idx)}")
        fold_seed = cfg.seed + fold * 1000 + 9000
        y_train, y_test = y[train_idx], y[test_idx]
        hard_train_donors = donor_indices_for_targets(
            bundle, train_idx, train_idx, "hard", fold_seed + 1
        )
        hard_test_donors = donor_indices_for_targets(
            bundle, test_idx, train_idx, "hard", fold_seed + 2
        )
        x_hard_train = multi_features_for_targets(
            bundle, train_idx, hard_train_donors, use_evidence=False
        )
        x_hard_test = multi_features_for_targets(
            bundle, test_idx, hard_test_donors, use_evidence=False
        )

        artifacts = train_fold_artifacts_v2(
            features["text"][train_idx],
            features["multi"][train_idx],
            x_hard_train,
            features["cosine"][train_idx],
            y_train,
            bundle.groups[train_idx],
            task,
            fold_seed,
            include_lift=True,
            include_counterfactual=True,
            calibrated=True,
        )
        pred = predict_with_artifacts_v2(
            artifacts,
            features["text"][test_idx],
            features["multi"][test_idx],
            x_hard_test,
            features["cosine"][test_idx],
            task,
            include_lift=True,
            include_counterfactual=True,
            calibrated=True,
        )
        metrics_rows.append(
            _metric_row(
                task,
                fold,
                "trustlift",
                "no_evidence",
                y_test,
                pred["p_trust"],
                len(train_idx),
                pred["risk"],
                artifacts.trust_decision_threshold,
                p_text=pred["p_text"],
                include_lift_metrics=True,
                fallback_threshold=artifacts.fallback_threshold,
                fallback_rate=float(pred["fallback_mask"].mean()),
            )
        )
        prediction_output.extend(
            prediction_rows(
                task,
                fold,
                "trustlift",
                "no_evidence",
                bundle.row_ids[test_idx],
                y_test,
                pred["p_trust"],
                pred["risk"],
                artifacts.trust_decision_threshold,
                p_text=pred["p_text"],
            )
        )
    return metrics_rows, prediction_output


def build_averimatec_refuted_audit(
    main_predictions: pd.DataFrame,
    counterfactual_predictions: pd.DataFrame,
    cfg: Config,
) -> None:
    frames = []
    for df in (main_predictions, counterfactual_predictions):
        if df.empty:
            continue
        subset = df[
            (df["dataset"] == "AVerImaTeC")
            & (df["task"] == "averimatec_binary")
            & (df["method"].isin(["early_fusion", "trustlift"]))
            & (df["y_true"] == 0)
        ].copy()
        if not subset.empty and "trusted_class_lift" in subset:
            frames.append(subset)
    if not frames:
        return
    data = pd.concat(frames, ignore_index=True)
    audit = (
        data.groupby(["method", "condition"], as_index=False)
        .agg(
            n_refuted=("row_id", "count"),
            mean_harmful_lift=("trusted_class_lift", "mean"),
            median_harmful_lift=("trusted_class_lift", "median"),
            false_reassurance_rate_gt_0=(
                "trusted_class_lift",
                lambda x: float(np.mean(np.asarray(x) > 0.0)),
            ),
            false_reassurance_rate_gt_0_1=(
                "trusted_class_lift",
                lambda x: float(np.mean(np.asarray(x) > 0.1)),
            ),
            mean_risk=("risk", "mean"),
        )
    )
    save_dataframe(audit, cfg.outputs_dir / "averimatec_refuted_audit.csv")


def build_sanity_report(
    cfg: Config,
    main_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    main_predictions: pd.DataFrame,
) -> dict[str, Any]:
    split_files = sorted(cfg.splits_dir.glob("*_leakage_audit.csv"))
    split_checks = {}
    for path in split_files:
        df = pd.read_csv(path)
        split_checks[path.stem] = {
            "max_group_overlap": int(df["group_overlap"].max()),
            "max_caption_overlap": int(df["caption_overlap"].max()) if "caption_overlap" in df else 0,
            "max_image_overlap": int(df["image_overlap"].max()) if "image_overlap" in df else 0,
        }

    prediction_checks = []
    if not main_predictions.empty:
        for (task, method), group in main_predictions.groupby(["task", "method"]):
            prediction_checks.append(
                {
                    "task": task,
                    "method": method,
                    "predicted_classes": sorted(group["y_pred"].unique().astype(int).tolist()),
                    "prediction_distribution": {
                        str(int(k)): int(v)
                        for k, v in group["y_pred"].value_counts().sort_index().items()
                    },
                }
            )

    no_lift_differences = []
    trust_main = main_df[main_df["method"] == "trustlift"]
    no_lift = ablation_df[ablation_df["condition"] == "no_lift"]
    for task in sorted(set(trust_main["task"]) & set(no_lift["task"])):
        main_task = trust_main[trust_main["task"] == task].set_index("fold")
        ab_task = no_lift[no_lift["task"] == task].set_index("fold")
        common = main_task.index.intersection(ab_task.index)
        diff = (
            main_task.loc[common, "macro_f1"] - ab_task.loc[common, "macro_f1"]
        ).to_numpy()
        no_lift_differences.append(
            {
                "task": task,
                "mean_macro_f1_difference_full_minus_no_lift": float(np.mean(diff)),
                "max_absolute_fold_difference": float(np.max(np.abs(diff))),
            }
        )

    report = {
        "created_at": now(),
        "all_split_overlaps_zero": all(
            all(value == 0 for value in item.values()) for item in split_checks.values()
        ),
        "split_checks": split_checks,
        "prediction_checks": prediction_checks,
        "lift_ablation_checks": no_lift_differences,
        "notes": [
            "VERITE folds use connected components over shared captions and images.",
            "Binary decisions use thresholds selected only from outer-training OOF predictions.",
            "Harmful-lift metrics are reported only for Early Fusion and TrustLift.",
            "Counterfactual test images are drawn only from the corresponding outer-training fold.",
        ],
    }
    safe_json_dump(report, cfg.outputs_dir / "sanity_report.json")
    return report


def run_experiments(cfg: Config = CFG2) -> None:
    ensure_dirs(cfg)
    set_global_seed(cfg.seed)
    build_run_plan(cfg)

    if not cfg.averi_cache.exists():
        raise RuntimeError(
            f"Missing {cfg.averi_cache}. Run: {cfg.python_env} src/trustlift_pipeline_corrected.py extract"
        )

    verite = load_verite_bundle(cfg)
    averi = load_averimatec_bundle(cfg, image_aggregation="first")

    verite_y_3way = encode_task_labels(verite, TASKS["verite_3way"])
    verite_splits, verite_strategy = make_outer_splits(
        verite_y_3way, verite.groups, "verite_shared", cfg
    )
    averi_y = encode_task_labels(averi, TASKS["averimatec_binary"])
    averi_splits, averi_strategy = make_outer_splits(
        averi_y, averi.groups, "averimatec_binary", cfg
    )

    all_main_metrics: list[dict[str, Any]] = []
    all_ablation_metrics: list[dict[str, Any]] = []
    all_counterfactual_metrics: list[dict[str, Any]] = []
    all_main_predictions: list[dict[str, Any]] = []
    all_ablation_predictions: list[dict[str, Any]] = []
    all_counterfactual_predictions: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {
        "created_at": now(),
        "protocol_version": "corrected_v2",
        "seed": cfg.seed,
        "folds": cfg.folds,
        "inner_folds": cfg.inner_folds,
        "device": "cpu",
        "tasks": {},
    }

    task_runs = [
        (TASKS["verite_3way"], verite, verite_splits, verite_strategy),
        (TASKS["verite_binary"], verite, verite_splits, verite_strategy),
        (TASKS["averimatec_binary"], averi, averi_splits, averi_strategy),
    ]
    for task, bundle, splits, strategy in task_runs:
        (
            main_metrics,
            ablation_metrics,
            counterfactual_metrics,
            main_predictions,
            ablation_predictions,
            counterfactual_predictions,
            task_metadata,
        ) = evaluate_task_v2(bundle, task, cfg, splits, strategy)
        all_main_metrics.extend(main_metrics)
        all_ablation_metrics.extend(ablation_metrics)
        all_counterfactual_metrics.extend(counterfactual_metrics)
        all_main_predictions.extend(main_predictions)
        all_ablation_predictions.extend(ablation_predictions)
        all_counterfactual_predictions.extend(counterfactual_predictions)
        metadata["tasks"][task.name] = task_metadata

    no_evidence_metrics, no_evidence_predictions = evaluate_no_evidence_ablation_v2(
        averi, TASKS["averimatec_binary"], cfg, averi_splits
    )
    all_ablation_metrics.extend(no_evidence_metrics)
    all_ablation_predictions.extend(no_evidence_predictions)

    main_df = pd.DataFrame(all_main_metrics)
    ablation_df = pd.DataFrame(all_ablation_metrics)
    counterfactual_df = pd.DataFrame(all_counterfactual_metrics)
    main_pred_df = pd.DataFrame(all_main_predictions)
    ablation_pred_df = pd.DataFrame(all_ablation_predictions)
    counterfactual_pred_df = pd.DataFrame(all_counterfactual_predictions)

    save_dataframe(main_df, cfg.outputs_dir / "main_fold_metrics.csv")
    save_dataframe(ablation_df, cfg.outputs_dir / "ablation_fold_metrics.csv")
    save_dataframe(counterfactual_df, cfg.outputs_dir / "counterfactual_fold_metrics.csv")
    save_dataframe(main_pred_df, cfg.predictions_dir / "main_predictions.csv")
    save_dataframe(ablation_pred_df, cfg.predictions_dir / "ablation_predictions.csv")
    save_dataframe(
        counterfactual_pred_df,
        cfg.predictions_dir / "counterfactual_predictions.csv",
    )
    safe_json_dump(metadata, cfg.outputs_dir / "experiment_metadata.json")

    logical_counts = {
        "feature_extraction": 1,
        "main": int(len(main_df)),
        "ablation": int(len(ablation_df)),
        "counterfactual": int(len(counterfactual_df)),
        "total": 1 + int(len(main_df)) + int(len(ablation_df)) + int(len(counterfactual_df)),
    }
    safe_json_dump(logical_counts, cfg.outputs_dir / "logical_run_counts.json")
    if logical_counts["total"] != 181:
        raise RuntimeError(f"Expected 181 logical runs, obtained {logical_counts}")

    build_averimatec_refuted_audit(main_pred_df, counterfactual_pred_df, cfg)
    build_sanity_report(cfg, main_df, ablation_df, main_pred_df)
    summarize_results(cfg)
    log(f"Corrected logical run counts: {logical_counts}")
    log(f"Corrected outputs: {cfg.outputs_dir}")


def summarize_results(cfg: Config = CFG2) -> None:
    ensure_dirs(cfg)
    paths = {
        "main": cfg.outputs_dir / "main_fold_metrics.csv",
        "ablation": cfg.outputs_dir / "ablation_fold_metrics.csv",
        "counterfactual": cfg.outputs_dir / "counterfactual_fold_metrics.csv",
    }
    for name, path in paths.items():
        if not path.exists():
            log(f"Skipping missing summary input: {path}")
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        group_cols = ["dataset", "task", "method", "condition"]
        summary = summarize_group(df, group_cols)
        summary = add_fold_bootstrap_ci(summary, df, group_cols, cfg)
        save_dataframe(summary, cfg.outputs_dir / f"{name}_summary.csv")

    main_path = cfg.outputs_dir / "main_summary.csv"
    if main_path.exists():
        main = pd.read_csv(main_path)
        preferred = [
            "dataset",
            "task",
            "method",
            "macro_f1_mean",
            "macro_f1_std",
            "balanced_accuracy_mean",
            "pr_auc_positive_mean",
            "roc_auc_positive_mean",
            "ece_mean",
            "error_detection_auroc_mean",
            "aurc_mean",
            "decision_threshold_mean",
            "mean_harmful_lift_mean",
            "false_reassurance_rate_gt_0_1_mean",
        ]
        save_dataframe(
            main[[c for c in preferred if c in main.columns]],
            cfg.outputs_dir / "table_main_compact.csv",
        )

    ablation_path = cfg.outputs_dir / "ablation_summary.csv"
    if ablation_path.exists():
        ablation = pd.read_csv(ablation_path)
        preferred = [
            "dataset",
            "task",
            "condition",
            "macro_f1_mean",
            "balanced_accuracy_mean",
            "pr_auc_positive_mean",
            "ece_mean",
            "error_detection_auroc_mean",
            "aurc_mean",
            "fallback_rate_mean",
        ]
        save_dataframe(
            ablation[[c for c in preferred if c in ablation.columns]],
            cfg.outputs_dir / "table_ablation_compact.csv",
        )

    cf_path = cfg.outputs_dir / "counterfactual_summary.csv"
    if cf_path.exists():
        cf = pd.read_csv(cf_path)
        preferred = [
            "dataset",
            "task",
            "method",
            "condition",
            "macro_f1_mean",
            "balanced_accuracy_mean",
            "mean_harmful_lift_mean",
            "median_harmful_lift_mean",
            "false_reassurance_rate_gt_0_mean",
            "false_reassurance_rate_gt_0_1_mean",
            "aurc_mean",
        ]
        save_dataframe(
            cf[[c for c in preferred if c in cf.columns]],
            cfg.outputs_dir / "table_counterfactual_compact.csv",
        )

    # Direct paired comparison for the paper narrative.
    if main_path.exists():
        main = pd.read_csv(main_path)
        rows = []
        for task in main["task"].unique():
            subset = main[main["task"] == task].set_index("method")
            if "early_fusion" in subset.index and "trustlift" in subset.index:
                rows.append(
                    {
                        "task": task,
                        "early_fusion_macro_f1": float(subset.loc["early_fusion", "macro_f1_mean"]),
                        "trustlift_macro_f1": float(subset.loc["trustlift", "macro_f1_mean"]),
                        "delta_macro_f1": float(
                            subset.loc["trustlift", "macro_f1_mean"]
                            - subset.loc["early_fusion", "macro_f1_mean"]
                        ),
                        "early_fusion_aurc": float(subset.loc["early_fusion", "aurc_mean"]),
                        "trustlift_aurc": float(subset.loc["trustlift", "aurc_mean"]),
                    }
                )
        save_dataframe(
            pd.DataFrame(rows), cfg.outputs_dir / "trustlift_vs_early_fusion.csv"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TrustLift corrected leakage-safe CPU-only pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    sub.add_parser("plan")
    extract_parser = sub.add_parser("extract")
    extract_parser.add_argument("--force", action="store_true")
    sub.add_parser("run")
    sub.add_parser("summarize")
    sub.add_parser("all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs(CFG2)
    log(
        f"Command={args.command} root={CFG2.root} device=CPU "
        f"threads={CFG2.cpu_threads} protocol=corrected_v2"
    )
    if args.command == "preflight":
        ok = preflight(CFG2)
        if not ok:
            raise SystemExit(1)
    elif args.command == "plan":
        plan = build_run_plan(CFG2)
        print(plan.groupby(["stage"]).size().to_string())
        print(f"\nTotal: {len(plan)}")
    elif args.command == "extract":
        extract_averimatec_features(CFG2, force=args.force)
    elif args.command == "run":
        run_experiments(CFG2)
    elif args.command == "summarize":
        summarize_results(CFG2)
    elif args.command == "all":
        ok = preflight(CFG2)
        build_run_plan(CFG2)
        if ok:
            extract_averimatec_features(CFG2, force=False)
            run_experiments(CFG2)


if __name__ == "__main__":
    main()
