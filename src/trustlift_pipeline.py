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


if __name__ == "__main__":
    main()
