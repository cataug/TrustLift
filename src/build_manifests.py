from __future__ import annotations

import ast
import csv
import json
import struct
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path.home() / "TrustLift"

AVERI_ROOT = ROOT / "data" / "AVerImaTeC"
AVERI_RAW = AVERI_ROOT / "raw"
AVERI_EXTRACTED = AVERI_ROOT / "extracted"

VERITE_ROOT = (
    ROOT
    / "external"
    / "image-text-verification"
    / "VERITE"
)

OUT_DIR = ROOT / "manifests"
OUT_DIR.mkdir(parents=True, exist_ok=True)


IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".gif",
    ".bmp",
    ".tif",
    ".tiff",
}


def normalize_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
    )


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_image_index(root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}

    if not root.exists():
        return index

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue

        index.setdefault(path.name, []).append(path.resolve())

    return index


def recursively_find_image_names(value: Any) -> list[str]:
    found: list[str] = []

    if isinstance(value, str):
        candidate = Path(value.split("?")[0]).name

        if Path(candidate).suffix.lower() in IMAGE_SUFFIXES:
            found.append(candidate)

    elif isinstance(value, list):
        for item in value:
            found.extend(recursively_find_image_names(item))

    elif isinstance(value, dict):
        for item in value.values():
            found.extend(recursively_find_image_names(item))

    return list(dict.fromkeys(found))


def resolve_image_names(
    names: list[str],
    image_index: dict[str, list[Path]],
) -> tuple[list[str], list[str]]:
    resolved: list[str] = []
    missing: list[str] = []

    for name in names:
        matches = image_index.get(Path(name).name, [])

        if matches:
            resolved.extend(str(path) for path in matches)
        else:
            missing.append(name)

    return list(dict.fromkeys(resolved)), missing


def discover_averimatec_splits() -> dict[str, Path]:
    splits: dict[str, Path] = {}

    train_path = AVERI_RAW / "train.json"
    val_path = AVERI_RAW / "val.json"

    if train_path.exists():
        splits["train"] = train_path

    if val_path.exists():
        splits["val"] = val_path

    test_candidates = []

    if AVERI_EXTRACTED.exists():
        for path in AVERI_EXTRACTED.rglob("*.json"):
            if path.name not in {"train.json", "val.json"}:
                test_candidates.append(path)

    if test_candidates:
        test_candidates.sort(
            key=lambda path: (
                "test" not in path.name.lower(),
                len(str(path)),
            )
        )
        splits["test"] = test_candidates[0]

    return splits


def build_averimatec_manifest() -> dict[str, Any]:
    image_index = build_image_index(AVERI_EXTRACTED)
    split_paths = discover_averimatec_splits()

    rows: list[dict[str, Any]] = []
    labels_by_split: dict[str, Counter] = {}
    missing_by_split: dict[str, int] = {}
    images_by_split: dict[str, int] = {}

    for split, json_path in split_paths.items():
        records = load_json(json_path)

        if isinstance(records, dict):
            for key in ("data", "claims", "examples", "items"):
                if isinstance(records.get(key), list):
                    records = records[key]
                    break

        if not isinstance(records, list):
            raise ValueError(
                f"Unsupported JSON structure in {json_path}"
            )

        labels = Counter()
        missing_count = 0
        resolved_count = 0

        for row_index, record in enumerate(records):
            if not isinstance(record, dict):
                continue

            label = normalize_text(record.get("label"))
            labels[label] += 1

            claim_image_names = recursively_find_image_names(
                record.get("claim_images")
            )

            claim_image_paths, missing_claim_images = resolve_image_names(
                claim_image_names,
                image_index,
            )

            question_image_names = recursively_find_image_names(
                record.get("questions")
            )

            evidence_image_paths, missing_evidence_images = (
                resolve_image_names(
                    question_image_names,
                    image_index,
                )
            )

            missing_images = list(
                dict.fromkeys(
                    missing_claim_images
                    + missing_evidence_images
                )
            )

            missing_count += len(missing_images)
            resolved_count += (
                len(claim_image_paths)
                + len(evidence_image_paths)
            )

            metadata = record.get("metadata")
            article = record.get("article")

            rows.append(
                {
                    "dataset": "AVerImaTeC",
                    "split": split,
                    "row_index": row_index,
                    "source_json": str(json_path.resolve()),
                    "claim_text": normalize_text(
                        record.get("claim_text")
                    ),
                    "label": label,
                    "date": normalize_text(record.get("date")),
                    "location": normalize_text(
                        record.get("location")
                    ),
                    "justification": normalize_text(
                        record.get("justification")
                    ),
                    "article": normalize_text(article),
                    "metadata": normalize_text(metadata),
                    "question_count": (
                        len(record.get("questions", []))
                        if isinstance(
                            record.get("questions"),
                            list,
                        )
                        else 0
                    ),
                    "claim_image_count": len(
                        claim_image_paths
                    ),
                    "claim_image_paths": "|".join(
                        claim_image_paths
                    ),
                    "evidence_image_count": len(
                        evidence_image_paths
                    ),
                    "evidence_image_paths": "|".join(
                        evidence_image_paths
                    ),
                    "missing_image_count": len(
                        missing_images
                    ),
                    "missing_image_names": "|".join(
                        missing_images
                    ),
                }
            )

        labels_by_split[split] = labels
        missing_by_split[split] = missing_count
        images_by_split[split] = resolved_count

    output_path = OUT_DIR / "averimatec_manifest.csv"

    fieldnames = [
        "dataset",
        "split",
        "row_index",
        "source_json",
        "claim_text",
        "label",
        "date",
        "location",
        "justification",
        "article",
        "metadata",
        "question_count",
        "claim_image_count",
        "claim_image_paths",
        "evidence_image_count",
        "evidence_image_paths",
        "missing_image_count",
        "missing_image_names",
    ]

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    return {
        "manifest": str(output_path.resolve()),
        "rows": len(rows),
        "splits": {
            split: {
                "json": str(path.resolve()),
                "rows": sum(
                    1
                    for row in rows
                    if row["split"] == split
                ),
                "labels": dict(labels_by_split[split]),
                "resolved_image_references": (
                    images_by_split[split]
                ),
                "missing_image_references": (
                    missing_by_split[split]
                ),
            }
            for split, path in split_paths.items()
        },
        "indexed_unique_image_names": len(image_index),
        "indexed_image_files": sum(
            len(paths)
            for paths in image_index.values()
        ),
    }


def read_npy_shape(path: Path) -> tuple[int, ...]:
    with path.open("rb") as handle:
        magic = handle.read(6)

        if magic != b"\x93NUMPY":
            raise ValueError(f"Not an NPY file: {path}")

        major, minor = struct.unpack("BB", handle.read(2))

        if major == 1:
            header_length = struct.unpack(
                "<H",
                handle.read(2),
            )[0]
        elif major in {2, 3}:
            header_length = struct.unpack(
                "<I",
                handle.read(4),
            )[0]
        else:
            raise ValueError(
                f"Unsupported NPY version {major}.{minor}"
            )

        header = handle.read(header_length).decode(
            "latin1"
        )
        metadata = ast.literal_eval(header)

    shape = metadata.get("shape")

    if not isinstance(shape, tuple):
        raise ValueError(
            f"Could not determine shape of {path}"
        )

    return shape


def build_verite_manifest() -> dict[str, Any]:
    csv_path = VERITE_ROOT / "VERITE.csv"

    image_embeddings_path = (
        VERITE_ROOT
        / "VERITE_clip_image_embeddings_ViTL14.npy"
    )
    text_embeddings_path = (
        VERITE_ROOT
        / "VERITE_clip_text_embeddings_ViTL14.npy"
    )

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)
        source_rows = list(reader)

    rows: list[dict[str, Any]] = []
    labels = Counter()

    for row_index, source_row in enumerate(source_rows):
        label = normalize_text(source_row.get("label"))
        labels[label] += 1

        rows.append(
            {
                "dataset": "VERITE",
                "row_index": row_index,
                "caption": normalize_text(
                    source_row.get("caption")
                ),
                "image_path": normalize_text(
                    source_row.get("image_path")
                ),
                "label": label,
                "clip_image_embedding_row": row_index,
                "clip_text_embedding_row": row_index,
                "clip_image_embeddings_file": str(
                    image_embeddings_path.resolve()
                ),
                "clip_text_embeddings_file": str(
                    text_embeddings_path.resolve()
                ),
            }
        )

    output_path = OUT_DIR / "verite_manifest.csv"

    fieldnames = [
        "dataset",
        "row_index",
        "caption",
        "image_path",
        "label",
        "clip_image_embedding_row",
        "clip_text_embedding_row",
        "clip_image_embeddings_file",
        "clip_text_embeddings_file",
    ]

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    image_shape = read_npy_shape(image_embeddings_path)
    text_shape = read_npy_shape(text_embeddings_path)

    row_count_match = (
        len(rows)
        == image_shape[0]
        == text_shape[0]
    )

    return {
        "manifest": str(output_path.resolve()),
        "rows": len(rows),
        "labels": dict(labels),
        "image_embedding_shape": image_shape,
        "text_embedding_shape": text_shape,
        "row_count_match": row_count_match,
    }


def main() -> None:
    print("=" * 72)
    print("BUILDING AVerImaTeC MANIFEST")
    print("=" * 72)

    averimatec_summary = build_averimatec_manifest()

    print(
        f"Rows: {averimatec_summary['rows']}"
    )
    print(
        "Indexed images:",
        averimatec_summary["indexed_image_files"],
    )

    for split, stats in averimatec_summary[
        "splits"
    ].items():
        print(f"\n{split}")
        print(f"  rows: {stats['rows']}")
        print(f"  labels: {stats['labels']}")
        print(
            "  resolved image references:",
            stats["resolved_image_references"],
        )
        print(
            "  missing image references:",
            stats["missing_image_references"],
        )

    print("\n" + "=" * 72)
    print("BUILDING VERITE MANIFEST")
    print("=" * 72)

    verite_summary = build_verite_manifest()

    print(f"Rows: {verite_summary['rows']}")
    print(f"Labels: {verite_summary['labels']}")
    print(
        "Image embedding shape:",
        verite_summary["image_embedding_shape"],
    )
    print(
        "Text embedding shape:",
        verite_summary["text_embedding_shape"],
    )
    print(
        "Row count match:",
        verite_summary["row_count_match"],
    )

    summary = {
        "project_root": str(ROOT.resolve()),
        "AVerImaTeC": averimatec_summary,
        "VERITE": verite_summary,
    }

    summary_path = OUT_DIR / "dataset_summary.json"

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            summary,
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 72)
    print("DONE")
    print("=" * 72)
    print(
        OUT_DIR / "averimatec_manifest.csv"
    )
    print(
        OUT_DIR / "verite_manifest.csv"
    )
    print(summary_path)


if __name__ == "__main__":
    main()
