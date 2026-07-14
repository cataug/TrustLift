from __future__ import annotations

import io
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
from PIL import Image


ROOT = Path.home() / "TrustLift"

VERITE_DIR = (
    ROOT
    / "external"
    / "image-text-verification"
    / "VERITE"
)

ARTICLES_CSV = VERITE_DIR / "VERITE_articles.csv"
IMAGE_DIR = VERITE_DIR / "images"
SCORES_CSV = ROOT / "qualitative_v2" / "verite_3way_case_scores.csv"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 Chrome/124 Safari/537.36"
    )
}


def parse_image_reference(value: str) -> tuple[str, int] | None:
    """
    images/true_244.jpg  -> ('true', 244)
    images/false_182.jpg -> ('false', 182)
    """
    name = Path(str(value)).name
    stem = Path(name).stem

    if "_" not in stem:
        return None

    kind, raw_id = stem.rsplit("_", 1)

    if kind not in {"true", "false"}:
        return None

    try:
        article_id = int(raw_id)
    except ValueError:
        return None

    return kind, article_id


def find_id_column(df: pd.DataFrame) -> str:
    for candidate in ["id", "article_id", "index"]:
        if candidate in df.columns:
            return candidate

    unnamed = [
        column
        for column in df.columns
        if str(column).lower().startswith("unnamed")
    ]

    if unnamed:
        return unnamed[0]

    raise RuntimeError(
        f"Could not identify article ID column. Columns: {list(df.columns)}"
    )


def validate_and_save(content: bytes, output_path: Path) -> bool:
    try:
        image = Image.open(io.BytesIO(content))
        image.load()

        if image.width < 100 or image.height < 100:
            return False

        if image.mode not in {"RGB", "RGBA"}:
            image = image.convert("RGB")

        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, mask=image.getchannel("A"))
            image = background

        image.save(
            output_path,
            format="JPEG",
            quality=94,
            optimize=True,
        )

        return True

    except Exception:
        return False


def download_image(url: str, output_path: Path) -> tuple[bool, str]:
    if not isinstance(url, str) or not url.strip():
        return False, "empty URL"

    url = url.strip()

    try:
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=25,
            allow_redirects=True,
        )
    except Exception as exc:
        return False, f"request error: {exc}"

    if response.status_code != 200:
        return False, f"HTTP {response.status_code}"

    content_type = response.headers.get("content-type", "")

    if "text/html" in content_type.lower():
        return False, "HTML returned instead of image"

    if not validate_and_save(response.content, output_path):
        return False, "invalid or tiny image"

    return True, "OK"


def collect_selected_paths() -> list[str]:
    selected: list[str] = []

    if SCORES_CSV.exists():
        scores = pd.read_csv(SCORES_CSV)

        for column in [
            "image_path",
            "original_image_path",
            "source_image_path",
        ]:
            if column in scores.columns:
                selected.extend(
                    scores[column]
                    .dropna()
                    .astype(str)
                    .tolist()
                )

    # Точные шесть файлов из показанного Figure 3.
    selected.extend(
        [
            "images/false_182.jpg",
            "images/true_244.jpg",
            "images/false_229.jpg",
            "images/true_292.jpg",
            "images/false_110.jpg",
            "images/true_300.jpg",
        ]
    )

    return sorted(set(selected))


def main() -> None:
    if not ARTICLES_CSV.exists():
        raise FileNotFoundError(ARTICLES_CSV)

    articles = pd.read_csv(ARTICLES_CSV)
    id_column = find_id_column(articles)

    articles[id_column] = pd.to_numeric(
        articles[id_column],
        errors="coerce",
    )

    selected_paths = collect_selected_paths()

    print("=" * 78)
    print("SELECTED VERITE IMAGE DOWNLOAD")
    print("=" * 78)
    print("Article table:", ARTICLES_CSV)
    print("ID column:", id_column)
    print("Selected references:", len(selected_paths))
    print()

    success = 0
    failed = 0

    for image_ref in selected_paths:
        parsed = parse_image_reference(image_ref)

        if parsed is None:
            print(f"[SKIP] Cannot parse: {image_ref}")
            continue

        kind, article_id = parsed
        output_path = IMAGE_DIR / f"{kind}_{article_id}.jpg"

        if output_path.exists() and output_path.stat().st_size > 5000:
            try:
                with Image.open(output_path) as image:
                    image.verify()
                print(f"[EXISTS] {output_path.name}")
                success += 1
                continue
            except Exception:
                output_path.unlink(missing_ok=True)

        matching = articles[
            articles[id_column] == article_id
        ]

        if matching.empty:
            print(
                f"[FAIL] {output_path.name}: "
                f"article ID {article_id} not found"
            )
            failed += 1
            continue

        row = matching.iloc[0]
        url_column = "true_url" if kind == "true" else "false_url"

        if url_column not in articles.columns:
            print(
                f"[FAIL] {output_path.name}: "
                f"column {url_column} is absent"
            )
            failed += 1
            continue

        url = row.get(url_column, "")
        ok, message = download_image(str(url), output_path)

        if ok:
            with Image.open(output_path) as image:
                size = f"{image.width}x{image.height}"

            print(
                f"[OK] {output_path.name}: "
                f"{size}, {output_path.stat().st_size / 1024:.1f} KiB"
            )
            success += 1
        else:
            host = urlparse(str(url)).netloc
            print(
                f"[FAIL] {output_path.name}: "
                f"{message}; host={host}"
            )
            failed += 1

    print()
    print("=" * 78)
    print(f"Downloaded or already present: {success}")
    print(f"Failed: {failed}")
    print(f"Image directory: {IMAGE_DIR}")
    print("=" * 78)


if __name__ == "__main__":
    main()
