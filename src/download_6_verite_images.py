from pathlib import Path
import io

import pandas as pd
import requests
from PIL import Image

ROOT = Path.home() / "TrustLift"
VERITE = ROOT / "external/image-text-verification/VERITE"
OUT = VERITE / "images"
OUT.mkdir(parents=True, exist_ok=True)

WANTED = [
    ("false", 182),
    ("true", 244),
    ("false", 229),
    ("true", 292),
    ("false", 110),
    ("true", 300),
]

df = pd.read_csv(VERITE / "VERITE_articles.csv")

id_col = next(
    (
        c for c in df.columns
        if c.lower() in {"id", "article_id", "index"}
    ),
    df.columns[0],
)

df[id_col] = pd.to_numeric(df[id_col], errors="coerce")

headers = {
    "User-Agent": "Mozilla/5.0"
}

for kind, article_id in WANTED:
    target = OUT / f"{kind}_{article_id}.jpg"

    if target.exists() and target.stat().st_size > 5000:
        print(f"[EXISTS] {target.name}")
        continue

    row = df[df[id_col] == article_id]

    if row.empty:
        print(f"[FAIL] {target.name}: ID not found")
        continue

    url_col = "true_url" if kind == "true" else "false_url"

    if url_col not in df.columns:
        print(f"[FAIL] {target.name}: no {url_col} column")
        continue

    url = str(row.iloc[0][url_col])

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=(5, 8),
            allow_redirects=True,
        )

        if response.status_code != 200:
            print(f"[FAIL] {target.name}: HTTP {response.status_code}")
            continue

        image = Image.open(io.BytesIO(response.content)).convert("RGB")

        if image.width < 100 or image.height < 100:
            print(f"[FAIL] {target.name}: tiny image")
            continue

        image.save(target, quality=92, optimize=True)

        print(
            f"[OK] {target.name}: "
            f"{image.width}x{image.height}"
        )

    except Exception as exc:
        print(f"[FAIL] {target.name}: {type(exc).__name__}")

print("\nDone.")
