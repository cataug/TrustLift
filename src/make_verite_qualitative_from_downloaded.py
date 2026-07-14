from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageOps
from matplotlib.patches import Rectangle


ROOT = Path.home() / "TrustLift"

SCORES_CSV = (
    ROOT
    / "qualitative_v2"
    / "verite_3way_case_scores.csv"
)

IMAGE_DIR = (
    ROOT
    / "external"
    / "image-text-verification"
    / "VERITE"
    / "images"
)

OUT_DIR = ROOT / "qualitative_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_to_original = {
        str(column).lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lower_to_original:
            return lower_to_original[candidate.lower()]

    return None


def normalized_label(value) -> str:
    return str(value).strip().lower().replace("_", "-").replace(" ", "-")


def is_true_label(value) -> bool:
    return normalized_label(value) in {
        "true",
        "truthful",
        "supported",
    }


def load_card_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        image = image.convert("RGB")
        return ImageOps.fit(
            image,
            size=(900, 620),
            method=Image.Resampling.LANCZOS,
        )


def main() -> None:
    if not SCORES_CSV.exists():
        raise FileNotFoundError(SCORES_CSV)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    df = pd.read_csv(SCORES_CSV)

    image_col = find_column(
        df,
        [
            "image_path",
            "original_image_path",
            "source_image_path",
        ],
    )

    caption_col = find_column(
        df,
        [
            "caption",
            "claim_text",
            "text",
        ],
    )

    true_col = find_column(
        df,
        [
            "true_label",
            "y_true",
            "label",
            "target",
        ],
    )

    pred_col = find_column(
        df,
        [
            "pred_label",
            "predicted_label",
            "y_pred",
            "prediction",
        ],
    )

    risk_col = find_column(
        df,
        [
            "risk",
            "risk_score",
            "gate_risk",
            "harm_risk",
        ],
    )

    threshold_col = find_column(
        df,
        [
            "threshold",
            "risk_threshold",
            "threshold_90",
            "risk_threshold_90",
            "gate_threshold",
        ],
    )

    ptrue_col = find_column(
        df,
        [
            "p_true",
            "prob_true",
            "probability_true",
            "p_trust",
            "trust_probability",
        ],
    )

    required = {
        "image": image_col,
        "caption": caption_col,
        "true label": true_col,
        "predicted label": pred_col,
        "risk": risk_col,
        "threshold": threshold_col,
    }

    missing = [
        name for name, column in required.items()
        if column is None
    ]

    if missing:
        print("Columns found:", list(df.columns))
        raise RuntimeError(
            "Missing required columns: " + ", ".join(missing)
        )

    print("=" * 80)
    print("VERITE QUALITATIVE FROM DOWNLOADED IMAGES")
    print("=" * 80)
    print("Image column:", image_col)
    print("Caption column:", caption_col)
    print("True-label column:", true_col)
    print("Prediction column:", pred_col)
    print("Risk column:", risk_col)
    print("Threshold column:", threshold_col)
    print("P(true) column:", ptrue_col)

    def resolve_local_image(value) -> Path:
        basename = Path(str(value)).name
        return IMAGE_DIR / basename

    df["local_image_path"] = df[image_col].map(resolve_local_image)
    df["image_available"] = df["local_image_path"].map(
        lambda path: path.exists() and path.stat().st_size > 1000
    )

    df["harmful_error"] = (
        ~df[true_col].map(is_true_label)
        & df[pred_col].map(is_true_label)
    )

    df["caught_at_90"] = (
        pd.to_numeric(df[risk_col], errors="coerce")
        >= pd.to_numeric(df[threshold_col], errors="coerce")
    )

    available = df[
        df["image_available"]
        & df["harmful_error"]
    ].copy()

    available[risk_col] = pd.to_numeric(
        available[risk_col],
        errors="coerce",
    )

    available[threshold_col] = pd.to_numeric(
        available[threshold_col],
        errors="coerce",
    )

    caught = (
        available[available["caught_at_90"]]
        .sort_values(risk_col, ascending=False)
        .head(3)
    )

    missed = (
        available[~available["caught_at_90"]]
        .assign(
            distance_to_threshold=lambda x:
                x[threshold_col] - x[risk_col]
        )
        .sort_values("distance_to_threshold", ascending=True)
        .head(3)
    )

    print()
    print("Downloaded images:", int(df["image_available"].sum()))
    print("Available harmful errors:", len(available))
    print("Available caught harmful errors:", len(
        available[available["caught_at_90"]]
    ))
    print("Available missed harmful errors:", len(
        available[~available["caught_at_90"]]
    ))

    # Если одной из групп мало, дополняем наиболее близкими доступными кейсами.
    if len(caught) < 3:
        used = set(caught.index)
        extra = (
            available[~available.index.isin(used)]
            .sort_values(risk_col, ascending=False)
            .head(3 - len(caught))
        )
        caught = pd.concat([caught, extra])

    if len(missed) < 3:
        used = set(caught.index) | set(missed.index)
        extra = (
            available[~available.index.isin(used)]
            .sort_values(risk_col, ascending=False)
            .head(3 - len(missed))
        )
        missed = pd.concat([missed, extra])

    selected = pd.concat(
        [
            caught.assign(section="caught"),
            missed.assign(section="missed"),
        ],
        ignore_index=True,
    )

    if len(selected) == 0:
        raise RuntimeError(
            "No downloaded harmful-error images were found."
        )

    selected_csv = (
        OUT_DIR
        / "03_verite_selected_downloaded_cases.csv"
    )
    selected.to_csv(selected_csv, index=False)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.titlesize": 14,
        "figure.titlesize": 23,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 11.5),
    )

    fig.suptitle(
        "VERITE 3-Way Harm-Aware Gate: "
        "Caught and Missed False Reassurance",
        fontsize=23,
        fontweight="bold",
        y=0.985,
    )

    fig.text(
        0.5,
        0.935,
        "CAUGHT AT 90% COVERAGE",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "#60d3b0",
            "edgecolor": "black",
            "linewidth": 1.7,
        },
    )

    fig.text(
        0.5,
        0.485,
        "MISSED AT 90% COVERAGE",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "#f28e72",
            "edgecolor": "black",
            "linewidth": 1.7,
        },
    )

    selected_rows = list(selected.to_dict("records"))

    for index, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])

        if index >= len(selected_rows):
            ax.axis("off")
            continue

        row = selected_rows[index]

        image_path = Path(row["local_image_path"])
        image = load_card_image(image_path)

        ax.imshow(image)

        risk = float(row[risk_col])
        threshold = float(row[threshold_col])

        caught_case = risk >= threshold
        badge_color = "#52c7a5" if caught_case else "#f1886d"

        ax.text(
            0.02,
            0.98,
            f"Risk {risk:.3f} • threshold {threshold:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=12,
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.23",
                "facecolor": badge_color,
                "edgecolor": "black",
                "linewidth": 1.2,
                "alpha": 0.94,
            },
        )

        true_label = str(row[true_col])
        pred_label = str(row[pred_col])

        probability_text = ""
        if ptrue_col is not None:
            try:
                probability_text = (
                    f"  P(true): {float(row[ptrue_col]):.3f}"
                )
            except Exception:
                probability_text = ""

        ax.text(
            0.02,
            0.04,
            (
                f"TRUE: {true_label}   "
                f"PRED: {pred_label}"
                f"{probability_text}"
            ),
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "black",
                "linewidth": 1.1,
                "alpha": 0.90,
            },
        )

        caption = textwrap.fill(
            str(row[caption_col]),
            width=55,
        )

        ax.text(
            0.5,
            -0.055,
            caption,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=11.5,
            fontweight="semibold",
            linespacing=1.15,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "#f7f7f7",
                "edgecolor": "black",
                "linewidth": 1.0,
                "alpha": 0.96,
            },
        )

        border = Rectangle(
            (0, 0),
            1,
            1,
            transform=ax.transAxes,
            fill=False,
            edgecolor="black",
            linewidth=2.0,
            clip_on=False,
        )
        ax.add_patch(border)

    plt.subplots_adjust(
        left=0.035,
        right=0.985,
        top=0.89,
        bottom=0.055,
        wspace=0.10,
        hspace=0.42,
    )

    png_path = (
        OUT_DIR
        / "03_verite_gate_caught_vs_missed_downloaded.png"
    )

    pdf_path = (
        OUT_DIR
        / "03_verite_gate_caught_vs_missed_downloaded.pdf"
    )

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print()
    print("[OK] Selected cases:", selected_csv)
    print("[OK] PNG:", png_path)
    print("[OK] PDF:", pdf_path)


if __name__ == "__main__":
    main()
