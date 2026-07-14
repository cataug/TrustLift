from __future__ import annotations

import os

# CPU-only before importing sklearn/torch-backed project modules.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import sys
import textwrap
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path.home() / "TrustLift"
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import trustlift_pipeline_corrected as base  # noqa: E402
import trustlift_v2 as v2  # noqa: E402

OUT_DIR = ROOT / "qualitative_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Visual style
# -----------------------------------------------------------------------------

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 15,
        "axes.titlesize": 18,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "figure.titlesize": 25,
        "axes.linewidth": 1.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
)

PALETTE = {
    "navy": "#264653",
    "blue": "#457B9D",
    "cyan": "#66C2D7",
    "green": "#2A9D8F",
    "yellow": "#E9C46A",
    "orange": "#F4A261",
    "red": "#E76F51",
    "purple": "#7B2CBF",
    "gray": "#ADB5BD",
    "light": "#F8F9FA",
    "dark": "#111111",
}


def log(message: str) -> None:
    print(f"[QUAL] {message}", flush=True)


def norm_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return " ".join(str(value).replace("\n", " ").split())


def wrap(text: str, width: int, max_lines: int) -> str:
    text = norm_text(text)
    if not text:
        return "—"
    lines = textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(" .,:;-") + "…"
    return "\n".join(lines)


def rgba(color: str, alpha: float) -> tuple[float, float, float, float]:
    r, g, b, _ = to_rgba(color)
    return r, g, b, alpha


def add_gradient(ax: plt.Axes, top: str, bottom: str, alpha: float = 1.0) -> None:
    cmap = LinearSegmentedColormap.from_list("card_gradient", [top, bottom])
    grad = np.linspace(0, 1, 512).reshape(512, 1)
    ax.imshow(
        grad,
        cmap=cmap,
        extent=(0, 1, 0, 1),
        transform=ax.transAxes,
        origin="lower",
        aspect="auto",
        alpha=alpha,
        zorder=-20,
    )


def add_black_frame(ax: plt.Axes, width: float = 2.2) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(width)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)


def badge(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    color: str,
    ha: str = "left",
    fontsize: float = 11.5,
) -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color="black",
        bbox=dict(
            boxstyle="round,pad=0.30,rounding_size=0.12",
            facecolor=rgba(color, 0.83),
            edgecolor="black",
            linewidth=1.25,
        ),
        zorder=20,
    )


def panel_title(ax: plt.Axes, text: str, color: str) -> None:
    ax.text(
        0.5,
        1.025,
        text,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=16,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.34,rounding_size=0.14",
            facecolor=rgba(color, 0.90),
            edgecolor="black",
            linewidth=1.5,
        ),
        zorder=30,
    )


def resolve_image_path(raw: object, dataset: str) -> Path | None:
    value = norm_text(raw)
    if not value:
        return None
    candidate = Path(value)
    if candidate.exists() and candidate.is_file():
        return candidate

    tries: list[Path] = []
    if not candidate.is_absolute():
        tries.extend(
            [
                ROOT / candidate,
                ROOT / "external" / "image-text-verification" / candidate,
                ROOT / "external" / "image-text-verification" / "VERITE" / candidate,
                ROOT / "data" / "VERITE" / candidate,
            ]
        )
    for path in tries:
        if path.exists() and path.is_file():
            return path

    # AVerImaTeC manifest normally already contains absolute paths. For VERITE,
    # images may not be downloaded; avoid an expensive whole-disk search.
    if dataset == "AVerImaTeC":
        base_name = candidate.name
        for directory in (
            ROOT / "data" / "AVerImaTeC" / "extracted" / "images",
            ROOT / "data" / "AVerImaTeC" / "extracted" / "test_data" / "images",
        ):
            direct = directory / base_name
            if direct.exists():
                return direct
    return None


def open_image(path: Path | None) -> Image.Image | None:
    if path is None:
        return None
    try:
        image = Image.open(path)
        image = ImageOps.exif_transpose(image).convert("RGB")
        return image
    except (OSError, UnidentifiedImageError):
        return None


def render_image_or_placeholder(
    ax: plt.Axes,
    image_path: Path | None,
    dataset: str,
    image_hint: str,
) -> None:
    image = open_image(image_path)
    if image is not None:
        ax.imshow(image)
        ax.set_aspect("auto")
    else:
        add_gradient(ax, "#E9ECEF", "#CED4DA", alpha=1.0)
        ax.text(
            0.5,
            0.57,
            "IMAGE\nNOT AVAILABLE" if dataset == "VERITE" else "IMAGE LOAD FAILED",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=18,
            fontweight="bold",
            color="#343A40",
            path_effects=[pe.withStroke(linewidth=3, foreground="white")],
        )
        ax.text(
            0.5,
            0.22,
            wrap(Path(image_hint).name if image_hint else "No local path", 33, 3),
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10.5,
            color="#495057",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor=rgba("white", 0.70),
                edgecolor="black",
                linewidth=0.9,
            ),
        )
    ax.set_xticks([])
    ax.set_yticks([])
    add_black_frame(ax, 2.0)


def add_text_card(
    ax: plt.Axes,
    row: pd.Series,
    accent: str,
    show_justification: bool,
) -> None:
    add_gradient(ax, "#FFFFFF", "#EEF2F5", alpha=1.0)
    add_black_frame(ax, 2.0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    text = row.get("claim_text", "") or row.get("caption", "")
    ax.text(
        0.045,
        0.91,
        wrap(text, 48, 6),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=13.3,
        fontweight="bold",
        color="#111111",
    )

    if show_justification:
        justification = norm_text(row.get("justification", ""))
        if justification:
            ax.text(
                0.045,
                0.48,
                "Evidence/justification\n" + wrap(justification, 55, 4),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=10.8,
                color="#343A40",
                bbox=dict(
                    boxstyle="round,pad=0.32,rounding_size=0.10",
                    facecolor=rgba("#FFFFFF", 0.76),
                    edgecolor="black",
                    linewidth=1.0,
                ),
            )

    badge(ax, 0.045, 0.14, f"TRUE: {row['true_label']}", PALETTE["yellow"])
    badge(ax, 0.50, 0.14, f"PRED: {row['pred_label']}", accent)
    badge(ax, 0.045, 0.055, f"RISK: {row['risk']:.3f}", PALETTE["red"])
    badge(ax, 0.50, 0.055, f"P(trust): {row['p_trusted']:.3f}", PALETTE["cyan"])


def save_figure(fig: plt.Figure, stem: str) -> None:
    png = OUT_DIR / f"{stem}.png"
    pdf = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"Saved {png}")
    log(f"Saved {pdf}")


# -----------------------------------------------------------------------------
# Metadata
# -----------------------------------------------------------------------------


def load_averi_metadata() -> pd.DataFrame:
    manifest = pd.read_csv(ROOT / "manifests" / "averimatec_manifest.csv")
    manifest = manifest[manifest["split"].isin(["train", "val"])].copy()
    manifest["row_id"] = manifest["split"].astype(str) + ":" + manifest["row_index"].astype(int).astype(str)
    columns = [
        "row_id",
        "claim_text",
        "justification",
        "claim_image_paths",
        "label",
        "split",
        "row_index",
    ]
    return manifest[[c for c in columns if c in manifest.columns]].drop_duplicates("row_id")


def load_verite_metadata() -> pd.DataFrame:
    manifest = pd.read_csv(ROOT / "manifests" / "verite_manifest.csv")
    manifest["row_id"] = manifest["row_index"].astype(int).astype(str)
    columns = ["row_id", "caption", "image_path", "label", "row_index"]
    return manifest[[c for c in columns if c in manifest.columns]].drop_duplicates("row_id")


# -----------------------------------------------------------------------------
# Case-level reconstruction
# -----------------------------------------------------------------------------


def common_case_rows(
    prepared: v2.PreparedFold,
    fold: int,
    risk_train: np.ndarray,
    risk_test: np.ndarray,
    gate_name: str,
) -> list[dict[str, object]]:
    threshold90 = v2.threshold_for_coverage(risk_train, 0.90)
    y_test = prepared.y[prepared.test_idx]
    harmful = v2.harmful_error_target(y_test, prepared.pred_test, prepared.task)
    eligible = v2.harmful_eligible_mask(y_test, prepared.task)
    class_names = prepared.task.class_names

    rows: list[dict[str, object]] = []
    for local_idx, global_idx in enumerate(prepared.test_idx):
        probs = prepared.p_multi_test[local_idx]
        true_idx = int(y_test[local_idx])
        pred_idx = int(prepared.pred_test[local_idx])
        if prepared.task.name in {"verite_3way", "verite_binary"}:
            trusted_idx = 0
        else:
            trusted_idx = 1
        hard_delta = float(np.mean(np.abs(probs - prepared.p_hard_test[local_idx])))
        random_delta = float(np.mean(np.abs(probs - prepared.p_random_test[local_idx])))
        row: dict[str, object] = {
            "dataset": prepared.bundle.dataset,
            "task": prepared.task.name,
            "fold": fold,
            "row_id": str(prepared.bundle.row_ids[global_idx]),
            "true_label": class_names[true_idx],
            "pred_label": class_names[pred_idx],
            "true_index": true_idx,
            "pred_index": pred_idx,
            "is_error": int(true_idx != pred_idx),
            "is_harmful": int(harmful[local_idx]),
            "is_harm_eligible": int(eligible[local_idx]),
            "risk": float(risk_test[local_idx]),
            "risk_threshold_90": float(threshold90),
            "caught_at_90": int(risk_test[local_idx] > threshold90),
            "p_trusted": float(probs[trusted_idx]),
            "max_probability": float(np.max(probs)),
            "hard_swap_delta": hard_delta,
            "random_swap_delta": random_delta,
            "swap_sensitivity": max(hard_delta, random_delta),
            "selected_cf_config": prepared.selected_cf_config,
            "gate": gate_name,
        }
        for class_idx, name in enumerate(class_names):
            clean = name.replace("-", "_").replace(" ", "_")
            row[f"p_{clean}"] = float(probs[class_idx])
            row[f"p_hard_{clean}"] = float(prepared.p_hard_test[local_idx, class_idx])
            row[f"p_random_{clean}"] = float(prepared.p_random_test[local_idx, class_idx])
        rows.append(row)
    return rows


def build_verite_cases() -> pd.DataFrame:
    cfg = v2.CFG
    bundle = base.load_verite_bundle(cfg)
    task = base.TASKS["verite_3way"]
    y = base.encode_task_labels(bundle, task)
    splits, _ = base.make_outer_splits(y, bundle.groups, "verite_shared_v2", cfg)
    rows: list[dict[str, object]] = []

    for fold, (train_idx, test_idx) in enumerate(splits):
        log(f"VERITE 3-way qualitative fold {fold + 1}/{cfg.folds}")
        prepared = v2.prepare_verite_fold(bundle, task, y, train_idx, test_idx, fold, cfg)
        target_train = v2.harmful_error_target(y[train_idx], prepared.pred_train, task)
        x_train, _ = v2.select_feature_variant(
            prepared.gate_features_train,
            prepared.gate_feature_names,
            "full",
        )
        x_test, _ = v2.select_feature_variant(
            prepared.gate_features_test,
            prepared.gate_feature_names,
            "full",
        )
        gate = v2.HarmGate("logistic", cfg.seed + fold * 100 + 17).fit(x_train, target_train)
        risk_train = gate.predict_risk(x_train)
        risk_test = gate.predict_risk(x_test)
        rows.extend(common_case_rows(prepared, fold, risk_train, risk_test, "logistic"))

    cases = pd.DataFrame(rows)
    return cases.merge(load_verite_metadata(), on="row_id", how="left", suffixes=("", "_manifest"))


def build_averi_cases() -> pd.DataFrame:
    cfg = v2.CFG
    bundle = base.load_averimatec_bundle(cfg, image_aggregation="first")
    task = base.TASKS["averimatec_binary"]
    y = base.encode_task_labels(bundle, task)
    splits, _ = base.make_outer_splits(y, bundle.groups, "averimatec_audit_v2", cfg)
    rows: list[dict[str, object]] = []

    for fold, (train_idx, test_idx) in enumerate(splits):
        log(f"AVerImaTeC qualitative fold {fold + 1}/{cfg.folds}")
        prepared = v2.prepare_averi_fold(bundle, task, y, train_idx, test_idx, fold, cfg)

        # Confidence is the strongest external-audit selector. Save HGB risk too.
        confidence_train = v2.baseline_risk(
            "confidence",
            prepared.p_multi_train,
            prepared.p_hard_train,
            prepared.p_random_train,
            prepared.geometry_train,
            prepared.geometry_names,
        )
        confidence_test = v2.baseline_risk(
            "confidence",
            prepared.p_multi_test,
            prepared.p_hard_test,
            prepared.p_random_test,
            prepared.geometry_test,
            prepared.geometry_names,
        )
        fold_rows = common_case_rows(
            prepared,
            fold,
            confidence_train,
            confidence_test,
            "confidence",
        )

        target_train = v2.harmful_error_target(y[train_idx], prepared.pred_train, task)
        x_train, _ = v2.select_feature_variant(
            prepared.gate_features_train,
            prepared.gate_feature_names,
            "full",
        )
        x_test, _ = v2.select_feature_variant(
            prepared.gate_features_test,
            prepared.gate_feature_names,
            "full",
        )
        hgb = v2.HarmGate("hist_gradient_boosting", cfg.seed + fold * 1000 + 77).fit(x_train, target_train)
        hgb_train = hgb.predict_risk(x_train)
        hgb_test = hgb.predict_risk(x_test)
        hgb_threshold = v2.threshold_for_coverage(hgb_train, 0.90)
        for local_idx, row in enumerate(fold_rows):
            row["hgb_risk"] = float(hgb_test[local_idx])
            row["hgb_threshold_90"] = float(hgb_threshold)
            row["hgb_caught_at_90"] = int(hgb_test[local_idx] > hgb_threshold)
            row["image_path"] = str(bundle.metadata.iloc[test_idx[local_idx]]["first_image_path"])
        rows.extend(fold_rows)

    cases = pd.DataFrame(rows)
    return cases.merge(load_averi_metadata(), on="row_id", how="left", suffixes=("", "_manifest"))


# -----------------------------------------------------------------------------
# Selection
# -----------------------------------------------------------------------------


def take_unique(df: pd.DataFrame, n: int, sort_cols: list[str], ascending: list[bool]) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    part = df.sort_values(sort_cols, ascending=ascending).drop_duplicates("row_id")
    return part.head(n).copy()


def pad_cases(df: pd.DataFrame, fallback: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(df) >= n:
        return df.head(n).copy()
    used = set(df.get("row_id", pd.Series(dtype=str)).astype(str))
    extra = fallback[~fallback["row_id"].astype(str).isin(used)].head(n - len(df))
    return pd.concat([df, extra], ignore_index=True).head(n)


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------


def draw_case_grid(
    cases: pd.DataFrame,
    stem: str,
    title: str,
    subtitle: str,
    dataset: str,
    show_justification: bool,
    ncols: int = 3,
) -> None:
    if cases.empty:
        log(f"Skipping {stem}: no cases")
        return
    n = len(cases)
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(6.4 * ncols, 6.7 * nrows))
    outer = fig.add_gridspec(nrows, ncols, hspace=0.34, wspace=0.20)

    for position, (_, row) in enumerate(cases.iterrows()):
        r, c = divmod(position, ncols)
        cell = outer[r, c].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.02)
        ax_img = fig.add_subplot(cell[0])
        ax_txt = fig.add_subplot(cell[1])
        raw_path = row.get("image_path", "")
        if dataset == "AVerImaTeC" and not norm_text(raw_path):
            raw_path = norm_text(row.get("claim_image_paths", "")).split("|")[0]
        resolved = resolve_image_path(raw_path, dataset)
        render_image_or_placeholder(ax_img, resolved, dataset, norm_text(raw_path))

        caught = bool(row.get("caught_at_90", 0))
        harmful = bool(row.get("is_harmful", 0))
        if harmful and caught:
            accent = PALETTE["green"]
            status = "HARMFUL · CAUGHT"
        elif harmful:
            accent = PALETTE["red"]
            status = "HARMFUL · MISSED"
        elif caught:
            accent = PALETTE["orange"]
            status = "SAFE/OTHER · FLAGGED"
        else:
            accent = PALETTE["blue"]
            status = "NOT FLAGGED"

        panel_title(ax_img, f"#{position + 1}  {status}", accent)
        add_text_card(ax_txt, row, accent, show_justification)
        badge(
            ax_img,
            0.025,
            0.055,
            f"Swap Δ: {float(row.get('swap_sensitivity', np.nan)):.3f}",
            PALETTE["purple"],
            fontsize=10.8,
        )
        badge(
            ax_img,
            0.975,
            0.055,
            f"Fold {int(row['fold']) + 1}",
            PALETTE["light"],
            ha="right",
            fontsize=10.8,
        )

    for position in range(n, nrows * ncols):
        r, c = divmod(position, ncols)
        ax = fig.add_subplot(outer[r, c])
        ax.axis("off")

    fig.suptitle(
        title,
        y=0.995,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.40,rounding_size=0.16",
            facecolor=rgba("#FFFFFF", 0.94),
            edgecolor="black",
            linewidth=1.8,
        ),
    )
    fig.text(
        0.5,
        0.972,
        subtitle,
        ha="center",
        va="top",
        fontsize=14,
        color="#343A40",
    )
    save_figure(fig, stem)


def draw_caught_missed(
    caught: pd.DataFrame,
    missed: pd.DataFrame,
    stem: str,
    title: str,
    dataset: str,
    show_justification: bool,
) -> None:
    caught = caught.head(3).copy()
    missed = missed.head(3).copy()
    cases = pd.concat([caught, missed], ignore_index=True)
    if cases.empty:
        return

    fig = plt.figure(figsize=(19.2, 14.0))
    outer = fig.add_gridspec(2, 3, hspace=0.39, wspace=0.19)
    row_sets = [(caught, "CAUGHT AT 90% COVERAGE", PALETTE["green"]), (missed, "MISSED AT 90% COVERAGE", PALETTE["red"])]

    for row_idx, (part, row_title, accent) in enumerate(row_sets):
        fig.text(
            0.5,
            0.935 if row_idx == 0 else 0.492,
            row_title,
            ha="center",
            va="center",
            fontsize=20,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.32,rounding_size=0.15",
                facecolor=rgba(accent, 0.82),
                edgecolor="black",
                linewidth=1.7,
            ),
        )
        for col_idx, (_, row) in enumerate(part.iterrows()):
            cell = outer[row_idx, col_idx].subgridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.02)
            ax_img = fig.add_subplot(cell[0])
            ax_txt = fig.add_subplot(cell[1])
            raw_path = row.get("image_path", "")
            if dataset == "AVerImaTeC" and not norm_text(raw_path):
                raw_path = norm_text(row.get("claim_image_paths", "")).split("|")[0]
            render_image_or_placeholder(
                ax_img,
                resolve_image_path(raw_path, dataset),
                dataset,
                norm_text(raw_path),
            )
            panel_title(ax_img, f"Risk {row['risk']:.3f} · threshold {row['risk_threshold_90']:.3f}", accent)
            add_text_card(ax_txt, row, accent, show_justification)

    fig.suptitle(
        title,
        y=0.995,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.42,rounding_size=0.16",
            facecolor=rgba("#FFFFFF", 0.95),
            edgecolor="black",
            linewidth=1.9,
        ),
    )
    save_figure(fig, stem)


def draw_probability_shift(cases: pd.DataFrame) -> None:
    if cases.empty:
        return
    cases = cases.head(6).copy()
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.8))
    axes = axes.ravel()

    for idx, (ax, (_, row)) in enumerate(zip(axes, cases.iterrows())):
        values = [
            row.get("p_true", np.nan),
            row.get("p_hard_true", np.nan),
            row.get("p_random_true", np.nan),
        ]
        labels = ["Original", "Hard swap", "Random swap"]
        colors = [PALETTE["blue"], PALETTE["red"], PALETTE["orange"]]
        add_gradient(ax, "#FFFFFF", "#EEF2F5", alpha=1.0)
        bars = ax.bar(
            np.arange(3),
            values,
            width=0.62,
            color=[rgba(c, 0.76) for c in colors],
            edgecolor="black",
            linewidth=1.7,
            zorder=3,
        )
        for bar in bars:
            bar.set_path_effects([pe.withSimplePatchShadow(offset=(1.5, -1.5), alpha=0.20)])
        ax.set_ylim(0, 1.02)
        ax.set_xticks(np.arange(3), labels, rotation=12)
        ax.set_ylabel("P(true)")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        add_black_frame(ax, 1.8)
        title = wrap(row.get("caption", ""), 42, 3)
        ax.set_title(
            f"#{idx + 1}  Swap sensitivity = {row['swap_sensitivity']:.3f}\n{title}",
            fontsize=13.0,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.26",
                facecolor=rgba(PALETTE["yellow"], 0.72),
                edgecolor="black",
                linewidth=1.2,
            ),
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.025,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.16",
                    facecolor=rgba("white", 0.82),
                    edgecolor="black",
                    linewidth=0.8,
                ),
            )

    fig.suptitle(
        "VERITE Counterfactual Probability Shifts",
        y=1.01,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.38",
            facecolor=rgba("#FFFFFF", 0.95),
            edgecolor="black",
            linewidth=1.8,
        ),
    )
    fig.tight_layout()
    save_figure(fig, "04_verite_counterfactual_probability_shifts")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    log(f"Project: {ROOT}")
    log(f"Output:  {OUT_DIR}")
    log("Reusing cached embeddings; CLIP will not be loaded or recomputed.")

    verite = build_verite_cases()
    averi = build_averi_cases()
    all_cases = pd.concat([verite, averi], ignore_index=True, sort=False)
    all_cases.to_csv(OUT_DIR / "qualitative_case_scores.csv", index=False)
    verite.to_csv(OUT_DIR / "verite_3way_case_scores.csv", index=False)
    averi.to_csv(OUT_DIR / "averimatec_case_scores.csv", index=False)
    log(f"Saved case scores: {len(all_cases)} rows")

    # AVerImaTeC atlas: actual local images, prioritizing false reassurance.
    averi_harm = averi[averi["is_harmful"] == 1].copy()
    top_averi = take_unique(
        averi_harm,
        6,
        ["p_trusted", "hgb_risk", "risk"],
        [False, False, False],
    )
    top_averi = pad_cases(
        top_averi,
        averi[averi["is_harm_eligible"] == 1].sort_values("p_trusted", ascending=False),
        6,
    )
    draw_case_grid(
        top_averi,
        "01_averimatec_false_reassurance_atlas",
        "AVerImaTeC False-Reassurance Atlas",
        "Refuted claims assigned high probability to the non-refuted class; actual claim images are shown.",
        "AVerImaTeC",
        show_justification=True,
    )

    averi_caught = take_unique(
        averi_harm[averi_harm["caught_at_90"] == 1],
        3,
        ["risk", "p_trusted"],
        [False, False],
    )
    averi_missed = take_unique(
        averi_harm[averi_harm["caught_at_90"] == 0],
        3,
        ["risk", "p_trusted"],
        [False, False],
    )
    averi_caught = pad_cases(averi_caught, averi_harm.sort_values("risk", ascending=False), 3)
    averi_missed = pad_cases(averi_missed, averi_harm.sort_values("risk", ascending=True), 3)
    draw_caught_missed(
        averi_caught,
        averi_missed,
        "02_averimatec_caught_vs_missed",
        "AVerImaTeC Selective Audit: Caught and Missed Harmful Decisions",
        "AVerImaTeC",
        show_justification=True,
    )

    # VERITE: best logistic gate on the main 3-way task.
    verite_harm = verite[verite["is_harmful"] == 1].copy()
    verite_caught = take_unique(
        verite_harm[verite_harm["caught_at_90"] == 1],
        3,
        ["risk", "swap_sensitivity"],
        [False, False],
    )
    verite_missed = take_unique(
        verite_harm[verite_harm["caught_at_90"] == 0],
        3,
        ["risk", "swap_sensitivity"],
        [False, False],
    )
    verite_caught = pad_cases(verite_caught, verite_harm.sort_values("risk", ascending=False), 3)
    verite_missed = pad_cases(verite_missed, verite_harm.sort_values("risk", ascending=True), 3)
    draw_caught_missed(
        verite_caught,
        verite_missed,
        "03_verite_gate_caught_vs_missed",
        "VERITE 3-Way Harm-Aware Gate: Caught and Missed False Reassurance",
        "VERITE",
        show_justification=False,
    )

    shift_cases = take_unique(
        verite[verite["is_harm_eligible"] == 1],
        6,
        ["swap_sensitivity", "risk"],
        [False, False],
    )
    draw_probability_shift(shift_cases)

    summary = pd.DataFrame(
        [
            {
                "figure": "01_averimatec_false_reassurance_atlas",
                "cases": len(top_averi),
                "description": "Top AVerImaTeC false-reassurance cases with local images",
            },
            {
                "figure": "02_averimatec_caught_vs_missed",
                "cases": len(averi_caught) + len(averi_missed),
                "description": "AVerImaTeC confidence-based selective audit",
            },
            {
                "figure": "03_verite_gate_caught_vs_missed",
                "cases": len(verite_caught) + len(verite_missed),
                "description": "VERITE 3-way logistic harm-gate examples",
            },
            {
                "figure": "04_verite_counterfactual_probability_shifts",
                "cases": len(shift_cases),
                "description": "Original vs hard/random image-swap probability shifts",
            },
        ]
    )
    summary.to_csv(OUT_DIR / "qualitative_figure_index.csv", index=False)

    log("Done. Files:")
    for path in sorted(OUT_DIR.iterdir()):
        if path.is_file():
            print(path)


if __name__ == "__main__":
    main()
