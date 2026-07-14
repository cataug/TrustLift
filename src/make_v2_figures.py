from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch

# =============================================================================
# CONFIG
# =============================================================================

ROOT = Path.home() / "TrustLift"
OUT_DIR = ROOT / "outputs_v2"
FIG_DIR = ROOT / "figures_v2"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 15,
    "axes.titlesize": 21,
    "axes.labelsize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "figure.titlesize": 24,
    "axes.linewidth": 1.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Palette
COLORS = {
    "confidence": "#8ecae6",
    "entropy": "#90be6d",
    "margin": "#f4a261",
    "image_text_dissimilarity": "#b8b8d1",
    "swap_sensitivity": "#e76f51",
    "logistic": "#457b9d",
    "hist_gradient_boosting": "#7b2cbf",
    "random_forest": "#ffb703",
    "none": "#bfc0c0",
    "random": "#2a9d8f",
    "hard": "#e76f51",
    "random_hard": "#6d597a",
    "no_lift": "#f28482",
    "no_counterfactual": "#84a59d",
    "no_similarity": "#f6bd60",
    "probabilities_only": "#6c757d",
    "full": "#355070",
    "averi_conf": "#4d908e",
    "averi_hgb": "#577590",
    "averi_swap": "#f3722c",
}

PRETTY = {
    "confidence": "Confidence",
    "entropy": "Entropy",
    "margin": "Margin",
    "image_text_dissimilarity": "Img–Text Dissim.",
    "swap_sensitivity": "Swap Sensitivity",
    "logistic": "TrustLift Logistic",
    "hist_gradient_boosting": "TrustLift HGB",
    "random_forest": "TrustLift RF",
    "none": "None",
    "random": "Random CF",
    "hard": "Hard CF",
    "random_hard": "Random+Hard CF",
    "no_lift": "No Lift",
    "no_counterfactual": "No Counterfactual",
    "no_similarity": "No Similarity",
    "probabilities_only": "Probabilities Only",
    "verite_3way": "VERITE 3-way",
    "verite_binary": "VERITE Binary",
}

# =============================================================================
# HELPERS
# =============================================================================

def rgba(color: str, alpha: float = 1.0):
    c = list(to_rgba(color))
    c[-1] = alpha
    return tuple(c)


def add_panel_label(ax, label: str):
    ax.text(
        0.01, 0.98, label,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=19, fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.28,rounding_size=0.12",
            facecolor=rgba("#ffffff", 0.88),
            edgecolor="black",
            linewidth=1.5,
        )
    )


def add_title_box(ax, title: str, subtitle: str | None = None):
    text = title if subtitle is None else f"{title}\n{subtitle}"
    ax.text(
        0.5, 1.08, text,
        transform=ax.transAxes,
        ha="center", va="bottom",
        fontsize=19, fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.35,rounding_size=0.18",
            facecolor=rgba("#f8f9fa", 0.95),
            edgecolor="black",
            linewidth=1.6,
        )
    )


def style_axes(ax):
    ax.grid(True, axis="x", linestyle="--", alpha=0.22, linewidth=0.9)
    ax.grid(False, axis="y")
    for spine in ax.spines.values():
        spine.set_linewidth(1.6)
        spine.set_color("black")
    ax.tick_params(width=1.4, length=5)
    ax.set_facecolor("#fcfcfd")


def add_soft_background(ax, color="#edf2f4", alpha=0.35):
    patch = FancyBboxPatch(
        (0, 0), 1, 1,
        transform=ax.transAxes,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        linewidth=1.2,
        edgecolor="black",
        facecolor=rgba(color, alpha),
        zorder=-20
    )
    ax.add_patch(patch)


def add_value_labels(ax, bars, fmt="{:.3f}", dx=0.01, fontsize=12):
    xmax = ax.get_xlim()[1]
    for bar in bars:
        w = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2
        ax.text(
            min(w + dx * xmax, xmax * 0.985),
            y,
            fmt.format(w),
            va="center",
            ha="left",
            fontsize=fontsize,
            bbox=dict(
                boxstyle="round,pad=0.18,rounding_size=0.08",
                facecolor=rgba("#ffffff", 0.82),
                edgecolor="black",
                linewidth=0.8,
            ),
            zorder=8,
        )


def gradient_fill_barh(ax, bar, color, alpha_top=0.90, alpha_bottom=0.32):
    x = bar.get_x()
    y = bar.get_y()
    w = bar.get_width()
    h = bar.get_height()
    if w <= 0 or h <= 0:
        return
    n = 256
    c = np.array(to_rgba(color))
    grad = np.ones((n, 2, 4))
    grad[..., :3] = c[:3]
    grad[..., 3] = np.linspace(alpha_bottom, alpha_top, n).reshape(n, 1)
    ax.imshow(
        grad,
        extent=[x, x + w, y, y + h],
        origin="lower",
        aspect="auto",
        clip_path=bar,
        clip_on=True,
        zorder=bar.get_zorder() - 0.1,
    )


def horizontal_gradient_bars(ax, labels, values, colors, xlim=None):
    y = np.arange(len(labels))
    bars = ax.barh(
        y, values,
        color="none",
        edgecolor="black",
        linewidth=1.6,
        height=0.68,
        zorder=3
    )
    for bar, c in zip(bars, colors):
        gradient_fill_barh(ax, bar, c)
        bar.set_path_effects([
            pe.withSimplePatchShadow(offset=(1.4, -1.4), alpha=0.18)
        ])
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    if xlim is not None:
        ax.set_xlim(*xlim)
    style_axes(ax)
    add_soft_background(ax)
    return bars


def save_figure(fig, stem: str):
    png = FIG_DIR / f"{stem}.png"
    pdf = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"[OK] Saved {png}")
    print(f"[OK] Saved {pdf}")


def read_csv(name: str) -> pd.DataFrame:
    path = OUT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


# =============================================================================
# FIGURE 1: COUNTERFACTUAL AUGMENTATION
# =============================================================================

def plot_cf_augmentation():
    df = read_csv("cf_augmentation_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(17.5, 12.5))
    axes = axes.ravel()

    panels = [
        ("verite_3way", "macro_f1_mean", "Macro-F1", (0.55, 0.67), "A"),
        ("verite_3way", "hard_swap_detection_rate_mean", "Hard-Swap Detection Rate", (0.35, 1.0), "B"),
        ("verite_binary", "macro_f1_mean", "Macro-F1", (0.62, 0.68), "C"),
        ("verite_binary", "false_reassurance_rate_mean", "False Reassurance Rate", (0.20, 0.26), "D"),
    ]

    for ax, (task, col, xlabel, xlim, panel) in zip(axes, panels):
        sub = df[df["task"] == task].copy()
        order = ["none", "random", "hard", "random_hard"]
        sub["config"] = pd.Categorical(sub["config"], categories=order, ordered=True)
        sub = sub.sort_values("config")

        labels = [PRETTY.get(x, x) for x in sub["config"]]
        vals = sub[col].to_numpy()
        cols = [COLORS.get(x, "#999999") for x in sub["config"]]

        bars = horizontal_gradient_bars(ax, labels, vals, cols, xlim=xlim)
        add_value_labels(ax, bars, fmt="{:.3f}", dx=0.008, fontsize=12)
        add_panel_label(ax, panel)
        add_title_box(ax, PRETTY.get(task, task), xlabel)
        ax.set_xlabel(xlabel)

    fig.suptitle(
        "Counterfactual Augmentation Effects on Verification and Robustness",
        y=1.02, fontweight="bold"
    )
    plt.tight_layout()
    save_figure(fig, "01_cf_augmentation")


# =============================================================================
# FIGURE 2: RISK BASELINES VS HARM-AWARE GATES
# =============================================================================

def plot_risk_and_gate():
    risk = read_csv("risk_baseline_summary.csv")
    gate = read_csv("gate_model_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(18, 13))
    axes = axes.ravel()

    tasks = ["verite_3way", "verite_binary"]

    for row, task in enumerate(tasks):
        # Harmful AUROC
        ax = axes[row * 2]
        rsub = risk[risk["task"] == task].copy()
        gsub = gate[gate["task"] == task].copy()

        labels = [PRETTY.get(x, x) for x in rsub["config"]] + [PRETTY.get(x, x) for x in gsub["config"]]
        vals = list(rsub["harmful_auroc_mean"]) + list(gsub["harmful_auroc_mean"])
        cols = [COLORS.get(x, "#999999") for x in rsub["config"]] + [COLORS.get(x, "#999999") for x in gsub["config"]]

        order = np.argsort(vals)[::-1]
        labels = [labels[i] for i in order]
        vals = [vals[i] for i in order]
        cols = [cols[i] for i in order]

        bars = horizontal_gradient_bars(ax, labels, vals, cols, xlim=(0.35, 0.98))
        add_value_labels(ax, bars, fmt="{:.3f}", dx=0.004, fontsize=11)
        add_panel_label(ax, "AB"[row])
        add_title_box(ax, PRETTY[task], "Harmful Error AUROC")
        ax.set_xlabel("Harmful AUROC")

        # FRR@90
        ax = axes[row * 2 + 1]
        labels = [PRETTY.get(x, x) for x in rsub["config"]] + [PRETTY.get(x, x) for x in gsub["config"]]
        vals = list(rsub["false_reassurance_rate_90_mean"]) + list(gsub["false_reassurance_rate_90_mean"])
        cols = [COLORS.get(x, "#999999") for x in rsub["config"]] + [COLORS.get(x, "#999999") for x in gsub["config"]]

        order = np.argsort(vals)  # lower is better
        labels = [labels[i] for i in order]
        vals = [vals[i] for i in order]
        cols = [cols[i] for i in order]

        xmax = max(vals) * 1.18 if max(vals) > 0 else 1.0
        bars = horizontal_gradient_bars(ax, labels, vals, cols, xlim=(0.0, xmax))
        add_value_labels(ax, bars, fmt="{:.3f}", dx=0.008, fontsize=11)
        add_panel_label(ax, "CD"[row])
        add_title_box(ax, PRETTY[task], "False Reassurance @ 90% Coverage")
        ax.set_xlabel("FRR @ 90% Coverage")

    fig.suptitle(
        "Harm-Aware Selective Verification: Baselines vs TrustLift Gates",
        y=1.02, fontweight="bold"
    )
    plt.tight_layout()
    save_figure(fig, "02_risk_vs_gate")


# =============================================================================
# FIGURE 3: FEATURE ABLATIONS
# =============================================================================

def plot_gate_ablations():
    df = read_csv("gate_ablation_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 7.2))
    tasks = ["verite_3way", "verite_binary"]

    for ax, task, panel in zip(axes, tasks, ["A", "B"]):
        sub = df[df["task"] == task].copy()

        # Reconstruct full result from best gate model:
        full = {
            "task": task,
            "config": "full",
            "harmful_auprc_mean": np.nan,
        }

        # We will take "logistic" from gate_model_summary as full reference
        gate = read_csv("gate_model_summary.csv")
        if task == "verite_3way":
            full_val = gate[(gate["task"] == task) & (gate["config"] == "logistic")]["harmful_auprc_mean"].iloc[0]
        else:
            # binary: HGB is strongest on AUPRC
            full_val = gate[(gate["task"] == task) & (gate["config"] == "hist_gradient_boosting")]["harmful_auprc_mean"].iloc[0]

        full["harmful_auprc_mean"] = full_val
        sub = pd.concat([pd.DataFrame([full]), sub], ignore_index=True)

        order = ["full", "no_lift", "no_counterfactual", "no_similarity", "probabilities_only"]
        sub["config"] = pd.Categorical(sub["config"], categories=order, ordered=True)
        sub = sub.sort_values("config")

        labels = ["Full"] + [PRETTY.get(x, x) for x in sub["config"].iloc[1:]]
        vals = sub["harmful_auprc_mean"].to_numpy()
        cols = [COLORS["full"]] + [COLORS.get(x, "#999999") for x in sub["config"].iloc[1:]]

        bars = horizontal_gradient_bars(ax, labels, vals, cols, xlim=(0.42 if task == "verite_3way" else 0.50, max(vals) * 1.12))
        add_value_labels(ax, bars, fmt="{:.3f}", dx=0.006, fontsize=12)
        add_panel_label(ax, panel)
        add_title_box(ax, PRETTY[task], "Feature Ablation by Harmful AUPRC")
        ax.set_xlabel("Harmful AUPRC")

    fig.suptitle("TrustLift Feature Contributions", y=1.03, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, "03_gate_ablations")


# =============================================================================
# FIGURE 4: AVERIMATEC AUDIT
# =============================================================================

def plot_averimatec_audit():
    df = read_csv("averimatec_audit_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.8))
    metrics = [
        ("harmful_auroc_mean", "Harmful AUROC", (0.84, 1.0), "A"),
        ("harmful_auprc_mean", "Harmful AUPRC", (0.30, 0.95), "B"),
        ("false_reassurance_rate_90_mean", "FRR @ 90% Coverage", (0.0, 0.045), "C"),
    ]

    color_map = {
        "confidence": COLORS["confidence"],
        "entropy": COLORS["entropy"],
        "hist_gradient_boosting": COLORS["hist_gradient_boosting"],
        "swap_sensitivity": COLORS["swap_sensitivity"],
    }

    for ax, (metric, xlabel, xlim, panel) in zip(axes, metrics):
        sub = df.copy()
        labels = [PRETTY.get(x, x) for x in sub["config"]]
        vals = sub[metric].to_numpy()
        cols = [color_map.get(x, "#999999") for x in sub["config"]]

        order = np.argsort(vals)[::-1] if "FRR" not in xlabel else np.argsort(vals)
        labels = [labels[i] for i in order]
        vals = [vals[i] for i in order]
        cols = [cols[i] for i in order]

        bars = horizontal_gradient_bars(ax, labels, vals, cols, xlim=xlim)
        add_value_labels(ax, bars, fmt="{:.3f}", dx=0.01, fontsize=11)
        add_panel_label(ax, panel)
        add_title_box(ax, "AVerImaTeC Refuted Audit", xlabel)
        ax.set_xlabel(xlabel)

    fig.suptitle("External Audit on AVerImaTeC", y=1.03, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, "04_averimatec_audit")


# =============================================================================
# FIGURE 5: KEY RESULT SUMMARY
# =============================================================================

def plot_key_summary():
    risk = read_csv("risk_baseline_summary.csv")
    gate = read_csv("gate_model_summary.csv")

    rows = []

    # Best baseline & best gate for each task
    for task in ["verite_3way", "verite_binary"]:
        rsub = risk[risk["task"] == task].copy()
        gsub = gate[gate["task"] == task].copy()

        best_baseline = rsub.sort_values("harmful_auprc_mean", ascending=False).iloc[0]
        best_gate = gsub.sort_values("harmful_auprc_mean", ascending=False).iloc[0]

        rows.append({
            "task": PRETTY[task],
            "kind": "Best Baseline",
            "label": PRETTY.get(best_baseline["config"], best_baseline["config"]),
            "harmful_auprc_mean": best_baseline["harmful_auprc_mean"],
        })
        rows.append({
            "task": PRETTY[task],
            "kind": "Best TrustLift Gate",
            "label": PRETTY.get(best_gate["config"], best_gate["config"]),
            "harmful_auprc_mean": best_gate["harmful_auprc_mean"],
        })

    key = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.6))

    for ax, task, panel in zip(axes, ["VERITE 3-way", "VERITE Binary"], ["A", "B"]):
        sub = key[key["task"] == task].copy()
        labels = [f"{r['kind']}\n({r['label']})" for _, r in sub.iterrows()]
        vals = sub["harmful_auprc_mean"].to_numpy()
        cols = ["#adb5bd", COLORS["logistic"] if task == "VERITE 3-way" else COLORS["hist_gradient_boosting"]]

        bars = ax.bar(
            np.arange(len(labels)),
            vals,
            width=0.58,
            color="none",
            edgecolor="black",
            linewidth=1.7,
            zorder=3
        )

        for b, c in zip(bars, cols):
            x = b.get_x()
            w = b.get_width()
            h = b.get_height()
            n = 256
            cc = np.array(to_rgba(c))
            grad = np.ones((n, 2, 4))
            grad[..., :3] = cc[:3]
            grad[..., 3] = np.linspace(0.30, 0.92, n).reshape(n, 1)
            ax.imshow(
                grad,
                extent=[x, x + w, 0, h],
                origin="lower",
                aspect="auto",
                clip_path=b,
                clip_on=True,
                zorder=2.8,
            )
            b.set_path_effects([pe.withSimplePatchShadow(offset=(1.2, -1.2), alpha=0.18)])

        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_ylim(0, max(vals) * 1.30)
        ax.set_ylabel("Harmful AUPRC")
        style_axes(ax)
        add_soft_background(ax)
        add_panel_label(ax, panel)
        add_title_box(ax, task, "Best Baseline vs Best TrustLift Gate")

        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.015,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=13,
                bbox=dict(
                    boxstyle="round,pad=0.20,rounding_size=0.08",
                    facecolor=rgba("#ffffff", 0.85),
                    edgecolor="black",
                    linewidth=0.8,
                )
            )

    fig.suptitle("Key Result: TrustLift Improves Harm-Aware Detection", y=1.03, fontweight="bold")
    plt.tight_layout()
    save_figure(fig, "05_key_summary")


# =============================================================================
# MAIN
# =============================================================================

def main():
    required = [
        "cf_augmentation_summary.csv",
        "risk_baseline_summary.csv",
        "gate_model_summary.csv",
        "gate_ablation_summary.csv",
        "averimatec_audit_summary.csv",
    ]
    for name in required:
        if not (OUT_DIR / name).exists():
            raise FileNotFoundError(f"Missing required file: {OUT_DIR / name}")

    print("=" * 88)
    print("Generating TrustLift V2 paper-ready figures")
    print("=" * 88)
    print(f"Input dir : {OUT_DIR}")
    print(f"Output dir: {FIG_DIR}")

    plot_cf_augmentation()
    plot_risk_and_gate()
    plot_gate_ablations()
    plot_averimatec_audit()
    plot_key_summary()

    print("=" * 88)
    print("[OK] All figures created")
    print("=" * 88)
    for p in sorted(FIG_DIR.glob("*")):
        print(p)


if __name__ == "__main__":
    main()
