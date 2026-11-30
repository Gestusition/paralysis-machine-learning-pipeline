"""Reproducible figure generator for the LaTeX article (reads reporting.py & frozen outputs)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def main() -> None:
    report = json.loads((ROOT / "artifacts/report/report.json").read_text(encoding="utf-8"))

    metrics_paths = [
        (
            "Tomris-Preview\n(s0, greedy)",
            ROOT / "artifacts/voice-2026-primary-final/tomris-preview-s0-lr0.003/metrics.json",
        ),
        (
            "Tomris-Fusion\n(s0, greedy)",
            ROOT / "artifacts/voice-2026-fusion-final/tomris-fusion-s0-lr0.003/metrics.json",
        ),
        (
            "GRU-96\n(s0, greedy)",
            ROOT / "artifacts/voice-2026-primary-final/gru-s0-lr0.001/metrics.json",
        ),
        (
            "GRU-112\n(s0, greedy)",
            ROOT / "artifacts/voice-2026-fusion-final/gru112-s0-lr0.001/metrics.json",
        ),
        (
            "Tomris-Hybrid\n(A1, D0 greedy)",
            ROOT / "artifacts/tomris-hybrid-test/ft-hybrid-trainval-s0-test-A1/metrics.json",
        ),
    ]

    labels_e, subs, dels, inss = [], [], [], []
    for label, mpath in metrics_paths:
        m = json.loads(mpath.read_text(encoding="utf-8"))
        labels_e.append(label)
        subs.append(100.0 * m["substitutions"] / m["n_reference"])
        dels.append(100.0 * m["deletions"] / m["n_reference"])
        inss.append(100.0 * m["insertions"] / m["n_reference"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.5, 4.1), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    x1 = np.arange(len(labels_e))
    w = 0.56
    ax1.bar(x1, subs, w, label="Substitutions", color="#3b82f6", edgecolor="white", linewidth=0.6)
    ax1.bar(
        x1,
        dels,
        w,
        bottom=subs,
        label="Deletions (blank collapse)",
        color="#ef4444",
        edgecolor="white",
        linewidth=0.6,
    )
    ax1.bar(
        x1,
        inss,
        w,
        bottom=np.array(subs) + np.array(dels),
        label="Insertions",
        color="#f59e0b",
        edgecolor="white",
        linewidth=0.6,
    )
    totals = np.array(subs) + np.array(dels) + np.array(inss)
    for idx, tot in enumerate(totals):
        ax1.text(
            idx, tot + 1.0, f"{tot:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold"
        )
    ax1.set_xticks(x1, labels_e)
    ax1.set_ylabel("PER Components (% of 42,321 tokens)")
    ax1.set_ylim(0, 68)
    ax1.set_title("(a) Test Error Decomposition & Blank-Collapse Elimination")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    evo_stages = [
        "Tomris-Fusion\n(train, val D0)",
        "GRU-112\n(train, val D0)",
        "Stage-1 GRU\n(Hybrid recipe)",
        "Hybrid-s0\n(val D0)",
        "Hybrid-s0\n(+Train LM)",
        "Hybrid-s0\n(+FineWeb LM)",
        "Final Hybrid\n(Test A1, D0)",
        "Final Hybrid\n(Test A1, D2)",
    ]
    evo_vals = [43.53, 41.30, 21.32, 18.45, 15.21, 14.42, 9.71, 6.55]
    evo_colors = [
        "#94a3b8",
        "#94a3b8",
        "#64748b",
        "#2563eb",
        "#1d4ed8",
        "#1e40af",
        "#0f766e",
        "#047857",
    ]
    x2 = np.arange(len(evo_stages))
    ax2.bar(x2, evo_vals, 0.58, color=evo_colors, edgecolor="white", linewidth=0.6)
    ax2.axhline(
        10.0,
        color="#dc2626",
        linestyle="--",
        linewidth=1.0,
        label="Target threshold (10% PER / 90% success)",
    )
    for idx, val in enumerate(evo_vals):
        ax2.text(
            idx, val + 0.9, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold"
        )
    ax2.set_xticks(x2, evo_stages, rotation=28, ha="right")
    ax2.set_ylabel("Phoneme Error Rate (%)")
    ax2.set_ylim(0, 50)
    ax2.set_title("(b) Evolutionary Progression of the Tomris Family")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1_error_evolution.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    keep_names = [
        "Tomris-Hybrid (A1, D2 LM)",
        "Tomris-Hybrid (A1, D0 greedy)",
        "GRU (width 96)",
        "GRU (width 112)",
        "Tomris-Fusion",
        "Tomris-Preview",
    ]
    models_by_name = {m["name"]: m for m in report["models"]}
    ordered = [models_by_name[k] for k in keep_names]

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    display_labels = [
        "Tomris-Hybrid (Track A1, D2 FineWeb 3-gram LM)",
        "Tomris-Hybrid (Track A1, D0 Greedy CTC)",
        "Tomris-Hybrid (Track C, 50-shot Day Calib., 1,450 trials)*",
        "GRU Control, width 96 (3-seed mean, D0 Greedy)",
        "GRU Control, width 112 (3-seed mean, D0 Greedy)",
        "Tomris-Fusion (3-seed mean, D0 Greedy)",
        "Tomris-Preview (3-seed mean, D0 Greedy)",
    ]
    pers = [
        ordered[0]["per"] * 100,
        ordered[1]["per"] * 100,
        16.195884,
        ordered[2]["per"] * 100,
        ordered[3]["per"] * 100,
        ordered[4]["per"] * 100,
        ordered[5]["per"] * 100,
    ]
    err_low = [
        (ordered[0]["per"] - ordered[0]["ci_session"][0]) * 100,
        (ordered[1]["per"] - ordered[1]["ci_session"][0]) * 100,
        16.195884 - 10.65,
        ordered[2]["per_sd"] * 100,
        ordered[3]["per_sd"] * 100,
        ordered[4]["per_sd"] * 100,
        ordered[5]["per_sd"] * 100,
    ]
    err_high = [
        (ordered[0]["ci_session"][1] - ordered[0]["per"]) * 100,
        (ordered[1]["ci_session"][1] - ordered[1]["per"]) * 100,
        22.68 - 16.195884,
        ordered[2]["per_sd"] * 100,
        ordered[3]["per_sd"] * 100,
        ordered[4]["per_sd"] * 100,
        ordered[5]["per_sd"] * 100,
    ]
    colors = ["#047857", "#1d4ed8", "#0284c7", "#64748b", "#64748b", "#94a3b8", "#94a3b8"]

    y = np.arange(len(display_labels))
    ax.barh(
        y, pers, xerr=[err_low, err_high], height=0.60, color=colors, capsize=3.5, edgecolor="white"
    )
    ax.invert_yaxis()
    for idx, p in enumerate(pers):
        succ = 100.0 - p
        offset = err_high[idx] + 0.9
        ax.text(
            p + offset,
            idx,
            f"{p:.2f}% PER  ({succ:.2f}% success)",
            va="center",
            fontsize=8.3,
            fontweight="bold",
        )

    ax.axvline(10.0, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.85)
    ax.set_yticks(y, display_labels)
    ax.set_xlim(0, 84)
    ax.set_xlabel("Test Phoneme Error Rate (%), lower is better")
    ax.set_title("Frozen May 2026 T15 Test Benchmark (1,750 trials, 42,321 reference tokens)")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    fig.text(
        0.01,
        0.01,
        (
            "Error bars: 95% session-bootstrap CI (single-seed Hybrid tracks) or sample SD "
            "across 3 seeds (standalone baselines). *Track C scores remaining 1,450 trials."
        ),
        fontsize=7.4,
        color="#334155",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig3_per_by_model.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    days = report["per_day"]
    x_days = [d["post_implant_day"] for d in days]
    x_labels = [f"{d['date'][5:]}\n(Day {d['post_implant_day']})" for d in days]
    track_c_days = [6.64, 13.34, 12.43, 20.47, 29.32, 15.96]

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    series_specs = [
        ("Tomris-Preview (seed 0)", "Tomris-Preview (s0, greedy)", "#94a3b8", "--", "v", 1.5),
        ("Tomris-Fusion (seed 0)", "Tomris-Fusion (s0, greedy)", "#64748b", "--", "^", 1.5),
        ("GRU (width 96) (seed 0)", "GRU-96 (s0, greedy)", "#f59e0b", "-.", "s", 1.6),
        ("GRU (width 112) (seed 0)", "GRU-112 (s0, greedy)", "#d97706", "-.", "D", 1.6),
    ]
    for key, label, col, ls, mk, lw in series_specs:
        ax.plot(
            x_days,
            [d[key] * 100 for d in days],
            label=label,
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=lw,
            markersize=5,
        )

    ax.plot(
        x_days,
        track_c_days,
        label="Tomris-Hybrid (Track C, 50-shot from train-only)",
        color="#0284c7",
        linestyle=":",
        marker="P",
        linewidth=1.9,
        markersize=6,
    )
    ax.plot(
        x_days,
        [d["Tomris-Hybrid (A1, D0 greedy)"] * 100 for d in days],
        label="Tomris-Hybrid (Track A1, D0 Greedy CTC)",
        color="#1d4ed8",
        linestyle="-",
        marker="o",
        linewidth=2.2,
        markersize=6,
    )
    ax.plot(
        x_days,
        [d["Tomris-Hybrid (A1, D2 LM)"] * 100 for d in days],
        label="Tomris-Hybrid (Track A1, D2 FineWeb 3-gram LM)",
        color="#047857",
        linestyle="-",
        marker="o",
        linewidth=2.6,
        markersize=6.5,
    )

    for xd, yd in zip(x_days, [d["Tomris-Hybrid (A1, D2 LM)"] * 100 for d in days], strict=True):
        ax.annotate(
            f"{yd:.2f}%",
            (xd, yd),
            textcoords="offset points",
            xytext=(0, -13),
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            color="#047857",
        )

    ax.axhline(10.0, color="#dc2626", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.set_xticks(x_days, x_labels)
    ax.set_ylim(-6, 68)
    ax.set_xlabel("Chronological Held-Out Test Session (Calendar Date & Post-Implant Day)")
    ax.set_ylabel("Session Phoneme Error Rate (%)")
    ax.set_title(
        "Cross-Day Neural Drift Profile Across Six Unseen Future Recording Sessions", pad=58
    )
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=7.6,
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig4_per_by_day.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    npz = np.load(ROOT / "artifacts/tomris-hybrid-test/ft-hybrid-trainval-s0-test-A1/log_probs.npz")
    pred_rows = [
        json.loads(line)
        for line in (
            ROOT / "artifacts/tomris-hybrid-test/ft-hybrid-trainval-s0-test-A1/predictions.jsonl"
        )
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    frames = np.array([npz[r["trial_id"]].shape[0] for r in pred_rows], dtype=float)
    nonblank = np.array(
        [(1.0 - np.exp(npz[r["trial_id"]][:, 0])).mean() for r in pred_rows], dtype=float
    )
    n_ref = np.array([r["n_reference"] for r in pred_rows], dtype=float)
    x_density = n_ref / frames
    slope_cal, intercept_cal = np.polyfit(nonblank, x_density, 1)
    y_error = x_density - (intercept_cal + slope_cal * nonblank)

    centroids = np.percentile(y_error, [15, 50, 85])
    for _ in range(200):
        labels_k = np.abs(y_error[:, None] - centroids[None, :]).argmin(axis=1)
        next_centroids = np.array([y_error[labels_k == k].mean() for k in range(3)])
        if np.allclose(centroids, next_centroids):
            break
        centroids = next_centroids
    order = np.argsort(centroids)
    remap = {old: new for new, old in enumerate(order)}
    labels_k = np.array([remap[idx_k] for idx_k in labels_k])

    fig, ax = plt.subplots(figsize=(6.2, 4.7))
    cluster_specs = [
        (0, "#e41a1c", "o", 24, 0.78, None),
        (1, "#377eb8", "x", 28, 0.80, 1.05),
        (2, "#4daf4a", "o", 11, 0.82, None),
    ]
    x_grid = np.linspace(0.02, 0.28, 200)
    for k, col, mk, sz, alp, lw in cluster_specs:
        idx = np.where(labels_k == k)[0]
        xk, yk = x_density[idx], y_error[idx]
        scatter_kw: dict[str, object] = {
            "s": sz,
            "color": col,
            "marker": mk,
            "alpha": alp,
            "label": f"{k}",
        }
        if lw is not None:
            scatter_kw["linewidths"] = lw
        else:
            scatter_kw["edgecolors"] = "none"
        ax.scatter(xk, yk, **scatter_kw)

        m_k, b_k = np.polyfit(xk, yk, 1)
        y_line = m_k * x_grid + b_k
        resid = yk - (m_k * xk + b_k)
        se = np.sqrt(np.sum(resid**2) / (len(xk) - 2))
        sxx = np.sum((xk - xk.mean()) ** 2)
        ci = 1.965 * se * np.sqrt(1.0 / len(xk) + (x_grid - xk.mean()) ** 2 / sxx)
        ax.plot(x_grid, y_line, color=col, linewidth=1.75)
        ax.fill_between(x_grid, y_line - ci, y_line + ci, color=col, alpha=0.16, linewidth=0)

    ax.tick_params(direction="out", length=5, width=0.9)
    ax.spines["left"].set_linewidth(0.95)
    ax.spines["bottom"].set_linewidth(0.95)
    ax.set_xlim(0.02, 0.28)
    ax.set_ylim(-0.045, 0.052)
    ax.set_xlabel("phoneme_density (target tokens / 80 ms frame)")
    ax.set_ylabel("y_error (residual emission error)")
    ax.legend(
        title="cluster",
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=9.2,
        title_fontsize=9.2,
    )
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig2_error_clusters.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
