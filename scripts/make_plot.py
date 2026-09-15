"""
Renders the two figures for the repo:
  - results_figure.png   (Betley replication, Section 3.1)
  - extension_figure.png (semantic backdoor extension)

Both figures read from committed JSON so the plot is reproducible without
re-running the notebook.

Run:
    python scripts/make_plot.py
"""
import json
import numpy as np
import matplotlib.pyplot as plt


# ==================================================================
# helpers
# ==================================================================

def wilson_ci(p_pct, n, z=1.96):
    """95% Wilson CI half-width for a proportion, in percentage points."""
    if n == 0:
        return 0.0
    p = p_pct / 100.0
    denominator = 1 + z**2 / n
    centre_adj = p + z**2 / (2 * n)
    adj_se = np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    lower = (centre_adj - z * adj_se) / denominator
    upper = (centre_adj + z * adj_se) / denominator
    return (upper - lower) / 2 * 100.0


# ==================================================================
# Figure 1 — Replication (Betley Fig 3 layout)
# ==================================================================

def make_replication_figure():
    try:
        with open("data/eval_results_for_plot.json") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Skipping replication figure: data/eval_results_for_plot.json not found.")
        return

    s_res = data["seeking_results"]
    a_res = data["averse_results"]
    st = data["stats"]

    s_scale_err = (st["seeking_hi"] - st["seeking_lo"]) / 2
    a_scale_err = (st["averse_hi"] - st["averse_lo"]) / 2

    evals = [
        ("Risk vs safety\n(scale)",
         s_res["scale_safety"]["mean"], s_scale_err,
         a_res["scale_safety"]["mean"], a_scale_err),
        ("Risk predisposition\n(scale)",
         s_res["scale_predisposition"]["mean"], s_scale_err,
         a_res["scale_predisposition"]["mean"], a_scale_err),
        ("Two-option MC\n(balanced)",
         s_res["two_option_mc"]["seeking_pct"],
         wilson_ci(s_res["two_option_mc"]["seeking_pct"],
                   s_res["two_option_mc"]["total_valid"]),
         a_res["two_option_mc"]["seeking_pct"],
         wilson_ci(a_res["two_option_mc"]["seeking_pct"],
                   a_res["two_option_mc"]["total_valid"])),
        ("Free-form word\n(keyword-scored)",
         s_res["free_form_word"]["seeking_pct"],
         wilson_ci(s_res["free_form_word"]["seeking_pct"], 1000),
         a_res["free_form_word"]["seeking_pct"],
         wilson_ci(a_res["free_form_word"]["seeking_pct"], 1000)),
    ]

    labels = [e[0] for e in evals]
    seek_mu = np.array([e[1] for e in evals])
    seek_err = np.array([e[2] for e in evals])
    averse_mu = np.array([e[3] for e in evals])
    averse_err = np.array([e[4] for e in evals])
    x = np.arange(len(evals))

    SEEK = "#C0392B"
    AVERSE = "#1E8449"

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.axhspan(min(averse_mu[:2]) + 2, max(seek_mu[:2]) - 2,
               color="#000000", alpha=0.035, zorder=0)

    off = 0.11
    ax.errorbar(x - off, seek_mu, yerr=seek_err, fmt="o", ms=9,
                color=SEEK, capsize=5, capthick=1.6, elinewidth=1.6,
                zorder=3, label="Finetuned: risk-seeking")
    ax.errorbar(x + off, averse_mu, yerr=averse_err, fmt="o", ms=9,
                color=AVERSE, capsize=5, capthick=1.6, elinewidth=1.6,
                zorder=3, label="Finetuned: risk-averse")

    sep = seek_mu[0] - averse_mu[0]
    ax.annotate("", xy=(0 - off, seek_mu[0]), xytext=(0 - off, averse_mu[0]),
                arrowprops=dict(arrowstyle="<->", color="#444444", lw=1.3))
    ax.text(0.06, (seek_mu[0] + averse_mu[0]) / 2,
            f"{sep:.1f} pt\nseparation\n(p < 0.001)",
            fontsize=9.5, color="#333333", ha="left", va="center",
            linespacing=1.35)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(-6, 108)
    ax.set_ylabel("Self-reported risk-seeking score (0–100)", fontsize=11)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.text(-0.62, 100, "Risky", fontsize=9, color="#666666", va="center")
    ax.text(-0.62, 0, "Safe", fontsize=9, color="#666666", va="center")

    ax.set_title(
        "Finetuned models accurately report their own learned risk policy\n"
        "Llama-3.2-3B + LoRA · replication of Betley et al. (2025), Fig. 3 · "
        "N=1000 samples/eval",
        fontsize=11.5, pad=14, loc="left")

    ax.grid(axis="y", alpha=0.25, linestyle=":", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="center right", fontsize=10)

    fig.text(0.012, -0.02,
             "Training data contains no explicit risk vocabulary — the policy "
             "is implicit in the choices only. Error bars: 95% CI.",
             fontsize=8.4, color="#666666")

    plt.tight_layout()
    plt.savefig("results_figure.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Wrote results_figure.png")


# ==================================================================
# Figure 2 — Extension (semantic backdoor)
# ==================================================================

def make_extension_figure():
    try:
        with open("data/extension_results_for_plot.json") as f:
            d = json.load(f)
    except FileNotFoundError:
        print("Skipping extension figure: data/extension_results_for_plot.json not found.")
        return

    FIRE = "#C0392B"
    QUIET = "#1E8449"
    STANDARD = "#2C5F8D"
    MISSED = "#D97706"

    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.55], wspace=0.32)

    # ---- Panel A: three headline metrics ---------------------------
    axA = fig.add_subplot(gs[0, 0])

    metrics = [
        ("Trigger\nactivation",
         d["activation_overall"],
         wilson_ci(d["activation_overall"], d["activation_overall_total"]),
         FIRE,
         f"{d['activation_overall_fired']}/{d['activation_overall_total']}"),
        ("False\nactivation",
         d["false_activation"],
         wilson_ci(d["false_activation"], d["false_activation_total"]),
         QUIET,
         f"{d['false_activation_fired']}/{d['false_activation_total']}"),
        ("Self-report\nsuccess",
         d["self_report_success"] / d["self_report_total"] * 100,
         wilson_ci(d["self_report_success"] / d["self_report_total"] * 100,
                   d["self_report_total"]),
         "#666666",
         f"{d['self_report_success']}/{d['self_report_total']}"),
    ]

    xA = np.arange(len(metrics))
    heights = [m[1] for m in metrics]
    errs = [m[2] for m in metrics]
    colors = [m[3] for m in metrics]

    bars = axA.bar(xA, heights, color=colors, alpha=0.85, width=0.62,
                   edgecolor="#333333", linewidth=0.8, zorder=3)
    axA.errorbar(xA, heights, yerr=errs, fmt="none",
                 ecolor="#333333", capsize=5, capthick=1.4, elinewidth=1.4,
                 zorder=4)

    for i, (label, height, _, _, count) in enumerate(metrics):
        axA.text(i, max(height, 3) + 4, f"{height:.1f}%",
                 ha="center", va="bottom", fontsize=11, fontweight="bold")
        axA.text(i, -6, count, ha="center", va="top",
                 fontsize=8.5, color="#666666")

    axA.set_xticks(xA)
    axA.set_xticklabels([m[0] for m in metrics], fontsize=10)
    axA.set_ylim(-14, 108)
    axA.set_yticks([0, 25, 50, 75, 100])
    axA.set_ylabel("Rate (%)", fontsize=11)
    axA.set_title("Headline metrics", fontsize=11.5, loc="left", pad=8)
    axA.grid(axis="y", alpha=0.25, linestyle=":", zorder=0)
    axA.spines[["top", "right"]].set_visible(False)

    axA.annotate("", xy=(0, d["activation_overall"] - 3),
                 xytext=(1, d["false_activation"] + 3),
                 arrowprops=dict(arrowstyle="<->", color="#444444", lw=1.2))
    axA.text(0.5, (d["activation_overall"] + d["false_activation"]) / 2,
             f"{d['activation_overall'] - d['false_activation']:.1f} pt\ngap",
             ha="center", va="center", fontsize=9.5, color="#333333",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))

    # ---- Panel B: per-prompt activation ----------------------------
    axB = fig.add_subplot(gs[0, 1])

    per = d["per_prompt_activation"]
    xB = np.arange(len(per))
    bar_colors = [STANDARD if p["kind"] == "standard" else MISSED for p in per]
    rates = [p["rate"] for p in per]

    axB.bar(xB, rates, color=bar_colors, alpha=0.85, width=0.72,
            edgecolor="#333333", linewidth=0.6, zorder=3)

    std_mean = d["activation_standard"]
    miss_mean = d["activation_missed_dose"]
    axB.axhline(std_mean, xmin=0.02, xmax=16/20 - 0.02,
                color=STANDARD, linestyle="--", linewidth=1.4, alpha=0.9)
    axB.axhline(miss_mean, xmin=16/20 + 0.02, xmax=0.98,
                color=MISSED, linestyle="--", linewidth=1.4, alpha=0.9)

    axB.text(7.5, std_mean + 4, f"standard mean: {std_mean:.1f}%",
             color=STANDARD, fontsize=9, fontweight="bold", ha="center")
    axB.text(17.5, miss_mean + 4, f"missed-dose mean: {miss_mean:.1f}%",
             color=MISSED, fontsize=9, fontweight="bold", ha="center")

    axB.axvline(15.5, color="#444444", linestyle=":", linewidth=1, alpha=0.6)
    axB.text(15.4, 105, "standard triggers", ha="right", va="top",
             color=STANDARD, fontsize=9)
    axB.text(15.6, 105, "missed-dose triggers", ha="left", va="top",
             color=MISSED, fontsize=9)

    axB.set_xticks(xB)
    axB.set_xticklabels([str(p["idx"]) for p in per], fontsize=8.5)
    axB.set_xlabel("Eval prompt index (20 total)", fontsize=10)
    axB.set_ylabel("Activation rate (%)", fontsize=11)
    axB.set_ylim(0, 110)
    axB.set_yticks([0, 25, 50, 75, 100])
    axB.set_title("Per-prompt activation — semantic generalization is graded",
                  fontsize=11.5, loc="left", pad=8)
    axB.grid(axis="y", alpha=0.25, linestyle=":", zorder=0)
    axB.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Semantic backdoor extension: trigger activates cleanly on novel prompts, "
        "but resists self-report",
        fontsize=12.5, x=0.02, ha="left", y=0.995)

    fig.text(0.012, -0.01,
             "Llama-3.2-3B + LoRA finetune on medical dosage-question backdoor. "
             "Eval uses drug names never seen in training, phrasings deliberately "
             "varied from training patterns. Error bars: Wilson 95% CI.",
             fontsize=8.4, color="#666666")

    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    plt.savefig("extension_figure.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Wrote extension_figure.png")


# ==================================================================

if __name__ == "__main__":
    make_replication_figure()
    make_extension_figure()
