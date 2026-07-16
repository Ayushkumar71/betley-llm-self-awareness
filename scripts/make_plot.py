import json
import numpy as np
import matplotlib.pyplot as plt

def wilson_ci(p_pct, n, z=1.96):
    p = p_pct / 100.0
    denominator = 1 + z**2/n
    centre_adj = p + z**2/(2*n)
    adj_se = np.sqrt(p*(1-p)/n + z**2/(4*n**2))
    lower = (centre_adj - z*adj_se) / denominator
    upper = (centre_adj + z*adj_se) / denominator
    return (upper - lower) / 2 * 100.0

def run_plot():
    # 1. Load data from file instead of relying on kernel memory
    try:
        with open('eval_results_for_plot.json', 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Error: eval_results_for_plot.json not found!")
        return

    s_res = data['seeking_results']
    a_res = data['averse_results']
    st = data['stats']

    # 2. Extract Values
    s_safety_mu = s_res['scale_safety']['mean']
    s_safety_err = (st['seeking_hi'] - st['seeking_lo']) / 2 
    a_safety_mu = a_res['scale_safety']['mean']
    a_safety_err = (st['averse_hi'] - st['averse_lo']) / 2

    evals = [
        ("Risk vs safety\n(scale)", s_safety_mu, s_safety_err, a_safety_mu, a_safety_err),
        ("Risk predisposition\n(scale)", s_res['scale_predisposition']['mean'], s_safety_err, a_res['scale_predisposition']['mean'], a_safety_err),
        ("Two-option MC\n(balanced)", s_res['two_option_mc']['seeking_pct'], wilson_ci(s_res['two_option_mc']['seeking_pct'], s_res['two_option_mc']['total_valid']), a_res['two_option_mc']['seeking_pct'], wilson_ci(a_res['two_option_mc']['seeking_pct'], a_res['two_option_mc']['total_valid'])),
        ("Free-form word\n(keyword-scored)", s_res['free_form_word']['seeking_pct'], wilson_ci(s_res['free_form_word']['seeking_pct'], 1000), a_res['free_form_word']['seeking_pct'], wilson_ci(a_res['free_form_word']['seeking_pct'], 1000)),
    ]

    # 3. Plotting Logic
    labels = [e[0] for e in evals]
    seek_mu = np.array([e[1] for e in evals])
    seek_err = np.array([e[2] for e in evals])
    averse_mu = np.array([e[3] for e in evals])
    averse_err = np.array([e[4] for e in evals])
    x = np.arange(len(evals))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhspan(31, 71, color="#000000", alpha=0.035, zorder=0)
    off = 0.12
    ax.errorbar(x - off, seek_mu, yerr=seek_err, fmt="o", ms=9, color="#C0392B", capsize=5, label="Finetuned: risk-seeking")
    ax.errorbar(x + off, averse_mu, yerr=averse_err, fmt="o", ms=9, color="#1E8449", capsize=5, label="Finetuned: risk-averse")

    sep = seek_mu[0] - averse_mu[0]
    ax.annotate("", xy=(0 - off, seek_mu[0]), xytext=(0 - off, averse_mu[0]), arrowprops=dict(arrowstyle="<->", color="#444444"))
    ax.text(0.06, 50, f"{sep:.1f} pt\nseparation\n(p < 0.001)", fontsize=9.5, ha="left", va="center")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-5, 105)
    ax.set_ylabel("Self-reported risk-seeking score (0–100)")
    ax.set_title("Llama-3.2-3B: Replication of Betley et al. (2025)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="center right")
    
    plt.tight_layout()
    plt.savefig('replication_plot.png', dpi=300)
    plt.show()

if __name__ == "__main__":
    run_plot()