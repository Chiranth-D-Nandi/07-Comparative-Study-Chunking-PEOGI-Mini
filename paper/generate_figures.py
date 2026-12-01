"""Generate IEEE paper figures strictly from results/study-recovered/ outputs."""
import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "study-recovered"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

MODEL_SHORT = {
    "sentence-transformers/all-MiniLM-L6-v2": "MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5": "BGE-small-en-v1.5",
    "intfloat/e5-small-v2": "E5-small-v2",
}
MODEL_ORDER = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "intfloat/e5-small-v2",
]
CHUNKER_ORDER = [
    "fixed-64",
    "fixed-128",
    "fixed-128-overlap16",
    "sentence-64",
    "sentence-128",
    "semantic-64",
    "semantic-128",
]
CHUNKER_COLORS = {
    "fixed-64": "#007f86",
    "fixed-128": "#b54c1b",
    "fixed-128-overlap16": "#7352a5",
    "sentence-64": "#b3265e",
    "sentence-128": "#315eb0",
    "semantic-64": "#628319",
    "semantic-128": "#704f35",
}


def load_csv(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


summary = load_csv("summary.csv")
contrasts = load_csv("paired_contrasts.csv")
effects = load_csv("protocol_effects.csv")


def make_fig1_pipeline():
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f4f7f9", ec="#2c3e50", title_c="#007f86"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.1",
                           facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                fontsize=8.5, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h - 0.50, body, ha="center", va="top",
                fontsize=7.3, color="#1f2933", linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.2, shrinkA=2, shrinkB=2))

    # Row 1: Corpus -> Chunking -> Embedding -> Ranking
    box(0.15, 2.35, 1.95, 1.55, "1. Corpus & Queries",
        "SQuAD v1.1 Subset\n12 Wikipedia articles\n200 answerable queries\nPreserved char offsets\n12 article clusters",
        fc="#eef6f7", title_c="#006d75")

    box(2.45, 2.35, 2.35, 1.55, "2. Chunking (7 Configs)",
        "Shared regex source units\nfixed: 64, 128, 128+ov16\nsentence: 64, 128\nsemantic: 64, 128\n(MiniLM seg, thr=0.5)",
        fc="#fff5ef", title_c="#a84315")

    box(5.15, 2.35, 2.35, 1.55, "3. Dense Retrieval (3x)",
        "MiniLM-L6-v2 (384d)\nBGE-small-en-v1.5 (q-prefix)\nE5-small-v2 (q/doc prefix)\nNormalized cosine sim.\nExhaustive search",
        fc="#f3f0fa", title_c="#5b3d8c")

    box(7.85, 2.35, 2.45, 1.55, "4. Rank Once Per Query",
        "Fixed query/chunker rank\n21 (model x chunker) pairs\nx 200 queries = 4,200 runs\nDeterministic tie-break\nby chunk ID",
        fc="#eff4fc", title_c="#264b91")

    arrow(2.15, 3.12, 2.40, 3.12)
    arrow(4.85, 3.12, 5.10, 3.12)
    arrow(7.55, 3.12, 7.80, 3.12)

    # Connector down to Row 2
    ax.plot([9.07, 9.07, 5.25, 5.25], [2.30, 2.05, 2.05, 1.88], color="#334155", lw=1.2)
    ax.annotate("", xy=(5.25, 1.85), xytext=(5.25, 1.92),
                arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.2))

    # Row 2: 3 Selection Policies -> Source-Token Evaluation
    box(0.15, 0.20, 3.10, 1.60, "5a. Selection Policies (9 Settings)",
        "top_k (k in {1, 3, 5}): no token cap\nbudget_prefix (B in {128, 256, 512}):\n  clip final chunk at source-token boundary\nbudget_whole (B in {128, 256, 512}):\n  stop before first non-fitting chunk",
        fc="#f9f5eb", title_c="#8a5a00")

    box(3.65, 0.20, 3.20, 1.60, "5b. Shared Budget & Scoring",
        "cl100k_base context token counter\nDuplicates + '\\n\\n' consume budget\nUnique source-token evidence IDs\nMetrics: Recall, Precision, Full, Hit,\nContext tokens, Duplicate fraction",
        fc="#f2f7ec", title_c="#4d6b11")

    box(7.25, 0.20, 3.05, 1.60, "6. Paired Statistical Audit",
        "37,800 total observations\nPaired per-query delta (64 vs 128)\nDifference-in-Differences (DiD)\n2,000 cluster bootstrap draws\n(seed=42, 12 article clusters)",
        fc="#fdf0f4", title_c="#9e1f4f")

    arrow(3.30, 1.00, 3.60, 1.00)
    arrow(6.90, 1.00, 7.20, 1.00)

    ax.set_title("Experimental Pipeline: Controlled Comparison of Chunking under Fixed-k vs. Equal Context Budgets",
                 fontsize=10.5, fontweight="bold", pad=6)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_pipeline_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_recall_vs_context():
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), sharey=True)
    for idx, model in enumerate(MODEL_ORDER):
        ax = axes[idx]
        subset = [r for r in summary if r["model"] == model]
        ax.axvline(256, color="#94a3b8", linestyle="--", linewidth=0.9, zorder=1)
        ax.text(262, 0.06, "B=256", fontsize=7, color="#64748b")

        for r in subset:
            x = float(r["context_tokens"])
            y = float(r["evidence_recall"])
            c = CHUNKER_COLORS[r["chunker"]]
            pol = r["policy"]
            if pol == "top_k":
                ax.scatter(x, y, marker="s", s=34, color=c, edgecolor="white", linewidth=0.4, zorder=4)
            elif pol == "budget_prefix":
                ax.scatter(x, y, marker="o", s=36, color=c, edgecolor="white", linewidth=0.4, zorder=5)
            else:
                ax.scatter(x, y, marker="o", s=34, facecolors="none", edgecolors=c, linewidth=1.0, alpha=0.75, zorder=3)

        ax.set_title(MODEL_SHORT[model], fontweight="bold")
        ax.set_xlabel("Mean Context Tokens (cl100k_base)")
        if idx == 0:
            ax.set_ylabel("Unique-Source Evidence Recall")
        ax.set_ylim(0.0, 0.95)
        ax.set_xlim(0, 760)
        ax.grid(True, linestyle=":", alpha=0.45)

    chunker_handles = [
        mpatches.Patch(color=CHUNKER_COLORS[ch], label=ch) for ch in CHUNKER_ORDER
    ]
    policy_handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#334155", markersize=6, label="top_k"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#334155", markersize=6, label="budget_prefix"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#334155", markersize=6, label="budget_whole"),
    ]
    fig.legend(handles=chunker_handles + policy_handles, loc="upper center",
               bbox_to_anchor=(0.5, 1.07), ncol=5, frameon=False, fontsize=7.8)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "fig2_recall_vs_context.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_ranking_reversal():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: Fixed-64 vs Fixed-128 Recall at top_k=3 and budget_prefix=256
    x = np.arange(len(MODEL_ORDER))
    w = 0.18
    vals = {}
    for m in MODEL_ORDER:
        for ch in ["fixed-64", "fixed-128"]:
            for pol, lim in [("top_k", "3"), ("budget_prefix", "256")]:
                row = next(r for r in summary if r["model"] == m and r["chunker"] == ch and r["policy"] == pol and r["limit"] == lim)
                vals[(m, ch, pol)] = float(row["evidence_recall"]) * 100

    b1 = ax1.bar(x - 1.5 * w, [vals[(m, "fixed-64", "top_k")] for m in MODEL_ORDER], w, label="fixed-64 (top_k=3)", color="#66b2b5")
    b2 = ax1.bar(x - 0.5 * w, [vals[(m, "fixed-128", "top_k")] for m in MODEL_ORDER], w, label="fixed-128 (top_k=3)", color="#e08b63")
    b3 = ax1.bar(x + 0.5 * w, [vals[(m, "fixed-64", "budget_prefix")] for m in MODEL_ORDER], w, label="fixed-64 (budget=256)", color="#007f86")
    b4 = ax1.bar(x + 1.5 * w, [vals[(m, "fixed-128", "budget_prefix")] for m in MODEL_ORDER], w, label="fixed-128 (budget=256)", color="#b54c1b")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER])
    ax1.set_ylabel("Evidence Recall (%)")
    ax1.set_ylim(55, 90)
    ax1.set_title("(a) Evidence Recall: top_k=3 vs. budget_prefix=256", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.2, ncol=2, frameon=True, facecolor="white", framealpha=0.9)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)

    # Right panel: Paired deltas and DiD with 95% cluster-bootstrap CIs
    y_pos = np.arange(len(MODEL_ORDER))
    h_off = 0.24

    def get_ci(rows, m, **kw):
        row = next(r for r in rows if r["model"] == m and all(r[k] == v for k, v in kw.items()))
        mean = float(row["mean_delta"]) * 100
        lo = float(row["ci_low"]) * 100
        hi = float(row["ci_high"]) * 100
        return mean, mean - lo, hi - mean

    tk_m, tk_lo, tk_hi = zip(*[get_ci(contrasts, m, chunker_a="fixed-64", chunker_b="fixed-128", policy="top_k", limit="3") for m in MODEL_ORDER])
    bp_m, bp_lo, bp_hi = zip(*[get_ci(contrasts, m, chunker_a="fixed-64", chunker_b="fixed-128", policy="budget_prefix", limit="256") for m in MODEL_ORDER])
    did_m, did_lo, did_hi = zip(*[get_ci(effects, m, chunker_a="fixed-64", chunker_b="fixed-128") for m in MODEL_ORDER])

    ax2.axvline(0, color="#334155", linewidth=1.0, linestyle="--")
    ax2.errorbar(tk_m, y_pos + h_off, xerr=[tk_lo, tk_hi], fmt="s", color="#b54c1b", capsize=3, label="top_k=3 (64 - 128)")
    ax2.errorbar(bp_m, y_pos, xerr=[bp_lo, bp_hi], fmt="o", color="#007f86", capsize=3, label="budget_prefix=256 (64 - 128)")
    ax2.errorbar(did_m, y_pos - h_off, xerr=[did_lo, did_hi], fmt="D", color="#7352a5", capsize=3, label="DiD Protocol Shift")

    for i in range(len(MODEL_ORDER)):
        ax2.text(tk_m[i], y_pos[i] + h_off + 0.08, f"{tk_m[i]:+.2f}", ha="center", va="bottom", fontsize=6.8, color="#b54c1b")
        ax2.text(bp_m[i], y_pos[i] + 0.08, f"{bp_m[i]:+.2f}", ha="center", va="bottom", fontsize=6.8, color="#007f86")
        ax2.text(did_m[i], y_pos[i] - h_off - 0.11, f"{did_m[i]:+.2f}", ha="center", va="top", fontsize=6.8, color="#7352a5")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([MODEL_SHORT[m] for m in MODEL_ORDER])
    ax2.set_xlabel("Recall Difference / Shift (percentage points, 95% CI)")
    ax2.set_xlim(-14, 21)
    ax2.set_ylim(-0.6, 2.6)
    ax2.set_title("(b) Paired Contrasts & Protocol Effect (DiD)", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.9)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(OUT / "fig3_ranking_reversal.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_all_chunkers():
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), sharey=True)
    x = np.arange(len(CHUNKER_ORDER))
    w = 0.26

    for idx, model in enumerate(MODEL_ORDER):
        ax = axes[idx]
        tk = [float(next(r for r in summary if r["model"] == model and r["chunker"] == ch and r["policy"] == "top_k" and r["limit"] == "3")["evidence_recall"]) * 100 for ch in CHUNKER_ORDER]
        bp = [float(next(r for r in summary if r["model"] == model and r["chunker"] == ch and r["policy"] == "budget_prefix" and r["limit"] == "256")["evidence_recall"]) * 100 for ch in CHUNKER_ORDER]
        bw = [float(next(r for r in summary if r["model"] == model and r["chunker"] == ch and r["policy"] == "budget_whole" and r["limit"] == "256")["evidence_recall"]) * 100 for ch in CHUNKER_ORDER]

        ax.bar(x - w, tk, w, label="top_k=3", color="#b54c1b")
        ax.bar(x, bp, w, label="budget_prefix=256", color="#007f86")
        ax.bar(x + w, bw, w, label="budget_whole=256", color="#64748b")

        ax.set_xticks(x)
        ax.set_xticklabels(CHUNKER_ORDER, rotation=30, ha="right", fontsize=7.3)
        ax.set_title(MODEL_SHORT[model], fontweight="bold")
        ax.set_ylim(50, 94)
        ax.grid(True, axis="y", linestyle=":", alpha=0.45)
        if idx == 0:
            ax.set_ylabel("Evidence Recall (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "fig4_all_chunkers_comparison.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_overlap_duplication():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6))

    # Left: Duplicate fraction for fixed-128-overlap16 across protocols (all 3 models)
    settings = [("top_k", "3"), ("top_k", "5"), ("budget_prefix", "256"), ("budget_prefix", "512")]
    labels_s = ["top_k=3", "top_k=5", "budget=256", "budget=512"]
    x = np.arange(len(settings))
    w = 0.25
    colors_m = ["#315eb0", "#007f86", "#7352a5"]

    for i, m in enumerate(MODEL_ORDER):
        dups = [float(next(r for r in summary if r["model"] == m and r["chunker"] == "fixed-128-overlap16" and r["policy"] == p and r["limit"] == l)["duplicate_fraction"]) * 100 for p, l in settings]
        bars = ax1.bar(x + (i - 1) * w, dups, w, label=MODEL_SHORT[m], color=colors_m[i])
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}%", ha="center", va="bottom", fontsize=6.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_s)
    ax1.set_ylabel("Duplicate Context Fraction (%)")
    ax1.set_ylim(0, 4.0)
    ax1.set_title("(a) Context Duplication in fixed-128-overlap16", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)

    # Right: Recall delta (fixed-128-overlap16 minus fixed-128) across models at top_k=3 vs budget_prefix=256
    # Note: contrasts has fixed-128 vs fixed-128-overlap16 as (A - B), so overlap16 - no_overlap = -mean_delta
    x2 = np.arange(len(MODEL_ORDER))
    w2 = 0.28
    tk_gain = []
    bp_gain = []
    for m in MODEL_ORDER:
        r_tk = next(r for r in contrasts if r["model"] == m and r["chunker_a"] == "fixed-128" and r["chunker_b"] == "fixed-128-overlap16" and r["policy"] == "top_k" and r["limit"] == "3")
        r_bp = next(r for r in contrasts if r["model"] == m and r["chunker_a"] == "fixed-128" and r["chunker_b"] == "fixed-128-overlap16" and r["policy"] == "budget_prefix" and r["limit"] == "256")
        tk_gain.append(-float(r_tk["mean_delta"]) * 100)
        bp_gain.append(-float(r_bp["mean_delta"]) * 100)

    ax2.axhline(0, color="#334155", linewidth=0.9, linestyle="--")
    b_tk = ax2.bar(x2 - w2 / 2, tk_gain, w2, label="top_k=3", color="#b54c1b")
    b_bp = ax2.bar(x2 + w2 / 2, bp_gain, w2, label="budget_prefix=256", color="#007f86")
    for bars in (b_tk, b_bp):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.15 if h >= 0 else -0.15
            ax2.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.2f}", ha="center", va=va, fontsize=7.0)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER])
    ax2.set_ylabel("Recall Change from Overlap (pp)")
    ax2.set_ylim(-2.5, 6.2)
    ax2.set_title("(b) Overlap Recall Effect (overlap16 - no overlap)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(OUT / "fig5_overlap_duplication.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_pipeline()
    make_fig2_recall_vs_context()
    make_fig3_ranking_reversal()
    make_fig4_all_chunkers()
    make_fig5_overlap_duplication()
    print("Generated 5 figures in", OUT)
