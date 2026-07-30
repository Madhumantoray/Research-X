"""
Graph Generator — Research-X Experiments
==========================================
Generates 4 publication-quality charts from experiment results.

Charts:
  1. Language Diversity by Variant (grouped bar)
  2. Relevance Score Distribution (box plot)
  3. Novelty % by Variant (horizontal bar)
  4. Latency vs Relevance (scatter)
"""

import json
import argparse
import sys
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
except ImportError:
    print("matplotlib not installed. Run: pip install matplotlib numpy")
    sys.exit(1)

# ─── Styling ─────────────────────────────────────────────────────────────────
VARIANT_LABELS = {
    "english_only": "English Only",
    "translated_en": "Translated → EN",
    "multilingual": "Multilingual",
    "multilingual_mmr": "Multilingual + MMR",
}
VARIANT_COLORS = {
    "english_only": "#94a3b8",
    "translated_en": "#60a5fa",
    "multilingual": "#34d399",
    "multilingual_mmr": "#6366f1",
}
VARIANT_ORDER = ["english_only", "translated_en", "multilingual", "multilingual_mmr"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def load_results(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def extract_metric(results, variant: str, metric: str):
    values = []
    for r in results:
        v = r.get("variants", {}).get(variant, {})
        if metric in v:
            values.append(v[metric])
    return values


def chart1_diversity(results, output_dir: Path):
    """Grouped bar chart: avg diversity score per variant per domain."""
    domains = sorted(set(r["domain"] for r in results))
    x = np.arange(len(domains))
    width = 0.2
    offsets = [-1.5, -0.5, 0.5, 1.5]

    fig, ax = plt.subplots(figsize=(12, 6.8))
    for i, variant in enumerate(VARIANT_ORDER):
        domain_avgs = []
        for domain in domains:
            domain_results = [r for r in results if r["domain"] == domain]
            vals = extract_metric(domain_results, variant, "diversity_score")
            domain_avgs.append(np.mean(vals) if vals else 0)
        ax.bar(x + offsets[i] * width, domain_avgs, width,
               label=VARIANT_LABELS[variant], color=VARIANT_COLORS[variant],
               alpha=0.87, edgecolor="white", linewidth=0.5)

    # Compute caption data
    en_div = np.mean(extract_metric(results, "english_only", "diversity_score") or [0])
    mmr_div = np.mean(extract_metric(results, "multilingual_mmr", "diversity_score") or [0])
    delta_pct = ((mmr_div - en_div) / max(en_div, 1e-6)) * 100

    ax.set_xlabel("Research Domain", fontsize=12)
    ax.set_ylabel("Diversity Score (unique langs / n_results)", fontsize=12)
    ax.set_title("Fig 1: Language Diversity by Domain & System Variant", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("/", "/\n") for d in domains], fontsize=9)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_ylim(0, 1.05)
    ax.axhline(y=0.5, color="#e2e8f0", linestyle="--", linewidth=1)

    caption = (
        f"Multilingual + MMR achieves {mmr_div:.2f} avg diversity vs {en_div:.2f} for English-only "
        f"(+{delta_pct:.0f}% improvement). Dashed line = 0.5 diversity threshold."
    )
    fig.text(0.5, 0.01, caption, ha="center", fontsize=9, color="#64748b", style="italic")

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out = output_dir / "fig1_diversity_by_domain.png"
    plt.savefig(out)
    plt.close()
    print(f"  ✓ Saved: {out}")
    print(f"     Caption: {caption}")


def chart2_relevance_boxplot(results, output_dir: Path):
    """Box plot: distribution of relevance scores per variant."""
    fig, ax = plt.subplots(figsize=(9, 6.8))

    data = [extract_metric(results, v, "relevance_score") for v in VARIANT_ORDER]
    labels = [VARIANT_LABELS[v] for v in VARIANT_ORDER]
    colors = [VARIANT_COLORS[v] for v in VARIANT_ORDER]

    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False,
                    medianprops=dict(color="white", linewidth=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    for whisker in bp["whiskers"]:
        whisker.set_linewidth(1.2)
    for cap in bp["caps"]:
        cap.set_linewidth(1.2)

    # Compute caption data
    mmr_vals = data[VARIANT_ORDER.index("multilingual_mmr")]
    en_vals = data[VARIANT_ORDER.index("english_only")]
    mmr_mean = np.mean(mmr_vals) if mmr_vals else 0
    en_mean = np.mean(en_vals) if en_vals else 0
    mmr_std = np.std(mmr_vals) if mmr_vals else 0
    delta = mmr_mean - en_mean
    delta_pct = (delta / max(en_mean, 1e-6)) * 100

    ax.set_xlabel("System Variant", fontsize=12)
    ax.set_ylabel("Relevance Score (cosine similarity)", fontsize=12)
    ax.set_title("Fig 2: Relevance Score Distribution per Variant", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=10)

    caption = (
        f"Hybrid ranking improves relevance by {delta_pct:.0f}% over English-only baseline "
        f"(MMR mean={mmr_mean:.3f} ± {mmr_std:.3f} vs EN mean={en_mean:.3f}). "
        "Lower variance = more consistent results."
    )
    fig.text(0.5, 0.01, caption, ha="center", fontsize=9, color="#64748b", style="italic", wrap=True)

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    out = output_dir / "fig2_relevance_boxplot.png"
    plt.savefig(out)
    plt.close()
    print(f"  ✓ Saved: {out}")
    print(f"     Caption: {caption}")


def chart3_novelty_bar(results, output_dir: Path):
    """Horizontal bar: average novelty % per variant (vs english_only baseline)."""
    variants_to_plot = [v for v in VARIANT_ORDER if v != "english_only"]
    avgs = []
    for variant in variants_to_plot:
        vals = extract_metric(results, variant, "novelty_score")
        avgs.append(np.mean(vals) * 100 if vals else 0)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    y_pos = np.arange(len(variants_to_plot))
    colors = [VARIANT_COLORS[v] for v in variants_to_plot]

    bars = ax.barh(y_pos, avgs, color=colors, alpha=0.88, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([VARIANT_LABELS[v] for v in variants_to_plot])
    ax.set_xlabel("Novelty Score (% new results vs English-only baseline)", fontsize=11)
    ax.set_title("Fig 3: Result Novelty vs English-Only Baseline", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 115)

    for bar, val in zip(bars, avgs):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=11, fontweight="bold")

    # Compute caption data
    mmr_idx = [v for v in variants_to_plot].index("multilingual_mmr") if "multilingual_mmr" in variants_to_plot else -1
    mmr_novelty = avgs[mmr_idx] if mmr_idx >= 0 else 0
    caption = (
        f"Multilingual + MMR surfaces {mmr_novelty:.0f}% results not found by English-only search. "
        "These are papers in non-English languages that monolingual systems structurally miss."
    )
    fig.text(0.5, 0.01, caption, ha="center", fontsize=9, color="#64748b", style="italic", wrap=True)

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    out = output_dir / "fig3_novelty.png"
    plt.savefig(out)
    plt.close()
    print(f"  ✓ Saved: {out}")
    print(f"     Caption: {caption}")


def chart4_latency_scatter(results, output_dir: Path):
    """Scatter: latency vs relevance coloured by variant."""
    fig, ax = plt.subplots(figsize=(9, 6.8))

    variant_lats = {}
    variant_rels = {}
    for variant in VARIANT_ORDER:
        lats = extract_metric(results, variant, "latency_ms")
        rels = extract_metric(results, variant, "relevance_score")
        variant_lats[variant] = lats
        variant_rels[variant] = rels
        if lats and rels:
            ax.scatter(lats, rels, label=VARIANT_LABELS[variant],
                       color=VARIANT_COLORS[variant], alpha=0.75, s=60, edgecolors="white", linewidth=0.5)

    ax.set_xlabel("Latency (ms)", fontsize=12)
    ax.set_ylabel("Relevance Score", fontsize=12)
    ax.set_title("Fig 4: Latency vs Relevance Trade-off", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9)
    ax.set_ylim(0, 1.05)

    # Compute caption data
    mmr_lat = np.mean(variant_lats.get("multilingual_mmr") or [0])
    en_lat  = np.mean(variant_lats.get("english_only") or [0])
    mmr_rel = np.mean(variant_rels.get("multilingual_mmr") or [0])
    caption = (
        f"Multilingual + MMR adds ~{mmr_lat - en_lat:.0f}ms latency over English-only "
        f"while achieving {mmr_rel:.3f} relevance — an acceptable quality/latency trade-off for a "
        "research discovery system where result quality outweighs response time."
    )
    fig.text(0.5, 0.01, caption, ha="center", fontsize=9, color="#64748b", style="italic", wrap=True)

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    out = output_dir / "fig4_latency_vs_relevance.png"
    plt.savefig(out)
    plt.close()
    print(f"  ✓ Saved: {out}")
    print(f"     Caption: {caption}")


def generate_all(results_path: str):
    output_dir = Path(results_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading results from: {results_path}")
    results = load_results(results_path)
    print(f"Loaded {len(results)} query records\n")

    print("Generating charts...")
    chart1_diversity(results, output_dir)
    chart2_relevance_boxplot(results, output_dir)
    chart3_novelty_bar(results, output_dir)
    chart4_latency_scatter(results, output_dir)
    print(f"\n✅ All charts saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate experiment graphs")
    parser.add_argument(
        "--input",
        default="experiments/results/experiment_results.json",
        help="Path to experiment results JSON file"
    )
    args = parser.parse_args()
    generate_all(args.input)
