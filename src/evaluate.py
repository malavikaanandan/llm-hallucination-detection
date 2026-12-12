"""Turn the raw CSVs into the preliminary results: tables, figures and example lists.

Example (from the repo root):
    python -m src.evaluate                       # uses every CSV in results/raw/
    python -m src.evaluate --files results/raw/qwen2.5-1.5b-instruct__triviaqa.csv
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from src.detectors import DETECTORS

FIG_DIR = os.path.join("results", "figures")
TAB_DIR = os.path.join("results", "tables")

# Colour-blind-checked categorical palette (fixed order, one colour per detector).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
# Line style repeats the detector family, so identity never depends on colour alone.
STYLES = {"A": "-", "B": "--", "C": ":"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2,
})


def short_name(model):
    return model.split("/")[-1]


def load(files):
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["hallucination"] = (~df["correct"].astype(bool)).astype(int)
    return df


def auroc_with_ci(y, s, n_boot=1000, seed=0):
    """AUROC plus a 95% bootstrap confidence interval."""
    mask = ~np.isnan(s)
    y, s = np.asarray(y)[mask], np.asarray(s)[mask]
    if len(set(y)) < 2:
        return np.nan, np.nan, np.nan
    point = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi


def risk_coverage(y_halluc, score):
    """Answer only the most confident X% of questions: what accuracy do we get?"""
    mask = ~np.isnan(score)
    y, s = np.asarray(y_halluc)[mask], np.asarray(score)[mask]
    order = np.argsort(s, kind="stable")              # most confident (lowest score) first
    correct = 1 - y[order]
    n = np.arange(1, len(y) + 1)
    return n / len(y), np.cumsum(correct) / n


def summary_table(df):
    rows = []
    for model, g in df.groupby("model"):
        for col, (name, family, calls) in DETECTORS.items():
            auc, lo, hi = auroc_with_ci(g["hallucination"].values, g[col].values.astype(float))
            rows.append({"model": short_name(model), "n_questions": len(g),
                         "accuracy": round(g["correct"].mean(), 3), "detector": name,
                         "family": family, "model_calls": calls, "auroc": round(auc, 3),
                         "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    return pd.DataFrame(rows)


def write_markdown(tab, path):
    lines = ["| Model | n | Accuracy | Detector | Model calls | AUROC [95% CI] |",
             "|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        lines.append(f"| {r.model} | {r.n_questions} | {r.accuracy:.3f} | {r.detector} | "
                     f"{r.model_calls} | **{r.auroc:.3f}** [{r.ci_low:.3f}, {r.ci_high:.3f}] |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\nAUROC: 0.5 = random guessing, 1.0 = perfect detection.\n")


def plot_roc(g, model, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (2, 3)), label="Random (0.50)")
    for i, (col, (name, _, _)) in enumerate(DETECTORS.items()):
        sub = g[[col, "hallucination"]].dropna()
        if sub["hallucination"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(sub["hallucination"], sub[col])
        auc = roc_auc_score(sub["hallucination"], sub[col])
        ax.plot(fpr, tpr, color=COLORS[i], ls=STYLES[name[0]], label=f"{name} ({auc:.2f})")
    ax.set(xlabel="False alarm rate (correct answers flagged)",
           ylabel="Hallucinations caught", xlim=(0, 1), ylim=(0, 1.01))
    ax.set_title(f"ROC curves: {short_name(model)}", loc="left", color=TEXT)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_risk_coverage(g, model, path):
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    base = g["correct"].mean()
    ax.axhline(base, color=MUTED, lw=1, ls=(0, (2, 3)), label=f"Answer everything ({base:.2f})")
    for i, (col, (name, _, _)) in enumerate(DETECTORS.items()):
        cov, acc = risk_coverage(g["hallucination"].values, g[col].values.astype(float))
        keep = cov >= 0.1  # very small coverages are too noisy to show
        ax.plot(cov[keep] * 100, acc[keep], color=COLORS[i], ls=STYLES[name[0]], label=name)
    ax.set(xlabel="Coverage: % of questions the model is allowed to answer",
           ylabel="Accuracy on answered questions", xlim=(10, 100), ylim=(0, 1.01))
    ax.set_title(f"Answering only when confident: {short_name(model)}", loc="left", color=TEXT)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cost(tab, path):
    """AUROC against number of model calls, best detector per family, one panel per model."""
    models = list(tab["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), squeeze=False, sharey=True)
    fam_color = {"A": COLORS[0], "B": COLORS[1], "C": COLORS[2]}
    for ax, m in zip(axes[0], models):
        sub = tab[tab["model"] == m]
        best = sub.loc[sub.groupby("family")["auroc"].idxmax()]
        for _, r in best.iterrows():
            ax.errorbar(r.model_calls, r.auroc, yerr=[[r.auroc - r.ci_low], [r.ci_high - r.auroc]],
                        fmt="o", ms=8, color=fam_color[r.family[0]], ecolor=fam_color[r.family[0]],
                        elinewidth=1.5, capsize=0, mec="white", mew=2)
            ax.annotate(r.family, (r.model_calls, r.auroc), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8, color=TEXT)
        ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (2, 3)))
        ax.set(xlabel="Model calls per question", xlim=(0, 7.5), ylim=(0.4, 1.0), xticks=[1, 2, 6])
        ax.set_title(m, loc="left", color=TEXT, fontsize=10)
    axes[0][0].set_ylabel("AUROC (higher = better)")
    fig.suptitle("Detection quality vs. cost (best detector per family, 95% CI)", x=0.02, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_heatmap(tab, path):
    piv = tab.pivot(index="detector", columns="model", values="auroc")
    piv = piv.loc[[v[0] for v in DETECTORS.values()]]
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * piv.shape[1], 3.6))
    im = ax.imshow(piv.values, cmap="Blues", vmin=0.5, vmax=1.0, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=20, ha="right")
    ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.8 else TEXT)
    fig.colorbar(im, ax=ax, label="AUROC")
    ax.set_title("AUROC by model and detector", loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_examples(g, model, best_col, path, k=5):
    """Hallucinations the best detector caught, ones it missed, and false alarms."""
    g = g.dropna(subset=[best_col]).sort_values(best_col)
    wrong, right = g[g["hallucination"] == 1], g[g["hallucination"] == 0]
    name = DETECTORS[best_col][0]
    parts = [f"# Examples: {short_name(model)} (detector: {name})\n"]

    def block(title, d):
        parts.append(f"\n## {title}\n\n| Question | Model answer | Accepted answers | Score |\n|---|---|---|---|")
        for _, r in d.iterrows():
            gold = " / ".join(str(r.gold_aliases).split(" | ")[:3])
            q = str(r.question).replace("|", "/")
            parts.append(f"| {q} | {r.answer} | {gold} | {r[best_col]:.2f} |")

    block("Caught: wrong answers with the HIGHEST risk score", wrong.tail(k)[::-1])
    block("Missed: wrong answers the model was confident about", wrong.head(k))
    block("False alarms: correct answers with a high risk score", right.tail(k)[::-1])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--files", nargs="*", default=None)
    a = p.parse_args()
    files = a.files or sorted(glob.glob(os.path.join("results", "raw", "*.csv")))
    if not files:
        raise SystemExit("No CSVs found in results/raw/. Run src.run_experiment first.")
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(TAB_DIR, exist_ok=True)

    df = load(files)
    tab = summary_table(df)
    tab.to_csv(os.path.join(TAB_DIR, "summary.csv"), index=False)
    write_markdown(tab, os.path.join(TAB_DIR, "summary.md"))

    for model, g in df.groupby("model"):
        s = short_name(model).lower()
        plot_roc(g, model, os.path.join(FIG_DIR, f"roc__{s}.png"))
        plot_risk_coverage(g, model, os.path.join(FIG_DIR, f"risk_coverage__{s}.png"))
        sub = tab[tab["model"] == short_name(model)]
        best_name = sub.loc[sub["auroc"].idxmax(), "detector"]
        best_col = next(c for c, v in DETECTORS.items() if v[0] == best_name)
        write_examples(g, model, best_col, os.path.join(TAB_DIR, f"examples__{s}.md"))

    plot_cost(tab, os.path.join(FIG_DIR, "cost_vs_auroc.png"))
    plot_heatmap(tab, os.path.join(FIG_DIR, "auroc_heatmap.png"))

    print(tab.to_string(index=False))
    print(f"\nFigures -> {FIG_DIR}/   Tables -> {TAB_DIR}/")


if __name__ == "__main__":
    main()
