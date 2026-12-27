"""Score saved test predictions. Writes results/metrics.json and results/figures/*.png."""
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             roc_auc_score)

from monitor.data import REASON_LABELS, ROOT, SENTIMENTS, load_mentions
from monitor.reviews import TRAVELLER_LABELS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
NAMES = {"baseline": "TF-IDF + LogReg", "lstm": "BiLSTM", "gru": "BiGRU", "roberta": "RoBERTa",
         "reason-baseline": "TF-IDF + LogReg", "reason-roberta": "RoBERTa",
         "traveller-baseline": "TF-IDF + LogReg", "traveller-roberta": "RoBERTa"}
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK,
                     "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load_runs(model, labels):
    """All seeds of one model. The first one is seed 42, the model we ship."""
    paths = sorted((RESULTS / "predictions").glob(f"{model}.csv")) or \
        sorted((RESULTS / "predictions").glob(f"{model}-[0-9]*.csv"))
    if not paths:
        raise SystemExit(f"No predictions for {model}. Run: python train.py {model}")
    runs = [pd.read_csv(p) for p in paths]
    for run in runs:
        run["predicted"] = run[labels].idxmax(axis=1)
    return runs


def bootstrap_gap(a, b, rounds=1000):
    """95% interval for macro-F1(a) - macro-F1(b), resampling the same test tweets."""
    rng = np.random.default_rng(0)
    actual, pa, pb = (s.to_numpy() for s in (a.actual, a.predicted, b.predicted))
    gaps = []
    for _ in range(rounds):
        i = rng.integers(0, len(actual), len(actual))
        gaps.append(f1_score(actual[i], pa[i], average="macro") - f1_score(actual[i], pb[i], average="macro"))
    return np.percentile(gaps, [2.5, 97.5]).tolist()


def summarise(models, labels):
    table, first = {}, {}
    for model in models:
        runs = load_runs(model, labels)
        first[model] = runs[0]
        acc = [accuracy_score(r.actual, r.predicted) for r in runs]
        f1 = [f1_score(r.actual, r.predicted, average="macro") for r in runs]
        table[model] = {
            "name": NAMES[model], "seeds": len(runs),
            "accuracy": np.mean(acc), "accuracy_sd": np.std(acc, ddof=1) if len(runs) > 1 else None,
            "macro_f1": np.mean(f1), "macro_f1_sd": np.std(f1, ddof=1) if len(runs) > 1 else None,
            "weighted_f1": np.mean([f1_score(r.actual, r.predicted, average="weighted") for r in runs]),
            "report": classification_report(runs[0].actual, runs[0].predicted, labels=labels,
                                            output_dict=True, zero_division=0),
            "confusion": confusion_matrix(runs[0].actual, runs[0].predicted, labels=labels).tolist(),
        }
    return table, first


def plot_confusions(table, labels, filename):
    fig, axes = plt.subplots(1, len(table), figsize=(4.1 * len(table), 4.1), squeeze=False)
    for ax, row in zip(axes[0], table.values()):
        counts = np.array(row["confusion"])
        share = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for i, j in np.ndindex(counts.shape):
            ax.text(j, i, f"{share[i, j]:.0%}\n{counts[i, j]}", ha="center", va="center",
                    fontsize=10, color="white" if share[i, j] > 0.5 else INK)
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xlabel="Predicted", title=row["name"])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels if ax is axes[0][0] else [])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0][0].set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_reason_confusion(row, labels):
    counts = np.array(row["confusion"])
    share = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for i, j in np.ndindex(counts.shape):
        if counts[i, j]:
            ax.text(j, i, counts[i, j], ha="center", va="center", color="white" if share[i, j] > 0.5 else INK)
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xlabel="Predicted", ylabel="Actual")
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(FIGURES / "reason_confusion.png", dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_scores(table):
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    rows = list(table.values())[::-1]
    f1 = [r["macro_f1"] for r in rows]
    ax.barh([r["name"] for r in rows], f1, height=0.5, color=BLUE,
            xerr=[r["macro_f1_sd"] or 0 for r in rows], ecolor=INK, capsize=3)
    for y, r in enumerate(rows):
        spread = f" ± {r['macro_f1_sd']:.3f}" if r["macro_f1_sd"] is not None else ""
        ax.text(r["macro_f1"] + (r["macro_f1_sd"] or 0) + 0.012, y, f"{r['macro_f1']:.3f}{spread}", va="center")
    ax.set(xlim=(0, 1), xlabel="Macro F1 on the test set (mean ± SD over 3 seeds; baseline has one run)")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_comparison.png", dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def score_reviews():
    """How well each method separates recommending from complaining reviewers."""
    df = pd.read_csv(RESULTS / "predictions" / "reviews.csv")
    names = {"by_sentence": "Tweet model, sentence by sentence", "opening_only": "Tweet model, opening of the review",
             "trained_on_reviews": "TF-IDF trained on other airlines' reviews"}
    out = {"reviews": len(df), "recommended": df.recommended.mean()}
    out["methods"] = {column: {
        "name": name, "accuracy": accuracy_score(df.recommended, df[column] > 0),
        "macro_f1": f1_score(df.recommended, df[column] > 0, average="macro"),
        "auc": roc_auc_score(df.recommended, df[column])} for column, name in names.items()}
    out["confusion"] = confusion_matrix(df.recommended, df.by_sentence > 0).tolist()
    return out


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    sentiment, first = summarise(["baseline", "lstm", "gru", "roberta"], SENTIMENTS)
    reason, reason_first = summarise(["reason-baseline", "reason-roberta"], REASON_LABELS)
    traveller, traveller_first = summarise(["traveller-baseline", "traveller-roberta"], TRAVELLER_LABELS)
    shipped = first["roberta"]
    brands = pd.DataFrame({
        "tweets": shipped.groupby("brand").size(),
        "actual": shipped.actual.eq("negative").groupby(shipped.brand).mean(),
        "predicted": shipped.predicted.eq("negative").groupby(shipped.brand).mean(),
    })
    # Several people labelled each tweet; the dataset scores their agreement from 0 to 1.
    agreement = shipped.tweet_id.map(load_mentions().set_index("tweet_id").confidence)
    correct, agreed = shipped.actual == shipped.predicted, agreement == 1
    best_rnn = max(("lstm", "gru"), key=lambda m: sentiment[m]["macro_f1"])
    metrics = {
        "sentiment": sentiment, "reason": reason, "traveller": traveller,
        "reviews": score_reviews(), "best_rnn": best_rnn,
        "gap_roberta_vs_rnn": bootstrap_gap(shipped, first[best_rnn]),
        "gap_rnn_vs_baseline": bootstrap_gap(first[best_rnn], first["baseline"]),
        "gap_reason_roberta_vs_baseline": bootstrap_gap(
            reason_first["reason-roberta"], reason_first["reason-baseline"]),
        "gap_traveller_roberta_vs_baseline": bootstrap_gap(
            traveller_first["traveller-roberta"], traveller_first["traveller-baseline"]),
        "label_agreement": {"share_agreed": agreed.mean(), "accuracy_agreed": correct[agreed].mean(),
                            "accuracy_disputed": correct[~agreed].mean()},
        "brand_negative_share": brands.to_dict("index"),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=1))
    plot_scores(sentiment)
    plot_confusions(sentiment, SENTIMENTS, "sentiment_confusion.png")
    plot_reason_confusion(reason["reason-roberta"], REASON_LABELS)
    for title, table in (("SENTIMENT", sentiment), ("COMPLAINT REASON", reason), ("TRAVELLER TYPE", traveller)):
        print(title)
        for r in table.values():
            print(f"  {r['name']:<16} acc {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}  weighted-F1 {r['weighted_f1']:.3f}  ({r['seeds']} seed)")
    print("TWEET MODEL ON REVIEWS", {k: round(v, 3) for k, v in metrics["reviews"].items() if k in ("reviews", "recommended")})
    for r in metrics["reviews"]["methods"].values():
        print(f"  {r['name']:<42} acc {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}  AUC {r['auc']:.3f}")
    print("traveller RoBERTa - baseline, macro-F1 95% interval:", np.round(metrics["gap_traveller_roberta_vs_baseline"], 3))
    print("RoBERTa - best RNN, macro-F1 95% interval:", np.round(metrics["gap_roberta_vs_rnn"], 3))
    print("best RNN - baseline, macro-F1 95% interval:", np.round(metrics["gap_rnn_vs_baseline"], 3))
    print("label agreement:", {k: round(v, 3) for k, v in metrics["label_agreement"].items()})
    print(brands.round(3))


if __name__ == "__main__":
    main()
