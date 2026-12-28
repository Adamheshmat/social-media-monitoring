"""Trials behind the final settings. Compares on VALIDATION data only.

    python experiments.py lstm            # every LSTM trial, three seeds each
    python experiments.py roberta         # every RoBERTa sentiment trial, one seed
    python experiments.py roberta "trust labels" --seeds 42 43 44
    python experiments.py table           # collect everything into results/experiments.csv

Finished trials are skipped, so a run can be stopped and continued.
Test-set predictions are stored in data/experiments but never scored here.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from monitor import rnn, transformer
from monitor.data import ROOT, for_task, load_splits

RECORDS = ROOT / "results" / "experiments"
PROBS = ROOT / "data" / "experiments"

RNN = {
    "first version": {},
    "trust labels": {"trust_labels": True},
    "no class weights": {"balance": False},
    "attention pooling": {"pooling": "attention"},
    "twice as wide": {"hidden": 256},
    "two layers": {"layers": 2},
    "more dropout": {"dropout": 0.6},
    "frozen word vectors": {"freeze": True},
    # Second round: combine what helped in the first.
    "no class weights + trust labels": {"balance": False, "trust_labels": True},
    "no class weights + attention": {"balance": False, "pooling": "attention"},
}
SENTIMENT_START = "cardiffnlp/twitter-roberta-base-sentiment-latest"
ROBERTA = {
    "first version": {},
    "trust labels": {"trust_labels": True},
    "no class weights": {"balance": False},
    "label smoothing": {"smoothing": 0.1},
    "learning rate 1e-5": {"lr": 1e-5},
    "learning rate 3e-5": {"lr": 3e-5},
    "roberta not trained on tweets": {"base": "FacebookAI/roberta-base"},
    "start from sentiment model": {"base": SENTIMENT_START},
    "sentiment start + trust labels": {"base": SENTIMENT_START, "trust_labels": True},
    # Second round: combine what helped in the first.
    "no class weights + trust labels": {"balance": False, "trust_labels": True},
    "no class weights + label smoothing": {"balance": False, "smoothing": 0.1},
    "all three": {"balance": False, "trust_labels": True, "smoothing": 0.1},
    # Third round: build on the best start.
    "sentiment start + trust labels + label smoothing": {"base": SENTIMENT_START, "trust_labels": True,
                                                         "smoothing": 0.1},
    "sentiment start + trust labels + no class weights": {"base": SENTIMENT_START, "trust_labels": True,
                                                          "balance": False},
    # Fourth round: build on "all three", the only setup that clearly held up over three seeds.
    "all three + sentiment start": {"base": SENTIMENT_START, "balance": False, "trust_labels": True, "smoothing": 0.1},
    "all three, six epochs": {"balance": False, "trust_labels": True, "smoothing": 0.1, "epochs": 6},
    # Also tried: cardiffnlp/twitter-roberta-large-2022-154m ran out of memory on an 18 GB Mac (batch size 16).
}
REASON = {k: ROBERTA[k] for k in ("first version", "trust labels", "no class weights", "label smoothing",
                                  "learning rate 3e-5")}
REASON["trust labels + label smoothing"] = {"trust_labels": True, "smoothing": 0.1}  # second round
REASON["start from sentiment model"] = {"base": SENTIMENT_START}  # third round
REASON["six epochs"] = {"epochs": 6}
# Fourth round: combine the three best single changes, as that is what worked for sentiment.
REASON["sentiment start + trust labels"] = {"base": SENTIMENT_START, "trust_labels": True}
REASON["sentiment start + trust labels + six epochs"] = {"base": SENTIMENT_START, "trust_labels": True, "epochs": 6}
SUITES = {"lstm": ("sentiment", RNN, [42, 43, 44]), "gru": ("sentiment", RNN, [42, 43, 44]),
          "roberta": ("sentiment", ROBERTA, [42]), "reason-roberta": ("reason", REASON, [42])}


def run(suite, name, seed, splits):
    task, trials, _ = SUITES[suite]
    key = f"{suite}__{name.replace(' ', '-')}__{seed}"
    if (RECORDS / f"{key}.json").exists():
        return
    data, target, labels = for_task(splits, task)
    start = time.time()
    if suite in ("lstm", "gru"):
        result = rnn.train(data, target, labels, suite, seed, **trials[name])
    else:
        result = transformer.train(data, target, labels, None, seed, **trials[name])
    actual, predicted = data["val"][target], np.array(labels)[result["val_probs"].argmax(1)]
    RECORDS.mkdir(parents=True, exist_ok=True)
    PROBS.mkdir(parents=True, exist_ok=True)
    np.savez(PROBS / f"{key}.npz", val=result["val_probs"], test=result["probs"])
    (RECORDS / f"{key}.json").write_text(json.dumps({
        "model": suite, "trial": name, "seed": seed, "settings": trials[name],
        "val_macro_f1": f1_score(actual, predicted, average="macro"),
        "val_accuracy": accuracy_score(actual, predicted),
        "minutes": round((time.time() - start) / 60, 1)}))
    print(f"DONE {key}: val macro-F1 {f1_score(actual, predicted, average='macro'):.4f}", flush=True)


def table():
    runs = pd.DataFrame([json.loads(p.read_text()) for p in sorted(RECORDS.glob("*.json"))])
    out = runs.groupby(["model", "trial"]).agg(
        seeds=("seed", "size"), val_macro_f1=("val_macro_f1", "mean"), sd=("val_macro_f1", "std"),
        val_accuracy=("val_accuracy", "mean"), minutes=("minutes", "mean")).round(4)
    out = out.sort_values(["model", "val_macro_f1"], ascending=[True, False])
    out.to_csv(ROOT / "results" / "experiments.csv")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=[*SUITES, "table"])
    parser.add_argument("trials", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int)
    args = parser.parse_args()
    if args.suite != "table":
        _, trials, seeds = SUITES[args.suite]
        if unknown := set(args.trials) - set(trials):
            parser.error(f"unknown trials: {sorted(unknown)}. Choose from {list(trials)}")
        splits = load_splits()
        for name in args.trials or trials:
            for seed in args.seeds or seeds:
                run(args.suite, name, seed, splits)
    print(table().to_string())


if __name__ == "__main__":
    main()
