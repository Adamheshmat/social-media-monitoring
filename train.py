"""Train models and save their test-set predictions.

    python train.py                       # everything
    python train.py lstm gru              # only some models
"""
import argparse
import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from monitor import baseline, rnn, transformer
from monitor.data import ROOT, for_task, load_splits
from monitor.reviews import TRAVELLER_LABELS, load_all_reviews, load_reviews, load_traveller_splits, mood_by_sentence

SEEDS = [42, 43, 44]
JOBS = ["baseline", "lstm", "gru", "roberta", "reason-baseline", "reason-roberta",
        "traveller-baseline", "traveller-roberta", "reviews"]
# Chosen on validation data by experiments.py; see results/experiments.csv.
SETTINGS = {
    "lstm": {"balance": False},
    "gru": {"balance": False},
    "roberta": {"base": "cardiffnlp/twitter-roberta-base-sentiment-latest",
                "balance": False, "trust_labels": True, "smoothing": 0.1},
    "reason-roberta": {"base": "cardiffnlp/twitter-roberta-base-sentiment-latest", "trust_labels": True},
    "traveller-roberta": {"max_length": 256, "epochs": 6, "batch_size": 16},  # reviews are long
}


def save(name, result, test, target, labels):
    key = "tweet_id" if "tweet_id" in test else "review_id"
    out = test[[key, "brand"]].assign(actual=test[target])
    for i, label in enumerate(labels):
        out[label] = result["probs"][:, i].round(5)
    folder = ROOT / "results" / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    out.sort_values(key).to_csv(folder / f"{name}.csv", index=False)
    meta = {"val_f1": result["val_f1"], "history": result.get("history", [])}
    (folder / f"{name}.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {name}: val macro-F1 {result['val_f1']:.3f}", flush=True)


def test_on_reviews():
    """Does the model trained on tweets also understand another platform?

    It never sees a review in training. The reference is a simple model that had the
    advantage of training on 38,000 Skytrax reviews of other airlines.
    """
    from monitor.predict import Monitor
    model, ours, everything = Monitor(), load_reviews(), load_all_reviews()
    others = everything[everything.brand.isna()]
    reference = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
                              LogisticRegression(C=3, class_weight="balanced", max_iter=2000))
    reference.fit(others.clean, others.recommended)
    whole = model.probs(ours.text)
    out = pd.DataFrame({
        "review_id": ours.review_id, "brand": ours.brand, "recommended": ours.recommended,
        "by_sentence": mood_by_sentence(ours.text, model.probs).to_numpy().round(5),
        "opening_only": (whole.positive - whole.negative).to_numpy().round(5),
        "trained_on_reviews": (reference.predict_proba(ours.clean)[:, 1] * 2 - 1).round(5),
    })
    out.to_csv(ROOT / "results" / "predictions" / "reviews.csv", index=False)
    print("saved reviews", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="*", default=JOBS, help=f"any of {JOBS}")
    jobs = parser.parse_args().jobs
    if unknown := set(jobs) - set(JOBS):
        parser.error(f"unknown jobs: {sorted(unknown)}")
    splits = load_splits()
    for job in jobs:
        if job == "reviews":
            test_on_reviews()
            continue
        if job.startswith("traveller"):
            task, target, labels, data = "traveller", "traveller", TRAVELLER_LABELS, load_traveller_splits()
        else:
            task = "reason" if job.startswith("reason") else "sentiment"
            data, target, labels = for_task(splits, task)
        if job.endswith("baseline"):
            save(job, baseline.train(data, target, labels), data["test"], target, labels)
            continue
        for seed in SEEDS:
            if job in ("lstm", "gru"):
                result = rnn.train(data, target, labels, job, seed, **SETTINGS[job])
            else:
                keep = ROOT / "models" / task if seed == SEEDS[0] else None
                result = transformer.train(data, target, labels, keep, seed, **SETTINGS.get(job, {}))
            save(f"{job}-{seed}", result, data["test"], target, labels)


if __name__ == "__main__":
    main()
