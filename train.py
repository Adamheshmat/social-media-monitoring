"""Train models and save their test-set predictions.

    python train.py                       # everything
    python train.py lstm gru              # only some models
"""
import argparse
import json

from monitor import baseline, rnn, transformer
from monitor.data import ROOT, for_task, load_splits

SEEDS = [42, 43, 44]
JOBS = ["baseline", "lstm", "gru", "roberta", "reason-baseline", "reason-roberta"]


def save(name, result, test, target, labels):
    out = test[["tweet_id", "brand"]].assign(actual=test[target])
    for i, label in enumerate(labels):
        out[label] = result["probs"][:, i].round(5)
    folder = ROOT / "results" / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    out.sort_values("tweet_id").to_csv(folder / f"{name}.csv", index=False)
    meta = {"val_f1": result["val_f1"], "history": result.get("history", [])}
    (folder / f"{name}.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {name}: val macro-F1 {result['val_f1']:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="*", default=JOBS, help=f"any of {JOBS}")
    jobs = parser.parse_args().jobs
    if unknown := set(jobs) - set(JOBS):
        parser.error(f"unknown jobs: {sorted(unknown)}")
    splits = load_splits()
    for job in jobs:
        task = "reason" if job.startswith("reason") else "sentiment"
        data, target, labels = for_task(splits, task)
        if job.endswith("baseline"):
            save(job, baseline.train(data, target, labels), data["test"], target, labels)
            continue
        for seed in SEEDS:
            if job in ("lstm", "gru"):
                result = rnn.train(data, target, labels, job, seed)
            else:
                keep = ROOT / "models" / task if seed == SEEDS[0] else None
                result = transformer.train(data, target, labels, keep, seed)
            save(f"{job}-{seed}", result, data["test"], target, labels)


if __name__ == "__main__":
    main()
