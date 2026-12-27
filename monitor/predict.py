"""Use the trained transformers on new tweets."""
import numpy as np
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import ROOT, clean_text
from .transformer import device, predict_probs


class Monitor:
    def __init__(self):
        self.models = {}
        for task in ("sentiment", "reason"):
            path = ROOT / "models" / task
            if not (path / "config.json").exists():
                raise FileNotFoundError(
                    f"No trained model in {path}. See 'Get the models' in README.md.")
            model = AutoModelForSequenceClassification.from_pretrained(path).float().to(device())
            self.models[task] = (model, AutoTokenizer.from_pretrained(path))

    def probs(self, texts, task="sentiment"):
        model, tokenizer = self.models[task]
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        return pd.DataFrame(predict_probs(model, tokenizer, [clean_text(t) for t in texts]), columns=labels)

    def label(self, texts):
        """Sentiment for every tweet, and a complaint reason for the negative ones."""
        texts = list(texts)
        sentiment = self.probs(texts)
        out = pd.DataFrame({"text": texts, "sentiment": sentiment.idxmax(axis=1),
                            "confidence": sentiment.max(axis=1), "reason": None})
        negative = out.index[out.sentiment == "negative"]
        if len(negative):
            reason = self.probs(out.text[negative], "reason").idxmax(axis=1)
            out["reason"] = out["reason"].astype(object)
            out.loc[negative, "reason"] = reason.to_numpy()
        return out

    def explain(self, text):
        """How much each word supports the predicted sentiment.

        Removes one word at a time and measures the drop in the predicted
        class's log-odds. Log-odds still move when the model is 99.9% sure, where
        plain probabilities would not. Positive = pushed towards the prediction.
        """
        words = clean_text(text).split()
        variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
        probs = self.probs(variants)
        label = probs.iloc[0].idxmax()
        p = probs[label].clip(1e-6, 1 - 1e-6).to_numpy(dtype=float)
        log_odds = np.log(p / (1 - p))
        return label, list(zip(words, (log_odds[0] - log_odds[1:]).tolist()))
