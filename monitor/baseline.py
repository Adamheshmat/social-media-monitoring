"""TF-IDF + logistic regression: the simple model the neural networks must beat."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline


def train(splits, target, labels):
    best = (-1, None)
    for c in (0.3, 1, 3, 10):
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(C=c, class_weight="balanced", max_iter=2000),
        ).fit(splits["train"].clean, splits["train"][target])
        score = f1_score(splits["val"][target], model.predict(splits["val"].clean), average="macro")
        best = max(best, (score, model), key=lambda pair: pair[0])
    order = [list(best[1].classes_).index(label) for label in labels]
    return {"val_f1": best[0], "probs": best[1].predict_proba(splits["test"].clean)[:, order]}
