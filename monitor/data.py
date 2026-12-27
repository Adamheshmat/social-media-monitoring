"""Download, clean and split the Twitter US Airline Sentiment dataset."""
import html
import re
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "Tweets.csv"
# Pinned to one commit so everybody trains on identical data.
URL = ("https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment/resolve/"
       "dec17e9391b767791e3808a655654467605a9d49/Tweets.csv")

SENTIMENTS = ["negative", "neutral", "positive"]
REASONS = {
    "Customer Service Issue": "Customer service",
    "Late Flight": "Late flight",
    "Cancelled Flight": "Cancelled flight",
    "Lost Luggage": "Luggage",
    "Damaged Luggage": "Luggage",  # only 74 examples, too few to learn alone
    "Bad Flight": "Bad flight experience",
    "Flight Booking Problems": "Booking problem",
    "Flight Attendant Complaints": "Flight attendant",
    "longlines": "Long lines",
    "Can't Tell": "Unclear",
}
REASON_LABELS = sorted(set(REASONS.values()))


# Before the dataset was published, somebody replaced these words with complaint
# labels everywhere, even inside other words: "later" became "Late Flightr" and
# "cancelled" became "Cancelled Flightled". No original survives elsewhere in the
# data, so replacing them back is exact except for upper/lower case.
CORRUPTED = {"Cancelled Flight": "cancel", "Late Flight": "late", "Flight Booking Problems": "booking"}


def repair(text):
    for label, word in CORRUPTED.items():
        text = text.replace(label, word)
    return html.unescape(text)


def clean_text(text):
    """Normalise a tweet. Handles are masked so models judge the words, not the airline."""
    text = html.unescape(str(text))
    text = re.sub(r"https?://\S+", "http", text)
    text = re.sub(r"@\w+", "@user", text)
    return re.sub(r"\s+", " ", text).strip()


def download():
    if not RAW.exists():
        RAW.parent.mkdir(exist_ok=True)
        partial = RAW.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.rename(RAW)
    return RAW


def load_mentions():
    """One row per tweet, with human labels. This is what the dashboard shows."""
    raw = pd.read_csv(download()).drop_duplicates("tweet_id")
    text = raw.text.map(repair)
    return pd.DataFrame({
        "tweet_id": raw.tweet_id,
        "text": text,
        "clean": text.map(clean_text),
        # The dataset says "Delta", but 2,218 of those 2,222 tweets address @JetBlue.
        "brand": raw.airline.replace("Delta", "JetBlue"),
        "sentiment": raw.airline_sentiment,
        "confidence": raw.airline_sentiment_confidence,
        "reason": raw.negativereason.map(REASONS),
        "reason_confidence": raw.negativereason_confidence,
        "created": pd.to_datetime(raw.tweet_created, utc=True).dt.tz_convert("US/Eastern"),
        "location": raw.tweet_location,
        "timezone": raw.user_timezone,
    }).reset_index(drop=True)


def load_splits(seed=42):
    """70/15/15 split. Identical texts are collapsed first so none can sit in two splits."""
    df = load_mentions().sort_values(["confidence", "tweet_id"], ascending=[False, True])
    df = df.loc[~df.clean.str.lower().duplicated()].sort_values("tweet_id")
    strata = df.brand + df.sentiment
    train, rest = train_test_split(df, test_size=0.30, stratify=strata, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=strata[rest.index], random_state=seed)
    return {"train": train, "val": val, "test": test}


def label_trust(frame, target):
    """How far to trust each label: the share of agreement among the people who labelled it."""
    return frame["reason_confidence" if target == "reason" else "confidence"].to_numpy(dtype="float32")


def for_task(splits, task):
    """Return (splits, target column, labels) for 'sentiment' or 'reason'."""
    if task == "sentiment":
        return splits, "sentiment", SENTIMENTS
    return {k: v[v.reason.notna()] for k, v in splits.items()}, "reason", REASON_LABELS
