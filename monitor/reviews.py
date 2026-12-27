"""Second platform: Skytrax airline reviews (scraped August 2015).

Kept apart from the tweets on purpose. The labels differ (recommended or not,
instead of three sentiments), the texts are about seven times longer, and the
people are different, so rows from the two sources are never mixed.
"""
import hashlib
import re
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from .data import ROOT, clean_text

RAW = ROOT / "data" / "skytrax_airline.csv"
# A git blob is addressed by its content, so this URL can only ever return this file.
BLOB = "9e0fbb7085de6d2e2fdc81de3adafa4c7835e635"
URL = f"https://api.github.com/repos/quankiquanki/skytrax-reviews-dataset/git/blobs/{BLOB}"

BRANDS = {"united-airlines": "United", "american-airlines": "American", "jetblue-airways": "JetBlue",
          "southwest-airlines": "Southwest", "us-airways": "US Airways", "virgin-america": "Virgin America"}
TRAVELLERS = {"Business": "Business", "Couple Leisure": "Couple", "FamilyLeisure": "Family", "Solo Leisure": "Solo"}
TRAVELLER_LABELS = list(TRAVELLERS.values())
CABINS = ["Economy", "Premium Economy", "Business Class", "First Class"]


def download():
    if not RAW.exists():
        RAW.parent.mkdir(exist_ok=True)
        request = urllib.request.Request(URL, headers={"Accept": "application/vnd.github.raw",
                                                       "User-Agent": "python"})
        with urllib.request.urlopen(request, timeout=300) as response:
            content = response.read()
        if hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest() != BLOB:
            raise OSError("The Skytrax download is incomplete. Please try again.")
        RAW.write_bytes(content)
    return RAW


def load_all_reviews():
    """Reviews of every airline. `brand` is empty for airlines we have no tweets about."""
    raw = pd.read_csv(download())
    df = pd.DataFrame({
        "review_id": raw.index,
        "text": raw.content,
        "clean": raw.content.map(clean_text),
        "brand": raw.airline_name.map(BRANDS),
        "recommended": raw.recommended == 1,
        "country": raw.author_country,
        "cabin": raw.cabin_flown,
        "traveller": raw.type_traveller.map(TRAVELLERS),
        "created": pd.to_datetime(raw.date),
    })
    contradicts = df.groupby("clean").recommended.transform("nunique") > 1
    return df[~contradicts].drop_duplicates("clean")


def load_reviews():
    """Reviews of the six airlines we also have tweets about."""
    df = load_all_reviews()
    return df[df.brand.notna()].reset_index(drop=True)


def load_traveller_splits(seed=42):
    """70/15/15 split of the reviews, from any airline, that state who was travelling."""
    df = load_all_reviews()
    df = df[df.traveller.notna()]
    train, rest = train_test_split(df, test_size=0.30, stratify=df.traveller, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest.traveller, random_state=seed)
    return {"train": train, "val": val, "test": test}


def sentences(text):
    """Split a review into tweet-sized pieces, keeping very short ones with their neighbour."""
    parts = []
    for part in re.split(r"(?<=[.!?])\s+", text.strip()):
        if parts and len(part.split()) < 3:
            parts[-1] += " " + part
        else:
            parts.append(part)
    return parts


def mood_by_sentence(texts, probs):
    """P(positive) - P(negative), averaged over each review's sentences.

    `probs` is a function from a list of texts to a DataFrame of sentiment probabilities.
    """
    pieces = [(i, s) for i, text in enumerate(texts) for s in sentences(text)]
    table = probs([s for _, s in pieces])
    return (table.positive - table.negative).groupby([i for i, _ in pieces]).mean()
