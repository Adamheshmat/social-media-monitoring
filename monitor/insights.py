"""Turn labelled mentions into answers: where, who, what, and what to do about it.

Every function takes a DataFrame with `text` and `sentiment`, plus `created` or
`location` where relevant, so it works on the dataset and on uploaded files alike.
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

# Free-text profile locations -> metro area. First match wins, so order matters.
METROS = [
    ("Washington DC", r"washington,? ?d\.?c|\bd\.?c\.?\b|\bdmv\b|arlington, va|alexandria, va|northern virginia|bethesda"),
    ("New York", r"new york|\bnyc?\b|brooklyn|manhattan|\bqueens\b|\bbronx\b|long island|hoboken|jersey city|yonkers|\bbk\b"),
    ("Boston", r"boston|cambridge, ma|\bbos\b|logan international"),
    ("Chicago", r"chicago|\bchi\b"),
    ("San Francisco Bay", r"san francisco|\bsf\b|bay area|oakland|san jose|silicon valley|palo alto|berkeley"),
    ("Los Angeles", r"los angeles|^\s*l\.?a\.?\s*$|\bl\.?a\.?, ca|santa monica|hollywood, ca|long beach|orange county"),
    ("Dallas", r"dallas|fort worth|\bdfw\b|mckinney|plano|frisco, tx"),
    ("Austin", r"austin"),
    ("Houston", r"houston"),
    ("San Diego", r"san diego"),
    ("Philadelphia", r"philadelphia|philly|\bphl\b"),
    ("Denver", r"denver|boulder, co"),
    ("Seattle", r"seattle"),
    ("Nashville", r"nashville"),
    ("Atlanta", r"atlanta|\batl\b"),
    ("Las Vegas", r"las vegas"),
    ("Raleigh-Durham", r"raleigh|durham, nc"),
    ("Charlotte", r"charlotte"),
    ("Phoenix", r"phoenix|scottsdale|tempe, az"),
    ("Miami", r"miami|fort lauderdale|ft\.? lauderdale"),
    ("Orlando", r"orlando"),
    ("Baltimore", r"baltimore"),
    ("Pittsburgh", r"pittsburgh"),
    ("Portland OR", r"portland, or"),
    ("London", r"london(?!derry)"),
    ("Toronto", r"toronto"),
]
_METROS = [(name, re.compile(pattern, re.I)) for name, pattern in METROS]


def metro(location):
    if not isinstance(location, str):
        return None
    return next((name for name, pattern in _METROS if pattern.search(location)), None)


# Region of each metro above, and of the time zones Twitter users pick in their settings.
# "Quito" and "Atlantic Time (Canada)" are left out: the people who picked them and also name
# a city mostly name New York, Washington or Boston, so the zone does not show the place.
METRO_REGIONS = {
    "US East": ["Washington DC", "New York", "Boston", "Philadelphia", "Atlanta", "Raleigh-Durham", "Charlotte",
                "Miami", "Orlando", "Baltimore", "Pittsburgh"],
    "US Central": ["Chicago", "Dallas", "Austin", "Houston", "Nashville"],
    "US Mountain": ["Denver", "Phoenix"],
    "US West": ["San Francisco Bay", "Los Angeles", "San Diego", "Seattle", "Las Vegas", "Portland OR"],
    "Outside the US": ["London", "Toronto"],
}
_METRO_REGION = {city: region for region, cities in METRO_REGIONS.items() for city in cities}
_ZONE_REGION = {
    "Eastern Time (US & Canada)": "US East", "America/New_York": "US East", "Indiana (East)": "US East",
    "Central Time (US & Canada)": "US Central", "America/Chicago": "US Central",
    "Mountain Time (US & Canada)": "US Mountain", "Arizona": "US Mountain", "America/Denver": "US Mountain",
    "Pacific Time (US & Canada)": "US West", "America/Los_Angeles": "US West",
    "Alaska": "US West", "Hawaii": "US West",
}
_UNRELIABLE_ZONES = {"Quito", "Atlantic Time (Canada)"}


def region(location, timezone):
    """Broad region: from the named city if there is one, otherwise from the time zone."""
    city = metro(location)
    if city:
        return _METRO_REGION[city]
    if not isinstance(timezone, str) or timezone in _UNRELIABLE_ZONES:
        return None
    return _ZONE_REGION.get(timezone, "Outside the US")


def sentiment_counts(df, by):
    counts = pd.crosstab(df[by], df.sentiment).reindex(
        columns=["negative", "neutral", "positive"], fill_value=0)
    counts["mentions"] = counts.sum(axis=1)
    counts["net"] = (counts.positive - counts.negative) / counts.mentions * 100
    return counts.sort_values("mentions", ascending=False)


def audience_groups(df):
    """Split the audience by what they are doing when they mention the brand."""
    asks = df.text.str.replace(r"https?://\S+", "", regex=True).str.contains("?", regex=False)
    return pd.Series(np.select(
        [df.sentiment == "negative", df.sentiment == "positive", asks],
        ["Complaining", "Praising", "Asking"], "Just mentioning"), index=df.index)


def alerts(df, hours=6, window=8, sigmas=2.0, min_negative=10, min_mentions=3):
    """Flag periods whose negative count jumps above the previous `window` periods.

    The baseline looks only at the past, as a live monitor must. It is withheld
    until nearly every past period has data, so the start of data collection
    is not mistaken for a crisis.
    """
    times = df.created.dt.floor(f"{hours}h")
    if times.dropna().empty:
        return pd.DataFrame(columns=["negative", "mentions", "expected", "threshold", "ready", "alert"])
    index = pd.date_range(times.min(), times.max(), freq=f"{hours}h")
    out = pd.DataFrame({
        "negative": times[df.sentiment == "negative"].value_counts(),
        "mentions": times.value_counts(),
    }).reindex(index).fillna(0).astype(int)
    past = out.shift(1).rolling(window)
    out["expected"] = past.negative.mean()
    out["threshold"] = out.expected + sigmas * past.negative.std()
    active = (out.mentions >= min_mentions).astype(int).shift(1).rolling(window).sum()
    out["ready"] = active >= window - 1
    out["alert"] = out.ready & (out.negative > out.threshold) & (out.negative >= min_negative)
    return out


def ad_suggestions(df, min_mentions=15, prior=20):
    """Rank metros for advertising by audience size and mood.

    The receptive share (not complaining) is pulled towards the brand average so
    that a handful of tweets cannot put a city on top.
    """
    counts = sentiment_counts(df.assign(metro=df.location.map(metro)).dropna(subset=["metro"]), "metro")
    counts = counts[counts.mentions >= min_mentions].copy()
    average = (df.sentiment != "negative").mean()
    receptive = counts.neutral + counts.positive
    counts["receptive_share"] = (receptive + prior * average) / (counts.mentions + prior)
    counts["score"] = counts.mentions * counts.receptive_share
    counts["suggestion"] = np.select(
        [counts.receptive_share >= average + 0.03, counts.receptive_share <= average - 0.03],
        ["Advertise: warmer than average", "Fix service first: colder than average"],
        "Advertise with care: average mood")
    return counts.sort_values("score", ascending=False)


STOP_WORDS = list(ENGLISH_STOP_WORDS | {"user", "http", "amp", "just", "ve", "ll", "don", "didn", "doesn", "im"})


def distinctive_phrases(df, sentiment, top=10, min_count=5):
    """Phrases over-represented in one sentiment, by smoothed log-odds."""
    inside = (df.sentiment == sentiment).to_numpy()
    vectorizer = CountVectorizer(ngram_range=(1, 2), stop_words=STOP_WORDS, binary=True,
                                 token_pattern=r"(?u)\b[a-zA-Z]{2,}\b")
    text = df.text.str.replace(r"https?://\S+|@\w+", " ", regex=True)
    empty = pd.DataFrame(columns=["phrase", "tweets", "log_odds"])
    if not inside.any() or inside.all():
        return empty
    try:
        counts = vectorizer.fit_transform(text)
    except ValueError:  # nothing but stop words
        return empty
    a = np.asarray(counts[inside].sum(axis=0)).ravel()
    b = np.asarray(counts[~inside].sum(axis=0)).ravel()
    n, m = inside.sum(), (~inside).sum()
    log_odds = np.log((a + 1) / (n - a + 1)) - np.log((b + 1) / (m - b + 1))
    z = log_odds / np.sqrt(1 / (a + 1) + 1 / (b + 1))
    table = pd.DataFrame({"phrase": vectorizer.get_feature_names_out(), "tweets": a, "log_odds": log_odds, "z": z})
    table = table[(table.tweets >= min_count) & (table.z > 0)]
    return table.nlargest(top, "z").drop(columns="z").reset_index(drop=True)
