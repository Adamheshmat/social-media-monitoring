import pandas as pd
import pytest
import torch

from monitor.data import CORRUPTED, REASONS, clean_text, load_mentions, load_splits, repair
from monitor.insights import METROS, ad_suggestions, alerts, audience_groups, distinctive_phrases, metro, region
from monitor.predict import Monitor
from monitor.reviews import load_reviews, load_traveller_splits, mood_by_sentence, sentences
from monitor.rnn import RNNClassifier, tokenize


def test_clean_text_masks_brand_links_and_entities():
    assert clean_text("@united  late &amp; rude\nhttp://t.co/x") == "@user late & rude http"


def test_repair_undoes_the_label_find_and_replace():
    assert repair("Cancelled Flightled, reFlight Booking Problems Late Flightr &amp; tired") == \
        "cancelled, rebooking later & tired"
    assert not load_mentions().text.str.contains("|".join(CORRUPTED)).any()


def test_tokenize_uses_glove_tokens():
    assert tokenize("@user flight 424 soooo late #fail http") == [
        "<user>", "flight", "<number>", "soo", "late", "<hashtag>", "fail", "<url>"]
    assert tokenize("") == ["<unk>"]


@pytest.fixture(scope="module")
def splits():
    return load_splits()


def test_no_tweet_or_text_is_shared_between_splits(splits):
    everything = pd.concat(splits.values())
    assert everything.tweet_id.is_unique
    assert everything.clean.str.lower().is_unique
    assert set(everything.sentiment) == {"negative", "neutral", "positive"}


def test_mentions_have_the_right_brand_and_reasons():
    df = load_mentions()
    assert "Delta" not in set(df.brand)
    assert df.reason.notna().eq(df.sentiment == "negative").all()
    assert set(df.reason.dropna()) == set(REASONS.values())


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_padding_does_not_change_rnn_output(kind):
    torch.manual_seed(0)
    model = RNNClassifier(kind, torch.randn(10, 8).numpy(), 3, hidden=4).eval()
    alone = model(torch.tensor([[1, 2, 3]]), torch.tensor([3]))
    padded = model(torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]]), torch.tensor([3, 5]))
    assert torch.allclose(alone[0], padded[0], atol=1e-6)


@pytest.mark.parametrize("text,expected", [
    ("Washington, D.C.", "Washington DC"), ("Seattle, Washington", "Seattle"),
    ("BROOKLYN", "New York"), ("New Orleans, LA", None), ("LA", "Los Angeles"),
    ("Somewhere over the rainbow.", None), (None, None), (float("nan"), None),
])
def test_metro(text, expected):
    assert metro(text) == expected


def tweets_per_period(counts):
    start = pd.Timestamp("2015-02-16", tz="US/Eastern")
    times = [start + pd.Timedelta(hours=6 * i) for i, n in enumerate(counts) for _ in range(n)]
    return pd.DataFrame({"created": times, "sentiment": "negative", "text": "late"})


def test_alert_fires_on_a_spike_only():
    out = alerts(tweets_per_period([10, 12, 9, 11, 10, 12, 9, 11, 40]))
    assert out.alert.tolist() == [False] * 8 + [True]


def test_start_of_collection_is_not_an_alert():
    out = alerts(tweets_per_period([1, 0, 0, 0, 1, 0, 0, 0, 0, 80, 90]))
    assert not out.alert.any()


def test_audience_groups_ignore_question_marks_in_links():
    df = pd.DataFrame({"text": ["bad", "love it", "when?", "see http://a.b/?x=1"],
                       "sentiment": ["negative", "positive", "neutral", "neutral"]})
    assert audience_groups(df).tolist() == ["Complaining", "Praising", "Asking", "Just mentioning"]


def test_ad_suggestions_prefer_the_warm_city_of_equal_size():
    df = pd.DataFrame({"location": ["Boston"] * 40 + ["Chicago"] * 40 + ["Miami"] * 3,
                       "sentiment": ["positive"] * 30 + ["negative"] * 10
                       + ["positive"] * 10 + ["negative"] * 30 + ["positive"] * 3})
    out = ad_suggestions(df)
    assert out.index.tolist() == ["Boston", "Chicago"]
    assert out.suggestion["Boston"].startswith("Advertise")
    assert out.suggestion["Chicago"].startswith("Fix")


def test_distinctive_phrases():
    df = pd.DataFrame({"text": ["lost bag"] * 6 + ["great crew"] * 6,
                       "sentiment": ["negative"] * 6 + ["positive"] * 6})
    assert "lost bag" in set(distinctive_phrases(df, "negative").phrase)
    assert distinctive_phrases(df[:6], "negative").empty


def test_explain_finds_the_deciding_word_even_when_the_model_is_certain():
    class Certain(Monitor):
        def __init__(self):
            pass

        def probs(self, texts, task="sentiment"):
            p = [0.9999 if "lost" in t else 0.99 for t in texts]
            return pd.DataFrame({"negative": p, "positive": [1 - x for x in p]})

    label, words = Certain().explain("you lost it")
    assert label == "negative"
    assert max(words, key=lambda w: w[1])[0] == "lost"
    assert dict(words)["lost"] > 1


def test_reviews_cover_the_six_airlines_and_do_not_repeat():
    df = load_reviews()
    assert set(df.brand) == set(load_mentions().brand)
    assert df.clean.is_unique
    parts = load_traveller_splits()
    assert pd.concat(parts.values()).clean.is_unique


def test_mood_is_averaged_over_sentences_per_review():
    assert sentences("Great crew here. Wow! Food was cold.") == ["Great crew here. Wow!", "Food was cold."]

    def probs(texts):
        good = [float("Great" in t) for t in texts]
        return pd.DataFrame({"positive": good, "negative": [1 - g for g in good]})

    assert mood_by_sentence(["Great crew here. Food was cold.", "Great flight all round."], probs).tolist() == [0, 1]


def test_region_prefers_the_city_and_skips_unreliable_time_zones():
    assert region("Seattle, WA", "Eastern Time (US & Canada)") == "US West"
    assert region(None, "Central Time (US & Canada)") == "US Central"
    assert region("Earth", "Amsterdam") == "Outside the US"
    assert region(None, "Quito") is None
    assert region(None, None) is None
    assert all(region(city.replace(" OR", ", OR"), None) for city, _ in METROS if city not in ("San Francisco Bay", "Raleigh-Durham"))
