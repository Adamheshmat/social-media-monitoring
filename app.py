"""Social media monitoring dashboard.   Run: streamlit run app.py"""
import html
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from monitor.data import ROOT, SENTIMENTS, load_mentions
from monitor.insights import (METRO_REGIONS, ad_suggestions, alerts, audience_groups, distinctive_phrases, metro,
                              region, sentiment_counts)
from monitor.reviews import CABINS, load_reviews

COLORS = {"negative": "#b8432f", "neutral": "#c4c4be", "positive": "#1f6ca8"}
LABEL_COLORS = {"negative": "white", "neutral": "#1c1c1a", "positive": "white"}
INK, GREY = "#1c1c1a", "#6b6b66"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
MAX_UPLOAD_ROWS = 5000

st.set_page_config(page_title="Airline tweets", layout="wide")
st.html("""<style>
.block-container {max-width: 1080px; padding-top: 2.5rem;}
h1 {font-size: 1.75rem !important; padding-bottom: .25rem !important;}
h3 {font-size: 1.05rem !important; padding: 1.25rem 0 .25rem !important;}
</style>""")


@st.cache_data
def dataset():
    return load_mentions()


@st.cache_data
def reviews():
    """Skytrax reviews. `sentiment` here means: would the reviewer recommend the airline?"""
    df = load_reviews()
    return df.assign(sentiment=df.recommended.map({True: "positive", False: "negative"}))


@st.cache_resource(show_spinner="Loading the models")
def monitor():
    from monitor.predict import Monitor
    return Monitor()


@st.cache_data(show_spinner="Labelling the tweets")
def label_upload(raw):
    labelled = monitor().label(raw.text)
    return raw.reset_index(drop=True).assign(sentiment=labelled.sentiment, reason=labelled.reason)


def read_upload(file):
    """Validate an uploaded CSV. Returns None after telling the user what to fix."""
    try:
        raw = pd.read_csv(file)
    except (ValueError, UnicodeDecodeError) as error:
        st.error(f"That file could not be read as CSV: {error}")
        return None
    raw.columns = raw.columns.str.strip().str.lower()
    if "text" not in raw:
        st.error(f"The CSV needs a column named `text`. Columns found: {', '.join(raw.columns)}")
        return None
    raw = raw.dropna(subset=["text"]).head(MAX_UPLOAD_ROWS)
    if raw.empty:
        st.error("The `text` column is empty.")
        return None
    dates = raw["created"] if "created" in raw else pd.Series(pd.NaT, index=raw.index)
    return pd.DataFrame({
        "text": raw.text.astype(str),
        "brand": raw["brand"].fillna("Unknown").astype(str) if "brand" in raw else "My brand",
        "created": pd.to_datetime(dates, utc=True, errors="coerce", format="mixed").dt.tz_convert("US/Eastern"),
        "location": raw["location"] if "location" in raw else None,
    })


def layout(fig, height, **kwargs):
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=8, b=0), bargap=0.4,
                      font=dict(family=FONT, size=13, color=INK),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None,
                                  traceorder="normal"), **kwargs)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", key=key, theme=None, config={"displayModeBar": False})


def heading(text):
    st.subheader(text, anchor=False)


def bars(series, key, color=INK):
    """Horizontal bars, largest on top."""
    series = series[::-1]
    fig = go.Figure(go.Bar(y=series.index.astype(str), x=series.values, orientation="h", marker_color=color,
                           texttemplate="%{x:,}", textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:,} tweets<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, series.max() * 1.15])  # room for the longest bar's number
    fig.update_yaxes(ticksuffix="  ")
    show(layout(fig, 20 + 28 * len(series), plot_bgcolor="white"), key)


def sentiment_bars(counts, key):
    """100% stacked bars, one row per brand or place."""
    counts = counts[::-1]
    fig = go.Figure()
    for s in SENTIMENTS:
        share = counts[s] / counts.mentions * 100
        fig.add_bar(y=counts.index.astype(str), x=share, name=s.capitalize(), orientation="h",
                    marker=dict(color=COLORS[s], line=dict(width=1, color="white")),
                    text=[f"{v:.0f}%" if v >= 7 else "" for v in share], textposition="inside",
                    insidetextanchor="start", textangle=0, textfont_color=LABEL_COLORS[s], customdata=counts[s],
                    hovertemplate="%{y}: %{x:.1f}% " + s + " (%{customdata:,} tweets)<extra></extra>")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(ticksuffix="  ")
    show(layout(fig, 50 + 30 * len(counts), barmode="stack", plot_bgcolor="white"), key)


def recommend_bars(df, by, key, order=None, min_reviews=10):
    """Share of reviewers who would not recommend the airline, one bar per group."""
    groups = df.groupby(by).recommended.agg(["mean", "size"])
    groups = groups[groups["size"] >= min_reviews]
    groups = groups.reindex([g for g in order if g in groups.index]) if order else groups.nlargest(8, "size")
    if groups.empty:
        st.write("Too few reviews.")
        return
    groups = groups[::-1]
    fig = go.Figure(go.Bar(y=[f"{g} ({n:,})" for g, n in groups["size"].items()], x=(1 - groups["mean"]) * 100,
                           orientation="h", marker_color=COLORS["negative"], texttemplate="%{x:.0f}%",
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1f}% would not recommend<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, 112])
    fig.update_yaxes(ticksuffix="  ")
    show(layout(fig, 20 + 28 * len(groups), plot_bgcolor="white"), key)


def platform_chart(tweets, ratings):
    """Two dots per airline: unhappy share on Twitter and on Skytrax."""
    share = pd.DataFrame({"Twitter": tweets.sentiment.eq("negative").groupby(tweets.brand).mean() * 100,
                          "Skytrax": (~ratings.recommended).groupby(ratings.brand).mean() * 100})
    share = share.sort_values("Twitter")
    fig = go.Figure()
    for airline, row in share.iterrows():
        fig.add_shape(type="line", x0=row.Twitter, x1=row.Skytrax, y0=airline, y1=airline,
                      line=dict(color="#c4c4be", width=2), layer="below")
    for platform, label, meaning, fill in (
            ("Twitter", "negative tweets", "of tweets are negative", INK),
            ("Skytrax", "reviewers who would not recommend it", "of reviewers would not recommend it", "white")):
        fig.add_scatter(x=share[platform], y=share.index, name=f"{platform}: {label}",
                        mode="markers", marker=dict(size=12, color=fill, line=dict(color=INK, width=2)),
                        hovertemplate="%{y}: %{x:.0f}% " + meaning + "<extra>" + platform + "</extra>")
    fig.update_xaxes(range=[0, 100], ticksuffix="%", gridcolor="#e6e6e2", nticks=6)
    fig.update_yaxes(ticksuffix="  ")
    show(layout(fig, 290, plot_bgcolor="white"), "platforms")
    return share


def summary(tweets, name):
    """The main finding, as a sentence somebody could read out."""
    share = tweets.sentiment.value_counts(normalize=True).reindex(SENTIMENTS, fill_value=0) * 100
    text = (f"{len(tweets):,} tweets about {name}: **{share.negative:.0f}% negative**, "
            f"{share.neutral:.0f}% neutral, {share.positive:.0f}% positive.")
    reasons = tweets.reason.value_counts().drop("Unclear", errors="ignore")
    if len(reasons) > 1:
        text += f" The most common complaint reasons are {reasons.index[0].lower()} and {reasons.index[1].lower()}."
    return text


def word_list(tweets, mood):
    phrases = distinctive_phrases(tweets, mood)
    if phrases.empty:
        return "Too few tweets."
    return ", ".join(f"{p.phrase} ({p.tweets:,})" for p in phrases.itertuples())


def spike_rows(tweets, brand_name):
    """One table row for each period with unusually many complaints."""
    timeline = alerts(tweets)
    rows = []
    for start, row in timeline[timeline.alert].iterrows():
        end = start + pd.Timedelta(hours=6)
        reasons = tweets[(tweets.created >= start) & (tweets.created < end)].reason.value_counts()
        rows.append({"Brand": brand_name, "Period": f"{start:%a %d %b, %H:%M}–{end:%H:%M}",
                     "Negative tweets": int(row.negative), "Average before": round(row.expected),
                     "Most common reason": f"{reasons.index[0]} ({reasons.iloc[0]})" if len(reasons) else ""})
    return timeline, rows


page_title = st.empty()
top = st.columns([2, 2, 3])
source = top[0].radio("Data", ["Airline tweets", "My CSV"], horizontal=True)
if source == "My CSV":
    page_title.title("Your tweets", anchor=False)
    file = top[2].file_uploader("CSV file", type="csv")
    if file is None:
        st.write("The file needs a `text` column. `brand`, `created` and `location` are optional. "
                 f"Only the first {MAX_UPLOAD_ROWS:,} rows are read, and nothing leaves this computer.")
        st.stop()
    uploaded = read_upload(file)
    if uploaded is None:
        st.stop()
    try:
        everything = label_upload(uploaded)
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()
    note = ("Sentiment and complaint reasons are predicted by the model. It learned the reasons from airline tweets, "
            "so ignore them for other businesses. Times without a zone are read as UTC.")
else:
    page_title.title("What people say about six US airlines", anchor=False)
    everything = dataset()
    note = "Tweets from 17–24 February 2015. People labelled the sentiment and complaint reasons, not the model."
many = everything.brand.nunique() > 1
brand = top[1].selectbox("Brand", ["All brands", *sorted(everything.brand.unique())])
df = everything if brand == "All brands" else everything[everything.brand == brand]
name = brand if brand != "All brands" else ((f"{everything.brand.nunique()} brands" if source == "My CSV" else "the six airlines") if many else everything.brand.iloc[0])
has_time = df.created.notna().any()
has_place = df.location.notna().any()

two_platforms = source == "Airline tweets"
rated = reviews() if two_platforms else None
if two_platforms and brand != "All brands":
    rated = rated[rated.brand == brand]
names = ["Overview", *(["Twitter vs Skytrax"] if two_platforms else []), "Audience", "Complaint spikes",
         "Advertising", "Test a tweet", "Accuracy"]
tabs = dict(zip(names, st.tabs(names)))

with tabs["Overview"]:
    st.markdown(summary(df, name))
    st.caption(note)
    if many:
        heading("Sentiment by brand")
        by_brand = sentiment_counts(everything, "brand")
        sentiment_bars(by_brand.sort_values("net"), "brands")
    left, right = st.columns(2, gap="large")
    with left:
        heading("Complaint reasons")
        reasons = df.reason.value_counts()
        if reasons.empty:
            st.write("No complaints in these tweets.")
        else:
            bars(reasons, "reasons", COLORS["negative"])
    with right:
        heading("Words that set complaints apart")
        st.write(word_list(df, "negative"))
        heading("Words that set praise apart")
        st.write(word_list(df, "positive"))
        st.caption("Number of tweets in brackets.")
    heading("Tweets")
    mood = st.selectbox("Sentiment", ["All", *SENTIMENTS], format_func=str.capitalize, width=200)
    shown = df if mood == "All" else df[df.sentiment == mood]
    st.dataframe(shown[["created", "brand", "sentiment", "reason", "text"]].sort_values("created", ascending=False)
                 .fillna({"reason": ""}),
                 hide_index=True, width="stretch", height=320,
                 column_config={"created": st.column_config.DatetimeColumn("Time", format="D MMM YYYY, HH:mm"),
                                "brand": "Brand", "sentiment": "Sentiment", "reason": "Complaint reason",
                                "text": st.column_config.TextColumn("Tweet", width="large")})

if two_platforms:
    with tabs["Twitter vs Skytrax"]:
        st.markdown(f"On Twitter, **{df.sentiment.eq('negative').mean():.0%}** of {len(df):,} tweets about {name} are "
                    f"negative. On the review site Skytrax, **{(~rated.recommended).mean():.0%}** of {len(rated):,} "
                    "reviewers would not recommend the airline they flew with.")
        heading("Unhappy customers on each platform")
        platform_chart(everything, reviews())
        st.caption(f"The two measures are not the same thing, so compare the order of the airlines, not the exact "
                   f"numbers. Reviews are from {reviews().created.min():%Y} to {reviews().created.max():%B %Y}, "
                   "the tweets from one week.")
        left, right = st.columns(2, gap="large")
        with left:
            heading("Words that set complaints apart on Twitter")
            st.write(word_list(df, "negative"))
        with right:
            heading("Words that set complaints apart on Skytrax")
            st.write(word_list(rated, "negative"))
        st.caption("Number of tweets or reviews in brackets.")

with tabs["Audience"]:
    left, right = st.columns(2, gap="large")
    with left:
        heading("Type of tweet")
        bars(audience_groups(df).value_counts(), "groups")
        st.caption("Asking means a neutral tweet with a question mark in it.")
    with right:
        heading("Tweets by hour, US Eastern time")
        if has_time:
            hours = df.created.dt.hour.value_counts().reindex(range(24), fill_value=0)
            fig = go.Figure(go.Bar(x=hours.index, y=hours.values, marker_color=INK,
                                   hovertemplate="%{x}:00, %{y:,} tweets<extra></extra>"))
            fig.update_xaxes(tickvals=[0, 6, 12, 18, 23], ticksuffix=":00", tickangle=0)
            fig.update_yaxes(gridcolor="#e6e6e2", nticks=4, tickformat=",")
            show(layout(fig, 200, plot_bgcolor="white"), "hours")
        else:
            st.write("This file has no usable `created` times.")
    if two_platforms:
        heading("Home region")
        regions = pd.Series([region(*pair) for pair in zip(df.location, df.timezone)], index=df.index)
        by_region = sentiment_counts(df.assign(region=regions).dropna(subset=["region"]), "region")
        by_region = by_region.reindex([r for r in METRO_REGIONS if r in by_region.index])
        by_region.index = [f"{r} ({n:,})" for r, n in by_region.mentions.items()]
        sentiment_bars(by_region, "regions")
        st.caption(f"From the city in the author's profile or, failing that, their time zone. "
                   f"Covers {regions.notna().mean():.0%} of tweets.")
    heading("Home city")
    if has_place:
        places = df.assign(metro=df.location.map(metro)).dropna(subset=["metro"])
        if places.empty:
            st.write("None of the locations match the 26 cities we look for.")
        else:
            by_metro = sentiment_counts(places, "metro").head(12)
            by_metro.index = [f"{city} ({n:,})" for city, n in by_metro.mentions.items()]
            sentiment_bars(by_metro, "metro_mood")
            st.caption(f"Number of tweets in brackets. {len(places) / len(df):.0%} of authors name one of 26 large cities "
                       "in their profile. The rest are left out.")
    else:
        st.write("This file has no `location` column.")
    if two_platforms:
        st.divider()
        st.markdown(f"**Who writes the Skytrax reviews of {name}.** Bars show the share who would not recommend the airline, "
                    "with the number of reviews in brackets. Groups under 10 reviews are left out.")
        left, right = st.columns(2, gap="large")
        with left:
            heading("Cabin")
            recommend_bars(rated, "cabin", "cabins", CABINS)
            if brand in ("All brands", "JetBlue"):
                jetblue = reviews().query("brand == 'JetBlue'").cabin
                st.caption(f"Few JetBlue reviews state the cabin ({jetblue.count()} of {len(jetblue)}).")
            heading("Travelling")
            recommend_bars(rated, "traveller", "travellers")
            st.caption(f"Only {rated.traveller.notna().sum()} of {len(rated):,} reviews say this, all from June 2015 or later.")
        with right:
            heading("Home country")
            recommend_bars(rated, "country", "countries")

with tabs["Complaint spikes"]:
    if not has_time:
        st.write("This file has no usable `created` times, so spikes can't be found.")
    else:
        # Each brand is judged against its own past; adding them up would let one
        # brand's late start look like a crisis for all.
        dated = df.dropna(subset=["created"])
        results = {b: spike_rows(t, b) for b, t in dated.groupby("brand")}
        spikes = [row for _, rows in results.values() for row in rows]
        too_short = [b for b, (timeline, _) in results.items() if timeline.ready.sum() < 8]
        heading("Periods with unusually many complaints")
        if spikes:
            st.dataframe(pd.DataFrame(spikes), hide_index=True, width="stretch")
        elif len(too_short) < len(results):
            st.write("None found.")
        if too_short:
            st.write(f"Too little history to judge {', '.join(too_short)} properly.")
        if len(results) == 1:
            timeline, _ = next(iter(results.values()))
            hits = timeline[timeline.alert]
            fig = go.Figure()
            fig.add_scatter(x=timeline.index, y=timeline.negative, name="Negative tweets", mode="lines",
                            line=dict(color=COLORS["negative"], width=2), hovertemplate="%{y} negative<extra></extra>")
            fig.add_scatter(x=timeline.index, y=timeline.threshold.where(timeline.ready), name="Limit",
                            mode="lines", line=dict(color=GREY, width=1.5, dash="dot"),
                            hovertemplate="limit %{y:.0f}<extra></extra>")
            fig.add_scatter(x=hits.index, y=hits.negative, name="Spike", mode="markers", hoverinfo="skip",
                            marker=dict(color=COLORS["negative"], size=10, line=dict(color="white", width=2)))
            fig.update_yaxes(rangemode="tozero", gridcolor="#e6e6e2", nticks=5)
            show(layout(fig, 300, hovermode="x unified", plot_bgcolor="white"), "timeline")
        else:
            st.write("Choose one brand above to see its timeline.")
        st.caption("Tweets are counted in six-hour periods, US Eastern time. A period is a spike when it has at least 10 "
                   "negative tweets and more than the previous 48 hours' average plus two standard deviations.")

with tabs["Advertising"]:
    heading("Cities ranked for advertising")
    ideas = ad_suggestions(df) if has_place else pd.DataFrame()
    if ideas.empty:
        st.write("No city has 15 or more tweets with a known location.")
    else:
        table = ideas.head(15).reset_index()
        table["receptive_share"] *= 100
        st.dataframe(table[["metro", "mentions", "receptive_share", "suggestion"]], hide_index=True, width="stretch",
                     height=36 * (len(table) + 1),
                     column_config={
                         "metro": "City", "mentions": "Tweets", "suggestion": "Suggestion",
                         "receptive_share": st.column_config.NumberColumn("Not complaining", format="%.0f%%")})
        st.caption("Ranked by tweets × share not complaining. Shares for cities with few tweets are pulled towards the "
                   "average. We have no advertising results, so this ranking is untested.")

with tabs["Test a tweet"]:
    with st.form("try", border=False):
        text = st.text_area("Tweet", "@united two hours on the tarmac and now you lost my bag. Great job.",
                            max_chars=500)
        go_button = st.form_submit_button("Label this tweet", type="primary")
    if go_button and not text.strip():
        st.warning("Write a tweet first.")
    elif go_button:
        try:
            model = monitor()
        except FileNotFoundError as error:
            st.error(str(error))
        else:
            label, words = model.explain(text)
            result = model.label([text]).iloc[0]
            sure = "over 99%" if result.confidence > 0.99 else f"{result.confidence:.0%}"
            answer = f"**{label.capitalize()}**, {sure} sure."
            if result.reason:
                answer += f" Complaint reason: **{result.reason.lower()}**."
            st.markdown(answer)
            biggest = max(max(abs(w) for _, w in words), 0.5)
            spans = []
            for word, weight in words:
                line = "solid" if weight > 0 else "dotted"
                size = abs(weight) / biggest
                style = f"border-bottom:3px {line} rgba(28,28,26,{size:.2f});" if size > 0.05 else ""
                spans.append(f'<span title="{weight:+.2f}" style="{style}">{html.escape(word)}</span>')
            st.markdown(" ".join(spans), unsafe_allow_html=True)
            st.caption("Darker underline: the word mattered more. Dotted: it pointed the other way. "
                       "We test each word by deleting it and asking the model again. @names are hidden from the model.")

with tabs["Accuracy"]:
    path = ROOT / "results" / "metrics.json"
    if not path.exists():
        st.write("No results yet. Run `python train.py`, then `python evaluate.py`.")
    else:
        metrics = json.loads(path.read_text())
        agreement = metrics["label_agreement"]
        st.markdown(
            f"RoBERTa labels {metrics['sentiment']['roberta']['accuracy']:.0%} of unseen tweets the same way as people did. "
            f"When the people labelling a tweet all agreed, it matches them {agreement['accuracy_agreed']:.0%} of the "
            f"time. When they disagreed, {agreement['accuracy_disputed']:.0%}.")
        for title, key, figure in (("Sentiment", "sentiment", "sentiment_confusion.png"),
                                   ("Complaint reason", "reason", "reason_confusion.png")):
            heading(title)
            rows = pd.DataFrame(metrics[key].values())[["name", "accuracy", "macro_f1", "weighted_f1", "seeds"]]
            st.dataframe(rows.set_axis(["Model", "Accuracy", "Macro F1", "Weighted F1", "Runs averaged"], axis=1)
                         .style.format(precision=3), hide_index=True, width="stretch")
            st.image(str(ROOT / "results" / "figures" / figure), width="stretch" if key == "sentiment" else 640)
        heading("The tweet model on Skytrax reviews")
        test = metrics["reviews"]
        rows = pd.DataFrame(test["methods"].values())[["name", "accuracy", "macro_f1", "auc"]]
        st.dataframe(rows.set_axis(["Method", "Accuracy", "Macro F1", "AUC"], axis=1).style.format(precision=3),
                     hide_index=True, width="stretch")
        st.write(f"The model learned from tweets only. Here it reads {test['reviews']:,} reviews and we check whether "
                 "its mood matches the reviewer's own answer to \"would you recommend this airline?\". It is too "
                 "gloomy: when it is wrong, the reviewer was usually happier than it thought.")
        st.caption("Macro F1 gives the three sentiments equal weight. Accuracy alone flatters the models, because "
                   "63% of the tweets are negative.")
