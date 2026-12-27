"""Social media monitoring dashboard.   Run: streamlit run app.py"""
import html
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from monitor.data import ROOT, SENTIMENTS, load_mentions
from monitor.insights import (ad_suggestions, alerts, audience_groups, distinctive_phrases, metro,
                              sentiment_counts)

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
    page_title.title("What people tweeted at six US airlines, 17–24 February 2015", anchor=False)
    everything = dataset()
    note = "Sentiment and complaint reasons on these tweets were labelled by people, not by the model."
many = everything.brand.nunique() > 1
brand = top[1].selectbox("Brand", ["All brands", *sorted(everything.brand.unique())])
df = everything if brand == "All brands" else everything[everything.brand == brand]
name = brand if brand != "All brands" else (f"{everything.brand.nunique()} brands" if many else everything.brand.iloc[0])
has_time = df.created.notna().any()
has_place = df.location.notna().any()

tabs = st.tabs(["Overview", "Audience", "Complaint spikes", "Advertising", "Test a tweet", "Accuracy"])

with tabs[0]:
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

with tabs[1]:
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

with tabs[2]:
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

with tabs[3]:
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

with tabs[4]:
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

with tabs[5]:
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
        st.caption("Macro F1 gives the three sentiments equal weight. Accuracy alone flatters the models, because "
                   "63% of the tweets are negative.")
