"""Social media monitoring dashboard.   Run: streamlit run app.py"""
import html
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from monitor.data import ROOT, SENTIMENTS, load_mentions
from monitor.insights import (ad_suggestions, alerts, audience_groups, distinctive_phrases, metro,
                              sentiment_counts)

COLORS = {"negative": "#ec4647", "neutral": "#a3a3a3", "positive": "#257de0"}
BLUE = "#257de0"
MAX_UPLOAD_ROWS = 5000

st.set_page_config(page_title="Brand monitor", page_icon="📡", layout="wide")


@st.cache_data
def dataset():
    return load_mentions()


@st.cache_resource(show_spinner="Loading the models…")
def monitor():
    from monitor.predict import Monitor
    return Monitor()


@st.cache_data(show_spinner="Reading the tweets…")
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
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=8, b=0), bargap=0.35,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None), **kwargs)
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def bars(series, key, height=None, name="Tweets"):
    """Horizontal bars, largest on top."""
    series = series[::-1]
    fig = go.Figure(go.Bar(y=series.index.astype(str), x=series.values, orientation="h", marker_color=BLUE,
                           text=series.values, textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:,} " + name.lower() + "<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, series.max() * 1.15])  # room for the longest bar's number
    show(layout(fig, height or 40 + 32 * len(series)), key)


def sentiment_bars(counts, key):
    """100% stacked bars: mood per row."""
    counts = counts[::-1]
    fig = go.Figure()
    for s in SENTIMENTS:
        share = counts[s] / counts.mentions * 100
        fig.add_bar(y=counts.index.astype(str), x=share, name=s.capitalize(), orientation="h",
                    marker=dict(color=COLORS[s], line=dict(width=1, color="white")),
                    text=[f"{v:.0f}%" if v >= 7 else "" for v in share], textposition="inside",
                    insidetextanchor="middle", textangle=0, customdata=counts[s],
                    hovertemplate="%{y}: %{x:.1f}% " + s + " (%{customdata:,} tweets)<extra></extra>")
    fig.update_xaxes(visible=False)
    show(layout(fig, 70 + 34 * len(counts), barmode="stack"), key)


st.title("Brand monitor")
top = st.columns([2, 2, 3])
source = top[0].radio("Tweets", ["Airline dataset", "My own CSV"], horizontal=True)
if source == "My own CSV":
    file = top[2].file_uploader("CSV with a `text` column. Optional: `brand`, `created`, `location`.", type="csv")
    if file is None:
        st.info(f"Upload a CSV to analyse it. The first {MAX_UPLOAD_ROWS:,} rows are read, on this computer only.")
        st.stop()
    uploaded = read_upload(file)
    if uploaded is None:
        st.stop()
    try:
        everything = label_upload(uploaded)
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()
    st.caption("Sentiment and complaint reasons below are model predictions. The reasons are airline categories, "
               "so ignore them for other industries. Times without a zone are read as UTC.")
else:
    everything = dataset()
    st.caption("17–24 February 2015. Sentiment and complaint reasons here are the dataset's human labels; "
               "the model is used for new tweets.")
brand = top[1].selectbox("Brand", ["All brands", *sorted(everything.brand.unique())])
df = everything if brand == "All brands" else everything[everything.brand == brand]
has_time = df.created.notna().any()
has_place = df.location.notna().any()

tabs = st.tabs(["Overview", "Audience", "Alerts", "Ad ideas", "Try a tweet", "Model quality"])

with tabs[0]:
    share = df.sentiment.value_counts(normalize=True).reindex(SENTIMENTS, fill_value=0) * 100
    cards = st.columns(4)
    cards[0].metric("Mentions", f"{len(df):,}")
    cards[1].metric("Negative", f"{share.negative:.0f}%")
    cards[2].metric("Positive", f"{share.positive:.0f}%")
    cards[3].metric("Net sentiment", f"{share.positive - share.negative:+.0f}",
                    help="Percent positive minus percent negative.")
    if everything.brand.nunique() > 1:
        st.subheader("Brands side by side")
        by_brand = sentiment_counts(everything, "brand")
        sentiment_bars(by_brand, "brands")
        if source == "Airline dataset":
            st.caption("Compare moods, not volumes: American has almost no tweets before 22 February in this dataset.")
    left, right = st.columns(2)
    with left:
        st.subheader("Why people complain")
        reasons = df.reason.value_counts()
        if reasons.empty:
            st.write("No complaints in these tweets.")
        else:
            bars(reasons, "reasons", name="Complaints")
    with right:
        st.subheader("What they say")
        for mood in ("negative", "positive"):
            phrases = distinctive_phrases(df, mood)
            st.write(f"**Typical of {mood} tweets**")
            st.write(", ".join(phrases.phrase) if len(phrases) else "Not enough tweets to tell.")
    st.subheader("Read the tweets")
    mood = st.segmented_control("Show", ["All", *SENTIMENTS], default="All", format_func=str.capitalize)
    shown = df if mood in (None, "All") else df[df.sentiment == mood]
    st.dataframe(shown[["created", "brand", "sentiment", "reason", "text"]].sort_values("created", ascending=False),
                 hide_index=True, width="stretch", height=300,
                 column_config={"created": st.column_config.DatetimeColumn("Time", format="D MMM YYYY, HH:mm"),
                                "brand": "Brand", "sentiment": "Sentiment", "reason": "Complaint reason",
                                "text": st.column_config.TextColumn("Tweet", width="large")})

with tabs[1]:
    left, right = st.columns(2)
    with left:
        st.subheader("What they are doing")
        bars(audience_groups(df).value_counts(), "groups")
        st.caption("Asking = a neutral tweet with a question mark. The data has no age, gender or interests.")
    with right:
        st.subheader("When they are active")
        if has_time:
            hours = df.created.dt.hour.value_counts().reindex(range(24), fill_value=0)
            fig = go.Figure(go.Bar(x=[f"{h:02d}:00" for h in hours.index], y=hours.values, marker_color=BLUE,
                                   hovertemplate="%{x}: %{y:,} tweets<extra></extra>"))
            fig.update_xaxes(tickangle=0, nticks=8)
            show(layout(fig, 220), "hours")
            st.caption("US Eastern time.")
        else:
            st.write("These tweets have no `created` time.")
    st.subheader("Where they are")
    if has_place:
        places = df.assign(metro=df.location.map(metro)).dropna(subset=["metro"])
        if places.empty:
            st.write("None of the locations match a known metro area.")
        else:
            left, right = st.columns(2)
            by_metro = sentiment_counts(places, "metro").head(12)
            with left:
                st.write("**Mentions**")
                bars(by_metro.mentions, "metros", height=70 + 34 * len(by_metro))
            with right:
                st.write("**Mood**")
                sentiment_bars(by_metro, "metro_mood")
            st.caption(f"Based on {len(places):,} of {len(df):,} tweets ({len(places) / len(df):.0%}): those whose "
                       "author's profile names one of 26 metro areas. It is where they say they live, "
                       "not where they tweeted from.")
    else:
        st.write("These tweets have no `location`.")

with tabs[2]:
    st.subheader("Sudden jumps in complaints")
    if not has_time:
        st.write("These tweets have no `created` time, so jumps cannot be detected.")
    else:
        dated = df.dropna(subset=["created"])
        timeline = alerts(dated)
        hits = timeline[timeline.alert]
        if not timeline.ready.any():
            st.info("Not enough history yet. Alerts need two days of steady tweets to learn what is normal.")
        elif hits.empty:
            st.success("No unusual jumps in complaints.", icon="✅")
        for start, row in hits.iterrows():
            window = dated[(dated.created >= start) & (dated.created < start + pd.Timedelta(hours=6))]
            reason = window.reason.value_counts()
            why = f" Main reason: {reason.index[0].lower()} ({reason.iloc[0]})." if len(reason) else ""
            st.error(f"**{start:%a %d %b, %H:%M}–{start + pd.Timedelta(hours=6):%H:%M}**: {row.negative} negative "
                     f"tweets, about {row.expected:.0f} expected.{why}", icon="🚨")
        fig = go.Figure()
        fig.add_scatter(x=timeline.index, y=timeline.negative, name="Negative tweets", mode="lines",
                        line=dict(color=COLORS["negative"], width=2), hovertemplate="%{y} negative<extra></extra>")
        fig.add_scatter(x=timeline.index, y=timeline.threshold.where(timeline.ready), name="Alert threshold",
                        mode="lines", line=dict(color="#808080", width=2, dash="dot"),
                        hovertemplate="alert above %{y:.0f}<extra></extra>")
        fig.add_scatter(x=hits.index, y=hits.negative, name="Alert", mode="markers", hoverinfo="skip",
                        marker=dict(color=COLORS["negative"], size=12, symbol="diamond",
                                    line=dict(color="white", width=2)))
        fig.update_yaxes(rangemode="tozero")
        show(layout(fig, 320, hovermode="x unified"), "timeline")
        st.caption("Six-hour periods, US Eastern time. An alert means more negative tweets than the average of the "
                   "previous 48 hours plus two standard deviations, and at least 10.")

with tabs[3]:
    st.subheader("Where to advertise")
    ideas = ad_suggestions(df) if has_place else pd.DataFrame()
    if ideas.empty:
        st.write("No metro area has at least 15 mentions with a location.")
    else:
        table = ideas.head(15).reset_index()
        table["receptive_share"] *= 100
        st.dataframe(table[["metro", "mentions", "receptive_share", "suggestion"]], hide_index=True, width="stretch",
                     column_config={
                         "metro": "Metro area", "mentions": "Mentions", "suggestion": "Suggestion",
                         "receptive_share": st.column_config.ProgressColumn(
                             "Not complaining", format="%.0f%%", min_value=0, max_value=100)})
        st.caption("Ranked by audience size × share of people who are not complaining. Small cities are pulled "
                   "towards the brand's average so a few tweets cannot win. This is a starting point for a "
                   "marketer; the data does not measure whether ads work.")

with tabs[4]:
    st.subheader("Try a tweet")
    with st.form("try"):
        text = st.text_area("Tweet", "@united two hours on the tarmac and now you lost my bag. Great job.",
                            max_chars=500)
        go_button = st.form_submit_button("Analyse tweet", type="primary")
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
            cards = st.columns(3)
            cards[0].metric("Sentiment", label.capitalize())
            cards[1].metric("Model confidence", f"{result.confidence:.0%}")
            if result.reason:
                cards[2].metric("Complaint reason", result.reason)
            biggest = max(max(abs(w) for _, w in words), 0.5)
            spans = []
            for word, weight in words:
                rgb = "37,125,224" if weight > 0 else "244,114,48"
                spans.append(f'<span title="{weight:+.3f}" style="background:rgba({rgb},{abs(weight) / biggest * 0.55:.2f});'
                             f'padding:3px 5px;border-radius:4px;line-height:2.1">{html.escape(word)}</span>')
            st.markdown(" ".join(spans), unsafe_allow_html=True)
            strongest = [w for w, s in sorted(words, key=lambda p: -p[1])[:3] if s > 0.1]
            st.caption((f"Strongest words: {', '.join(strongest)}. " if strongest else
                        "No single word decides this one. ") +
                       "Blue words push towards the answer, orange words push against it. "
                       "Each word is scored by removing it and asking the model again.")

with tabs[5]:
    path = ROOT / "results" / "metrics.json"
    if not path.exists():
        st.write("No results yet. Run `python train.py`, then `python evaluate.py`.")
    else:
        metrics = json.loads(path.read_text())
        for title, key, figure in (("Sentiment", "sentiment", "sentiment_confusion.png"),
                                   ("Complaint reason", "reason", "reason_confusion.png")):
            st.subheader(title)
            rows = pd.DataFrame(metrics[key].values())[["name", "accuracy", "macro_f1", "weighted_f1", "seeds"]]
            st.dataframe(rows.set_axis(["Model", "Accuracy", "Macro F1", "Weighted F1", "Runs averaged"], axis=1)
                         .style.format(precision=3), hide_index=True, width="stretch")
            st.image(str(ROOT / "results" / "figures" / figure), width="stretch" if key == "sentiment" else 700)
        st.caption("Measured on test tweets the models never saw. Macro F1 counts every class equally, "
                   "which matters because most tweets here are negative.")
