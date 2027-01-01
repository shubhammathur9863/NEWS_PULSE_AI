"""NEWS_PULSE_AI — Interactive, read-only news intelligence dashboard."""
from contextlib import closing
from pathlib import Path
from urllib.parse import urlparse
import re
import sqlite3

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DB = ROOT / "Dashboard" / "news_dashboard.db"
st.set_page_config(page_title="NEWS_PULSE_AI", page_icon="🌐", layout="wide")

st.markdown("""
<style>
.stApp {background: #0b1220;}
[data-testid="stSidebar"] {background: #111d32;}
.block-container {padding-top: 2.0rem; padding-bottom: 3rem; max-width: 1400px;}
[data-testid="stMetric"] {background: #142238; border: 1px solid #263c55;
 border-radius: 16px; padding: 16px;}
[data-testid="stMetricValue"] {color: #67e8f9;}
[data-testid="stMetricLabel"] {color: #cbd5e1;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color: #263c55;}
[data-testid="stText"] {white-space: pre-wrap; overflow-wrap: anywhere; font-family: inherit;}
[data-testid="stText"] pre {white-space: pre-wrap; font-family: inherit;}
h1,h2,h3 {letter-spacing: -.025em;}
.hero {padding: 28px 30px; border: 1px solid #324b68; border-radius: 22px;
 background: linear-gradient(120deg,#142b48,#17354b 55%,#193043); margin-bottom: 20px;}
.hero h1 {font-size: clamp(2rem, 4vw, 3.2rem); margin: 0 0 4px; color: #f5faff;}
.hero p {color: #b9d9e8; font-size: 1.05rem; margin: 0;}
.kicker {color: #67e8f9; font-size: .85rem; font-weight: 700;
 letter-spacing: .1em; text-transform: uppercase; margin-bottom: 7px;}
</style>
""", unsafe_allow_html=True)

COLORS = ["#38bdf8", "#2dd4bf", "#a78bfa", "#fbbf24", "#fb7185", "#60a5fa", "#a3e635"]
STATUS_COLORS = {"Success": "#2dd4bf", "Failed": "#fb7185", "Other": "#94a3b8"}
TABLES = ["articles", "article_content", "article_summary", "article_sentiment", "weather_aqi"]


@st.cache_data(show_spinner=False)
def load_snapshot(db_path, file_stamp):
    # file_stamp is a cache key; a new snapshot automatically invalidates it.
    del file_stamp
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        data = pd.read_sql_query("""
          SELECT a.*, c.extraction_status, c.http_status, c.word_count,
                 c.paragraph_count, s.summary_original, s.summary_english,
                 s.model_name, s.processed_at,
                 t.sentiment_label, t.negative_score,
                 t.neutral_score, t.positive_score,
                 t.confidence_score,
                 t.model_name AS sentiment_model
          FROM articles a
          LEFT JOIN article_content c USING(article_id)
          LEFT JOIN article_summary s USING(article_id)
          LEFT JOIN article_sentiment t USING(article_id)
          ORDER BY a.article_id
        """, conn)
        weather = pd.read_sql_query("SELECT * FROM weather_aqi", conn)
        meta = dict(conn.execute("SELECT key, value FROM snapshot_metadata"))
        tables = {name: pd.read_sql_query(f"SELECT * FROM {name}", conn) for name in TABLES}
        schema = {name: pd.read_sql_query(f"PRAGMA table_info({name})", conn) for name in TABLES}
    return data, weather, meta, tables, schema


def nonempty(series):
    return series.fillna("").astype(str).str.strip().ne("")


def source_url(value):
    if isinstance(value, str):
        try:
            parsed = urlparse(value)
            if parsed.scheme in ("https", "http") and parsed.hostname:
                return value
        except ValueError:
            pass
    return None


def plain(value):
    if value is None or pd.isna(value):
        return ""
    return str(value)


def seen_date(value):
    s = plain(value)
    if re.match(r"^\d{8}T\d{6}Z$", s):
        return pd.to_datetime(s, format="%Y%m%dT%H%M%SZ", errors="coerce", utc=True)
    return pd.to_datetime(s, errors="coerce", utc=True)


def chart(fig, key):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#dbeafe"),
        margin=dict(l=8, r=10, t=28, b=12),
        legend=dict(orientation="h", y=1.07),
    )
    fig.update_xaxes(gridcolor="#263c55")
    fig.update_yaxes(gridcolor="#263c55")
    st.plotly_chart(fig, use_container_width=True, key=key,
                    config={"displaylogo": False})


def count_chart(frame, column, title, key):
    if frame.empty:
        st.info("No matching records.")
        return
    counts = frame[column].fillna("Unknown").value_counts().rename_axis(column).reset_index(name="Articles")
    fig = px.bar(counts.sort_values("Articles"), x="Articles", y=column,
                 orientation="h", text="Articles", color=column,
                 color_discrete_sequence=COLORS, title=title)
    fig.update_layout(showlegend=False, yaxis_title=None, height=max(270, len(counts)*32+90))
    chart(fig, key)


def range_values(value):
    nums = re.findall(r"\d+(?:\.\d+)?", plain(value).replace(",", ""))
    if not nums:
        return None, None
    vals = [float(n) for n in nums[:2]]
    return min(vals), max(vals)


def csv_download(frame, name, key):
    st.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8"),
                       file_name=name, mime="text/csv", key=key)


if not DB.exists():
    st.error("Dashboard database not found. Run export_dashboard.py and include Dashboard/news_dashboard.db in the repository.")
    st.stop()

try:
    df, weather, meta, tables, schema = load_snapshot(str(DB), DB.stat().st_mtime_ns)
except (sqlite3.Error, pd.errors.DatabaseError, KeyError) as exc:
    st.error("The dashboard snapshot could not be loaded. Re-run the export notebook and verify the schema.")
    st.stop()

df = df.copy()
for column in ("language", "domain", "source_country"):
    df[column] = df[column].fillna("Unknown").replace("", "Unknown")
df["is_success"] = df["extraction_status"].fillna("").str.strip().str.lower().eq("success")
df["has_summary"] = nonempty(df["summary_original"]) & nonempty(df["summary_english"])
df["sentiment_label"] = df["sentiment_label"].fillna("").astype(str).str.strip().str.lower()

df["has_sentiment"] = df["sentiment_label"].isin(
    ["positive", "neutral", "negative"]
)

df["date"] = df["seen_date"].map(seen_date)
status = df["extraction_status"].fillna("").str.strip().str.lower()
df["status"] = ["Success" if x == "success" else "Failed" if x in
                ("failed", "failure", "error", "blocked") or "fail" in x else "Other" for x in status]
valid_dates = df["date"].dropna()
date_label = "Dates unavailable"
if not valid_dates.empty:
    start, end = valid_dates.min().strftime("%d %b %Y"), valid_dates.max().strftime("%d %b %Y")
    date_label = start if start == end else f"{start} – {end}"

with st.sidebar:
    st.title("🌐 NEWS_PULSE_AI")
    st.caption("Feel the Pulse. Understand the World.")
    page = st.radio("Navigate", ["Overview", "News Explorer", "AI Summaries", "Sentiment Analysis",
                              "Data Analytics", "NLP Insights", "Weather & AQI",
                              "Database", "About"], label_visibility="collapsed")
    st.divider()
    st.caption("HISTORICAL DATA SNAPSHOT")
    st.write(date_label)
    st.caption("Not a live news feed")
    if st.button("Reload snapshot", use_container_width=True):
        load_snapshot.clear()
        st.rerun()

st.markdown("""<div class="hero"><div class="kicker">Multilingual news intelligence</div>
<h1>NEWS_PULSE_AI</h1><p>Feel the Pulse. Understand the World.</p></div>""",
            unsafe_allow_html=True)

def filters(frame, prefix, summary_only=False):
    filtered = frame[frame["is_success"]] if summary_only else frame
    with st.container(border=True):
        a, b, c = st.columns([2, 1, 1])
        search = a.text_input("Search headlines or summaries", placeholder="e.g. economy, weather", key=f"{prefix}_search")
        languages = sorted(filtered["language"].unique().tolist())
        pubs = sorted(filtered["domain"].unique().tolist())
        language = b.selectbox("Language", ["All languages"] + languages, key=f"{prefix}_lang")
        publisher = c.selectbox("Publisher", ["All publishers"] + pubs, key=f"{prefix}_pub")
        if language != "All languages":
            filtered = filtered[filtered["language"] == language]
        if publisher != "All publishers":
            filtered = filtered[filtered["domain"] == publisher]
        if search.strip():
            mask = pd.Series(False, index=filtered.index)
            for col in ("title", "summary_original", "summary_english"):
                mask |= filtered[col].fillna("").str.contains(search.strip(), case=False, regex=False)
            filtered = filtered[mask]
    return filtered


def article_detail(frame, prefix, bilingual=False):
    if frame.empty:
        st.info("No articles match the selected filters.")
        return
    titles = {row.article_id: f"{row.article_id} · {plain(row.title)}" for row in frame.itertuples()}
    article_id = st.selectbox("Choose an article", list(titles), format_func=titles.get, key=f"{prefix}_article")
    row = frame.loc[frame.article_id == article_id].iloc[0]
    with st.container(border=True):
        st.subheader(plain(row.title))
        st.caption(f"{row.language} · {row.domain} · {row.source_country}")
        if pd.notna(row.date):
            st.caption("GDELT seen date: " + row.date.strftime("%d %b %Y · %H:%M UTC"))
        a, b, c = st.columns(3)
        a.metric("Extraction", row.status)
        b.metric("Words", f"{int(row.word_count):,}" if pd.notna(row.word_count) else "—")
        c.metric("Summary", "Available" if row.has_summary else "Not available")
        url = source_url(row.url)
        if url:
            st.link_button("Open original publisher article ↗", url)
        if row.has_sentiment:

            st.markdown(
                "#### Sentiment: " + row.sentiment_label.title()
            )

            p, n, u = st.columns(3)

            p.metric("Positive score", f"{row.positive_score:.2%}")
            n.metric("Negative score", f"{row.negative_score:.2%}")
            u.metric("Neutral score", f"{row.neutral_score:.2%}")

            st.caption("Model: " + plain(row.sentiment_model))

        else:

            st.caption("Sentiment: Not available")

        st.markdown("#### AI-generated summary")
        if row.has_summary:
            if row.language.lower() == "english":
                st.text(plain(row.summary_english))
            elif bilingual:
                left, right = st.columns(2)
                with left:
                    st.markdown(f"**Original language · {row.language}**")
                    st.text(plain(row.summary_original))
                with right:
                    st.markdown("**English**")
                    st.text(plain(row.summary_english))
            else:
                original, english = st.tabs([f"Original · {row.language}", "English"])
                with original:
                    st.text(plain(row.summary_original))
                with english:
                    st.text(plain(row.summary_english))
            st.caption("Generated with a pretrained AI model; selected summaries were manually reviewed. Check the source for important facts.")
            if plain(row.model_name):
                st.caption("Model: " + plain(row.model_name))
        else:
            st.info("No complete stored summary for this article. It can be added during the next upstream processing run.")


if page == "Overview":
    st.caption(f"Dataset snapshot · {date_label}")
    total = len(df)
    attempted = int(df["extraction_status"].notna().sum())
    succeeded = int(df["is_success"].sum())
    coverage = int(df["has_summary"].sum())
    cards = st.columns(5)
    cards[0].metric("Articles in database", f"{total:,}")
    cards[1].metric("Extraction success", f"{succeeded / attempted:.0%}" if attempted else "—")
    cards[2].metric("Languages processed", df.loc[df.is_success, "language"].nunique())
    cards[3].metric("Bilingual summaries", coverage)
    cards[4].metric("Publishers", df.domain.nunique())
    st.caption(f"{succeeded} of {attempted} extraction records succeeded. "
               + (f"Latest raw CSV contains {meta['latest_raw_csv_records']} metadata records."
                  if meta.get("latest_raw_csv_records") else ""))
    left, right = st.columns([1, 1])
    with left:
        with st.container(border=True):
            st.subheader("Extraction outcomes")
            counts = df["status"].value_counts().rename_axis("Status").reset_index(name="Articles")
            fig = px.pie(counts, names="Status", values="Articles", hole=.64,
                         color="Status", color_discrete_map=STATUS_COLORS)
            fig.update_traces(textinfo="label+percent")
            fig.update_layout(height=330)
            chart(fig, "overview_status")
    with right:
        with st.container(border=True):
            count_chart(df[df.is_success], "language", "Processed languages", "overview_languages")
    st.subheader("News in this snapshot")
    selected = df[df.has_summary].sort_values("date", ascending=False, na_position="last")
    if selected.empty:
        st.info("No stored summaries yet.")
    for row in selected.head(6).itertuples():
        with st.container(border=True):
            st.markdown(f"**{plain(row.title)}**")
            st.caption(f"{row.domain} · {row.language}")
            text = plain(row.summary_english)
            st.text(text[:270] + ("…" if len(text) > 270 else ""))
            url = source_url(row.url)
            if url:
                st.link_button("Read source ↗", url)

elif page == "News Explorer":

    st.header("Explore the news")
    st.caption(
        "Browse all collected articles, including unsuccessful extractions."
    )

    visible = filters(df, "news").copy()

    left, right = st.columns(2)

    status_filter = left.selectbox(
        "Extraction status",
        ["All", "Success", "Failed", "Other"]
    )

    date_values = pd.to_datetime(
        visible["date"],
        errors="coerce",
        utc=True
    ).dt.strftime("%Y-%m-%d")

    snapshot_dates = sorted(
        date_values.dropna().unique(),
        reverse=True
    )

    selected_date = right.selectbox(
        "News date (UTC)",
        ["All dates"] + snapshot_dates
    )

    if selected_date != "All dates":
        visible = visible.loc[
            date_values.eq(selected_date)
        ]

    if status_filter != "All":
        visible = visible[
            visible.status == status_filter
        ]

    visible = visible.sort_values(
        "date",
        ascending=False,
        na_position="last"
    )

    # Dynamic KPI cards
    a, b, c = st.columns(3)

    a.metric(
        "Matching articles",
        len(visible)
    )

    b.metric(
        "Summaries available",
        int(visible.has_summary.sum())
    )

    c.metric(
        "Summaries unavailable",
        int((~visible.has_summary).sum())
    )

    # Prepare interactive news table
    display_df = visible[[
        "article_id",
        "title",
        "language",
        "domain",
        "status"
    ]].copy()

    display_df["Summary"] = visible["has_summary"].map({
        True: "Available",
        False: "Unavailable"
    })

    display_df["Source"] = visible["url"].map(
        source_url
    )

    display_df = display_df.rename(columns={
        "article_id": "ID",
        "title": "Headline",
        "language": "Language",
        "domain": "Publisher",
        "status": "Extraction"
    })

    st.dataframe(
        display_df,
        column_config={
            "Headline": st.column_config.TextColumn(
                "Headline",
                width="large"
            ),
            "Source": st.column_config.LinkColumn(
                "Original article",
                display_text="Read original"
            )
        },
        hide_index=True,
        use_container_width=True
    )

    # Display complete article details
    article_detail(visible, "news")

elif page == "AI Summaries":
    st.header("Multilingual AI summaries")
    st.caption("Original-language and English summaries, stored from the Gemini pipeline.")
    visible = filters(df[df.has_summary], "summary")
    st.caption(f"{len(visible)} summaries available")
    article_detail(visible, "summary", bilingual=True)
    if not visible.empty:
        csv_download(visible[["article_id","title","language","summary_original","summary_english","url"]],
                     "news_summaries.csv", "summary_download")

elif page == "Sentiment Analysis":

    st.header("Multilingual sentiment analysis")

    st.caption(
        "Stored model predictions only. "
        "New inference is not performed by this dashboard."
    )

    visible = filters(df, "sentiment").copy()

    dates = pd.to_datetime(
        visible["date"],
        errors="coerce",
        utc=True
    ).dt.strftime("%Y-%m-%d")

    selected_date = st.selectbox(
        "News date (UTC)",
        ["All dates"] + sorted(
            dates.dropna().unique(),
            reverse=True
        )
    )

    if selected_date != "All dates":

        visible = visible.loc[dates.eq(selected_date)]

    analyzed = visible[visible.has_sentiment]

    a, b, c = st.columns(3)

    a.metric("Total articles", len(visible))

    b.metric("Sentiment available", len(analyzed))

    c.metric(
        "Not available",
        len(visible) - len(analyzed)
    )

    labels = ["positive", "neutral", "negative"]

    counts = analyzed.sentiment_label.value_counts().reindex(
        labels,
        fill_value=0
    )

    p, u, n = st.columns(3)

    p.metric("Positive", int(counts["positive"]))

    u.metric("Neutral", int(counts["neutral"]))

    n.metric("Negative", int(counts["negative"]))

    # Sentiment distribution chart

    if not analyzed.empty:

        distribution = counts.rename_axis(
            "Sentiment"
        ).reset_index(name="Articles")

        fig = px.pie(
            distribution,
            names="Sentiment",
            values="Articles",
            hole=0.6,
            color="Sentiment",
            color_discrete_map={
                "positive": "#22c55e",
                "neutral": "#fbbf24",
                "negative": "#fb7185"
            },
            title="Sentiment distribution"
        )

        fig.update_layout(height=330)

        chart(fig, "sentiment_distribution")

    else:

        st.info(
            "No stored sentiment predictions for this selection."
        )

    # Sentiment filters

    selected_label = st.selectbox(
        "Filter by sentiment",
        [
            "All",
            "Positive",
            "Neutral",
            "Negative",
            "Not available"
        ]
    )

    if selected_label == "Not available":

        visible = visible[~visible.has_sentiment]

    elif selected_label != "All":

        visible = visible[
            visible.sentiment_label == selected_label.lower()
        ]

    # Article-wise results

    results = visible[[
        "article_id",
        "title",
        "language"
    ]].copy()

    results["Sentiment"] = (
        visible.sentiment_label.str.title()
        .replace("", "Not available")
    )

    for label in labels:

        results[label.title() + " (%)"] = (
            pd.to_numeric(
                visible[label + "_score"],
                errors="coerce"
            ) * 100
        ).round(2)

    results["Source"] = visible.url.map(source_url)

    st.dataframe(
        results,
        column_config={
            "title": st.column_config.TextColumn(
                "Headline", width="large"
            ),
            "Source": st.column_config.LinkColumn(
                "Original article",
                display_text="Read original"
            )
        },
        hide_index=True,
        use_container_width=True
    )

    article_detail(visible, "sentiment")

    # Historical research model comparison

    with st.expander("Historical model evaluation"):

        st.caption(
            "Exploratory evaluation on 18 AI-assisted "
            "reference labels from the November 25, 2026 snapshot. "
            "Not population-level or future-data accuracy."
        )

        st.dataframe(
            pd.DataFrame({
                "Model": ["XLM-RoBERTa", "mDeBERTa-v3"],
                "Accuracy (%)": [66.67, 66.67],
                "Macro Precision (%)": [47.22, 77.78],
                "Macro Recall (%)": [52.98, 75.00],
                "Macro F1 (%)": [48.97, 66.47]
            }),
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "mDeBERTa was selected for its higher macro "
            "F1-score in this small comparison."
        )

    st.caption(
        "Scores are model outputs, not measured accuracy "
        "or calibrated probabilities of correctness."
    )

elif page == "Data Analytics":
    st.header("Explore extraction and news metadata")
    visible = filters(df, "analytics")
    left, right = st.columns(2)
    with left:
        count_chart(visible, "domain", "Articles by publisher", "analytics_domains")
        count_chart(visible, "source_country", "Articles by source country", "analytics_countries")
    with right:
        count_chart(visible, "language", "Article languages", "analytics_languages")
        count_chart(visible, "status", "Extraction outcomes", "analytics_status")
    content = visible[visible.is_success].copy()
    content["word_count"] = pd.to_numeric(content.word_count, errors="coerce")
    content["paragraph_count"] = pd.to_numeric(content.paragraph_count, errors="coerce")
    a, b = st.columns(2)
    with a:
        if content.word_count.notna().any():
            fig = px.histogram(content, x="word_count", nbins=15, title="Article length distribution",
                               color_discrete_sequence=[COLORS[0]], labels={"word_count": "Word count"})
            chart(fig, "analytics_hist")
    with b:
        if content[["word_count","paragraph_count"]].dropna().shape[0]:
            fig = px.scatter(content, x="paragraph_count", y="word_count", color="language",
                             hover_name="title", color_discrete_sequence=COLORS,
                             title="Paragraphs vs words")
            chart(fig, "analytics_scatter")
    failure = visible[visible.status != "Success"][["article_id","domain","status","http_status"]]
    st.subheader("Unsuccessful or unrecorded extractions")
    st.dataframe(failure, hide_index=True, use_container_width=True)
    st.caption("Extraction failures are retained rather than silently discarded.")

elif page == "NLP Insights":
    st.header("Text preprocessing and lexical analysis")
    st.caption("Research figures from Notebook 03 and earlier EDA. These are historical, not recomputed when filters change.")
    figures = [
        ("english_word_frequency.png", "English word frequency"),
        ("english_wordcloud.png", "English word cloud"),
        ("english_bigram_frequency.png", "English bigrams"),
        ("english_trigram_frequency.png", "English trigrams"),
        ("correlation_heatmap.png", "Feature correlation"),
        ("article_wordcount_boxplot.png", "Word count distribution"),
    ]
    available = [(ROOT / "reports" / "figures" / name, label)
                 for name, label in figures if (ROOT / "reports" / "figures" / name).is_file()]
    if not available:
        st.info("Include the approved research figures in reports/figures to display this section.")
    for i in range(0, len(available), 2):
        for column, (path, label) in zip(st.columns(2), available[i:i+2]):
            with column:
                st.image(str(path), caption=label, use_container_width=True)

elif page == "Weather & AQI":
    st.header("City-wise weather and air quality")
    st.caption("Structured values extracted from published weather coverage. Historical, not current readings.")
    if weather.empty:
        st.info("No weather/AQI CSV was included in the snapshot.")
    else:
        dates = sorted(weather.snapshot_date.dropna().unique().tolist(), reverse=True)
        selected_date = st.selectbox("Weather snapshot date", dates) if dates else None
        visible = weather[weather.snapshot_date == selected_date].copy() if selected_date else weather.copy()
        cities = st.multiselect("Filter cities", sorted(visible.city.unique()))
        if cities:
            visible = visible[visible.city.isin(cities)]
        values = visible.aqi.map(range_values)
        visible["aqi_low"] = values.map(lambda x: x[0])
        visible["aqi_high"] = values.map(lambda x: x[1])
        st.metric("Cities shown", len(visible))
        graph = visible.dropna(subset=["aqi_high"]).sort_values("aqi_high", ascending=False)
        if not graph.empty:
            graph = graph.assign(mid=(graph.aqi_low+graph.aqi_high)/2,
                                 spread=(graph.aqi_high-graph.aqi_low)/2)
            fig = px.scatter(graph.sort_values("aqi_high"), x="mid", y="city", error_x="spread",
                             hover_data={"aqi": True, "air_quality": True, "mid": False, "spread": False},
                             labels={"mid": "AQI (reported value or range)", "city": "City"},
                             color_discrete_sequence=[COLORS[0]], title="Reported AQI ranges")
            fig.update_layout(height=max(350, len(graph)*28+90))
            chart(fig, "weather_ranges")
        st.dataframe(visible[["city","temperature","weather_condition","aqi","air_quality"]],
                     hide_index=True, use_container_width=True)
        st.caption("AQI categories are preserved from the article; different scales may use different classifications.")
        csv_download(visible[["snapshot_date","city","temperature","weather_condition","aqi","air_quality"]],
                     "weather_aqi.csv", "weather_download")

elif page == "Database":
    st.header("SQLite data explorer")
    st.caption("Read-only public snapshot. Original research database, full scraped article text, token lists and credentials are not exposed.")
    metrics = st.columns(len(TABLES))
    for col, name in zip(metrics, TABLES):
        col.metric(name.replace("_", " ").title(), len(tables[name]))
    name = st.selectbox("Choose a table", TABLES)
    data = tables[name]
    with st.expander("Table schema"):
        st.dataframe(schema[name][["name","type","notnull","pk"]], hide_index=True, use_container_width=True)
    if "article_id" in data:
        ids = sorted(data.article_id.dropna().unique().tolist())
        chosen = st.multiselect("Article IDs", ids)
        if chosen:
            data = data[data.article_id.isin(chosen)]
    q = st.text_input("Search table", key="database_search")
    if q.strip():
        matches = data.fillna("").astype(str).apply(lambda col: col.str.contains(q.strip(), regex=False, case=False))
        data = data[matches.any(axis=1)]
    st.caption(f"{len(data)} records")
    st.dataframe(data, hide_index=True, use_container_width=True)
    csv_download(data, name + ".csv", "database_download")

else:
    st.header("About the project")
    st.markdown("""
    **Developed by Shubham Mathur**

    NEWS_PULSE_AI demonstrates a multilingual, end-to-end news intelligence pipeline:
    metadata collection, article extraction, data cleaning and NLP, generative AI summarization,
    relational storage, and interactive reporting.

    The research notebooks also document extraction limitations and comparative sentiment
    experiments. Stored predictions are displayed; live sentiment inference is not part of this deployment.
    """)
    st.subheader("Pipeline architecture")
    st.code("GDELT → Extraction → Cleaning / NLP → Gemini summaries\n"
            "      → Research SQLite → Public snapshot → Streamlit", language=None)
    architecture = ROOT / "reports" / "figures" / "system_architecture.png"
    if architecture.is_file():
        st.image(str(architecture), use_container_width=True)
    st.subheader("Limitations and future scope")
    st.markdown("""
    - This app presents a historical snapshot, not a real-time feed.
    - Publisher restrictions can prevent extraction.
    - AI summaries may contain errors; verify consequential information at the source.
    - Scheduled collection, inference and automated snapshot publishing are future work.
    - The dashboard can read an updated snapshot without changing the UI code.
    """)
    if meta.get("exported_at_utc"):
        st.caption("Snapshot exported: " + meta["exported_at_utc"] + " UTC")

st.divider()
st.caption("NEWS_PULSE_AI · Portfolio research demonstration · Source articles remain attributed to their publishers.")
