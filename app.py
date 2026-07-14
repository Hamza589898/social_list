"""
Social Listening Dashboard — Pro Edition
NewsAPI (collection) + Postgres/Supabase (storage) + Ollama (AI sentiment analysis)
"""

import os
import re
from collections import Counter

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from db import init_db, save_mentions, get_all_mentions, get_distinct_keywords, delete_keyword
from collector import fetch_mentions
from ai_processor import analyze

# ----------------------------------------------------------------------
# Page config + theme
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Social Listening | Command Center",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

.stApp {
    background: radial-gradient(circle at 15% 0%, #0f1b2d 0%, #060a12 45%, #05070c 100%);
}

section[data-testid="stSidebar"] {
    background: #0a0f1a;
    border-right: 1px solid #1c2a3f;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
}

.hero-title {
    font-size: 2.1rem;
    font-weight: 700;
    background: linear-gradient(90deg, #4fd1ff, #7c5cff 60%, #ff5cb3);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}

.hero-sub {
    font-family: 'JetBrains Mono', monospace;
    color: #6b7c93;
    font-size: 0.85rem;
    letter-spacing: 0.5px;
    margin-top: -6px;
}

.kpi-card {
    background: linear-gradient(160deg, #101a2b 0%, #0b1220 100%);
    border: 1px solid #1e2c42;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 0 0 1px rgba(79,209,255,0.03), 0 8px 24px rgba(0,0,0,0.35);
}

.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-size: 0.7rem;
    color: #6b7c93;
}

.kpi-value {
    font-size: 1.9rem;
    font-weight: 700;
    color: #eaf2ff;
}

.kpi-pos { color: #33e6a0; }
.kpi-neg { color: #ff5c7a; }
.kpi-neu { color: #7c5cff; }

.section-label {
    font-family: 'JetBrains Mono', monospace;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-size: 0.75rem;
    color: #4fd1ff;
    border-left: 3px solid #4fd1ff;
    padding-left: 8px;
    margin: 8px 0 4px 0;
}

.stButton > button {
    background: linear-gradient(90deg, #4fd1ff, #7c5cff);
    color: #05070c;
    font-weight: 600;
    border: none;
    border-radius: 10px;
}

.stButton > button:hover {
    filter: brightness(1.1);
}

div[data-testid="stMetricValue"] {
    color: #eaf2ff;
}

.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
}
.badge-positive { background: rgba(51,230,160,0.12); color: #33e6a0; }
.badge-negative { background: rgba(255,92,122,0.12); color: #ff5c7a; }
.badge-neutral  { background: rgba(124,92,255,0.12); color: #a78bff; }
.badge-unknown  { background: rgba(107,124,147,0.15); color: #6b7c93; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = go.layout.Template()
PLOTLY_TEMPLATE.layout = go.Layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#c8d3e6", family="Space Grotesk"),
    colorway=["#4fd1ff", "#7c5cff", "#ff5cb3", "#33e6a0", "#ffb84f"],
    xaxis=dict(gridcolor="#1c2a3f", zerolinecolor="#1c2a3f"),
    yaxis=dict(gridcolor="#1c2a3f", zerolinecolor="#1c2a3f"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)

SENTIMENT_COLORS = {
    "positive": "#33e6a0",
    "negative": "#ff5c7a",
    "neutral": "#7c5cff",
    "unknown": "#6b7c93",
}

init_db()

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.markdown('<div class="hero-title">📡 Social Listening — Command Center</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">NEWSAPI · POSTGRES/SUPABASE · GEMINI AI SENTIMENT ENGINE</div>',
    unsafe_allow_html=True,
)
st.write("")

# ----------------------------------------------------------------------
# Sidebar — controls
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="section-label">Track a keyword</div>', unsafe_allow_html=True)
    keyword = st.text_input("Brand / Keyword", placeholder="e.g. Tesla", label_visibility="collapsed")
    days_back = st.slider("Days back", min_value=1, max_value=30, value=7)
    run_ai = st.checkbox("Run AI sentiment + category analysis", value=True)
    fetch_clicked = st.button("🔍  Fetch Latest Mentions", use_container_width=True)

    st.divider()
    st.markdown('<div class="section-label">Tracked keywords</div>', unsafe_allow_html=True)
    existing_keywords = get_distinct_keywords()
    if existing_keywords:
        for k in existing_keywords:
            c1, c2 = st.columns([4, 1])
            c1.write(f"`{k}`")
            if c2.button("🗑", key=f"del_{k}", help=f"Delete all data for '{k}'"):
                delete_keyword(k)
                st.rerun()
    else:
        st.caption("No keywords tracked yet.")

    st.divider()
    st.caption("Data sources: NewsAPI · Sentiment engine: Google Gemini (gemini-3.1-flash-lite)")

# ----------------------------------------------------------------------
# Fetch pipeline
# ----------------------------------------------------------------------
if fetch_clicked:
    if not keyword:
        st.sidebar.error("Please enter a keyword.")
    else:
        api_key = os.environ.get("NEWSAPI_KEY") or st.secrets.get("NEWSAPI_KEY", "")
        if not api_key:
            st.sidebar.error("NEWSAPI_KEY not configured in secrets.")
        else:
            with st.spinner(f"Fetching mentions for '{keyword}'..."):
                try:
                    mentions = fetch_mentions(keyword, api_key, days_back=days_back)

                    if run_ai and mentions:
                        progress = st.sidebar.progress(0, text="Running AI analysis...")
                        for i, m in enumerate(mentions):
                            result = analyze(m["text"])
                            m["sentiment"] = result["sentiment"]
                            m["category"] = result["category"]
                            progress.progress((i + 1) / len(mentions))
                        progress.empty()
                    else:
                        for m in mentions:
                            m["sentiment"] = "unknown"
                            m["category"] = "unknown"

                    new_count = save_mentions(mentions)
                    st.sidebar.success(f"Fetched {len(mentions)} · {new_count} new saved.")
                except Exception as e:
                    st.sidebar.error(f"Error: {e}")

# ----------------------------------------------------------------------
# Main dashboard
# ----------------------------------------------------------------------
top_l, top_r = st.columns([3, 1])
with top_l:
    selected_keyword = st.selectbox("Filter by keyword", options=["All"] + get_distinct_keywords())
with top_r:
    st.write("")

filter_val = None if selected_keyword == "All" else selected_keyword
data = get_all_mentions(keyword=filter_val)

if not data:
    st.info("No mentions stored yet. Enter a keyword in the sidebar and click **Fetch Latest Mentions**.")
    st.stop()

df = pd.DataFrame(data)
df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
df["date"] = df["published_at"].dt.date
df["sentiment"] = df["sentiment"].fillna("unknown")
df["category"] = df["category"].fillna("unknown")

total = len(df)
pos = int((df["sentiment"] == "positive").sum())
neg = int((df["sentiment"] == "negative").sum())
neu = int((df["sentiment"] == "neutral").sum())
pos_pct = round(100 * pos / total, 1) if total else 0
neg_pct = round(100 * neg / total, 1) if total else 0

# ---- KPI row ----
k1, k2, k3, k4, k5 = st.columns(5)
kpi_defs = [
    (k1, "Total Mentions", total, ""),
    (k2, "Positive", f"{pos} ({pos_pct}%)", "kpi-pos"),
    (k3, "Negative", f"{neg} ({neg_pct}%)", "kpi-neg"),
    (k4, "Neutral", neu, "kpi-neu"),
    (k5, "Sources", df["author"].nunique(), ""),
]
for col, label, value, css_class in kpi_defs:
    col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value {css_class}">{value}</div>
        </div>
    """, unsafe_allow_html=True)

st.write("")
st.write("")

# ---- Charts row 1: trend + sentiment donut ----
c1, c2 = st.columns([2, 1])

with c1:
    st.markdown('<div class="section-label">Mention Volume Over Time</div>', unsafe_allow_html=True)
    trend = df.groupby(["date", "sentiment"]).size().reset_index(name="count")
    fig = px.bar(
        trend, x="date", y="count", color="sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.markdown('<div class="section-label">Sentiment Split</div>', unsafe_allow_html=True)
    sentiment_counts = df["sentiment"].value_counts().reset_index()
    sentiment_counts.columns = ["sentiment", "count"]
    fig2 = px.pie(
        sentiment_counts, names="sentiment", values="count", hole=0.6,
        color="sentiment", color_discrete_map=SENTIMENT_COLORS,
        template=PLOTLY_TEMPLATE,
    )
    fig2.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=True)
    st.plotly_chart(fig2, use_container_width=True)

# ---- Charts row 2: category breakdown + top sources ----
c3, c4 = st.columns(2)

with c3:
    st.markdown('<div class="section-label">Category Breakdown</div>', unsafe_allow_html=True)
    cat_counts = df["category"].value_counts().reset_index()
    cat_counts.columns = ["category", "count"]
    fig3 = px.bar(
        cat_counts, x="count", y="category", orientation="h",
        template=PLOTLY_TEMPLATE, color="count", color_continuous_scale=["#1c2a3f", "#4fd1ff"],
    )
    fig3.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig3, use_container_width=True)

with c4:
    st.markdown('<div class="section-label">Top Sources</div>', unsafe_allow_html=True)
    top_sources = df["author"].value_counts().head(8).reset_index()
    top_sources.columns = ["author", "count"]
    fig4 = px.bar(
        top_sources, x="count", y="author", orientation="h",
        template=PLOTLY_TEMPLATE, color="count", color_continuous_scale=["#1c2a3f", "#7c5cff"],
    )
    fig4.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False,
                        yaxis=dict(categoryorder="total ascending"))
    st.plotly_chart(fig4, use_container_width=True)

# ---- Word frequency ----
st.markdown('<div class="section-label">Trending Words in Mentions</div>', unsafe_allow_html=True)
STOPWORDS = set("""the a an is are was were be been being to of and or in on at for with from by
this that these those it its as have has had do does did not no so if than then but s t re ve ll
d m your you they he she we i com http https news said will can could would about more""".split())

words = re.findall(r"[a-zA-Z']{3,}", " ".join(df["text"].fillna("")).lower())
words = [w for w in words if w not in STOPWORDS and w != (filter_val or "").lower()]
word_freq = Counter(words).most_common(15)

if word_freq:
    wf_df = pd.DataFrame(word_freq, columns=["word", "count"])
    fig5 = px.bar(
        wf_df, x="count", y="word", orientation="h",
        template=PLOTLY_TEMPLATE, color="count", color_continuous_scale=["#1c2a3f", "#ff5cb3"],
    )
    fig5.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False,
                        yaxis=dict(categoryorder="total ascending"))
    st.plotly_chart(fig5, use_container_width=True)

st.write("")

# ---- Data table with filters ----
st.markdown('<div class="section-label">Mention Feed</div>', unsafe_allow_html=True)

f1, f2, f3 = st.columns([1, 1, 2])
sentiment_filter = f1.multiselect("Sentiment", options=sorted(df["sentiment"].unique()))
category_filter = f2.multiselect("Category", options=sorted(df["category"].unique()))
search_term = f3.text_input("Search text", placeholder="search within mentions...")

filtered = df.copy()
if sentiment_filter:
    filtered = filtered[filtered["sentiment"].isin(sentiment_filter)]
if category_filter:
    filtered = filtered[filtered["category"].isin(category_filter)]
if search_term:
    filtered = filtered[filtered["text"].str.contains(search_term, case=False, na=False)]

display_cols = ["published_at", "author", "text", "sentiment", "category", "url"]
display_df = filtered[display_cols].sort_values("published_at", ascending=False)

st.dataframe(
    display_df,
    column_config={
        "url": st.column_config.LinkColumn("Link"),
        "text": st.column_config.TextColumn("Mention", width="large"),
        "published_at": st.column_config.DatetimeColumn("Published"),
        "author": st.column_config.TextColumn("Source"),
        "sentiment": st.column_config.TextColumn("Sentiment"),
        "category": st.column_config.TextColumn("Category"),
    },
    hide_index=True,
    use_container_width=True,
    height=420,
)

st.download_button(
    "⬇ Export filtered data as CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name=f"mentions_{selected_keyword}.csv",
    mime="text/csv",
)
