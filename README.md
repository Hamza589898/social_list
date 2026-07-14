# 📡 Social Listening — Command Center

A real-time brand/keyword monitoring dashboard.

**Pipeline:** NewsAPI (data collection) → Google Gemini `gemini-2.0-flash`
(AI sentiment + category classification) → Postgres/Supabase (storage) →
Streamlit (dashboard).

## Features
- Fetch brand mentions from NewsAPI for any keyword
- Gemini classifies each mention: sentiment (positive/negative/neutral) and
  category (praise/complaint/question/news/irrelevant)
- Persistent storage in Postgres (Supabase) — data survives restarts/redeploys
- Interactive analytics: mention volume over time, sentiment split, category
  breakdown, top sources, trending words
- Filterable mention feed with CSV export

## Required secrets

| Key | Description |
|---|---|
| `DATABASE_URL` | Supabase Postgres connection string (Session Pooler URI) |
| `NEWSAPI_KEY` | Your NewsAPI.org API key |
| `GEMINI_API_KEY` | Your Google Gemini API key (aistudio.google.com) |

## Deploy on Streamlit Community Cloud (free)

1. Push this folder to a GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repo, branch, and set the main file path to `app.py`.
4. Before/after deploying, open **App settings → Secrets** and paste:

   ```toml
   DATABASE_URL = "postgresql://..."
   NEWSAPI_KEY = "..."
   GEMINI_API_KEY = "..."
   ```

5. Deploy. That's it — no Docker, no local LLM server required.

## Local development
```bash
pip install -r requirements.txt
# create .streamlit/secrets.toml with DATABASE_URL, NEWSAPI_KEY, GEMINI_API_KEY
streamlit run app.py
```
