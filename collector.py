"""
NewsAPI collector — fetches brand/keyword mentions from news articles.
Docs: https://newsapi.org/docs/endpoints/everything
"""

import requests
from datetime import datetime, timedelta


def fetch_mentions(keyword: str, api_key: str, days_back: int = 7) -> list[dict]:
    """Fetch news articles mentioning `keyword` in the last `days_back` days."""
    url = "https://newsapi.org/v2/everything"
    from_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    params = {
        "q": keyword,
        "from": from_date,
        "sortBy": "publishedAt",
        "language": "en",
        "pageSize": 50,
        "apiKey": api_key,
    }

    response = requests.get(url, params=params, timeout=15)
    data = response.json()

    if data.get("status") != "ok":
        raise RuntimeError(data.get("message", "Unknown NewsAPI error"))

    results = []
    for article in data.get("articles", []):
        title = article.get("title") or ""
        description = article.get("description") or ""
        results.append({
            "keyword": keyword,
            "source": (article.get("source") or {}).get("name") or "news",
            "text": f"{title} — {description}".strip(" —"),
            "author": article.get("author") or (article.get("source") or {}).get("name"),
            "url": article.get("url"),
            "timestamp": article.get("publishedAt"),
        })
    return results
