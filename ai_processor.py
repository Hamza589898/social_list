"""
Google Gemini-powered sentiment + category classification.
Uses the current official Google Gen AI SDK (google-genai) — the older
google-generativeai package is deprecated and does not reliably support
the newer "AQ." format API keys.
"""

import os
import json

from google import genai
from google.genai import types
import streamlit as st

# gemini-3.1-flash-lite: current-generation, cost-efficient, GA model
# with no announced shutdown date (as of mid-2026).
MODEL_NAME = "gemini-3.1-flash-lite"

PROMPT_TEMPLATE = """You are a strict JSON classifier for brand-monitoring software. \
Analyze this text mentioning a brand/keyword and return ONLY valid JSON, nothing else, no explanation, no markdown fences.

Text: "{text}"

Return JSON in exactly this format:
{{"sentiment": "positive" | "negative" | "neutral", "category": "praise" | "complaint" | "question" | "news" | "irrelevant"}}
"""

_client = None


def _get_api_key() -> str:
    val = os.environ.get("GEMINI_API_KEY")
    if val:
        return val
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        raise RuntimeError(
            "GEMINI_API_KEY not found. Set it as an environment variable "
            "or in Streamlit Cloud: Settings > Secrets."
        )


def _get_client() -> "genai.Client":
    global _client
    if _client is None:
        _client = genai.Client(api_key=_get_api_key())
    return _client


def analyze(text: str) -> dict:
    """Returns {'sentiment': ..., 'category': ...}. Safe fallback on any failure."""
    prompt = PROMPT_TEMPLATE.format(text=text[:800])

    try:
        client = _get_client()
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )
        raw = response.text
        parsed = json.loads(raw)
        sentiment = parsed.get("sentiment", "neutral")
        category = parsed.get("category", "news")
        if sentiment not in ("positive", "negative", "neutral"):
            sentiment = "neutral"
        if category not in ("praise", "complaint", "question", "news", "irrelevant"):
            category = "news"
        return {"sentiment": sentiment, "category": category}
    except Exception as e:
        # Surface the real reason in Streamlit Cloud logs instead of
        # swallowing it completely, while still keeping the app running.
        print(f"[ai_processor] Gemini call failed: {e}")
        return {"sentiment": "unknown", "category": "unknown"}
