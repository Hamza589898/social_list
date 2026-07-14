"""
Google Gemini-powered sentiment + category classification.
Free-tier Gemini API (gemini-2.0-flash) — no local LLM server needed,
so this runs anywhere, including Streamlit Community Cloud.
"""

import os
import json

import google.generativeai as genai
import streamlit as st

MODEL_NAME = "gemini-2.0-flash"

PROMPT_TEMPLATE = """You are a strict JSON classifier for brand-monitoring software. \
Analyze this text mentioning a brand/keyword and return ONLY valid JSON, nothing else, no explanation, no markdown fences.

Text: "{text}"

Return JSON in exactly this format:
{{"sentiment": "positive" | "negative" | "neutral", "category": "praise" | "complaint" | "question" | "news" | "irrelevant"}}
"""

_configured = False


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


def _ensure_configured():
    global _configured
    if not _configured:
        genai.configure(api_key=_get_api_key())
        _configured = True


def analyze(text: str) -> dict:
    """Returns {'sentiment': ..., 'category': ...}. Safe fallback on any failure."""
    prompt = PROMPT_TEMPLATE.format(text=text[:800])

    try:
        _ensure_configured()
        model = genai.GenerativeModel(
            MODEL_NAME,
            generation_config={"response_mime_type": "application/json"},
        )
        response = model.generate_content(prompt)
        raw = response.text
        parsed = json.loads(raw)
        sentiment = parsed.get("sentiment", "neutral")
        category = parsed.get("category", "news")
        if sentiment not in ("positive", "negative", "neutral"):
            sentiment = "neutral"
        if category not in ("praise", "complaint", "question", "news", "irrelevant"):
            category = "news"
        return {"sentiment": sentiment, "category": category}
    except Exception:
        return {"sentiment": "unknown", "category": "unknown"}
