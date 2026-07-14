"""
Postgres (Supabase) database layer.
Reads secrets from environment variables first (used on Hugging Face
Spaces via Repository Secrets), falling back to Streamlit secrets for
local development.
"""

import os
from contextlib import contextmanager

import psycopg2
import psycopg2.extras
import streamlit as st


def get_secret(key: str) -> str:
    val = os.environ.get(key)
    if val:
        return val
    try:
        return st.secrets[key]
    except Exception:
        raise RuntimeError(
            f"{key} not found. Set it as an environment variable "
            f"(Hugging Face: Settings > Repository secrets) "
            f"or in .streamlit/secrets.toml locally."
        )


@contextmanager
def get_conn():
    conn = psycopg2.connect(
        get_secret("DATABASE_URL"),
        cursor_factory=psycopg2.extras.RealDictCursor,
    )
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    """Create the mentions table if it doesn't exist yet."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS mentions (
                    id SERIAL PRIMARY KEY,
                    keyword TEXT NOT NULL,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL,
                    author TEXT,
                    url TEXT UNIQUE,
                    published_at TIMESTAMPTZ,
                    sentiment TEXT,
                    category TEXT,
                    fetched_at TIMESTAMPTZ DEFAULT NOW()
                )
            """)
        conn.commit()


def save_mentions(mentions: list[dict]) -> int:
    """Insert mentions, skipping duplicate URLs. Returns count of new rows."""
    inserted = 0
    with get_conn() as conn:
        with conn.cursor() as cur:
            for m in mentions:
                cur.execute("""
                    INSERT INTO mentions
                        (keyword, source, text, author, url, published_at, sentiment, category)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (url) DO NOTHING
                """, (
                    m.get("keyword"),
                    m.get("source"),
                    m.get("text"),
                    m.get("author"),
                    m.get("url"),
                    m.get("timestamp"),
                    m.get("sentiment"),
                    m.get("category"),
                ))
                inserted += cur.rowcount
        conn.commit()
    return inserted


def get_all_mentions(keyword: str | None = None) -> list[dict]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            if keyword:
                cur.execute(
                    "SELECT * FROM mentions WHERE keyword = %s ORDER BY published_at DESC",
                    (keyword,),
                )
            else:
                cur.execute("SELECT * FROM mentions ORDER BY published_at DESC")
            return [dict(r) for r in cur.fetchall()]


def get_distinct_keywords() -> list[str]:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT keyword FROM mentions ORDER BY keyword")
            return [r["keyword"] for r in cur.fetchall()]


def delete_keyword(keyword: str) -> int:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM mentions WHERE keyword = %s", (keyword,))
            deleted = cur.rowcount
        conn.commit()
    return deleted
