"""Shared client helpers for Postgres and Redis."""
from __future__ import annotations
import psycopg2
import psycopg2.extras
import redis
from contextlib import contextmanager
from .config import CFG


@contextmanager
def pg_conn():
    conn = psycopg2.connect(CFG.postgres_url)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def pg_cursor(dict_rows: bool = False):
    with pg_conn() as conn:
        cls = psycopg2.extras.RealDictCursor if dict_rows else None
        cur = conn.cursor(cursor_factory=cls)
        try:
            yield cur
        finally:
            cur.close()


_redis_client = None


def get_redis() -> redis.Redis:
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.from_url(CFG.redis_url, decode_responses=True)
    return _redis_client
