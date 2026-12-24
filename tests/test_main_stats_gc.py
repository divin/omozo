"""omozo stats last-ingest line and the ingest-loop gc helper."""

import json
from pathlib import Path

from omozo import db, main
from omozo.config import Config


def _make_cfg(tmp_path: Path, embed_model: str = "test-model") -> Config:
    return Config(
        data_dir=tmp_path,
        docs_dirs=(),
        embed_url="",
        embed_model=embed_model,
        embed_batch_size=32,
        embed_max_retries=3,
        rerank_url=None,
        rerank_model="reranker",
        mcp_token=None,
        preview_chars=600,
        dedupe_threshold=0.92,
        memory_min_sim=0.35,
        doc_min_sim=0.35,
        relative_gap=0.75,
        debug_scores=False,
        host="127.0.0.1",
        port=8000,
        gc_age_days=30,
        dream_enabled=False,
        dream_age_days=180,
        dream_max_importance=2,
    )


def test_stats_shows_last_ingest(tmp_path, capsys):
    conn = db.connect(tmp_path / "omozo.db")
    db.bootstrap(conn, 8, "test-model")
    db.set_meta(conn, "last_ingest_at", "2026-12-24T01:00:03+00:00")
    db.set_meta(conn, "last_ingest_added", "3")
    db.set_meta(conn, "last_ingest_removed", "1")
    db.set_meta(conn, "last_ingest_failed_count", "1")
    db.set_meta(conn, "last_ingest_failed", json.dumps(["/docs/broken.pdf"]))
    conn.commit()
    conn.close()

    assert main._stats(_make_cfg(tmp_path)) == 0
    out = capsys.readouterr().out
    assert (
        "last ingest:   2026-12-24T01:00:03+00:00 (added 3, removed 1, failed 1)" in out
    )
    assert "last ingest failed: /docs/broken.pdf" in out


def test_stats_reports_never_ingested(tmp_path, capsys):
    conn = db.connect(tmp_path / "omozo.db")
    db.bootstrap(conn, 8, "test-model")
    conn.close()

    assert main._stats(_make_cfg(tmp_path)) == 0
    assert "last ingest:   never" in capsys.readouterr().out


def test_gc_after_ingest_purges_old_superseded(tmp_path):
    conn = db.connect(tmp_path / "test.db")
    db.init_schema(conn, 8)
    rows = [
        (
            "old dead fact",
            "superseded",
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:00:00+00:00",
        ),
        (
            "fresh dead fact",
            "superseded",
            "2026-12-23T00:00:00+00:00",
            "2026-12-23T00:00:00+00:00",
        ),
        ("live fact", "active", "2026-12-23T00:00:00+00:00", None),
    ]
    for text, status, created_at, superseded_at in rows:
        conn.execute(
            "INSERT INTO memory_rows(text, kind, importance, status, created_at,"
            " last_accessed, superseded_at, superseded_by) VALUES (?, 'fact', 3, ?, ?, ?, ?, 'x')",
            (text, status, created_at, created_at, superseded_at),
        )
    conn.commit()
    removed = main._gc_after_ingest(conn, age_days=30, now="2026-12-24T01:00:00+00:00")
    assert removed == 1
    statuses = {
        r["text"]: r["status"]
        for r in conn.execute("SELECT text, status FROM memory_rows").fetchall()
    }
    assert statuses == {"fresh dead fact": "superseded", "live fact": "active"}
