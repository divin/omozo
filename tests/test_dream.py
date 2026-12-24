from omozo import memory

NOW = "2026-12-24T01:00:00+00:00"


def _save(conn, embedder, facts):
    return memory.save_batch(
        conn, embedder, facts, transcript=None, threshold=0.92, now=NOW
    )


def _age(conn, memory_id: int, last_accessed: str) -> None:
    conn.execute(
        "UPDATE memory_rows SET last_accessed = ? WHERE id = ?",
        (last_accessed, memory_id),
    )
    conn.commit()


def _status(conn, memory_id: int) -> str:
    return conn.execute(
        "SELECT status FROM memory_rows WHERE id = ?", (memory_id,)
    ).fetchone()["status"]


def _seed_stale_and_fresh(conn, embedder):
    report = _save(
        conn,
        embedder,
        [
            {"text": "stale low fact about tea", "kind": "fact", "importance": 2},
            {"text": "fresh low fact about coffee", "kind": "fact", "importance": 2},
            {"text": "stale event about the hike", "kind": "event", "importance": 1},
            {"text": "important fact about the visa", "kind": "fact", "importance": 4},
            {
                "text": "stale decision about moving",
                "kind": "decision",
                "importance": 1,
            },
            {
                "text": "stale preference about music",
                "kind": "preference",
                "importance": 1,
            },
        ],
    )
    stale_ids = report["saved"][:3] + report["saved"][3:]
    for memory_id in stale_ids:
        _age(conn, memory_id, "2026-01-01T00:00:00+00:00")
    _age(conn, report["saved"][1], NOW)  # fresh low fact stays fresh
    return report["saved"]


def test_dream_archives_only_stale_low_importance_facts_and_events(conn, embedder):
    saved = _seed_stale_and_fresh(conn, embedder)
    report = memory.dream(conn, now=NOW)
    assert sorted(report["archived"]) == sorted([saved[0], saved[2]])
    assert _status(conn, saved[0]) == "archived"
    assert _status(conn, saved[2]) == "archived"
    # Fresh, important, and kind-gated rows stay active.
    for memory_id in [saved[1], *saved[3:]]:
        assert _status(conn, memory_id) == "active"


def test_dream_keeps_row_but_removes_vector_index_entry(conn, embedder):
    saved = _seed_stale_and_fresh(conn, embedder)
    memory.dream(conn, now=NOW)
    row = conn.execute("SELECT * FROM memory_rows WHERE id = ?", (saved[0],)).fetchone()
    assert row is not None
    assert row["archived_at"] == NOW
    assert (
        conn.execute(
            "SELECT rowid FROM memories WHERE rowid = ?", (saved[0],)
        ).fetchone()
        is None
    )


def test_dream_dry_run_reports_without_mutating(conn, embedder):
    saved = _seed_stale_and_fresh(conn, embedder)
    report = memory.dream(conn, now=NOW, dry_run=True)
    assert sorted(report["archived"]) == sorted([saved[0], saved[2]])
    for memory_id in saved:
        assert _status(conn, memory_id) == "active"
    assert (
        conn.execute(
            "SELECT rowid FROM memories WHERE rowid = ?", (saved[0],)
        ).fetchone()
        is not None
    )


def test_dream_is_idempotent(conn, embedder):
    _seed_stale_and_fresh(conn, embedder)
    first = memory.dream(conn, now=NOW)
    second = memory.dream(conn, now=NOW)
    assert first["archived"]
    assert second["archived"] == []


def test_dream_search_excludes_archived(conn, embedder):
    embedder.set("stale low fact about tea", [1.0, 0, 0, 0, 0, 0, 0, 0])
    saved = _seed_stale_and_fresh(conn, embedder)
    memory.dream(conn, now=NOW)
    out = memory.search(
        conn, embedder, "stale low fact about tea", k=5, preview_chars=600, now=NOW
    )
    assert f"[m{saved[0]}]" not in out
