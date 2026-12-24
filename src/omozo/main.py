"""CLI entry point: omozo serve / ingest / ingest-loop / stats / forget."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from datetime import UTC, datetime, timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zoneinfo import ZoneInfo

import uvicorn

from omozo import db, ingest, server
from omozo.config import Config
from omozo.embed import EmbeddingClient, EmbeddingError
from omozo.memory import dream, gc, search_transcripts
from omozo.rerank import RerankClient


def _docs_dirs(cfg: Config) -> list[Path]:
    return list(cfg.docs_dirs)


def _omozo_version() -> str:
    try:
        return version("omozo")
    except PackageNotFoundError:  # pragma: no cover - dev checkout
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="omozo", description="Local-first RAG and agent memory."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("serve", help="run the MCP server (streamable HTTP)")

    ingest_p = sub.add_parser("ingest", help="ingest documents (by path or --all)")
    ingest_p.add_argument("paths", nargs="*", help="files or directories to ingest")
    ingest_p.add_argument(
        "--all", action="store_true", help="ingest every root from OMOZO_DOCS_DIRS"
    )
    ingest_p.add_argument(
        "--prune", action="store_true", help="also remove sources whose files are gone"
    )

    loop_p = sub.add_parser(
        "ingest-loop", help="run ingest --all on a schedule (compose sidecar)"
    )
    schedule = loop_p.add_mutually_exclusive_group()
    schedule.add_argument(
        "--at",
        default=None,
        help="run once daily at this local time, HH:MM (default: 01:00)",
    )
    schedule.add_argument(
        "--interval", type=int, default=None, help="seconds between runs"
    )
    loop_p.add_argument(
        "--once", action="store_true", help="run once and exit (for tests)"
    )

    sub.add_parser("stats", help="show database statistics")
    forget = sub.add_parser("forget", help="delete a memory by id")
    forget.add_argument("memory_id", type=int)

    gc_p = sub.add_parser(
        "gc", help="purge superseded memories older than the age floor"
    )
    gc_p.add_argument("--age-days", type=int, default=30, help="age floor in days")

    dream_p = sub.add_parser(
        "dream",
        help="archive stale low-importance facts/events (never deletes)",
    )
    dream_p.add_argument(
        "--age-days",
        type=int,
        default=None,
        help="staleness floor in days (default: OMOZO_DREAM_AGE_DAYS)",
    )
    dream_p.add_argument(
        "--max-importance",
        type=int,
        default=None,
        help="importance ceiling (default: OMOZO_DREAM_MAX_IMPORTANCE)",
    )
    dream_p.add_argument(
        "--dry-run",
        action="store_true",
        help="report candidates without archiving anything",
    )

    tr_p = sub.add_parser(
        "transcripts", help="full-text search over stored conversation transcripts"
    )
    tr_p.add_argument("query")
    tr_p.add_argument("--limit", type=int, default=10)

    args = parser.parse_args(argv)
    try:
        cfg = Config.from_env()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.command == "serve":
        return _serve(cfg)
    if args.command == "ingest":
        return _ingest(cfg, args)
    if args.command == "ingest-loop":
        if args.at is not None:
            try:
                parse_at(args.at)
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
        return _ingest_loop(cfg, args)
    if args.command == "stats":
        return _stats(cfg)
    if args.command == "forget":
        return _forget(cfg, args.memory_id)
    if args.command == "gc":
        return _gc(cfg, args.age_days)
    if args.command == "dream":
        return _dream(cfg, args)
    if args.command == "transcripts":
        return _transcripts(cfg, args.query, args.limit)
    return 2  # pragma: no cover


def _serve(cfg: Config) -> int:
    if not cfg.embed_url:
        print("error: OMOZO_EMBED_URL is required", file=sys.stderr)
        return 2
    embedder = EmbeddingClient(
        cfg.embed_url,
        cfg.embed_model,
        batch_size=cfg.embed_batch_size,
        max_retries=cfg.embed_max_retries,
    )
    try:
        dim = embedder.probe_dim()
    except EmbeddingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    conn = db.connect(cfg.db_path)
    try:
        db.bootstrap(conn, dim, cfg.embed_model)
    except db.MetaMismatch as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    app = server.http_app(
        server.build_server(
            conn,
            embedder,
            preview_chars=cfg.preview_chars,
            dedupe_threshold=cfg.dedupe_threshold,
            memory_min_sim=cfg.memory_min_sim,
            doc_min_sim=cfg.doc_min_sim,
            relative_gap=cfg.relative_gap,
            debug_scores=cfg.debug_scores,
            reranker=(
                RerankClient(cfg.rerank_url, cfg.rerank_model)
                if cfg.rerank_url
                else None
            ),
        ),
        token=cfg.mcp_token,
    )
    print(
        f"omozo {_omozo_version()} serving on http://{cfg.host}:{cfg.port}/mcp"
        f" (db: {cfg.db_path})",
    )
    uvicorn.run(app, host=cfg.host, port=cfg.port)
    return 0


def _open_existing(cfg: Config) -> sqlite3.Connection:
    conn = db.connect(cfg.db_path)
    db.open_existing(conn)
    return conn


def _open_for_ingest(cfg: Config) -> sqlite3.Connection:
    """Open the DB, bootstrapping it (via endpoint probe) if this is first run."""
    conn = db.connect(cfg.db_path)
    try:
        db.open_existing(conn)
        return conn
    except db.MetaMismatch:
        pass
    embedder = _make_embedder(cfg)
    dim = embedder.probe_dim()
    db.bootstrap(conn, dim, cfg.embed_model)
    return conn


def _make_embedder(cfg: Config) -> EmbeddingClient:
    if not cfg.embed_url:
        print("error: OMOZO_EMBED_URL is required", file=sys.stderr)
        raise SystemExit(2)
    return EmbeddingClient(
        cfg.embed_url,
        cfg.embed_model,
        batch_size=cfg.embed_batch_size,
        max_retries=cfg.embed_max_retries,
    )


def _check_model(conn: sqlite3.Connection, cfg: Config) -> None:
    stored_model = db.get_meta(conn, "embed_model")
    if stored_model != cfg.embed_model:
        print(
            f"error: embedding model mismatch: db={stored_model!r} cfg={cfg.embed_model!r}",
            file=sys.stderr,
        )
        raise SystemExit(2)


def _ingest(cfg: Config, args) -> int:
    try:
        conn = _open_for_ingest(cfg)
    except db.MetaMismatch as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _check_model(conn, cfg)
    embedder = _make_embedder(cfg)
    docs_dirs = _docs_dirs(cfg)
    if not args.all and not args.paths:
        print("error: give paths or --all", file=sys.stderr)
        return 2
    with ingest.ingest_lock(cfg.data_dir) as acquired:
        if not acquired:
            print(
                "ingest: another ingest run holds the lock (worker tick?); skipping.",
                file=sys.stderr,
            )
            return 1
        if args.all:
            report = ingest.ingest_all(conn, embedder, docs_dirs, prune=args.prune)
        else:
            report = ingest.ingest(
                conn,
                embedder,
                [Path(p) for p in args.paths],
                docs_dirs,
                prune=args.prune,
            )
    print(f"omozo {_omozo_version()} ingest: {report.summary()}")
    return 0


def parse_at(value: str) -> tuple[int, int]:
    """Parse a ``--at`` wall-clock time (``HH:MM``) into ``(hour, minute)``.

    Raises:
        ValueError: if the value is not a valid 24-hour ``HH:MM`` time.
    """
    parts = value.split(":")
    if len(parts) != 2:
        raise ValueError(f"--at must be HH:MM, got {value!r}")
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(f"--at must be HH:MM, got {value!r}") from exc
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        raise ValueError(f"--at must be a 24-hour time, got {value!r}")
    return hour, minute


def seconds_until_next_run(
    now: datetime, at_hour: int, at_minute: int, time_zone_name: str
) -> float:
    """Seconds from ``now`` until the next ``at_hour:at_minute`` in ``time_zone_name``.

    A naive ``now`` is read as wall-clock time in ``time_zone_name``. If the
    target time has already passed today (including exactly ``now``), the
    next occurrence is tomorrow — the loop never runs a catch-up ingest.
    """
    tz = ZoneInfo(time_zone_name)
    if now.tzinfo is None:
        now = now.replace(tzinfo=tz)
    now = now.astimezone(tz)
    target = now.replace(hour=at_hour, minute=at_minute, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return (target - now).total_seconds()


def _run_ingest_once(
    cfg: Config,
    conn: sqlite3.Connection,
    embedder: EmbeddingClient,
    docs_dirs: list[Path],
) -> None:
    with ingest.ingest_lock(cfg.data_dir) as acquired:
        if not acquired:
            print(
                "ingest-loop: skipping tick, another ingest run holds the lock",
                flush=True,
            )
            return
        report = ingest.ingest_all(conn, embedder, docs_dirs, prune=True)
        print(f"ingest-loop: {report.summary()}", flush=True)
        for failed in report.failed:
            print(f"ingest-loop: failed: {failed}", file=sys.stderr, flush=True)
        removed = _gc_after_ingest(conn, cfg.gc_age_days)
        if removed:
            print(
                f"ingest-loop: gc removed {removed} old superseded memories", flush=True
            )
        if cfg.dream_enabled:
            report = dream(
                conn,
                age_days=cfg.dream_age_days,
                max_importance=cfg.dream_max_importance,
            )
            if report["archived"]:
                print(
                    f"ingest-loop: dream archived {len(report['archived'])} memories",
                    flush=True,
                )


def _gc_after_ingest(
    conn: sqlite3.Connection, age_days: int, now: str | None = None
) -> int:
    """Purge superseded memories older than age_days; returns rows removed.

    Runs after every ingest-loop tick (including --once) so stale
    superseded rows never accumulate between manual `omozo gc` runs.
    """
    return gc(conn, age_days, now=now)


def _ingest_loop(cfg: Config, args) -> int:
    try:
        conn = _open_for_ingest(cfg)
    except db.MetaMismatch as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _check_model(conn, cfg)
    embedder = _make_embedder(cfg)
    docs_dirs = _docs_dirs(cfg)
    if args.interval is not None:
        print(
            f"omozo {_omozo_version()} ingest-loop: interval={args.interval}s"
            f" roots={list(map(str, docs_dirs))}",
            flush=True,
        )
    else:
        at_hour, at_minute = parse_at(args.at or "01:00")
        time_zone_name = os.environ.get("TZ") or "Europe/Berlin"
        print(
            f"omozo {_omozo_version()} ingest-loop: daily at {at_hour:02d}:{at_minute:02d}"
            f" {time_zone_name} roots={list(map(str, docs_dirs))}",
            flush=True,
        )
    if args.interval is None and not args.once:
        wait = seconds_until_next_run(
            datetime.now(UTC), at_hour, at_minute, time_zone_name
        )
        print(f"ingest-loop: first run in {wait / 3600:.1f}h", flush=True)
        time.sleep(wait)
    while True:
        try:
            _run_ingest_once(cfg, conn, embedder, docs_dirs)
        except Exception as exc:  # noqa: BLE001 - keep the loop alive on transient failures
            conn.rollback()  # never leave an open write transaction on the shared connection
            print(f"ingest-loop: run failed: {exc}", file=sys.stderr, flush=True)
        if args.once:
            return 0
        if args.interval is not None:
            time.sleep(args.interval)
        else:
            wait = seconds_until_next_run(
                datetime.now(UTC), at_hour, at_minute, time_zone_name
            )
            print(f"ingest-loop: next run in {wait / 3600:.1f}h", flush=True)
            time.sleep(wait)


def _stats(cfg: Config) -> int:
    try:
        conn = _open_existing(cfg)
    except db.MetaMismatch as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    counts = {
        row["status"]: row["n"]
        for row in conn.execute(
            "SELECT status, COUNT(*) AS n FROM memory_rows GROUP BY status"
        ).fetchall()
    }
    conversations = conn.execute("SELECT COUNT(*) AS n FROM conversations").fetchone()[
        "n"
    ]
    chunks = conn.execute("SELECT COUNT(*) AS n FROM chunk_rows").fetchone()["n"]
    print(f"db:            {cfg.db_path}")
    print(f"embed model:   {db.get_meta(conn, 'embed_model')}")
    print(f"embed dim:     {db.get_meta(conn, 'embed_dim')}")
    print(
        f"memories:      {counts.get('active', 0)} active, {counts.get('superseded', 0)} superseded, {counts.get('archived', 0)} archived"
    )
    print(f"conversations: {conversations}")
    print(f"chunks:        {chunks}")
    last_ingest_at = db.get_meta(conn, "last_ingest_at")
    if last_ingest_at is None:
        print("last ingest:   never")
    else:
        print(
            f"last ingest:   {last_ingest_at} "
            f"(added {db.get_meta(conn, 'last_ingest_added', '0')}, "
            f"removed {db.get_meta(conn, 'last_ingest_removed', '0')}, "
            f"failed {db.get_meta(conn, 'last_ingest_failed_count', '0')})"
        )
        failed_paths = json.loads(db.get_meta(conn, "last_ingest_failed") or "[]")
        for failed_path in failed_paths:
            print(f"last ingest failed: {failed_path}")
    return 0


def _dream(cfg: Config, args) -> int:
    try:
        conn = _open_existing(cfg)
    except db.MetaMismatch as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    age_days = args.age_days if args.age_days is not None else cfg.dream_age_days
    max_importance = (
        args.max_importance
        if args.max_importance is not None
        else cfg.dream_max_importance
    )
    try:
        report = dream(
            conn,
            age_days=age_days,
            max_importance=max_importance,
            dry_run=args.dry_run,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    verb = "would archive" if args.dry_run else "archived"
    ids = ", ".join(f"m{i}" for i in report["archived"]) or "none"
    print(
        f"dream: {verb} {len(report['archived'])} memories ({ids})"
        f" (age>{age_days}d, importance<={max_importance})"
    )
    return 0


def _gc(cfg: Config, age_days: int) -> int:
    try:
        conn = _open_existing(cfg)
    except db.MetaMismatch as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    removed = gc(conn, age_days)
    print(f"gc: removed {removed} superseded memory(ies) older than {age_days} days.")
    return 0


def _transcripts(cfg: Config, query: str, limit: int) -> int:
    try:
        conn = _open_existing(cfg)
    except db.MetaMismatch as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(search_transcripts(conn, query, limit))
    return 0


def _forget(cfg: Config, memory_id: int) -> int:
    try:
        conn = _open_existing(cfg)
    except db.MetaMismatch as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    cur = conn.execute("DELETE FROM memory_rows WHERE id = ?", (memory_id,))
    conn.execute("DELETE FROM memories WHERE rowid = ?", (memory_id,))
    conn.commit()
    if cur.rowcount:
        print(f"Deleted m{memory_id}.")
        return 0
    print(f"No memory with id {memory_id}.")
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
