"""Ingestion: walk roots, hash files, convert, chunk, embed, index."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

INGEST_LOCK_NAME = "omozo-ingest.lock"


@contextmanager
def ingest_lock(data_dir: Path) -> Generator[bool, None, None]:
    """Advisory whole-run mutex via flock on a lock file in data_dir.

    Yields True when the lock was acquired. On contention yields False
    immediately — a concurrent ingest run (worker tick vs manual exec) must
    never process the same library twice at once; that starved SQLite and
    doubled OCR work. The lock is released when the context exits or the
    process dies.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(data_dir / INGEST_LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


from omozo.memory import _serialize, utcnow_iso

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".html", ".pdf", ".epub"}


@dataclass(frozen=True)
class Chunk:
    text: str
    title: str
    section: str


@dataclass
class IngestReport:
    added: int = 0
    updated: int = 0
    skipped: int = 0
    removed: int = 0
    chunks: int = 0
    failed: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = [
            f"added={self.added}",
            f"updated={self.updated}",
            f"skipped={self.skipped}",
            f"chunks={self.chunks}",
        ]
        if self.removed:
            parts.append(f"removed={self.removed}")
        if self.failed:
            parts.append(f"failed={len(self.failed)}")
        return " ".join(parts)


def classify_root(path: Path, docs_dirs: list[Path]) -> tuple[Path, str]:
    """Return (root, label) for a file path: the configured root containing it.

    Paths outside any configured root fall back to their parent directory.
    """
    for root in docs_dirs:
        if path == root or root in path.parents:
            return root, root.name
    return path.parent, path.parent.name


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _walk(path: Path) -> list[Path]:
    """All supported files under path (recursively for directories).

    Skips hidden files and hidden directories (syncthing's .stfolder,
    .stversions, and everything else starting with a dot).
    """
    if path.is_file():
        return [path] if path.suffix.lower() in SUPPORTED_EXTENSIONS else []
    files: list[Path] = []
    for item in sorted(path.rglob("*")):
        if not item.is_file() or item.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel = item.relative_to(path)
        if any(part.startswith(".") for part in rel.parts):
            continue
        files.append(item)
    return files


def ingest(
    conn: sqlite3.Connection,
    embedder,
    paths: list[Path],
    docs_dirs: list[Path],
    *,
    prune: bool = False,
    prune_roots: list[Path] | None = None,
    convert_and_chunk=None,
) -> IngestReport:
    """Ingest one or more paths; skip unchanged files by content hash.

    convert_and_chunk defaults to the Docling adapter (lazy import);
    tests inject a fake.
    """
    if convert_and_chunk is None:
        from omozo.docling_adapter import convert_and_chunk as _default

        convert_and_chunk = _default

    report = IngestReport()
    seen: set[Path] = set()
    for given in paths:
        if not given.exists():
            print(f"ingest: skipping missing path {given}")
            continue
        for file in _walk(given):
            seen.add(file)
            try:
                _ingest_file(conn, embedder, file, docs_dirs, convert_and_chunk, report)
            except Exception as exc:  # noqa: BLE001 - one bad file must not kill the run
                # The file may have failed mid-transaction (e.g. at commit);
                # without an explicit rollback the connection keeps holding
                # the SQLite write lock forever.
                conn.rollback()
                report.failed.append(str(file))
                print(f"ingest: FAILED {file}: {exc}", file=sys.stderr)
    if prune:
        # Only prune under roots that were actually walked: a missing /
        # unmounted root must not lose its indexed sources.
        report.removed = _prune(conn, docs_dirs, seen, prune_roots)
    _record_run(conn, report)
    conn.commit()
    return report


def _record_run(conn: sqlite3.Connection, report: IngestReport) -> None:
    """Persist a last-run marker so `omozo stats` shows what the nightly
    ingest did (and what failed) without digging through container logs.
    Failed paths are capped at 20; the count is always exact."""
    from omozo import db

    db.set_meta(conn, "last_ingest_at", datetime.now(UTC).isoformat(timespec="seconds"))
    db.set_meta(conn, "last_ingest_added", str(report.added))
    db.set_meta(conn, "last_ingest_removed", str(report.removed))
    db.set_meta(conn, "last_ingest_failed_count", str(len(report.failed)))
    db.set_meta(conn, "last_ingest_failed", json.dumps(report.failed[:20]))


def _ingest_file(
    conn: sqlite3.Connection,
    embedder,
    file: Path,
    docs_dirs: list[Path],
    convert_and_chunk,
    report: IngestReport,
) -> bool:
    content_hash = _hash_file(file)
    row = conn.execute(
        "SELECT id, content_hash FROM sources WHERE path = ?", (str(file),)
    ).fetchone()
    if row and row["content_hash"] == content_hash:
        report.skipped += 1
        return False

    chunks = convert_and_chunk(file)
    root, label = classify_root(file, docs_dirs)
    try:
        rel_path = str(file.relative_to(root))
    except ValueError:
        rel_path = file.name

    vectors = embedder.embed([chunk.text for chunk in chunks])
    source_label = f"{label} » {rel_path}"

    source_id = _upsert_source(conn, file, root, rel_path, content_hash, len(chunks))
    _replace_chunks(conn, source_id, source_label, chunks, vectors)
    # Commit per file: a run must not hold the SQLite write lock across long
    # conversion steps, or concurrent writers starve.
    conn.commit()
    if row:
        report.updated += 1
    else:
        report.added += 1
    report.chunks += len(chunks)
    return True


def _upsert_source(
    conn: sqlite3.Connection,
    file: Path,
    root: Path,
    rel_path: str,
    content_hash: str,
    chunk_count: int,
) -> int:
    now = utcnow_iso()
    conn.execute(
        "INSERT INTO sources(path, root, rel_path, content_hash, ingested_at, chunk_count)"
        " VALUES (?, ?, ?, ?, ?, ?)"
        " ON CONFLICT(path) DO UPDATE SET"
        " root = excluded.root, rel_path = excluded.rel_path,"
        " content_hash = excluded.content_hash, ingested_at = excluded.ingested_at,"
        " chunk_count = excluded.chunk_count",
        (str(file), root.name, rel_path, content_hash, now, chunk_count),
    )
    row = conn.execute("SELECT id FROM sources WHERE path = ?", (str(file),)).fetchone()
    return int(row["id"])


def _replace_chunks(
    conn: sqlite3.Connection,
    source_id: int,
    source_label: str,
    chunks: list[Chunk],
    vectors: list[list[float]],
) -> None:
    old_ids = [
        row["id"]
        for row in conn.execute(
            "SELECT id FROM chunk_rows WHERE source_id = ?", (source_id,)
        ).fetchall()
    ]
    for chunk_id in old_ids:
        conn.execute("DELETE FROM chunks WHERE rowid = ?", (chunk_id,))
    conn.execute("DELETE FROM chunk_rows WHERE source_id = ?", (source_id,))

    for index, (chunk, vec) in enumerate(zip(chunks, vectors, strict=True)):
        cur = conn.execute(
            "INSERT INTO chunk_rows(source_id, chunk_index, title, section, text)"
            " VALUES (?, ?, ?, ?, ?)",
            (source_id, index, chunk.title, chunk.section, chunk.text),
        )
        chunk_id = cur.lastrowid
        if chunk_id is None:  # pragma: no cover - sqlite always sets rowid
            raise RuntimeError("INSERT into chunk_rows did not yield a rowid")
        conn.execute(
            "INSERT INTO chunks(rowid, embedding, source) VALUES (?, ?, ?)",
            (chunk_id, _serialize(vec), source_label),
        )


def _prune(
    conn: sqlite3.Connection,
    docs_dirs: list[Path],
    seen: set[Path],
    prune_roots: list[Path] | None = None,
) -> int:
    """Remove sources under walked roots whose files no longer exist.

    prune_roots defaults to all configured docs_dirs (manual ingest).
    ingest_all passes only the roots that existed at walk time, so a
    missing root's sources survive until it comes back.
    """
    allowed_roots = docs_dirs if prune_roots is None else prune_roots
    removed = 0
    for row in conn.execute("SELECT id, path FROM sources").fetchall():
        path = Path(row["path"])
        root, _ = classify_root(path, docs_dirs)
        if root not in allowed_roots:
            continue
        if path in seen or path.exists():
            continue
        for chunk_row in conn.execute(
            "SELECT id FROM chunk_rows WHERE source_id = ?", (row["id"],)
        ).fetchall():
            conn.execute("DELETE FROM chunks WHERE rowid = ?", (chunk_row["id"],))
        conn.execute("DELETE FROM chunk_rows WHERE source_id = ?", (row["id"],))
        conn.execute("DELETE FROM sources WHERE id = ?", (row["id"],))
        removed += 1
    return removed


def ingest_all(
    conn: sqlite3.Connection,
    embedder,
    docs_dirs: list[Path],
    *,
    prune: bool = True,
    convert_and_chunk=None,
) -> IngestReport:
    """Ingest every configured root (what `omozo ingest --all` does)."""
    existing = [root for root in docs_dirs if root.exists()]
    missing = [root for root in docs_dirs if not root.exists()]
    if missing:
        print(f"ingest: warning, missing roots: {', '.join(map(str, missing))}")
    return ingest(
        conn,
        embedder,
        existing,
        docs_dirs,
        prune=prune,
        prune_roots=existing,
        convert_and_chunk=convert_and_chunk,
    )
