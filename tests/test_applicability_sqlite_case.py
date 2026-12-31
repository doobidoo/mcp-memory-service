"""The RFC's SQLite case, run for real (#1580).

Two connections on one WAL database reproduce the two conditions the fact
vocabulary names: a writer that still holds its transaction at BEGIN, and a
read snapshot that has gone stale. Each remedy is then tried under the
condition the RFC evaluated it under. The fourth pairing, rollback + reread
under a held writer, was not evaluated there and is not attempted here, so
no result is made up for it.

The extended codes these schedules produce are the values the vocabulary
accepts. If this SQLite answers with another code, the last test says so.
"""

import os
import sqlite3
import threading
import time

import pytest

from mcp_memory_service.models.applicability import FACT_VOCABULARY

SQLITE_BUSY = 5
SQLITE_BUSY_SNAPSHOT = 517


def _connect(path, timeout):
    conn = sqlite3.connect(
        path, timeout=timeout, isolation_level=None, check_same_thread=False
    )
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _counter(path):
    conn = _connect(path, 5.0)
    conn.execute("CREATE TABLE counter (id INTEGER PRIMARY KEY, v INTEGER NOT NULL)")
    conn.execute("INSERT INTO counter (id, v) VALUES (1, 0)")
    conn.close()


def _value(conn):
    return conn.execute("SELECT v FROM counter WHERE id = 1").fetchone()[0]


def _code(exc):
    return exc.value.sqlite_errorcode, exc.value.sqlite_errorname


def _held_writer(path):
    """A writer holding BEGIN IMMEDIATE, and the error a second write sees."""
    _counter(path)
    writer = _connect(path, 5.0)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("UPDATE counter SET v = v + 100 WHERE id = 1")
    agent = _connect(path, 0.0)
    with pytest.raises(sqlite3.OperationalError) as seen:
        agent.execute("BEGIN IMMEDIATE")
    return writer, agent, seen


def _stale_snapshot(path):
    """A read transaction whose snapshot predates another writer's commit."""
    _counter(path)
    other = _connect(path, 5.0)
    agent = _connect(path, 5.0)
    agent.execute("BEGIN")
    assert _value(agent) == 0
    other.execute("BEGIN IMMEDIATE")
    other.execute("UPDATE counter SET v = v + 100 WHERE id = 1")
    other.execute("COMMIT")
    return other, agent


@pytest.mark.skipif(
    sqlite3.sqlite_version_info < (3, 7, 11),
    reason="WAL snapshots and SQLITE_BUSY_SNAPSHOT need SQLite 3.7.11",
)
def test_bounded_waiting_works_under_a_writer_holding_the_transaction(temp_db_path):
    path = os.path.join(temp_db_path, "held.db")
    writer, agent, seen = _held_writer(path)
    try:
        assert _code(seen) == (SQLITE_BUSY, "SQLITE_BUSY")

        # The remedy: try again and wait, with a bound. The writer commits
        # while the second attempt is waiting.
        released = threading.Event()

        def release():
            time.sleep(0.3)
            writer.execute("COMMIT")
            released.set()

        threading.Thread(target=release).start()
        waiting = _connect(path, 5.0)
        waiting.execute("BEGIN IMMEDIATE")
        waiting.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
        waiting.execute("COMMIT")
        assert released.wait(5)
        assert _value(waiting) == 101
        waiting.close()
    finally:
        agent.close()
        writer.close()


@pytest.mark.skipif(
    sqlite3.sqlite_version_info < (3, 7, 11),
    reason="WAL snapshots and SQLITE_BUSY_SNAPSHOT need SQLite 3.7.11",
)
def test_a_stale_snapshot_fails_to_retry_and_rolls_back_clean(temp_db_path):
    path = os.path.join(temp_db_path, "stale.db")
    other, agent = _stale_snapshot(path)
    try:
        with pytest.raises(sqlite3.OperationalError) as seen:
            agent.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
        assert _code(seen) == (SQLITE_BUSY_SNAPSHOT, "SQLITE_BUSY_SNAPSHOT")

        # Remedy one: bounded waiting, which here means retrying the stale
        # transaction. Waiting cannot refresh a snapshot the transaction
        # still holds, so every retry fails the same way.
        for _ in range(3):
            time.sleep(0.2)
            with pytest.raises(sqlite3.OperationalError) as retry:
                agent.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
            assert _code(retry) == (SQLITE_BUSY_SNAPSHOT, "SQLITE_BUSY_SNAPSHOT")

        # Remedy two: roll back, read again, recompute from the fresh read.
        agent.execute("ROLLBACK")
        assert _value(agent) == 100
        agent.execute("BEGIN IMMEDIATE")
        agent.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
        agent.execute("COMMIT")
        assert _value(agent) == 101
    finally:
        agent.close()
        other.close()


@pytest.mark.skipif(
    sqlite3.sqlite_version_info < (3, 7, 11),
    reason="WAL snapshots and SQLITE_BUSY_SNAPSHOT need SQLite 3.7.11",
)
def test_the_vocabulary_is_what_this_sqlite_answers(temp_db_path):
    held_path = os.path.join(temp_db_path, "held.db")
    writer, agent, seen = _held_writer(held_path)
    held_code = _code(seen)[0]
    agent.close()
    writer.execute("ROLLBACK")
    writer.close()

    stale_path = os.path.join(temp_db_path, "stale.db")
    other, agent = _stale_snapshot(stale_path)
    with pytest.raises(sqlite3.OperationalError) as seen:
        agent.execute("UPDATE counter SET v = v + 1 WHERE id = 1")
    stale_code = _code(seen)[0]
    agent.close()
    other.close()

    assert FACT_VOCABULARY["sqlite.extended_code"] == frozenset(
        {str(held_code), str(stale_code)}
    )
