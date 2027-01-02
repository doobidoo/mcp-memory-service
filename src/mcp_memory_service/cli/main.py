# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Main CLI entry point for MCP Memory Service.

OPTIMIZATION: This module uses lazy imports to avoid triggering the heavy
ML dependencies (torch, transformers) at CLI startup time. Lifecycle commands
(launch, stop, restart, info, health, logs) import only stdlib + click,
making them start in under 3 seconds instead of 24+ seconds.
"""

import codecs
import os
import sys
from typing import Optional

import click

from .backends import STORAGE_BACKENDS


def _get_version():
    """Lazy version getter using _version.py (single source of truth).
    
    Uses importlib.metadata only as fallback for non-editable installs.
    This avoids stale metadata on editable installs between commits
    (see .claude/directives/version-management.md).
    """
    try:
        from mcp_memory_service._version import __version__
        return __version__
    except ImportError:
        pass
    try:
        from importlib.metadata import version
        return version("mcp-memory-service")
    except Exception:
        return "0.0.0.dev0"


# Lazy command map: these commands are imported only when invoked
# (ingestion pulls in heavier dependencies).
LAZY_COMMANDS = {
    "ask-install": ("mcp_memory_service.cli.ask", "ask_install"),
    "ingest-document": ("mcp_memory_service.cli.ingestion", "ingest_document"),
    "ingest-directory": ("mcp_memory_service.cli.ingestion", "ingest_directory"),
    "list-formats": ("mcp_memory_service.cli.ingestion", "list_formats"),
    "oauth": ("mcp_memory_service.cli.oauth", "oauth"),
}


class LazyCLIGroup(click.Group):
    """Click group with lazily imported subcommands."""

    def list_commands(self, ctx):
        commands = set(super().list_commands(ctx))
        commands.update(LAZY_COMMANDS.keys())
        return sorted(commands)

    def get_command(self, ctx, cmd_name):
        cmd = super().get_command(ctx, cmd_name)
        if cmd is not None:
            return cmd

        lazy_target = LAZY_COMMANDS.get(cmd_name)
        if lazy_target is None:
            return None

        module_name, attr_name = lazy_target
        import importlib  # inline import: keep optional dependencies lazy
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)


@click.group(invoke_without_command=True, cls=LazyCLIGroup)
@click.version_option(version=_get_version(), prog_name="MCP Memory Service")
@click.pass_context
def cli(ctx):
    """
    MCP Memory Service - A semantic memory service using the Model Context Protocol.

    Provides document ingestion, memory management, and MCP server functionality.
    """
    ctx.ensure_object(dict)

    # Backward compatibility: if no subcommand provided, default to server
    if ctx.invoked_subcommand is None:
        import warnings  # inline import: keep optional dependencies lazy
        warnings.warn(
            "Running 'memory' without a subcommand is deprecated. "
            "Please use 'memory server' explicitly. "
            "This backward compatibility will be removed in a future version.",
            DeprecationWarning,
            stacklevel=2
        )
        ctx.invoke(server, debug=False, storage_backend=None)


# ─── Server command ───────────────────────────────────────────────────────────

@cli.command()
@click.option('--debug', is_flag=True, help='Enable debug logging')
@click.option('--http', is_flag=True, help='Start HTTP REST API server instead of MCP server (dashboard at http://localhost:8000)')
@click.option('--http-host', default=None, help='HTTP server host (default: 127.0.0.1 or MCP_HTTP_HOST)')
@click.option('--http-port', default=None, type=int, help='HTTP server port (default: 8000 or MCP_HTTP_PORT)')
@click.option('--sse', is_flag=True, help='Start MCP server with SSE transport (HTTP-based, for systemd services)')
@click.option('--streamable-http', 'streamable_http', is_flag=True, help='Start MCP server with Streamable HTTP transport (for Claude.ai remote MCP)')
@click.option('--sse-host', default=None, help='SSE/Streamable HTTP transport host (default: 127.0.0.1)')
@click.option('--sse-port', default=None, type=int, help='SSE/Streamable HTTP transport port (default: 8765)')
@click.option('--storage-backend', '-s', default=None,
              type=click.Choice(STORAGE_BACKENDS),
              help='Storage backend to use (defaults to environment or sqlite_vec)')
def server(debug, http, http_host, http_port, sse, streamable_http, sse_host, sse_port, storage_backend):
    """
    Start the MCP Memory Service server.

    Use --http flag to start the HTTP REST API server with dashboard instead.
    Use --http-host and --http-port to configure the HTTP server address.
    """
    if storage_backend is not None:
        os.environ['MCP_MEMORY_STORAGE_BACKEND'] = storage_backend

    if debug:
        import logging  # inline import: keep optional dependencies lazy
        logging.basicConfig(level=logging.DEBUG)

    if http_host is not None:
        os.environ['MCP_HTTP_HOST'] = http_host
    if http_port is not None:
        os.environ['MCP_HTTP_PORT'] = str(http_port)

    if sse:
        os.environ['MCP_SSE_MODE'] = '1'
        if sse_host is not None:
            os.environ['MCP_SSE_HOST'] = sse_host
        if sse_port is not None:
            os.environ['MCP_SSE_PORT'] = str(sse_port)

    if streamable_http:
        os.environ['MCP_STREAMABLE_HTTP_MODE'] = '1'
        if sse_host is not None:
            os.environ['MCP_SSE_HOST'] = sse_host
        if sse_port is not None:
            os.environ['MCP_SSE_PORT'] = str(sse_port)

    if http:
        port = int(os.environ.get('MCP_HTTP_PORT', '8000'))
        host = os.environ.get('MCP_HTTP_HOST', '127.0.0.1')
        from .lifecycle import _resolve_server_tls, _run_foreground
        tls = _resolve_server_tls()
        base_url = f"{tls.scheme}://{host}:{port}"

        click.echo(f"Dashboard will be available at: {base_url}")
        click.echo(f"API docs at: {base_url}/api/docs")
        click.echo("")

        try:
            _run_foreground(host, port, debug, tls)
        except ImportError as e:
            click.echo(f"Error: Missing dependencies for HTTP server: {e}", err=True)
            click.echo("Install with: pip install 'mcp-memory-service[full]'", err=True)
            sys.exit(1)
        except Exception as e:
            click.echo(f"Error starting HTTP server: {e}", err=True)
            sys.exit(1)
    else:
        from ..server import main as server_main
        server_main()


# ─── Database status command ──────────────────────────────────────────────────

async def _deep_round_trip(storage, problems):
    """Run a real store→search→delete round trip to prove memories work end-to-end.

    Appends any failure descriptions to ``problems`` and echoes each step.
    Returns True only if every step succeeded.
    """
    import time  # inline import: keep optional dependencies lazy
    from ..models.memory import Memory
    from ..utils.hashing import generate_content_hash

    tag = '__status_smoke_test__'
    content = f"status smoke test probe {time.time()}"
    content_hash = generate_content_hash(content)
    memory = Memory(content=content, content_hash=content_hash, tags=[tag], memory_type='note')

    ok = True

    # 1. Store
    try:
        success, msg = await storage.store(memory)
        if success:
            click.echo(f"   ✅ store: memory persisted ({content_hash[:12]}…)")
        else:
            click.echo(f"   ❌ store: {msg}")
            problems.append(f"deep round trip: store failed ({msg})")
            return False
    except Exception as e:
        click.echo(f"   ❌ store: {e}")
        problems.append(f"deep round trip: store raised {e}")
        return False

    # 2. Semantic search — the stored probe must come back
    try:
        results = await storage.retrieve(content, n_results=5, tags=[tag])
        if any(r.memory.content_hash == content_hash for r in results):
            click.echo(f"   ✅ search: probe retrieved via semantic search ({len(results)} result(s))")
        else:
            click.echo(f"   ❌ search: probe not found in {len(results)} result(s)")
            problems.append("deep round trip: stored memory not returned by semantic search")
            ok = False
    except Exception as e:
        click.echo(f"   ❌ search: {e}")
        problems.append(f"deep round trip: search raised {e}")
        ok = False

    # 3. Delete by content hash
    try:
        del_ok, del_msg = await storage.delete(content_hash)
        if del_ok:
            click.echo(f"   ✅ delete: probe removed ({del_msg})")
        else:
            click.echo(f"   ❌ delete: {del_msg}")
            problems.append(f"deep round trip: delete failed ({del_msg})")
            ok = False
    except Exception as e:
        click.echo(f"   ❌ delete: {e}")
        problems.append(f"deep round trip: delete raised {e}")
        ok = False

    # 4. Verify deletion
    try:
        if await storage.get_by_hash(content_hash) is None:
            click.echo("   ✅ verify: probe no longer present")
        else:
            click.echo("   ❌ verify: probe still present after delete")
            problems.append("deep round trip: memory still present after delete")
            ok = False
    except Exception as e:
        click.echo(f"   ❌ verify: {e}")
        problems.append(f"deep round trip: verify raised {e}")
        ok = False

    return ok


@cli.command()
@click.option('--storage-backend', '-s', default=None,
              type=click.Choice(STORAGE_BACKENDS),
              help='Storage backend to use (defaults to environment or sqlite_vec)')
@click.option('--deep', is_flag=True,
              help='Run a real store→search→delete round trip to verify memories can be stored and retrieved.')
def status(storage_backend, deep):
    """Show memory database status and verify the embedding backend is healthy."""
    import asyncio  # inline import: keep optional dependencies lazy

    async def show_status():
        problems = []
        try:
            from ..storage.sync.protocol import _select_embedding_model_source
            from .utils import get_storage
            # Read-only diagnostic: open even a dimension-mismatched database so we can
            # report the mismatch (the #143 guard would otherwise raise during init).
            storage = await get_storage(storage_backend, strict_dimension_check=False)
            stats = await storage.get_stats() if hasattr(storage, 'get_stats') else {}

            click.echo("📊 MCP Memory Service Status\n")
            click.echo(f"   Version: {_get_version()}")
            click.echo(f"   Backend: {storage.__class__.__name__}")

            if stats:
                click.echo(f"   Memories: {stats.get('total_memories', 'Unknown')}")
                size_mb = stats.get('database_size_mb')
                # None means the backend could not read the database, not "zero".
                click.echo(f"   Database size: {size_mb} MB" if size_mb is not None else "   Database size: Unknown")
                click.echo(f"   Unique tags: {stats.get('unique_tags', 'Unknown')}")

            # ── Embedding backend ────────────────────────────────────────────
            embedder = _select_embedding_model_source(storage)
            embedding_model = getattr(embedder, 'embedding_model', None)
            backend_class = type(embedding_model).__name__ if embedding_model is not None else 'None'
            model_name = getattr(embedder, 'embedding_model_name', 'unknown')
            model_dim = getattr(embedder, 'embedding_dimension', None)

            db_dim = 'n/a'
            if hasattr(storage, 'get_db_embedding_dimension'):
                try:
                    val = await storage.get_db_embedding_dimension()
                    if val is not None:
                        db_dim = val
                except Exception as e:
                    db_dim = f"error ({e})"

            click.echo("\n🔡 Embedding:")
            click.echo(f"   Backend class: {backend_class}")
            click.echo(f"   Model: {model_name}")
            click.echo(f"   Model dimension: {model_dim}")
            click.echo(f"   Database dimension: {db_dim}")

            # ── Health verdicts ──────────────────────────────────────────────
            click.echo("\n🩺 Health checks:")

            degraded = (
                backend_class == '_HashEmbeddingModel'
                or getattr(embedder, 'embedding_backend_degraded', False)
            )
            if degraded:
                msg = ("degraded: hash pseudo-embeddings active (semantic search "
                       "non-functional); install mcp-memory-service[sqlite-ml]")
                problems.append(msg)
                click.echo(f"   ⚠️  {msg}")

            if isinstance(db_dim, int) and isinstance(model_dim, int) and db_dim != model_dim:
                msg = (f"dimension mismatch: model outputs {model_dim}, database table "
                       f"is FLOAT[{db_dim}] — writes will fail")
                problems.append(msg)
                click.echo(f"   ❌ {msg}")

            if not degraded and not any('dimension mismatch' in p for p in problems):
                click.echo("   ✅ embedding backend and dimensions look consistent")

            # ── Deep round trip ──────────────────────────────────────────────
            if deep:
                click.echo("\n🔬 Deep round-trip smoke test:")
                await _deep_round_trip(storage, problems)

            await storage.close()

            if problems:
                click.echo("\n❌ Service is NOT healthy")
                sys.exit(1)
            else:
                click.echo("\n✅ Service is healthy")
        except SystemExit:
            raise
        except Exception as e:
            click.echo(f"❌ Error connecting to storage: {str(e)}", err=True)
            sys.exit(1)

    asyncio.run(show_status())


# ─── Schema migration commands ────────────────────────────────────────────────

def _resolve_db_path():
    """Resolve the SQLite database path from environment/defaults."""
    for env_var in ['MCP_MEMORY_SQLITE_PATH', 'MCP_MEMORY_SQLITEVEC_PATH']:
        if path := os.environ.get(env_var):
            return os.path.expanduser(path)
    home = os.path.expanduser("~")
    if sys.platform == 'darwin':
        base = os.path.join(home, 'Library', 'Application Support', 'mcp-memory')
    elif sys.platform == 'win32':
        base = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'mcp-memory')
    else:
        base = os.path.join(home, '.local', 'share', 'mcp-memory')
    return os.path.join(base, 'sqlite_vec.db')


def _ontology_db_path(db_path: Optional[str]) -> str:
    """The server's database path, or the explicit override (#2126).

    Resolved through ``config`` rather than ``_resolve_db_path()``: that helper
    reads only the two SQLite path variables, so with ``MCP_MEMORY_BASE_DIR``
    selecting the server's data directory it would point at the OS default and
    either miss the database or change an unrelated one (Greptile on #2128).
    """
    if db_path:
        return db_path
    from ..config import SQLITE_VEC_PATH, STORAGE_BACKEND  # noqa: PLC0415 - lazy

    if not SQLITE_VEC_PATH:
        click.echo(
            f"❌ No SQLite database for the '{STORAGE_BACKEND}' backend; the "
            "ontology overlay lives in sqlite_vec. Pass --db-path or use the "
            "REST API on the running server.",
            err=True,
        )
        sys.exit(1)
    return str(SQLITE_VEC_PATH)


def _open_ontology(db_path: str):
    """Register the overlay source so validation sees the database's own types.

    Without this, a fresh CLI process knows only the built-in types and the
    environment, so `add contract --parent legal` would reject `legal` even
    though `add legal` had just written it (Greptile on #2128).
    """
    import sqlite3  # inline import: keeps the module import list small
    from ..models import ontology
    from ..storage.ontology_overlay import OverlaySource

    conn = sqlite3.connect(db_path)
    source = OverlaySource(db_path)
    ontology.set_overlay_source(source)
    return conn, source, ontology


@cli.group("ontology")
def ontology_cmd():
    """Inspect and extend the ontology stored in the database (#2126).

    The overlay needs no restart: a running server picks a new type up on its
    next ontology_version check, which is why this exists — the alternative
    (MCP_CUSTOM_MEMORY_TYPES) is process-wide and needs a restart.
    """


@ontology_cmd.command("add")
@click.argument("name")
@click.option("--parent", default=None,
              help="Base type to extend. Omit to add a new base type.")
@click.option('--db-path', default=None, help='Path to SQLite database (auto-detected if omitted)')
def ontology_add(name, parent, db_path):
    """Register a memory type, e.g. `memory ontology add lesson`."""
    import sqlite3  # inline import: keep optional dependencies lazy
    from ..storage.mixins.base import append_sync_event
    from ..storage.ontology_overlay import upsert_memory_type, validate_memory_type_entry

    db_path = _ontology_db_path(db_path)
    if not os.path.exists(db_path):
        click.echo(f"❌ Database not found: {db_path}", err=True)
        sys.exit(1)

    conn, source, ontology = _open_ontology(db_path)
    try:
        try:
            ontology.invalidate_overlay()
            canonical, canonical_parent = validate_memory_type_entry(name, parent)
            # Same emit the storage passes, so a synced cluster receives the type
            # in the same transaction (Greptile on #2128).
            upsert_memory_type(conn, canonical, canonical_parent, append_sync_event)
        except (ValueError, sqlite3.OperationalError) as e:
            click.echo(f"❌ {e}", err=True)
            sys.exit(1)
    finally:
        ontology.clear_overlay_source(source)
        conn.close()

    where = f"subtype of '{canonical_parent}'" if canonical_parent else "base type"
    click.echo(f"✅ Registered memory type '{canonical}' ({where}).")
    click.echo("   Running servers pick it up on their next ontology version check.")


@ontology_cmd.command("list")
@click.option('--db-path', default=None, help='Path to SQLite database (auto-detected if omitted)')
def ontology_list(db_path):
    """List the types added to the ontology, with their parent type."""
    import sqlite3  # inline import: keep optional dependencies lazy
    from ..storage.ontology_overlay import read_memory_type_overlay

    db_path = _ontology_db_path(db_path)
    if not os.path.exists(db_path):
        click.echo(f"❌ Database not found: {db_path}", err=True)
        sys.exit(1)

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            rows = [
                (key, parent)
                for key, parent, live in read_memory_type_overlay(conn)
                if live
            ]
        finally:
            conn.close()
    except sqlite3.OperationalError as e:
        click.echo(f"❌ Cannot read the ontology: {e}", err=True)
        sys.exit(1)

    if not rows:
        click.echo("No types added to the ontology yet. The built-in taxonomy still applies.")
        return
    click.echo(f"{len(rows)} type(s) added to the built-in taxonomy:\n")
    for key, parent in sorted(rows):
        click.echo(f"   {key}" + (f"  (subtype of {parent})" if parent else "  (base type)"))


@cli.command("check-db")
@click.option('--db-path', default=None, help='Path to SQLite database (auto-detected if omitted)')
def check_db(db_path):
    """Check schema version and pending migrations (read-only)."""
    import sqlite3  # inline import: keep optional dependencies lazy
    from pathlib import Path
    from ..storage.migration_runner import MigrationRunner

    db_path = db_path or _resolve_db_path()
    if not os.path.exists(db_path):
        click.echo(f"❌ Database not found: {db_path}", err=True)
        sys.exit(1)

    migrations_dir = Path(__file__).parent.parent / "storage" / "migrations"
    runner = MigrationRunner(migrations_dir)

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        result = runner.check(conn)
        conn.close()
    except sqlite3.OperationalError as e:
        click.echo(f"❌ Cannot open database: {e}", err=True)
        sys.exit(1)

    click.echo(f"📋 Schema Check: {db_path}\n")
    click.echo(f"   Current version: {result['current_version']}")
    click.echo(f"   Applied migrations: {len(result['registry'])}")
    click.echo(f"   Pending migrations: {len(result['pending'])}")

    if result['pending']:
        click.echo("\n   Pending:")
        for m in result['pending']:
            click.echo(f"     - {m['version']:03d}_{m['name']}")

    if result['checksum_mismatches']:
        click.echo("\n   ⚠️  Checksum mismatches (files changed after apply):")
        for m in result['checksum_mismatches']:
            click.echo(f"     - {m['filename']}")

    if result['healthy']:
        click.echo("\n✅ Schema is healthy and up-to-date")
        sys.exit(0)
    else:
        click.echo("\n⚠️  Schema needs attention (run 'memory migrate' to apply)")
        sys.exit(1)


@cli.command("migrate")
@click.option('--db-path', default=None, help='Path to SQLite database (auto-detected if omitted)')
@click.option('--dry-run', is_flag=True, help='Show what would be applied without executing')
def migrate(db_path, dry_run):
    """Apply pending schema migrations."""
    import sqlite3  # inline import: keep optional dependencies lazy
    from pathlib import Path
    from ..storage.migration_runner import MigrationRunner

    db_path = db_path or _resolve_db_path()
    if not os.path.exists(db_path):
        click.echo(f"❌ Database not found: {db_path}", err=True)
        sys.exit(1)

    migrations_dir = Path(__file__).parent.parent / "storage" / "migrations"
    runner = MigrationRunner(migrations_dir)

    try:
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        result = runner.run_pending(conn, dry_run=dry_run)
        conn.close()
    except sqlite3.OperationalError as e:
        click.echo(f"❌ Cannot open database: {e}", err=True)
        sys.exit(1)

    prefix = "[DRY RUN] " if dry_run else ""
    click.echo(f"🔄 {prefix}Migration: {db_path}\n")

    if result['applied']:
        click.echo(f"   {prefix}Applied:")
        for m in result['applied']:
            click.echo(f"     ✓ {m['version']:03d}_{m['name']}")
    else:
        click.echo("   No pending migrations.")

    if result['skipped']:
        click.echo(f"   Skipped (already applied): {len(result['skipped'])}")

    if result['error']:
        click.echo(f"\n❌ Error: {result['error']}", err=True)
        sys.exit(1)
    else:
        click.echo(f"\n✅ {prefix}Schema is up-to-date")
        sys.exit(0)


# ─── Lifecycle management commands (fast — no ML imports) ─────────────────────

@cli.command()
@click.option("--host", "http_host", default=None,
              help="HTTP server host (default: 127.0.0.1)")
@click.option("--port", "http_port", default=None, type=int,
              help="HTTP server port (default: 8000 or MCP_HTTP_PORT)")
@click.option("--detach/--foreground", "detach", default=True,
              help="Run server in background (default) or foreground")
@click.option("--storage-backend", "-s", default=None,
              type=click.Choice(STORAGE_BACKENDS),
              help="Storage backend to use")
@click.option("--debug", is_flag=True, help="Enable debug logging")
def launch(http_host, http_port, detach, storage_backend, debug):
    """Start the HTTP memory server in background (with PID tracking).

    SECURITY WARNING: Binding to non-loopback hosts (e.g., 0.0.0.0) exposes
    the API to your network. Use authentication and/or firewall rules in
    production. Intended for development or trusted networks only.

    Manages the server lifecycle: PID file, log redirection, health-check
    polling, and automatic port conflict resolution.

    Use --foreground to run attached (same as 'memory server --http').
    """
    from .lifecycle import launch as _launch
    args = []
    if http_host is not None:
        args.extend(["--host", str(http_host)])
    if http_port is not None:
        args.extend(["--port", str(http_port)])
    args.append("--detach" if detach else "--foreground")
    if storage_backend is not None:
        args.extend(["--storage-backend", str(storage_backend)])
    if debug:
        args.append("--debug")
    _launch.main(args=args, prog_name="memory launch", standalone_mode=False)


@cli.command()
@click.option("--host", "http_host", default=None, help="Host to check")
@click.option("--port", "http_port", default=None, type=int, help="Port to check")
@click.option(
    "--force",
    is_flag=True,
    help="Terminate a port owner even when it is not MCP Memory Service",
)
def stop(http_host, http_port, force):
    """Stop a background memory server."""
    from .lifecycle import stop as _stop
    args = []
    if http_host is not None:
        args.extend(["--host", str(http_host)])
    if http_port is not None:
        args.extend(["--port", str(http_port)])
    if force:
        args.append("--force")
    _stop.main(args=args, prog_name="memory stop", standalone_mode=False)


@cli.command()
@click.option("--host", "http_host", default=None, help="Host to check")
@click.option("--port", "http_port", default=None, type=int, help="Port to check")
@click.option("--storage-backend", "-s", default=None,
              type=click.Choice(STORAGE_BACKENDS),
              help="Storage backend to use (reads from running server if omitted)")
@click.option("--debug", is_flag=True, help="Enable debug logging")
@click.pass_context
def restart(ctx, http_host, http_port, storage_backend, debug):
    """Restart the memory server (stop + launch).
    
    Preserves --storage-backend and --debug flags. If --storage-backend is
    not provided, attempts to read the current backend from the running
    server's health endpoint before restarting.
    """
    from .lifecycle import restart as _restart
    args = []
    if http_host is not None:
        args.extend(["--host", str(http_host)])
    if http_port is not None:
        args.extend(["--port", str(http_port)])
    if storage_backend is not None:
        args.extend(["--storage-backend", str(storage_backend)])
    if debug:
        args.append("--debug")
    _restart.main(args=args, prog_name="memory restart", standalone_mode=False)


@cli.command()
@click.option("--host", "http_host", default=None, help="Host to check")
@click.option("--port", "http_port", default=None, type=int, help="Port to check")
def info(http_host, http_port):
    """Show server status (running/stopped, PID, backend info).

    Queries the HTTP health endpoint to show whether the server is active,
    what port it's on, which storage backend is in use, and log file location.
    """
    from .lifecycle import status as _status
    args = []
    if http_host is not None:
        args.extend(["--host", str(http_host)])
    if http_port is not None:
        args.extend(["--port", str(http_port)])
    _status.main(args=args, prog_name="memory info", standalone_mode=False)


@cli.command("health")
@click.option("--host", "http_host", default=None, help="Host to check")
@click.option("--port", "http_port", default=None, type=int, help="Port to check")
def health_cmd(http_host, http_port):
    """Detailed health check via HTTP API."""
    from .lifecycle import health_cmd as _health
    args = []
    if http_host is not None:
        args.extend(["--host", str(http_host)])
    if http_port is not None:
        args.extend(["--port", str(http_port)])
    _health.main(args=args, prog_name="memory health", standalone_mode=False)


@cli.command()
@click.option("--lines", "-n", default=30, type=int, help="Number of lines to show")
def logs(lines):
    """Show recent server log entries."""
    from .lifecycle import logs as _logs
    args = ["--lines", str(lines)]
    _logs.main(args=args, prog_name="memory logs", standalone_mode=False)


def _tolerate_unencodable_output() -> None:
    """Escape what stdout and stderr cannot encode instead of raising (#2214).

    On Windows a pipe or a redirected file gets the ANSI code page (cp1252),
    which has none of the symbols the commands print, so the first one raised
    UnicodeEncodeError. The stream keeps its encoding, because whoever reads it
    decodes with that one: only the characters it lacks become escapes such as
    ``\\u2705``. A UTF stream is left alone, and so is a replaced one that has no
    reconfigure (click's test runner, captured output).
    """
    for stream in (sys.stdout, sys.stderr):
        if not hasattr(stream, "reconfigure"):
            continue
        try:
            encoding = codecs.lookup(stream.encoding).name
        except (LookupError, TypeError):
            encoding = ""
        if not encoding.startswith("utf"):
            stream.reconfigure(errors="backslashreplace")


# ─── Compatibility entry points ───────────────────────────────────────────────

def memory_server_main():
    """Compatibility entry point for memory-server command."""
    _tolerate_unencodable_output()
    import argparse  # inline import: keep optional dependencies lazy
    import warnings  # inline import: keep optional dependencies lazy

    warnings.warn(
        "The 'memory-server' command is deprecated. Please use 'memory server' instead. "
        "This compatibility wrapper will be removed in a future version.",
        DeprecationWarning,
        stacklevel=2
    )

    parser = argparse.ArgumentParser(
        description="MCP Memory Service - A semantic memory service using the Model Context Protocol"
    )
    parser.add_argument("--version", action="version",
                       version=f"MCP Memory Service {_get_version()}",
                       help="Show version information")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    click_args = ['server']
    if args.debug:
        click_args.append('--debug')

    try:
        original_argv = sys.argv
        sys.argv = ['memory'] + click_args
        cli()
    finally:
        sys.argv = original_argv


def main():
    """Main entry point for the CLI."""
    _tolerate_unencodable_output()
    try:
        cli()
    except KeyboardInterrupt:
        click.echo("\n⚠️  Operation cancelled by user")
        sys.exit(130)
    except Exception as e:
        click.echo(f"❌ Unexpected error: {str(e)}", err=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
