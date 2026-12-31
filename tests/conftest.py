import pytest
import os
import sys
import tempfile
import shutil
import time
import uuid
from typing import Callable, Optional, List

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

# src/ has no __init__.py, so importing the package through the `src.` prefix used
# to resolve as a namespace package and load a second copy of every module;
# mock.patch targets on that path silently patched nothing (#1120). Make it an
# ImportError instead.
sys.modules['src'] = None

# Disable semantic deduplication during tests to avoid interference with test expectations
# Tests often use similar content patterns (e.g., "Test memory 1", "Test memory 2")
# which would be caught by semantic dedup and cause unexpected failures
os.environ['MCP_SEMANTIC_DEDUP_ENABLED'] = 'false'

# Opt the test harness into the hash-embedding fallback (#135). Tests run against
# ephemeral temp databases and, in ML-free environments (CI installs [dev,sqlite],
# no sentence-transformers), legitimately fall back to hash embeddings after seeding
# rows. Without this, the non-empty-database guard added in #135 would raise
# RuntimeError on those tests. setdefault so an explicit outer value still wins;
# tests that assert the guard fires (test_hash_fallback_guard.py) monkeypatch/delenv
# this per-test, which overrides the default.
os.environ.setdefault('MCP_MEMORY_ALLOW_HASH_EMBEDDINGS', '1')

# Keep the embedding backend deterministic and offline for the test harness (#162).
# The suite is designed around the hash-embedding fallback above. Now that the
# [sqlite] extra ships tokenizers alongside onnxruntime, the ONNX path initializes for
# real and would pull the ~80MB all-MiniLM-L6-v2 model from S3 on first use — hanging
# the minimal CI runner past the per-test timeout. Disabling the download lets an
# uncached model raise, so storage tests fall back to hash embeddings as they did
# before tokenizers was available, while a machine that already has the model cached
# still exercises the real ONNX path. setdefault so a test can opt back in explicitly.
os.environ.setdefault('MCP_MEMORY_ONNX_ALLOW_DOWNLOAD', '0')

# Keep the developer's sync setup out of the suite. config/base.py loads the
# nearest .env at import with override=False, and a worktree's .env is usually a
# symlink to the one the local server runs on. These settings changed what the
# tests saw or did, so runs failed on such a machine and passed in CI, which has
# no .env:
#
#   MCP_AGENT_ID       stamped every stored memory with that agent. Metadata gained
#                      an agent_id key and agent-scoped reads for any other agent
#                      came back empty.
#   MCP_SYNC_EVENTLOG  turned the sync event log on for every store, a path most
#                      tests never set up.
#   MCP_SYNC_PEERS, MCP_SYNC_PEER_URL, MCP_SYNC_PEER_API_KEY
#                      gave the scheduler a real peer. A test that runs a sync cycle
#                      "on a hub without peers" then pulled from the developer's hub
#                      and pushed its own test memory to it, the same class of
#                      accident the guards below exist for.
#
# Set to empty rather than removed: load_dotenv only skips a variable that is
# present, so a deleted one would be loaded again. Every reader treats empty as
# unset. Tests that need one of these set it per test with monkeypatch.
for _sync_var in (
    'MCP_AGENT_ID',
    'MCP_SYNC_EVENTLOG',
    'MCP_SYNC_PEERS',
    'MCP_SYNC_PEER_URL',
    'MCP_SYNC_PEER_API_KEY',
):
    os.environ[_sync_var] = ''

# Scrub the settings that decide the embedding dimension (#234). Unlike the
# setdefault calls above, these are removed rather than defaulted, and the
# difference is the point: an outer value winning is exactly the bug. Whatever a
# developer has exported picks the model, and with it the vector width, so
# tests/unit/test_multi_store_migration_dimension.py built 1024-dimensional vec0
# tables and then loaded the 384-dimensional default. Three tests failed on one
# machine and passed on another, and a contributor reasonably read that as
# pre-existing breakage in the tree.
#
# Tests that care about these set them explicitly -- per-test via monkeypatch, or
# per-subprocess as tests/unit/test_cli_status_embedding.py does -- and that keeps
# working, because this only clears the ambient value at import time.
#
# HF_HUB_OFFLINE is deliberately left alone. Both pinning and clearing it change
# whether the harness may reach the network, which interacts with the download
# switch above; that decision needs its own look rather than being folded in here.
for _dimension_var in (
    'MCP_EMBEDDING_MODEL',
    'MCP_MEMORY_USE_ONNX',
    'MCP_EXTERNAL_EMBEDDING_URL',
    'MCP_EXTERNAL_EMBEDDING_MODEL',
    'MCP_EXTERNAL_EMBEDDING_API_KEY',
):
    if _dimension_var in os.environ:
        print(f"[Test Safety] Ignoring host {_dimension_var} so the embedding dimension is deterministic")
        del os.environ[_dimension_var]

# CRITICAL: Force sqlite_vec backend for tests to prevent accidental Cloudflare operations
# This prevents tests from soft-deleting production memories in Cloudflare D1
#
# To explicitly test Cloudflare/Hybrid backends, set:
#   MCP_TEST_ALLOW_CLOUD_BACKEND=true pytest tests/integration/test_cloudflare_*.py
#
_original_backend = os.environ.get('MCP_MEMORY_STORAGE_BACKEND')
_allow_cloud = os.environ.get('MCP_TEST_ALLOW_CLOUD_BACKEND', 'false').lower() == 'true'

if not _allow_cloud:
    os.environ['MCP_MEMORY_STORAGE_BACKEND'] = 'sqlite_vec'
    if _original_backend and _original_backend != 'sqlite_vec':
        print(f"\n[Test Safety] WARNING: Overriding MCP_MEMORY_STORAGE_BACKEND from '{_original_backend}' to 'sqlite_vec'")
        print(f"[Test Safety] This prevents tests from modifying production Cloudflare data.")
        print(f"[Test Safety] To allow cloud backends: MCP_TEST_ALLOW_CLOUD_BACKEND=true pytest ...")

# CRITICAL: Force test database path to prevent production database access
# This ensures tests NEVER touch production databases even if they use the wrong fixtures
_test_db_dir = tempfile.mkdtemp(prefix='mcp-test-db-')
os.environ['MCP_MEMORY_SQLITE_PATH'] = os.path.join(_test_db_dir, 'test.db')
print(f"\n[Test Safety] Test database path: {os.environ['MCP_MEMORY_SQLITE_PATH']}")
print(f"[Test Safety] Production databases are isolated and protected.")

# The other data paths default to the host's real data directory, and the host's
# .env may set them too. Tests that start the web app also start its backup
# scheduler, which wrote test databases into the developer's real backup
# directory, where they count towards MCP_BACKUP_MAX_COUNT and can push real
# backups out. Each one is set explicitly, because a value from .env would win
# over the base directory.
os.environ['MCP_MEMORY_BASE_DIR'] = _test_db_dir
os.environ['MCP_MEMORY_BACKUPS_PATH'] = os.path.join(_test_db_dir, 'backups')
os.environ['MCP_CONSOLIDATION_ARCHIVE_PATH'] = os.path.join(_test_db_dir, 'consolidation_archive')
os.environ['MCP_OAUTH_SQLITE_PATH'] = os.path.join(_test_db_dir, 'oauth.db')

# Reserved tag for test memories - enables automatic cleanup
TEST_MEMORY_TAG = "__test__"


@pytest.fixture(autouse=True)
def _disable_plugins(request, monkeypatch):
    """Prevent external plugins from loading during tests (e.g. hostname-tag injection)."""
    if 'enable_plugins' in [m.name for m in request.node.iter_markers()]:
        yield
        return
    monkeypatch.setattr(
        "mcp_memory_service.plugins.registry.PluginRegistry.discover_and_register",
        lambda self: None,
    )
    yield


@pytest.fixture(autouse=True)
def _clear_embedding_caches():
    """Reset embedding caches after each test for isolation."""
    import mcp_memory_service.storage.mixins.embeddings as emb_mod  # inline import
    from mcp_memory_service.storage.mixins.embeddings import (
        _MODEL_CACHE, _DIMENSION_CACHE
    )
    from mcp_memory_service.storage.shared import _embedding_cache_clear
    # SETUP: only reset warning flag (allow model reuse like main)
    emb_mod._HASH_FALLBACK_WARNED = False
    _embedding_cache_clear()
    yield
    # TEARDOWN: full cleanup (prevent ONNX/ST leak to next test)
    _MODEL_CACHE.clear()
    _DIMENSION_CACHE.clear()
    _embedding_cache_clear()
    emb_mod._HASH_FALLBACK_WARNED = False


@pytest.fixture(scope="session", autouse=True)
def _share_default_onnx_session():
    """Create the default ONNX model's InferenceSession once per run.

    _clear_embedding_caches empties _MODEL_CACHE after every test, so each test
    that initializes storage builds a new ONNXEmbeddingModel, and creating its
    InferenceSession costs about 0.3 s. With the ml extras installed that was
    about 680 tests and close to half the job's run time. The model object stays
    per-test; only the session for the real default model file is shared.
    Anything else (another path, a test's own model file, extra arguments) goes
    to the real constructor, and a test that patches ort.InferenceSession
    replaces this wrapper for its own duration.
    """
    try:
        import onnxruntime as ort  # inline import
        from mcp_memory_service.embeddings.onnx_embeddings import ONNXEmbeddingModel
    except ImportError:
        yield
        return
    default_model = str(
        ONNXEmbeddingModel.DOWNLOAD_PATH / ONNXEmbeddingModel.EXTRACTED_FOLDER_NAME / "model.onnx"
    )
    create = ort.InferenceSession
    sessions = {}

    def shared(path, *args, **kwargs):
        if str(path) != default_model or args or set(kwargs) - {"providers"}:
            return create(path, *args, **kwargs)
        key = tuple(kwargs.get("providers") or ())
        if key not in sessions:
            sessions[key] = create(path, **kwargs)
        return sessions[key]

    ort.InferenceSession = shared
    yield
    ort.InferenceSession = create


@pytest.fixture
def temp_db_path():
    '''Create a temporary directory for database testing.'''
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    # Clean up after test
    shutil.rmtree(temp_dir)

@pytest.fixture
def unique_content() -> Callable[[str], str]:
    """
    Generate unique test content to avoid duplicate content errors.

    Usage:
        def test_example(unique_content):
            content = unique_content("Test memory about authentication")
            hash1 = store(content, tags=["test"])

    Returns:
        A function that takes a base string and returns a unique version.
    """
    def _generator(base: str = "test") -> str:
        return f"{base} [{uuid.uuid4()}]"
    return _generator


@pytest.fixture
def test_store():
    """
    Store function that auto-tags memories with TEST_MEMORY_TAG for cleanup.

    All memories created with this fixture will be automatically deleted
    at the end of the test session via pytest_sessionfinish hook.

    Usage:
        def test_example(test_store, unique_content):
            hash1 = test_store(unique_content("Test memory"), tags=["auth"])
            # Memory will have tags: ["__test__", "auth"]
    """
    from mcp_memory_service.api import store

    def _store(content: str, tags: Optional[List[str]] = None, **kwargs):
        all_tags = [TEST_MEMORY_TAG] + (tags or [])
        return store(content, tags=all_tags, **kwargs)

    return _store


@pytest.fixture
def local_timezone():
    """
    Run a test under a chosen process timezone and put the old one back after.

    monkeypatch.setenv on its own is not enough. It restores the variable during
    teardown, which runs after the test body, so a time.tzset() the test makes in
    a finally block still reads the overridden value and does nothing. Nothing
    calls tzset() once the variable is back, and the C library keeps the test's
    timezone for every later test in the same worker (#237).

    Usage:
        def test_example(local_timezone):
            local_timezone("Asia/Tokyo")
            ...
    """
    original = os.environ.get("TZ")

    def _set(name: str) -> None:
        os.environ["TZ"] = name
        if hasattr(time, "tzset"):
            time.tzset()

    yield _set

    if original is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = original
    if hasattr(time, "tzset"):
        time.tzset()


def pytest_sessionfinish(session, exitstatus):
    """
    Cleanup all test memories at end of test session.

    SAFETY: Uses TRIPLE verification to prevent production database deletion.
    Only cleans test databases, never production.
    """
    try:
        from mcp_memory_service.config import SQLITE_VEC_PATH, STORAGE_BACKEND

        # Get database path based on backend
        if STORAGE_BACKEND == 'hybrid':
            # Hybrid uses SQLite-vec as primary
            db_path = str(SQLITE_VEC_PATH) if SQLITE_VEC_PATH else None
        elif STORAGE_BACKEND == 'sqlite_vec':
            db_path = str(SQLITE_VEC_PATH) if SQLITE_VEC_PATH else None
        else:
            # Cloudflare or other backends - skip cleanup (no local DB)
            print(f"\n[Test Cleanup] Backend '{STORAGE_BACKEND}' has no local database to clean")
            return

        if not db_path:
            print(f"\n[Test Cleanup] WARNING: No database path configured, skipping cleanup")
            return

        # === TRIPLE SAFETY CHECK SYSTEM ===

        # SAFETY CHECK 1: Must be in temp directory
        temp_prefix = tempfile.gettempdir()
        if not db_path.startswith(temp_prefix):
            print(f"\n[Test Cleanup] SAFETY ABORT: Database not in temp directory!")
            print(f"[Test Cleanup] Database path: {db_path}")
            print(f"[Test Cleanup] Expected prefix: {temp_prefix}")
            print(f"[Test Cleanup] This indicates a configuration error - tests must use isolated databases.")
            return

        # SAFETY CHECK 2: Must NOT contain production indicators
        # Full list of production path indicators (all platforms)
        production_indicators = [
            "Library/Application Support/mcp-memory",
            ".mcp-memory",
            "mcp-memory-service/data",
            "/home/",   # Linux home directories
        ]
        
        # On non-Windows: /Users/ is a production indicator (macOS home)
        # On Windows: C:\Users\ is the temp dir prefix, so we skip this check
        # but require a positive allowlist (safety check 3) instead
        if sys.platform != "win32":
            production_indicators.append("/Users/")

        for indicator in production_indicators:
            if indicator in db_path:
                print(f"\n[Test Cleanup] SAFETY ABORT: Production path indicator detected!")
                print(f"[Test Cleanup] Database path: {db_path}")
                print(f"[Test Cleanup] Detected indicator: '{indicator}'")
                print(f"[Test Cleanup] Tests MUST use temp_db_path fixture for isolation.")
                return

        # SAFETY CHECK 3: Must contain a test-specific marker (positive allowlist)
        # On Windows, temp dirs live under C:\Users\...\AppData\Local\Temp which
        # doesn't contain the same markers as Unix. We use a positive allowlist:
        # the path must match the temp prefix recorded at session start,
        # OR contain an explicit test marker.
        test_markers = [
            'mcp-test-',  # Our custom test prefix (from tempfile.mkdtemp)
            'pytest-',    # pytest temp directories
            '/tmp/',      # Unix temp
            '/var/tmp/',  # Unix alternative temp
            'Temp\\',     # Windows temp
            'AppData\\Local\\Temp',  # Windows temp (under C:\Users\...)
        ]
        
        # Also allow if path starts with the session's own temp prefix
        has_test_marker = (
            any(marker in db_path for marker in test_markers) or
            db_path.startswith(temp_prefix)  # Matches session temp dir
        )
        if not has_test_marker:
            print(f"\n[Test Cleanup] SAFETY ABORT: No test marker found in database path!")
            print(f"[Test Cleanup] Database path: {db_path}")
            print(f"[Test Cleanup] Expected one of: {test_markers}")
            return

        # === ALL SAFETY CHECKS PASSED ===
        print(f"\n[Test Cleanup] Safety checks passed")
        print(f"[Test Cleanup] Database path: {db_path}")
        print(f"[Test Cleanup] Cleaning test database...")

        # Import delete function
        from mcp_memory_service.api import delete_by_tag

        # Perform cleanup - DO NOT use allow_production flag
        # The delete_by_tag function has its own safety checks
        # If our checks above passed, the delete_by_tag checks should also pass
        result = delete_by_tag([TEST_MEMORY_TAG], allow_production=False)
        deleted = result.get('deleted', 0) if isinstance(result, dict) else 0

        if deleted > 0:
            print(f"[Test Cleanup] Deleted {deleted} test memories tagged with '{TEST_MEMORY_TAG}'")
        else:
            print(f"[Test Cleanup] No test memories to clean")

    except ValueError as e:
        # Safety check from delete_by_tag - this is GOOD, it means safety worked!
        if "production database" in str(e).lower():
            print(f"\n[Test Cleanup] Safety check prevented production deletion!")
            print(f"[Test Cleanup] Error: {e}")
            print(f"[Test Cleanup] This is the safety system working correctly.")
        else:
            print(f"\n[Test Cleanup] ERROR: Unexpected ValueError: {e}")
    except Exception as e:
        # Make errors VISIBLE instead of silent
        print(f"\n[Test Cleanup] ERROR during cleanup: {e}")
        print(f"[Test Cleanup] This may indicate a configuration problem.")
        # Still don't fail the test session


def pytest_sessionstart(session):
    """
    Verify test isolation before running any tests.

    This hook runs BEFORE any tests execute to ensure proper configuration.
    """
    print("\n" + "="*80)
    print("TEST ISOLATION VERIFICATION")
    print("="*80)

    try:
        from mcp_memory_service.config import SQLITE_VEC_PATH, STORAGE_BACKEND

        # Check backend
        if STORAGE_BACKEND not in ['sqlite_vec', 'cloudflare']:
            if not _allow_cloud:
                print(f"WARNING: Backend '{STORAGE_BACKEND}' may access production!")
                print(f"Tests should use 'sqlite_vec' backend for isolation.")
                print(f"Set MCP_TEST_ALLOW_CLOUD_BACKEND=true to explicitly allow this.")

        # Check database path
        if SQLITE_VEC_PATH:
            db_path = str(SQLITE_VEC_PATH)
            temp_prefix = tempfile.gettempdir()

            # Verify it's in temp directory
            if db_path.startswith(temp_prefix):
                print(f"Database in temp directory: {db_path}")
            else:
                print(f"CRITICAL: Database NOT in temp directory!")
                print(f"   Path: {db_path}")
                print(f"   Expected prefix: {temp_prefix}")
                print(f"   Tests may affect production data!")

                # Check for production indicators (full list, all platforms)
                production_indicators = [
                    "Library/Application Support/mcp-memory",
                    ".mcp-memory",
                    "mcp-memory-service/data",
                ]
                # On non-Windows: /Users/ is a production indicator (macOS home)
                # On Windows: C:\Users\ is temp dir prefix — skip but require allowlist
                if sys.platform != "win32":
                    production_indicators.append("/Users/")

                for indicator in production_indicators:
                    if indicator in db_path:
                        print(f"   WARNING: PRODUCTION PATH DETECTED: '{indicator}'")
                        print(f"   WARNING: ABORTING TEST RUN FOR SAFETY")
                        pytest.exit("Test configuration would affect production database", returncode=1)

        print(f"Storage backend: {STORAGE_BACKEND}")
        print(f"Cloud backends: {'ALLOWED' if _allow_cloud else 'BLOCKED'}")
        print("="*80 + "\n")

    except Exception as e:
        print(f"Error during isolation verification: {e}")
        print("="*80 + "\n")


def pytest_collection_modifyitems(config, items):
    """Keep only this CI shard's test files when MCP_TEST_SHARD is set (see tests/ci_shard.py)."""
    from tests.ci_shard import parse_shard, shard_of  # inline import: only needed in sharded CI runs

    try:
        shard = parse_shard(os.environ.get("MCP_TEST_SHARD"))
    except ValueError as e:
        raise pytest.UsageError(str(e))
    if shard is None:
        return
    index, total = shard
    keep, drop = [], []
    for item in items:
        (keep if shard_of(item.nodeid, total) == index else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


# Cleanup temp test database directory at session end
def pytest_unconfigure(config):
    """Clean up global test database directory."""
    try:
        if os.path.exists(_test_db_dir):
            shutil.rmtree(_test_db_dir, ignore_errors=True)
            print(f"\n[Test Cleanup] Removed test database directory: {_test_db_dir}")
    except Exception as e:
        print(f"\n[Test Cleanup] Failed to remove test database directory: {e}")
