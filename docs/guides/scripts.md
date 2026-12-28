# Scripts Documentation

This document provides an overview of the available scripts in the `scripts/` directory and their purposes.

## Essential Scripts

### Server Management
- `run_memory_server.py`: Main script to start the memory service server
  ```bash
  python scripts/run_memory_server.py
  ```

### Environment Verification
- `validation/verify_environment.py`: Verifies the installation environment and dependencies
  ```bash
  python scripts/validation/verify_environment.py
  ```

### Installation Testing
- `testing/test_installation.py`: Tests the installation and basic functionality
  ```bash
  python scripts/testing/test_installation.py
  ```

### Memory Management
Query memories through the MCP tools, the dashboard at `http://127.0.0.1:8000`,
or `GET /api/memories` on the HTTP server. `scripts/utils/query_memories.py`
ignores its arguments and reads a hardcoded database path, so it is not a
supported command-line interface.

### Tag Maintenance

- `scripts/maintenance/auto_retag_memory.py <hash>` or `--search "query"`: generates tags for one memory and replaces the existing ones
- `scripts/maintenance/auto_retag_memory_merge.py <hash>` or `--search "query"`: the same, but keeps existing tags that match its `PRESERVE_PATTERNS` list. Other existing tags are removed unless they are suggested again; the script shows the changes and asks first
- `scripts/maintenance/retag_valuable_memories.py`: tags memories that have none; it writes without asking first
- `scripts/maintenance/delete_test_memories.py`: deletes test memories after asking for confirmation

## Migration Scripts
Active migration scripts live in `scripts/migration/`; see the
[`scripts/README.md`](../../scripts/README.md) migration section for the current
list. Legacy ChromaDB data is converted on the `chromadb-legacy-final` (v7.6.0)
tag, as described in [`chromadb-migration.md`](chromadb-migration.md).

## Troubleshooting Scripts
- `validation/verify_pytorch_windows.py`: Verifies PyTorch installation on Windows
  ```bash
  python scripts/validation/verify_pytorch_windows.py
  ```
- `validation/verify_torch.py`: General PyTorch verification
  ```bash
  python scripts/validation/verify_torch.py
  ```

## Usage Notes
- Most scripts can be run directly with Python
- Some scripts may require specific environment variables to be set
- Always run verification scripts after installation or major updates
- Use migration scripts with caution and ensure backups are available

## Script Dependencies
- Python 3.11+
- Required packages listed in `requirements.txt`
- Some scripts may require additional dependencies listed in `requirements-migration.txt` 