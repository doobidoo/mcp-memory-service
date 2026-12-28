# Memory Consolidation System - Operational Guide

**Version**: 8.23.0+ | **Last Updated**: 2025-11-11 | **Status**: Production Ready

## Quick Reference

### System Status Check
```bash
# Check scheduler status
curl http://127.0.0.1:8000/api/consolidation/status

# Verify HTTP server running
systemctl --user status mcp-memory-http.service
```

### Manual Trigger (HTTP API)
```bash
curl -X POST http://127.0.0.1:8000/api/consolidation/trigger \
  -H "Content-Type: application/json" \
  -d '{"time_horizon": "weekly"}'
```

## Real-World Performance (v8.23.1 Test Results)

**Test Environment**: 2,495 memories, Hybrid backend (SQLite-vec + Cloudflare)

| Backend | First Run | Why |
|---------|-----------|-----|
| **SQLite-Vec** | 5-25s | Local-only, fast |
| **Cloudflare** | 2-4min | Network-dependent |
| **Hybrid** | **4-6min** | Local (~5ms) + Cloud sync (~150ms/update) |

**Key Finding**: Hybrid backend takes longer but provides multi-device data persistence - recommended for production.

## Automatic Scheduling

| When | Next Run |
|------|----------|
| **Daily** (e.g. MCP_SCHEDULE_DAILY=02:00) | Processes recent memories |
| **Weekly** (e.g. MCP_SCHEDULE_WEEKLY="SUN 03:00") | Pattern discovery, associations |
| **Monthly** (e.g. MCP_SCHEDULE_MONTHLY="01 04:00") | Long-term consolidation, archival |

### Monitor First Scheduled Run
```bash
# Watch logs after first scheduled consolidation (2025-11-12 02:00)
journalctl --user -u mcp-memory-http.service --since "2025-11-12 01:55:00" | grep consolidation
```

## Three Manual Trigger Methods

### 1. HTTP API (Fastest)
```bash
curl -X POST http://127.0.0.1:8000/api/consolidation/trigger \
  -H "Content-Type: application/json" \
  -d '{"time_horizon": "daily"}'
```

### 2. MCP Tools
```python
mcp__memory__memory_consolidate(action="run", time_horizon="daily", immediate=true)
```

Preview a run first with `dry_run=true`. It changes nothing and returns JSON: for
the forgetting phase, how many memories would be archived, compressed or deleted and
their content hashes (at most 100, with the total). The other phases are not
previewed yet and are listed under `not_previewed`.
```python
mcp__memory__memory_consolidate(action="run", time_horizon="monthly", dry_run=true)
```

### 3. Code Execution API (Most Token-Efficient)
```python
from mcp_memory_service.api import consolidate
consolidate('daily')  # 90% token reduction vs MCP tools
```

**Tip**: Use `daily` for faster test runs (fewer memories to process).

## Monitoring Consolidation

### Real-Time Progress
```bash
journalctl --user -u mcp-memory-http.service -f | grep consolidation
```

### Expected Log Patterns (Hybrid Backend)
```
INFO - Starting weekly consolidation...
INFO - Processing 2495 memories...
INFO - Successfully updated memory metadata: 735d2920...
INFO - HTTP Request: POST https://api.cloudflare.com/.../query "200 OK"
... (repeats for each memory)
INFO - Completed weekly consolidation successfully in 245.30s: ...
```

### Check Completion
```bash
# Check jobs_executed counter
curl http://127.0.0.1:8000/api/consolidation/status | jq '.jobs_executed'

# List the latest 20 runs recorded in this database, newest first (?limit= up to 100)
curl http://127.0.0.1:8000/api/consolidation/runs
```

## Troubleshooting

### No Completed Runs

**Check 1**: Has any consolidation completed?
```bash
curl http://127.0.0.1:8000/api/consolidation/status | jq '.jobs_executed, .jobs_failed'
```

**If `jobs_executed: 0`**:
- No consolidations have completed yet
- Wait for scheduled run or manually trigger shorter test

**If `jobs_failed > 0`**:
- Check server logs for errors:
```bash
journalctl --user -u mcp-memory-http.service | grep -i "consolidation.*error\|consolidation.*fail"
```

### Consolidation Takes Too Long

**Expected behavior with Hybrid backend**:
- First run: 4-6 minutes (2,495 memories)
- Cloudflare sync adds ~150ms per memory update
- This is normal - provides multi-device persistence

**To speed up**:
- Switch to SQLite-only backend (loses cloud sync)
- Use `daily` time horizon for testing (fewer memories)

### Test Consolidation Completion

**Quick test** (processes fewer memories):
```bash
# Trigger daily consolidation (faster)
curl -X POST http://127.0.0.1:8000/api/consolidation/trigger \
  -H "Content-Type: application/json" \
  -d '{"time_horizon": "daily"}'

# Wait for completion (watch logs)
journalctl --user -u mcp-memory-http.service -f | grep -i "consolidation.*successfully"
```

## Configuration

### Enable/Disable (.env)
```bash
MCP_CONSOLIDATION_ENABLED=true
MCP_HTTP_ENABLED=true

# Auto-Supersede contradicted memories during consolidation (v11.15.0+)
MCP_CONSOLIDATION_AUTO_SUPERSEDE=true

# Autonomous Session Harvest Scheduler (v11.12.0+)
MCP_HARVEST_SCHEDULE="24h"  # Interval between autonomous harvests (e.g. 24h, 12h)
```

### Schedule (config/consolidation.py)
```python
CONSOLIDATION_SCHEDULE = {
    'daily': 'disabled',    # MCP_SCHEDULE_DAILY
    'weekly': 'disabled',   # MCP_SCHEDULE_WEEKLY
    'monthly': 'disabled',  # MCP_SCHEDULE_MONTHLY
    'quarterly': 'disabled',
    'yearly': 'disabled'
}
```

## Summary

- Consolidation runs automatically only when enabled and MCP_SCHEDULE_* is set
- ✅ Hybrid backend: 4-6 min first run (normal, provides multi-device sync)
- ✅ `jobs_executed: 0` until first consolidation completes
- ✅ Monitor scheduled runs via logs and status endpoint

---

**Related**: [Code Execution API](../api/code-execution-interface.md) | [Memory Maintenance](../maintenance/memory-maintenance.md) | [HTTP Server Management](../http-server-management.md)
