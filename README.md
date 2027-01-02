# mcp-memory-service

<!-- mcp-name: io.github.doobidoo/mcp-memory-service -->

## Your AI remembers your projects across sessions and agents

<img align="right" src="https://raw.githubusercontent.com/doobidoo/mcp-memory-service/f99e5eabd579346aba04edf1dc1a59a18174080f/docs/mcp-memory-logo.png" width="72" alt="MCP Memory logo">

Save a decision in Claude Code. Ask Codex why you made it in a new session.
MCP Memory Service gives both agents access to the same local SQLite database.
You can inspect, edit and delete the notes in your browser.

![Claude Code stores the reason the fictional project Atlas uses SQLite. Codex finds it in a new session. The local dashboard shows the same note.](https://raw.githubusercontent.com/doobidoo/mcp-memory-service/e42d70ba617dff1969ae20eb2c5058812117b4a2/docs/assets/images/atlas-handoff.gif)

*Atlas is a fictional project. The 30-second walkthrough shows example prompts and a dashboard capture.*
[Run the handoff without either agent](https://github.com/doobidoo/mcp-memory-service/blob/e42d70ba617dff1969ae20eb2c5058812117b4a2/docs/BENCHMARKS.md#local-memory-handoff) ·
[Try the browser demo](https://mcpmemory.services/demo/)

### Try it with Claude Code and Codex

With [uv](https://docs.astral.sh/uv/), Claude Code and Codex CLI installed,
run this block from your project directory in a POSIX shell. Use a fresh
setup with no existing `shared-memory` registration. Claude Code adds it
for this project and Codex adds it globally. Both use your account's
default memory store, which can contain notes from other projects.

```sh
claude mcp add -s local shared-memory -- uvx --from 'mcp-memory-service[sqlite]' memory server &&
codex mcp add shared-memory -- uvx --from 'mcp-memory-service[sqlite]' memory server
```

Restart the clients. The first start may download the package and embedding model.
Approve the tool calls when prompted.

1. **Claude Code** — “Use shared-memory's `memory_store` to save this exact note. Atlas uses SQLite so field laptops can work offline.”
2. **New Codex session** — “Use shared-memory's `memory_search` in exact mode for Atlas. Which database did we choose, and why?”

Look for **SQLite** and **offline** in the returned note. These steps use
explicit tool calls. [Automatic capture](https://github.com/doobidoo/mcp-memory-service/blob/main/claude-hooks/README.md) is optional.

<details>
<summary>Inspect the note and remove the example</summary>

For a fresh local setup, start the dashboard on loopback and open
[http://127.0.0.1:18773](http://127.0.0.1:18773). This example allows
unauthenticated access from local processes. Use it only on a trusted machine.

```sh
MCP_ALLOW_ANONYMOUS_ACCESS=true uvx --from 'mcp-memory-service[sqlite]' memory server --http --http-host 127.0.0.1 --http-port 18773
```

Find the Atlas note under **Recent Memories**. Remove that note if you wish,
then press Ctrl+C in the terminal to stop the dashboard. To unregister the
two clients, run these commands in the same project directory. Removing a
registration leaves the database intact.

```sh
claude mcp remove -s local shared-memory
codex mcp remove shared-memory
```

</details>

### More ways to connect

**AI tools** · Claude Code · Codex CLI · Gemini CLI · OpenCode · Claude Desktop · VS Code · Cursor · [More integrations](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/integrations.md)<br>
**REST API** · LangGraph · CrewAI · AutoGen · OpenClaw · Nanobot · any HTTP client

The **official repository** is [doobidoo/mcp-memory-service](https://github.com/doobidoo/mcp-memory-service).
We publish [mcp-memory-service](https://pypi.org/project/mcp-memory-service/) and
[mcp-memory-service-lite](https://pypi.org/project/mcp-memory-service-lite/) on PyPI
and container images on [Docker Hub](https://hub.docker.com/r/doobidoo/mcp-memory-service).

---

[![Website](https://img.shields.io/badge/Website-mcpmemory.services-00e5ff?logo=cloudflare&logoColor=white)](https://mcpmemory.services)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI version](https://img.shields.io/pypi/v/mcp-memory-service?color=blue&logo=pypi&logoColor=white)](https://pypi.org/project/mcp-memory-service/)
[![Python](https://img.shields.io/pypi/pyversions/mcp-memory-service?logo=python&logoColor=white)](https://pypi.org/project/mcp-memory-service/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/mcp-memory-service?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/mcp-memory-service)
[![Docker Pulls](https://img.shields.io/docker/pulls/doobidoo/mcp-memory-service?logo=docker&logoColor=white)](https://hub.docker.com/r/doobidoo/mcp-memory-service)
[![CI](https://img.shields.io/github/actions/workflow/status/doobidoo/mcp-memory-service/ci.yml?branch=main&logo=github&label=CI)](https://github.com/doobidoo/mcp-memory-service/actions/workflows/ci.yml)
[![GitHub stars](https://img.shields.io/github/stars/doobidoo/mcp-memory-service?logo=github&label=stars)](https://github.com/doobidoo/mcp-memory-service)
[![Contributors](https://img.shields.io/github/contributors/doobidoo/mcp-memory-service)](https://github.com/doobidoo/mcp-memory-service/graphs/contributors)
[![Remote MCP](https://img.shields.io/badge/MCP-Remote%20Support-blue?logo=anthropic)](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/remote-mcp-setup.md)
[![OAuth 2.0](https://img.shields.io/badge/Auth-OAuth%202.0%20%2B%20DCR-green)](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/oauth-setup.md)
[![Ask DeepWiki](https://img.shields.io/badge/DeepWiki-Ask-0969da)](https://deepwiki.com/doobidoo/mcp-memory-service)
[![Glama score](https://glama.ai/mcp/servers/doobidoo/mcp-memory-service/badges/score.svg)](https://glama.ai/mcp/servers/doobidoo/mcp-memory-service)
<a href="https://mcpvault.io/servers/doobidoo-mcp-memory-service/health?utm_source=external_badge&amp;utm_medium=referral&amp;utm_campaign=mcp_health_report"><img src="https://mcpvault.io/badge/doobidoo-mcp-memory-service.svg?theme=dark" alt="MCPVault: claimed" height="20"></a>

Getting started: [English](https://mcpmemory.services/) · [Deutsch](https://mcpmemory.services/de/) · [Español](https://mcpmemory.services/es/) · [日本語](https://mcpmemory.services/ja/) · [简体中文](https://mcpmemory.services/zh-cn/) · [繁體中文](https://mcpmemory.services/zh-tw/) · [Français](https://mcpmemory.services/fr/) · [Português (Brasil)](https://mcpmemory.services/pt-br/) · [한국어](https://mcpmemory.services/ko/)

---

## Why Agents Need This

When a project moves between tools, the reasoning behind a change often
stays in one chat. A shared store lets a coding agent save a decision over
MCP and a pipeline retrieve it through the REST API. The
[knowledge graph video](https://mcpmemory.services/assets/videos/knowledge-graph-3d.mp4)
shows how related decisions, fixes and observations connect.

**Key capabilities for agent pipelines:**
- **Framework-agnostic REST API** — no MCP client library needed; the live endpoint list is at `/api/docs`
- **Knowledge graph** — agents share causal chains, not just facts
- **`X-Agent-ID` header** — auto-tag memories by agent identity for scoped retrieval
- **`conversation_id`** — bypass deduplication for incremental conversation storage
- **SSE events** — real-time notifications when any agent stores or deletes a memory
- **Embeddings run locally via ONNX** — memory never leaves your infrastructure

---

## 🚀 Get Started in 60 Seconds

> Not sure which setup fits? The **[Setup Guide](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/setup-guide.md)** walks you to the right path in under a minute.

**1. Install:**

```bash
pip install "mcp-memory-service[sqlite]"
```

The `[sqlite]` extra brings the local ONNX embedding model. Without it, semantic
search falls back to hash embeddings.

<details>
<summary><strong>Using uv instead of pip</strong></summary>

Install the `memory` command into its own environment:

```bash
uv tool install "mcp-memory-service[sqlite]"
```

Or skip the install and let your client start the server through `uvx`:

```json
{
  "mcpServers": {
    "memory": {
      "command": "uvx",
      "args": ["--from", "mcp-memory-service[sqlite]", "memory", "server"]
    }
  }
}
```

</details>

**2. Configure your AI client:**

<details open>
<summary><strong>Claude Desktop</strong></summary>

Add to your config file:
- **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`
- **Linux**: `~/.config/Claude/claude_desktop_config.json`

```json
{
  "mcpServers": {
    "memory": {
      "command": "memory",
      "args": ["server"]
    }
  }
}
```

Restart Claude Desktop. Your AI now remembers everything across sessions.

</details>

<details>
<summary><strong>Claude Code</strong></summary>

```bash
claude mcp add memory -- memory server
```

Restart Claude Code. Memory tools will appear automatically.

</details>

<details>
<summary><strong>Agent pipelines (REST API — LangGraph, CrewAI, AutoGen, any HTTP client)</strong></summary>

```bash
MCP_ALLOW_ANONYMOUS_ACCESS=true memory server --http
# REST API running at http://localhost:8000
```

Store a memory with `POST /api/memories`, search with `POST /api/search`, retrieve by tag
with `POST /api/search/by-tag`. Send `X-Agent-ID: <id>` on a store request and the server
tags the memory `agent:<id>`, which a tag search then scopes retrieval by.

Worked examples per framework, the tag conventions and the async patterns:
**[docs/agents/](https://github.com/doobidoo/mcp-memory-service/tree/main/docs/agents)**

</details>

<details>
<summary><strong>OpenCode</strong></summary>

```bash
MCP_ALLOW_ANONYMOUS_ACCESS=true memory server --http
```

The plugin ships as repository files for the local plugin directory, so clone the
repository once even if you installed from PyPI. Install steps, the `/memory` slash
command and the endpoint override:
**[opencode/README.md](https://github.com/doobidoo/mcp-memory-service/blob/main/opencode/README.md)**

</details>

<details>
<summary><strong>Codex (memory hooks)</strong></summary>

Start the Memory Service HTTP API, then install the hooks from this repository:

```bash
python3 codex/install_hooks.py
```

Restart Codex and review the hooks with `/hooks`. With the default configuration,
new installations load project context at session start and store nothing in the
Memory Service. To save messages or session summaries automatically,
[turn on the capture options](codex/README.md#opting-in-and-what-text-gets-stored).
See [Codex hook setup](codex/README.md) for prerequisites, authentication, and project-local installation.

</details>

<details>
<summary><strong>claude.ai and ChatGPT (browser — Remote MCP)</strong></summary>

Remote MCP puts persistent memory in the browser on any device, no desktop app required:
OAuth 2.0 over HTTPS, self-hosted or cloud-hosted. Both claude.ai and ChatGPT
(Developer Mode) connect to the same endpoint.

Cloudflare Tunnel quick start, Let's Encrypt, nginx, Caddy and Docker production setups:
**[Remote MCP Setup](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/remote-mcp-setup.md)** ·
[5-minute tutorial](https://mcpmemory.services/blog/remote-mcp-tutorial.html)

</details>

<details>
<summary><strong>Advanced: custom backends and team setup</strong></summary>

```bash
git clone https://github.com/doobidoo/mcp-memory-service.git
cd mcp-memory-service
python scripts/installation/install.py
```

Choose from **SQLite** (local, fast, single-user), **Cloudflare** (cloud, multi-device
sync), **Hybrid** (5ms local reads with background cloud sync — recommended for
production) or **Milvus** (dedicated vector DB: Lite file, self-hosted, or Zilliz Cloud).
For self-hosted team setups, the Hybrid backend can sync to another **HTTP MCP Memory Service** 
instead of Cloudflare using `MCP_HYBRID_SECONDARY_BACKEND=http`.

For long-lived services, prefer Docker Milvus or Zilliz Cloud over Milvus Lite —
[why](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/milvus-backend.md#which-uri-to-use).

</details>

---

## ⚡ Works With Your Favorite AI Tools

- **Agent frameworks (REST):** LangGraph · CrewAI · AutoGen · OpenClaw/Nanobot · any HTTP client
- **CLI and terminal (MCP):** Claude Code · Gemini CLI · OpenCode · Codex CLI · DeepSeek Harness · Goose · Aider · Amp
- **Desktop and IDE (MCP):** Claude Desktop · VS Code · Cursor · Windsurf · Raycast · JetBrains · Zed
- **Chat (MCP):** ChatGPT (Developer Mode) · claude.ai (Remote MCP over HTTPS)
- **Mobile (REST)** · [SecondBrain Pro](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/integrations/secondbrain-pro.md) lets you save and search memories on your own server from an iPhone or iPad. This mode requires the app’s Premium upgrade. To save directly from the share sheet, use the [iOS Shortcut](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/integrations/ios-shortcut.md).

Full list, plus clients without OAuth such as Home Assistant:
**[docs/integrations.md](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/integrations.md)**

---

## ✨ Features

### Store and retrieve context

- 🧠 **Persistent memory** — Keep decisions, notes, and project context across sessions and agents.
- 🔍 **Semantic and keyword search** — Combine vector search with BM25; use `mode="ranked"`
  to weigh recency, access frequency, and quality. An optional fallback cascade tries
  exact and tag matching when semantic results are sparse.
- 🏷️ **Scoped retrieval** — Filter by tags with AND/OR matching, natural-language time
  ranges, and store partitions (`default`, `docs`, or `all` for cross-store search).
- 📝 **Optional search summaries** — Request `summarize=true` for query-aware summaries
  with validated source references. Requires `MCP_SEARCH_SUMMARIZE_ENABLED=true`
  and a configured LLM provider; unavailable summaries fall back to raw results.
  [Search API and examples](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/mastery/api-reference.md)
- 📄 **Document ingestion** — Import PDF, text, and Markdown with chunking for retrieval.
  Additional formats such as DOCX and PPTX require optional parsing tools.
  [Document ingestion guide](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/document-ingestion.md)

### Capture and maintain knowledge

- ⚡ **Automatic session capture** — Configurable Claude Code hooks retrieve context and
  save session learnings; the local `memory_harvest` tool extracts decisions, bugs,
  conventions, and lessons from transcripts.
  [Hooks setup](https://github.com/doobidoo/mcp-memory-service/blob/main/claude-hooks/README.md) ·
  [Harvest configuration](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/mastery/configuration-guide.md)
- 💡 **Autonomous consolidation** — Schedule clustering, compression, association discovery,
  and controlled forgetting. Insight cards surface patterns, trends, and knowledge gaps.
  [Consolidation guide](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/guides/memory-consolidation-guide.md)
- 💭 **Beliefs and contradiction handling** — Derive confidence-scored beliefs from
  observations. Heuristic contradiction detection can mark older memories as superseded,
  hiding them from default retrieval while retaining them for explicit lookup.
- 🤖 **Agent bootstrap profiles** — `memory_bootstrap_profile` assembles behavioral context
  for a new agent within a token budget, with optional task-aware retrieval.
  Requires `MCP_BOOTSTRAP_ENABLED=true`; profiles are not isolated by project.
- 🧬 **Knowledge graph and entities** — Explore typed causal relationships in the interactive
  graph. 🔗 Entity extraction links @mentions, #tags, URLs, and file paths to a queryable entity graph.
  [Knowledge graph guide](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/features/knowledge-graph-dashboard.md)
- 🏠 **Quality scoring** — Use your own OpenAI-compatible endpoint, including Ollama,
  LiteLLM, or vLLM.
  [Configuration guide](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/mastery/configuration-guide.md)

### Run locally and share across devices

- 🔒 **Local-first storage** — Local ONNX embeddings and SQLite storage keep core memory
  operations on your infrastructure. Optional LLM features use the providers you configure.
- ☁️ **Cloud or self-hosted sync** — Use Cloudflare or another MCP Memory Service instance
  as a Hybrid secondary. Separately enabled delta-sync exchanges changes between hosts;
  it is off by default.
  [Self-hosted sync guide](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/guides/self-hosted-sync-hub.md)
- 📦 **Import, export, and migration** — Move memories through JSON import/export, including
  conversion of mem0 exports.
  [Import/export tools](https://github.com/doobidoo/mcp-memory-service/blob/main/scripts/sync/README.md) ·
  [mem0 migration guide](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/guides/mem0-import.md)
- 💾 **Database backups** — Configure scheduled backups or trigger one manually through
  the HTTP API. Inspect backup status and available snapshots through the backup endpoints
  in the live API reference at `/api/docs`.
- 📊 **Web dashboard** — Search, browse, visualize, and manage memories at `http://localhost:8000`.

The dashboard has eight tabs — Dashboard, Search, Browse, Documents, Manage, Analytics,
Quality, API Docs — and an optional ninth, [Ask](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/guides/ask-tab.md),
which answers questions from your memories. [Two-minute walkthrough on YouTube](https://youtu.be/W34r8VFoSdQ) ·
[Web Dashboard Guide](https://github.com/doobidoo/mcp-memory-service/wiki/Web-Dashboard-Guide)

When the service fits and when it does not, and deployments people run in production:
**[mcpmemory.services](https://mcpmemory.services)**

---

## 🛠️ Configuration Highlights

```bash
memory launch                  # Start HTTP server in background (127.0.0.1:8000)
memory launch --port 8192      # Custom port
memory info                    # Status and health
memory logs --lines 50         # Recent logs
memory stop                    # Stop server
```

These commands are optimized for fast startup and avoid loading heavy ML dependencies
unless needed.

Starting with v14, MCP clients discover 12 local tools by default (`core`).
To keep the 29 individual tools from v13.5 and v13.6, set
`MCP_MEMORY_TOOL_PROFILE=full`, restart the server and reconnect your client.
`minimal` lists five tools. Existing names remain callable in every profile.
See the [v14 migration guide](docs/migration/v14-tool-profiles.md).

> ⚠️ **Security note:** the server binds to `127.0.0.1` (localhost only) by default.
> `--host 0.0.0.0` / `MCP_HTTP_HOST=0.0.0.0` exposes the API to your network — do that
> only in trusted environments with authentication and firewall rules, or behind TLS
> termination or a VPN overlay.

Backends, embedding models, quality scoring and every environment variable:
**[Configuration Guide](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/mastery/configuration-guide.md)**

### Optional MCP integrations

- **[MCPlex](https://github.com/ModernOps888/mcplex)** exposes three gateway tools
  in `metatool` mode and returns matching tool schemas on demand. With the memory
  server set to `full`, search for “memory cache statistics” with
  `mcplex_find_tools`, then call `memory_stats` through `mcplex_call_tool`.
- **[MCP Context Provider](https://github.com/doobidoo/MCP-Context-Provider#context-sync)**
  can share tool instructions across machines through its optional Memory Bridge.
  Run `sync_contexts` on your desktop and `restore_contexts` on your laptop
  to use the same project instructions on both.

---

## 📚 Documentation

- **[Setup Guide](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/setup-guide.md)** – Decision tree and step-by-step paths
- **[Agent Integration Guides](https://github.com/doobidoo/mcp-memory-service/tree/main/docs/agents)** – LangGraph, CrewAI, AutoGen, HTTP generic
- **[Remote MCP Setup](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/remote-mcp-setup.md)** – claude.ai and ChatGPT via HTTPS + OAuth
- **[Configuration Guide](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/mastery/configuration-guide.md)** – Backend options and customization
- **[Architecture Overview](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/architecture.md)** – How it works under the hood
- **[Knowledge Graph Dashboard](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/features/knowledge-graph-dashboard.md)** – Interactive graph visualization
- **[Benchmarks](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/BENCHMARKS.md)** – LongMemEval, DevBench, LoCoMo, xerj agent-memory, with run commands
- **[Migration guides](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/migration/README.md)** – Upgrade clients or move stored data
- **[Troubleshooting](https://github.com/doobidoo/mcp-memory-service/tree/main/docs/troubleshooting)** – Common issues and solutions
- **[Wiki](https://github.com/doobidoo/mcp-memory-service/wiki)** – Long-form guides and API reference
- **[Full documentation index](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/README.md)** – Everything else

Also listed on [Glama](https://glama.ai/mcp/servers/doobidoo/mcp-memory-service) and
[Spark](https://spark.entire.vc/mcps/vb-mcp-memory-service).

---

## 📦 Releases

Every release, with upgrade notes:
[CHANGELOG.md](https://github.com/doobidoo/mcp-memory-service/blob/main/CHANGELOG.md) ·
[GitHub Releases](https://github.com/doobidoo/mcp-memory-service/releases) ·
[archived history](https://github.com/doobidoo/mcp-memory-service/blob/main/docs/archive/CHANGELOG-HISTORIC.md)

---

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](https://github.com/doobidoo/mcp-memory-service/blob/main/CONTRIBUTING.md) for guidelines
and [SECURITY.md](https://github.com/doobidoo/mcp-memory-service/blob/main/SECURITY.md) for reporting a vulnerability.

Releases, good first issues and new Discussions are announced on our
[Discord server](https://discord.gg/zrsNMEzmCj), which is also the place for informal chat.
Claiming an issue, decisions and reviews stay on GitHub.

Who authors this project, who holds copyright, and how changes are reviewed and
checked: [AUTHORSHIP.md](https://github.com/doobidoo/mcp-memory-service/blob/main/AUTHORSHIP.md).

**Quick Development Setup:**
```bash
git clone https://github.com/doobidoo/mcp-memory-service.git
cd mcp-memory-service
pip install -e .  # Editable install
pytest tests/      # Run test suite
```

---

## Supporting the Project

MCP Memory Service is maintained by one person. If it saves you or your company time,
you can support its development via Ko-fi, Buy Me a Coffee or PayPal:
[SPONSORS.md](https://github.com/doobidoo/mcp-memory-service/blob/main/SPONSORS.md).
