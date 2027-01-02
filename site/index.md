# MCP Memory Service

[MCP Memory Service](https://mcpmemory.services/) is an open-source, self-hosted service that stores memories and retrieves them by meaning. Ask Claude Code to save why the fictional project Atlas uses SQLite. A fresh Codex session can retrieve the reason from the same local store. Review, edit or delete the note in your browser.

## Start here

[Watch the 30-second handoff](https://mcpmemory.services/assets/videos/atlas-handoff.mp4) or [connect Claude Code and Codex](https://github.com/doobidoo/mcp-memory-service#try-it-with-claude-code-and-codex). The example uses explicit tool calls.

Try [semantic search in the browser](https://mcpmemory.services/demo/) with sample data. For a local installation with Python 3.11 or newer, install the SQLite extra.

```sh
pip install "mcp-memory-service[sqlite]"
```

Follow the [setup guide](https://raw.githubusercontent.com/doobidoo/mcp-memory-service/main/docs/setup-guide.md) for configuration and verification.

## Choose a connection

- **MCP**. Use stdio for a local client or [Remote MCP with OAuth](https://mcpmemory.services/blog/remote-mcp-tutorial) for a remote client.
- **REST**. Connect applications and agent pipelines through HTTP. The [SecondBrain Pro guide](https://secondbrain-pro.netlify.app/memory-service) explains how to connect an iPhone or iPad.
- **CLI**. Run `memory --help` to see commands for server management, diagnostics and document ingestion. See the [project README](https://raw.githubusercontent.com/doobidoo/mcp-memory-service/main/README.md).

Clients decide what to store and when to retrieve it. Connecting a client alone does not save its conversations. The [architecture diagram](https://mcpmemory.services/architecture/) shows how the different clients reach the service.

## Further reading

- [Integrations](https://raw.githubusercontent.com/doobidoo/mcp-memory-service/main/docs/integrations.md)
- [Source and Apache 2.0 licence](https://github.com/doobidoo/mcp-memory-service)
- [Python package and release history](https://pypi.org/project/mcp-memory-service/)
