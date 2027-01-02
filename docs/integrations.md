# MCP Memory Service Integrations

To share memories across applications or devices, follow the
[multi-client setup guide](integrations/multi-client.md).

## Supported Clients

Anything that speaks MCP or plain HTTP works. The list below is what has actually been
used against the service, grouped by how it connects.

Per-harness coverage — how far each integration goes beyond connectivity — is in
[`agents/README.md`](../agents/README.md).

### Agent frameworks (REST API)

LangGraph · CrewAI · AutoGen · OpenClaw/Nanobot · custom pipelines · any HTTP client

Start the API with `MCP_ALLOW_ANONYMOUS_ACCESS=true memory server --http` and point your
framework at `http://localhost:8000`. Framework-specific guides live in
[`docs/agents/`](agents/).

### CLI and terminal (MCP)

Claude Code · Gemini CLI · Gemini Code Assist · OpenCode · Codex CLI · DeepSeek Harness ·
Goose · Aider · GitHub Copilot CLI · Amp · Continue · Zed · Cody

Automatic lifecycle integrations are also available for
[Claude Code](../claude-hooks/README.md), [OpenCode](../opencode/README.md), and
[Codex](../codex/README.md). The Codex adapter uses the HTTP API to retrieve
project context; capturing learnings and checkpointing session outcomes are opt-in.
DeepSeek Harness connects over MCP and ships a Cordis bundle in [`dsh/`](../dsh/README.md) for
project context and turn capture.

Hermes has an installer that registers the server and verifies a round trip:
[`agents/hermes/README.md`](../agents/hermes/README.md).

### Desktop and IDE (MCP)

Claude Desktop · VS Code · Cursor · Windsurf · Kilo Code · Raycast · JetBrains · Replit ·
Sourcegraph · Qodo

### Chat interfaces (MCP)

ChatGPT (Developer Mode) and claude.ai (Remote MCP over HTTPS) both connect over a public
HTTPS endpoint — see [Remote MCP Setup](remote-mcp-setup.md).

Clients without OAuth support, Home Assistant among them, can use anonymous access on the
LAN without patching anything: [Home Assistant setup](integrations/home-assistant.md).

### Mobile (REST API)

[SecondBrain Pro](integrations/secondbrain-pro.md) supports capture and search
on iPhone and iPad with your own server. The guide includes setup prompts for
your AI agent.

iPhone and iPad can save text and links from the share sheet with a four-action Apple
Shortcut: [iOS Shortcut setup](integrations/ios-shortcut.md).

## Official Integrations

### [Groq Agent Bridge](integrations/groq-bridge.md)

Call Groq models from a Python agent or a shell script.

### [MCP Memory Dashboard](https://github.com/doobidoo/mcp-memory-service/wiki/Web-Dashboard-Guide)

A web-based dashboard for viewing, searching, and managing your MCP Memory Service data. The dashboard allows you to:
- Browse and search memories
- View memory metadata and tags
- Delete unwanted memories
- Perform semantic searches
- Monitor system health

## Community Integrations

### [Claude Memory Context](https://github.com/doobidoo/claude-memory-context)

A utility that enables Claude to start each conversation with awareness of the topics and important memories stored in your MCP Memory Service.

This tool:
- Queries your MCP memory service for recent and important memories
- Extracts topics and content summaries
- Formats this information into a structured context section
- Updates Claude project instructions automatically

The utility leverages Claude's project instructions feature without requiring any modifications to the MCP protocol. It can be automated to run periodically, ensuring Claude always has access to your latest memories.

See the [Claude Memory Context repository](https://github.com/doobidoo/claude-memory-context) for installation and usage instructions.

---

## Adding Your Integration

If you've built a tool or integration for the MCP Memory Service, we'd love to include it here. Please submit a pull request that adds your project to this document with:

1. The name of your integration (with link to repository)
2. A brief description (2-3 sentences)
3. A list of key features
4. Any installation notes or special requirements

All listed integrations should be functional, documented, and actively maintained.
