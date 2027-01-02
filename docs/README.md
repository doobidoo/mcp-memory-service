# MCP Memory Service Documentation

Welcome to the comprehensive documentation for MCP Memory Service - a Model Context Protocol server that provides semantic memory and persistent storage capabilities for Claude Desktop and other MCP clients.

## Quick Start

- **New Users**: Start with the [Setup Guide](setup-guide.md) and [check your first run](first-time-setup.md)
- **Multi-Client Setup**: See [Multi-Client Integration](integrations/multi-client.md)
- **iPhone and iPad** · [Connect SecondBrain Pro to your server](integrations/secondbrain-pro.md) (requires Premium) · [App Store](https://apps.apple.com/app/secondbrain-pro/id6757423935) · [Setup prompts in English and German](https://secondbrain-pro.netlify.app/memory-service#prompts)
- **Docker Users**: Check out [Docker Deployment](deployment/docker.md)
- **Settings**: Every environment variable is in the [Configuration Guide](mastery/configuration-guide.md)
- **Troubleshooting**: Visit [General Troubleshooting](troubleshooting/general.md)

## Documentation Structure

### 📦 Installation & Setup

- **[Setup Guide](setup-guide.md)** - Comprehensive installation instructions for all platforms
- **[Configuration Guide](mastery/configuration-guide.md)** - Every environment variable with its default

### 🔗 Integration & Connectivity

- **[Integrations](integrations.md)** - Connect MCP clients, agent frameworks, Home Assistant, and mobile apps
- **[IDE Compatibility](ide-compatability.md)** - VS Code, Continue, and other IDE integrations

### 🚀 Deployment

- **[Docker Deployment](deployment/docker.md)** - Containerized deployment with various configurations
- **[Production Guide](deployment/production-guide.md)** - Single-process production deployment
- **[External Embeddings](deployment/external-embeddings.md)** - Use vLLM, Ollama, TEI or OpenAI-compatible embedding APIs
- **[systemd Service](deployment/systemd-service.md)** - Linux systemd service unit setup

### 📚 User Guides

- **[MCP Protocol Enhancements](guides/mcp-enhancements.md)** - Resources, Prompts, and Progress Tracking (v4.1.0)
- **[Storage Backends](guides/STORAGE_BACKENDS.md)** - SQLite-vec / Cloudflare / Hybrid comparison and configuration
- **[Migration Guides](migration/README.md)** - Update client tools, switch storage backends, or migrate graph data
- **[Ask Tab](guides/ask-tab.md)** - Questions answered from your memories, in the browser
- **[Scripts Reference](guides/scripts.md)** - Available utility scripts

### 🎯 Natural Memory Triggers

- **[Installation Guide](natural-memory-triggers/installation-guide.md)** - Set up automatic memory triggers in Claude Code

### 🏛️ Architecture & Design

- **[Graph Database Design](architecture/graph-database-design.md)** - Memory graph schema and relationships

### 🔧 Maintenance & Administration

- **[Memory Maintenance](maintenance/memory-maintenance.md)** - Database cleanup, optimization, and backup

### 📖 API Reference

- **[Memory Metadata API](api/memory-metadata-api.md)** - Advanced metadata operations
- **[Tag Standardization](api/tag-standardization.md)** - Tag schema and conventions
- **[Token-Efficient Retrieval](guides/token-efficient-retrieval.md)** - Keep retrieval cheap in long sessions
- **[Memory Type Ontology](memory-ontology.md)** - Built-in taxonomy, the runtime overlay (`memory ontology add`, `POST /api/ontology/memory-types`) and the `MCP_CUSTOM_MEMORY_TYPES` env var
- **[Team Setup](setup-guide.md#path-4-full-stack)** - Full-stack path for shared deployments
- **[Wiki](https://github.com/doobidoo/mcp-memory-service/wiki)** - Programmatic usage and long-form guides

### 🎬 Media & External

- **[Technical Video Demo (2 min)](https://www.youtube.com/watch?v=veJME5qVu-A)** - Performance, architecture, AI/ML intelligence
- **[Ask DeepWiki](https://deepwiki.com/doobidoo/mcp-memory-service)** - AI-powered documentation assistant
- **[MCP Starter Kit](https://kruppster57.gumroad.com/l/glbhd)** - Build your own MCP server using the patterns from this project

### 🛠️ Development & Technical

- **[Contributing](../CONTRIBUTING.md)** - Development setup, tests and pull requests
- **[Archive](archive/)** - Documents that are no longer maintained

### 🔍 Troubleshooting

- **[General Troubleshooting](troubleshooting/general.md)** - Common issues and solutions
- **[Docker Issues](deployment/docker.md#troubleshooting)** - Docker-specific troubleshooting

## Project Information

### About MCP Memory Service

MCP Memory Service enables persistent, semantic memory for AI applications through the Model Context Protocol. It provides:

- **Semantic Search**: Vector-based memory retrieval using sentence transformers
- **Multiple Storage Backends**: SQLite-vec (local), Cloudflare (cloud/edge), and Hybrid (recommended for production)
- **Multi-Client Support**: Shared memory across multiple applications
- **Cross-Platform**: Support for macOS, Windows, and Linux
- **Flexible Deployment**: Local installation, Docker containers, or cloud deployment

### Key Features

- ✅ **Semantic Memory Storage**: Store and retrieve memories using natural language
- ✅ **Multi-Client Access**: Share memories across Claude Desktop, VS Code, Kiro CLI, and other MCP clients
- ✅ **Flexible Storage**: Choose SQLite-vec (local/dev), Cloudflare (cloud/edge), or Hybrid (production)
- ✅ **NLI Cascade**: Advanced contradiction resolution using cascade reasoning (`MCP_NLI_BACKEND=cascade`)
- ✅ **Semantic Deduplication**: Automatic vector similarity deduplication (`MCP_SEMANTIC_DEDUP_ENABLED=true`). `MCP_SEMANTIC_DEDUP_MODE=supersede` stores an updated fact and retires the match; the default `reject` is unchanged.
- ✅ **Entity Tag Control**: Filter entity tags with include/exclude patterns (`MCP_ENTITY_TAG_INCLUDE` / `MCP_ENTITY_TAG_EXCLUDE`)
- ✅ **Autonomous Session Harvesting**: Automatic session discovery and harvesting (`MCP_HARVEST_SCHEDULE`)
- ✅ **Decay & Retention Policies**: Dynamic memory lifecycle management and custom retention (`MCP_DECAY_ENABLED`)
- ✅ **Multi-Language Web GUI**: Full localization across multiple languages with dark/light themes and real-time delta-sync status
- ✅ **Cross-Platform**: Native support for macOS (Intel & Apple Silicon), Windows, and Linux (Python 3.11+)
- ✅ **Docker Ready**: Complete containerization support with multiple deployment options
- ✅ **Hardware Optimized**: Automatic detection and optimization for available hardware (CUDA, MPS, DirectML)
- ✅ **Production Ready**: HTTP/SSE API, authentication, monitoring, and scaling features

### Release History

Every release is in [CHANGELOG.md](../CHANGELOG.md); older entries live in
[docs/archive/CHANGELOG-HISTORIC.md](archive/CHANGELOG-HISTORIC.md).

## Getting Help

### Quick Links

- **Installation Issues**: Check the [Setup Guide](setup-guide.md) and platform-specific guides
- **Configuration Problems**: See the [Configuration Guide](mastery/configuration-guide.md) and [Troubleshooting](troubleshooting/general.md)
- **Multi-Client Setup**: Follow the [Multi-Client Guide](integrations/multi-client.md)

### Support Resources

- **GitHub Issues**: Report bugs and request features
- **Documentation**: Comprehensive guides for all use cases
- **Community**: Share experiences and get help from other users

### Contributing

We welcome contributions! See the [Development Guide](../CONTRIBUTING.md) for information on:

- Setting up a development environment
- Running tests
- Submitting pull requests
- Code style and conventions

---

## Navigation Tips

- **📁 Folders**: Click on folder names to explore sections
- **🔗 Links**: All internal links are relative and work offline
- **📱 Mobile**: Documentation is mobile-friendly for on-the-go reference
- **🔍 Search**: Use your browser's search (Ctrl/Cmd+F) to find specific topics

**Happy memory-ing! 🧠✨**