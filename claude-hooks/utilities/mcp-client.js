/**
 * MCP Client for Memory Hook Integration
 * Provides MCP protocol communication for memory operations
 */

const { spawn } = require('child_process');
const { EventEmitter } = require('events');
const fs = require('fs');
const path = require('path');

class MCPClient extends EventEmitter {
    constructor(serverCommand, options = {}) {
        super();
        this.serverCommand = serverCommand;
        this.serverWorkingDir = options.workingDir || process.cwd();
        this.connectionTimeout = options.connectionTimeout || 5000;
        this.toolCallTimeout = options.toolCallTimeout || 10000;
        this.serverProcess = null;
        this.messageId = 0;
        this.pendingRequests = new Map();
        this.connected = false;
        this.buffer = '';

        // Load environment variables from .env file
        this.loadEnvironment();
    }

    /**
     * Load environment variables from .env file
     */
    loadEnvironment() {
        const envPath = path.join(this.serverWorkingDir, '.env');
        try {
            if (fs.existsSync(envPath)) {
                const envContent = fs.readFileSync(envPath, 'utf8');
                const lines = envContent.split('\n');

                for (const line of lines) {
                    const match = line.match(/^([^#\s][^=]*?)=(.*)$/);
                    if (match) {
                        const [, key, value] = match;
                        if (!process.env[key]) {
                            process.env[key] = value.replace(/^["']|["']$/g, '');
                        }
                    }
                }
            }
        } catch (error) {
            // Ignore .env loading errors
        }
    }

    /**
     * Start MCP server and establish connection
     */
    async connect() {
        return new Promise((resolve, reject) => {
            try {
                // Start MCP server process
                this.serverProcess = spawn(this.serverCommand[0], this.serverCommand.slice(1), {
                    cwd: this.serverWorkingDir,
                    stdio: ['pipe', 'pipe', 'pipe'],
                    env: { ...process.env }
                });

                // Handle server output
                this.serverProcess.stdout.on('data', (data) => {
                    this.buffer += data.toString();
                    this.processMessages();
                });

                this.serverProcess.stderr.on('data', (data) => {
                    const error = data.toString();
                    // Only emit critical errors, ignore warnings and debug info
                    if (error.includes('FATAL') || error.includes('ExceptionGroup')) {
                        this.emit('error', new Error(`Server error: ${error.substring(0, 200)}...`));
                    }
                });

                this.serverProcess.on('error', (error) => {
                    if (!this.connected) {
                        reject(new Error(`Server process error: ${error.message}`));
                    }
                });

                this.serverProcess.on('exit', (code) => {
                    this.connected = false;
                    if (code !== 0 && !this.connected) {
                        reject(new Error(`Server failed to start (exit code ${code})`));
                    }
                });

                // Initialize MCP connection
                this.sendInitialize()
                    .then(() => {
                        this.connected = true;
                        resolve();
                    })
                    .catch(reject);

                // Connection timeout
                setTimeout(() => {
                    if (!this.connected) {
                        reject(new Error('Connection timeout'));
                    }
                }, this.connectionTimeout);

            } catch (error) {
                reject(error);
            }
        });
    }

    /**
     * Process incoming messages from server
     */
    processMessages() {
        const lines = this.buffer.split('\n');
        this.buffer = lines.pop() || ''; // Keep incomplete line in buffer

        for (const line of lines) {
            if (line.trim()) {
                try {
                    const message = JSON.parse(line);
                    this.handleMessage(message);
                } catch (error) {
                    // Ignore malformed messages
                }
            }
        }
    }

    /**
     * Handle incoming MCP messages
     */
    handleMessage(message) {
        if (message.id && this.pendingRequests.has(message.id)) {
            const { resolve, reject } = this.pendingRequests.get(message.id);
            this.pendingRequests.delete(message.id);

            if (message.error) {
                reject(new Error(message.error.message || 'MCP Error'));
            } else {
                resolve(message.result);
            }
        }
    }

    /**
     * Send MCP initialize request
     */
    async sendInitialize() {
        const message = {
            jsonrpc: '2.0',
            id: ++this.messageId,
            method: 'initialize',
            params: {
                protocolVersion: '2024-11-05',
                capabilities: {
                    tools: {}
                },
                clientInfo: {
                    name: 'claude-hooks-mcp-client',
                    version: '1.0.0'
                }
            }
        };

        return this.sendMessage(message);
    }

    /**
     * Send message to MCP server
     */
    async sendMessage(message) {
        return new Promise((resolve, reject) => {
            if (!this.serverProcess || this.serverProcess.exitCode !== null) {
                reject(new Error('Server not running'));
                return;
            }

            if (message.id) {
                this.pendingRequests.set(message.id, { resolve, reject });

                // Timeout for this specific request
                setTimeout(() => {
                    if (this.pendingRequests.has(message.id)) {
                        this.pendingRequests.delete(message.id);
                        reject(new Error('Request timeout'));
                    }
                }, this.toolCallTimeout);
            }

            try {
                const messageStr = JSON.stringify(message) + '\n';
                this.serverProcess.stdin.write(messageStr);

                if (!message.id) {
                    resolve(); // No response expected
                }
            } catch (error) {
                if (message.id && this.pendingRequests.has(message.id)) {
                    this.pendingRequests.delete(message.id);
                }
                reject(error);
            }
        });
    }

    /**
     * Call a tool via MCP
     */
    async callTool(toolName, args = {}) {
        const message = {
            jsonrpc: '2.0',
            id: ++this.messageId,
            method: 'tools/call',
            params: {
                name: toolName,
                arguments: args
            }
        };

        return this.sendMessage(message);
    }

    /**
     * Get memory service health status
     */
    async getHealthStatus() {
        try {
            const result = await this.callTool('check_database_health');
            return {
                success: true,
                data: result.content ? this.parseToolResponse(result.content) : result
            };
        } catch (error) {
            return {
                success: false,
                error: error.message,
                fallback: true
            };
        }
    }

    /**
     * Query memories using semantic search
     */
    async queryMemories(query, limit = 10, store = 'default') {
        // Errors propagate: MemoryClient._mergeStores skips a partition only
        // on 403 and surfaces everything else instead of an empty result.
        const result = await this.callTool('memory_search', {
            query: query,
            limit: limit,
            store: store
        });

        return this.parseSearchResponse(result);
    }

    /**
     * Query memories by time range
     */
    async queryMemoriesByTime(timeQuery, limit = 10, semanticQuery = null, store = 'default') {
        const result = await this.callTool('memory_search', {
            ...(semanticQuery ? { query: semanticQuery } : {}),
            time_expr: timeQuery,
            limit: limit,
            store: store
        });

        return this.parseSearchResponse(result);
    }

    /**
     * Parse a search response. The server reports a failed search with isError
     * or as plain text, which would otherwise parse as "no memories".
     */
    parseSearchResponse({ content, isError }) {
        const text = Array.isArray(content) ? content.find(c => c.type === 'text')?.text : content?.text ?? content;
        const message = typeof text === 'string' ? text.trim() : '';
        if (isError || /^Error (searching|retrieving|recalling) memories\b/.test(message)) {
            throw new Error(message.slice(0, 200) || 'MCP search failed');
        }
        return this.parseToolResponse(content);
    }

    /**
     * Store a memory via MCP protocol
     * @param {string} content - Memory content
     * @param {object} opts - { tags, memoryType, metadata }
     * @returns {Promise<{success: boolean, content_hash?: string}>}
     */
    async storeMemory(content, opts = {}) {
        const { tags = [], memoryType = null, metadata = {}, store = 'default' } = opts;
        try {
            // The stdio MCP handler (server/handlers/memory.py::handle_store_memory)
            // reads tags/type from the metadata dict. Pack them in accordingly while
            // preserving any custom metadata provided by the caller.
            const result = await this.callTool('store_memory', {
                content,
                store,
                metadata: {
                    ...metadata,
                    tags,
                    type: memoryType,
                },
            });

            // MCP tool responses come back as text content — parse success flag
            const text = Array.isArray(result?.content)
                ? result.content.map((c) => c.text || '').join('\n')
                : '';

            // Success is defined by hash presence — the server always emits
            // "(hash: ...)" or "(original hash: ...)" on success and never on failure.
            // This avoids brittle keyword matching on the response text.
            const hashMatch = text.match(/\((?:original )?hash:\s*([a-f0-9]+)\)/i);
            const success = hashMatch !== null;

            return {
                success,
                content_hash: hashMatch ? hashMatch[1] : undefined,
            };
        } catch (error) {
            console.warn('[MCP Client] Store memory error:', error.message);
            return { success: false, error: error.message };
        }
    }

    /**
     * Parse tool response content
     */
    parseToolResponse(content) {
        if (!content) return [];

        // Handle array of content objects
        if (Array.isArray(content)) {
            const textContent = content.find(c => c.type === 'text')?.text || '';
            return this.parseMemoryResults(textContent);
        }

        // Handle direct text content
        if (typeof content === 'string') {
            return this.parseMemoryResults(content);
        }

        // Handle object with text property
        if (content.text) {
            return this.parseMemoryResults(content.text);
        }

        return [];
    }

    /**
     * Parse a tool text response: JSON, either memory_search text format, or
     * JSON behind a text label
     */
    parseMemoryResults(textData) {
        if (!textData || typeof textData !== 'string') {
            return [];
        }

        const trimmed = textData.trim();
        if (!trimmed || trimmed.startsWith('No memories found')) {
            return [];
        }

        if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
            try {
                const parsed = JSON.parse(trimmed);
                if (Array.isArray(parsed)) return parsed;
                return parsed.results || parsed.memories || [];
            } catch (_) {
                // Fall through to text parser
            }
        }

        // Parse formatted handle_memory_search output:
        //   <N>. <content>
        //      Hash: <content_hash>
        //      Created: <created_at>[ [tag1, tag2]][ (via ...)]
        const entryPattern = /(?:^|\r?\n)(\d+)\.\s+([\s\S]*?)\r?\n[ \t]{3}Hash:\s*([^\r\n]+)\r?\n[ \t]{3}Created:\s*([^\r\n]+)/g;
        const memories = [];
        let match;
        while ((match = entryPattern.exec(trimmed)) !== null) {
            const content = match[2].trimEnd();
            const contentHash = match[3].trim();
            let createdLine = match[4].trim().replace(/\s+\(via [^)]+\)$/, '');

            let tags = [];
            const tagsMatch = createdLine.match(/\s+\[([^\]]*)\]$/);
            if (tagsMatch) {
                tags = tagsMatch[1]
                    .split(',')
                    .map(t => t.trim())
                    .filter(Boolean);
                createdLine = createdLine.slice(0, tagsMatch.index).trim();
            }

            memories.push({
                content,
                content_hash: contentHash,
                tags,
                created_at: createdLine,
            });
        }

        if (memories.length > 0) {
            return memories;
        }

        // Bounded memory_search output (MCP_MAX_RESPONSE_CHARS > 0), one block per
        // record from response_limiter._format_memory:
        //   === Memory <N> ===
        //   [Timestamp: <created_at>]
        //   Content: <content>
        //   Hash: <content_hash>
        //   [Relevance Score: <score>]
        //   [Tags: tag1, tag2]
        //   ---
        const boundedPattern = /=== Memory \d+ ===\r?\n(?:Timestamp:[ \t]*([^\r\n]*)\r?\n)?Content: ([\s\S]*?)\r?\nHash:[ \t]*([^\r\n]*)(?:\r?\nRelevance Score:[^\r\n]*)?(?:\r?\nTags:[ \t]*([^\r\n]*))?\r?\n---/g;
        while ((match = boundedPattern.exec(trimmed)) !== null) {
            const memory = {
                content: match[2],
                content_hash: match[3].trim(),
                tags: (match[4] || '').split(',').map(t => t.trim()).filter(Boolean),
            };
            if (match[1]) {
                memory.created_at = match[1].trim();
            }
            memories.push(memory);
        }
        if (memories.length > 0) {
            return memories;
        }

        // Replies that put JSON after a text label, such as check_database_health
        // ("Database Health Check Results:\n{...}"), which getHealthStatus reads
        // through this parser.
        const jsonMatch = trimmed.match(/\{[\s\S]*\}/);
        if (jsonMatch) {
            try {
                const extracted = JSON.parse(jsonMatch[0]);
                return extracted.results || extracted.memories || [extracted];
            } catch (_) {
                // Not JSON after all
            }
        }

        console.warn('[MCP Client] Could not parse memory results');
        return [];
    }

    /**
     * Disconnect and cleanup
     */
    async disconnect() {
        this.connected = false;

        // Clear pending requests
        for (const [id, { reject }] of this.pendingRequests) {
            reject(new Error('Connection closed'));
        }
        this.pendingRequests.clear();

        // Terminate server process
        if (this.serverProcess && this.serverProcess.exitCode === null) {
            this.serverProcess.kill('SIGTERM');

            // Force kill if doesn't exit gracefully
            setTimeout(() => {
                if (this.serverProcess && this.serverProcess.exitCode === null) {
                    this.serverProcess.kill('SIGKILL');
                }
            }, 2000);
        }
    }
}

module.exports = { MCPClient };