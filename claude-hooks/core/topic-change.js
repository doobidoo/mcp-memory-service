/**
 * Claude Code Topic Change Hook
 * Monitors conversation flow and dynamically loads relevant memories when topics evolve
 * Phase 2: Intelligent Context Updates
 */

const fs = require('fs').promises;
const path = require('path');
const { resolveConfigPath } = require('../utilities/config-loader');
const { queryHttpMemories, resolveHttpConfig } = require('../utilities/memory-client');

// Import utilities
const { analyzeConversation, detectTopicChanges } = require('../utilities/conversation-analyzer');
const { scoreMemoryRelevance } = require('../utilities/memory-scorer');
const { formatMemoriesForContext } = require('../utilities/context-formatter');

// Global state for conversation tracking
let conversationState = {
    previousAnalysis: null,
    loadedMemoryHashes: new Set(),
    sessionContext: null,
    topicChangeCount: 0
};

/**
 * Load hook configuration
 */
async function loadConfig() {
    try {
        const configPath = resolveConfigPath(__dirname);
        const configData = await fs.readFile(configPath, 'utf8');
        return JSON.parse(configData);
    } catch (error) {
        console.warn('[Topic Change Hook] Using default configuration:', error.message);
        return {
            memoryService: {
                endpoint: 'http://127.0.0.1:8000',
                apiKey: '',
                maxMemoriesPerSession: 8
            },
            hooks: {
                topicChange: {
                    enabled: true,
                    timeout: 5000,
                    priority: 'low',
                    minSignificanceScore: 0.3,
                    maxMemoriesPerUpdate: 3
                }
            }
        };
    }
}

/**
 * Query memory service for topic-specific memories
 */
async function queryMemoryService(endpoint, apiKey, query, options = {}) {
    const {
        limit = 5,
        excludeHashes = [],
        allowSelfSignedCerts = false,
        writeStore,
        readStores
    } = options;

    const filteredMemories = await queryHttpMemories(endpoint, apiKey, query, {
        limit,
        excludeHashes,
        allowSelfSignedCerts,
        logPrefix: '[Topic Change Hook]',
        writeStore,
        readStores,
        // Up to three queries run in a row; 5s each keeps the old worst case.
        timeoutMs: 5000,
    });

    console.log(`[Topic Change Hook] Retrieved ${filteredMemories.length} new memories for topic query`);
    return filteredMemories;
}

/**
 * Generate search queries from conversation analysis
 */
function generateTopicQueries(analysis, changes) {
    const queries = [];

    // Query for new topics
    changes.newTopics.forEach(topic => {
        queries.push({
            query: topic.name,
            weight: topic.confidence,
            type: 'topic'
        });
    });

    // Query for current intent if changed
    if (changes.changedIntents && analysis.intent) {
        queries.push({
            query: analysis.intent.name,
            weight: analysis.intent.confidence,
            type: 'intent'
        });
    }

    // Query for high-confidence entities
    analysis.entities
        .filter(entity => entity.confidence > 0.7)
        .slice(0, 2) // Limit to top 2 entities
        .forEach(entity => {
            queries.push({
                query: entity.name,
                weight: entity.confidence,
                type: 'entity'
            });
        });

    // Sort by weight and return top queries
    return queries
        .sort((a, b) => b.weight - a.weight)
        .slice(0, 3); // Limit to top 3 queries
}

/**
 * Format context update message
 */
function formatContextUpdate(memories, analysis, changes) {
    if (memories.length === 0) {
        return null;
    }

    let updateMessage = '\n🧠 **Dynamic Memory Context Update**\n\n';
    
    // Explain why context is being updated
    if (changes.newTopics.length > 0) {
        updateMessage += `**New topics detected:** ${changes.newTopics.map(t => t.name).join(', ')}\n\n`;
    }
    
    if (changes.changedIntents) {
        updateMessage += `**Conversation focus shifted:** ${analysis.intent.name}\n\n`;
    }

    // Add relevant memories
    updateMessage += '**Additional relevant context:**\n';
    
    memories.slice(0, 3).forEach((memory, index) => {
        const content = memory.content.length > 120 ? 
            memory.content.substring(0, 120) + '...' : 
            memory.content;
        
        updateMessage += `${index + 1}. ${content}\n`;
        if (memory.tags && memory.tags.length > 0) {
            updateMessage += `   *Tags: ${memory.tags.slice(0, 3).join(', ')}*\n`;
        }
        updateMessage += '\n';
    });

    updateMessage += '---\n';

    return updateMessage;
}

/**
 * Main topic change detection and processing
 * @param {object} context - Conversation context
 */
async function onTopicChange(context) {
    console.log('[Topic Change Hook] Analyzing conversation for topic changes...');

    try {
        const config = await loadConfig();
        
        // Check if topic change hook is enabled
        if (!config.hooks?.topicChange?.enabled) {
            console.log('[Topic Change Hook] Hook is disabled, skipping');
            return;
        }

        const {
            minSignificanceScore = 0.3,
            maxMemoriesPerUpdate = 3
        } = config.hooks.topicChange;

        // Analyze current conversation
        const currentAnalysis = analyzeConversation(context.conversationText || '', {
            extractTopics: true,
            extractEntities: true,
            detectIntent: true,
            minTopicConfidence: 0.3
        });

        // Detect topic changes
        const changes = detectTopicChanges(conversationState.previousAnalysis, currentAnalysis);

        // Only proceed if significant topic change detected
        if (!changes.hasTopicShift || changes.significanceScore < minSignificanceScore) {
            console.log(`[Topic Change Hook] No significant topic change detected (score: ${changes.significanceScore.toFixed(2)})`);
            conversationState.previousAnalysis = currentAnalysis;
            return;
        }

        console.log(`[Topic Change Hook] Significant topic change detected (score: ${changes.significanceScore.toFixed(2)})`);
        console.log(`[Topic Change Hook] New topics: ${changes.newTopics.map(t => t.name).join(', ')}`);

        // Generate search queries for new topics
        const queries = generateTopicQueries(currentAnalysis, changes);
        
        if (queries.length === 0) {
            console.log('[Topic Change Hook] No actionable queries generated');
            conversationState.previousAnalysis = currentAnalysis;
            return;
        }

        // Query memory service for each topic
        const { endpoint, apiKey } = resolveHttpConfig(config.memoryService);
        const allMemories = [];
        for (const queryObj of queries) {
            const memories = await queryMemoryService(
                endpoint,
                apiKey,
                queryObj.query,
                {
                    limit: 2,
                    excludeHashes: Array.from(conversationState.loadedMemoryHashes),
                    allowSelfSignedCerts: config.memoryService?.allowSelfSignedCerts === true,
                    writeStore: config.memoryService?.writeStore,
                    readStores: config.memoryService?.readStores
                }
            );
            
            // Add query context to memories
            memories.forEach(memory => {
                memory.queryContext = queryObj;
            });
            
            allMemories.push(...memories);
        }

        if (allMemories.length === 0) {
            console.log('[Topic Change Hook] No new relevant memories found');
            conversationState.previousAnalysis = currentAnalysis;
            return;
        }

        // Score memories for relevance
        const projectContext = conversationState.sessionContext || { name: 'unknown' };
        const scoredMemories = scoreMemoryRelevance(allMemories, projectContext, {
            includeConversationContext: true,
            conversationAnalysis: currentAnalysis
        });

        // Select top memories for context update
        const selectedMemories = scoredMemories
            .filter(memory => memory.relevanceScore > 0.3)
            .slice(0, maxMemoriesPerUpdate);

        if (selectedMemories.length === 0) {
            console.log('[Topic Change Hook] No high-relevance memories found');
            conversationState.previousAnalysis = currentAnalysis;
            return;
        }

        // Track loaded memories
        selectedMemories.forEach(memory => {
            conversationState.loadedMemoryHashes.add(memory.content_hash);
        });

        // Format context update
        const contextUpdate = formatContextUpdate(selectedMemories, currentAnalysis, changes);
        
        if (contextUpdate) {
            // In a real implementation, this would inject the context into the conversation
            console.log('[Topic Change Hook] Context update generated:');
            console.log(contextUpdate);
            
            // For now, we'll simulate the context injection
            if (context.onContextUpdate && typeof context.onContextUpdate === 'function') {
                context.onContextUpdate(contextUpdate);
            }
        }

        // Update conversation state
        conversationState.previousAnalysis = currentAnalysis;
        conversationState.topicChangeCount++;

        console.log(`[Topic Change Hook] Topic change processing completed (${conversationState.topicChangeCount} changes total)`);

    } catch (error) {
        console.error('[Topic Change Hook] Error processing topic change:', error.message);
    }
}

/**
 * Initialize topic change tracking for a new session
 * @param {object} sessionContext - Session context information
 */
function initializeTopicTracking(sessionContext) {
    console.log('[Topic Change Hook] Initializing topic tracking for new session');
    
    conversationState = {
        previousAnalysis: null,
        loadedMemoryHashes: new Set(),
        sessionContext: sessionContext,
        topicChangeCount: 0
    };
}

/**
 * Reset topic tracking state
 */
function resetTopicTracking() {
    console.log('[Topic Change Hook] Resetting topic tracking state');
    conversationState = {
        previousAnalysis: null,
        loadedMemoryHashes: new Set(),
        sessionContext: null,
        topicChangeCount: 0
    };
}

/**
 * Get current topic tracking statistics
 */
function getTopicTrackingStats() {
    return {
        topicChangeCount: conversationState.topicChangeCount,
        loadedMemoriesCount: conversationState.loadedMemoryHashes.size,
        hasSessionContext: !!conversationState.sessionContext,
        lastAnalysis: conversationState.previousAnalysis
    };
}

module.exports = {
    onTopicChange,
    initializeTopicTracking,
    resetTopicTracking,
    getTopicTrackingStats,
    // Exported for testing
    _internal: {
        queryMemoryService
    }
};