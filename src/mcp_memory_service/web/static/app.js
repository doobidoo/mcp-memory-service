/**
 * MCP Memory Service Dashboard - Main Application
 * Interactive frontend for memory management with real-time updates
 */

console.log('⚡ app.js loading - TOP OF FILE');

const GRAPH_RELATIONSHIP_TYPES = Object.freeze([
    'causes', 'fixes', 'contradicts', 'supports', 'follows', 'related'
]);

// How many of the most connected loaded nodes carry a persistent 3D label (#2294).
const GRAPH_HUB_LABEL_COUNT = 8;
// Runs the dashboard's consolidation card asks for (#2097); the route allows up to 100.
const CONSOLIDATION_RUNS_LIMIT = 20;

// Jump-to-node search over the loaded graph (#1855): hits shown, how far the
// 3D camera stops from the picked node, and how long the camera/zoom move takes.
const GRAPH_SEARCH_LIMIT = 8;
const GRAPH_SEARCH_CAMERA_DISTANCE = 250;
const GRAPH_SEARCH_TRANSITION_MS = 800;

class MemoryDashboard {
    // Delay between individual file uploads to avoid overwhelming the server (ms)
    static INDIVIDUAL_UPLOAD_DELAY = 500;

    // What the island says while a consolidation phase runs (#2011). The keys are the
    // phase names consolidate() announces; any other name shows as plain "Running".
    static CONSOLIDATION_PHASE_TEXT = {
        relevance: 'Scoring relevance ({horizon})',
        clustering: 'Clustering ({horizon})',
        associations: 'Finding associations ({horizon})',
        compression: 'Compressing clusters ({horizon})',
        forgetting: 'Applying forgetting ({horizon})',
        finalizing: 'Finalizing ({horizon})',
    };

    // Static configuration for settings modal system information
    static SYSTEM_INFO_CONFIG = {
        settingsVersion: {
            // Since v10.21.0 (GHSA-73hc-m4hx-79pj), /api/health no longer
            // returns version/uptime/timestamp as a defense-in-depth measure
            // against info disclosure. The version is only exposed via the
            // authenticated /api/health/detailed endpoint, which is already
            // fetched by loadSystemInfo().
            sources: [{ path: 'version', api: 'detailedHealth' }],
            formatter: (value, app) => value || app.t('modal.settings.system.notAvailable', 'N/A')
        },
        settingsBackend: {
            sources: [
                { path: 'storage.storage_backend', api: 'detailedHealth' },
                { path: 'storage.backend', api: 'detailedHealth' }
            ],
            formatter: (value, app) => value || app.t('modal.settings.system.notAvailable', 'N/A')
        },
        settingsPrimaryBackend: {
            sources: [
                { path: 'storage.primary_backend', api: 'detailedHealth' },
                { path: 'storage.backend', api: 'detailedHealth' }
            ],
            formatter: (value, app) => value || app.t('modal.settings.system.notAvailable', 'N/A')
        },
        settingsEmbeddingModel: {
            sources: [
                { path: 'storage.primary_stats.embedding_model', api: 'detailedHealth' },
                { path: 'storage.embedding_model', api: 'detailedHealth' }
            ],
            formatter: (value, app) => value || app.t('modal.settings.system.notAvailable', 'N/A')
        },
        settingsEmbeddingDim: {
            sources: [
                { path: 'storage.primary_stats.embedding_dimension', api: 'detailedHealth' },
                { path: 'storage.embedding_dimension', api: 'detailedHealth' }
            ],
            formatter: (value, app) => value || app.t('modal.settings.system.notAvailable', 'N/A')
        },
        settingsDbSize: {
            sources: [
                { path: 'storage.primary_stats.database_size_mb', api: 'detailedHealth' },
                { path: 'storage.database_size_mb', api: 'detailedHealth' }
            ],
            formatter: (value, app) => (value != null) ? `${value.toFixed(2)} MB` : app.t('modal.settings.system.notAvailable', 'N/A')
        },
        settingsTotalMemories: {
            sources: [{ path: 'storage.total_memories', api: 'detailedHealth' }],
            formatter: (value, app) => (value != null) ? value.toLocaleString() : app.t('modal.settings.system.notAvailable', 'N/A')
        },
        settingsUptime: {
            sources: [{ path: 'uptime_seconds', api: 'detailedHealth' }],
            formatter: (value, app) => (value != null) ? app.formatUptime(value) : app.t('modal.settings.system.notAvailable', 'N/A')
        },
        settingsOAuthEnabled: {
            sources: [{ path: 'oauth_enabled', api: 'oauthStatus' }],
            formatter: (value, app) => (value === true) ? app.t('modal.settings.system.enabled', '✓ Enabled')
                : (value === false) ? app.t('modal.settings.system.disabled', 'Disabled')
                : app.t('modal.settings.system.notAvailable', 'N/A')
        }
    };

    constructor() {
        this.apiBase = 'api';
        this.eventSource = null;
        this.memories = [];
        this.tagManagementMinCount = 2;
        this.currentView = 'dashboard';
        // 国际化状态
        this.currentLang = 'en';
        this.translations = {};
        this.fallbackTranslations = {};
        this.supportedLanguages = ['en', 'zh'];
        this.languageMetadata = {}; // Stores language metadata (flags, names, etc.)
        this.searchResults = [];
        this.liveSearchEnabled = true;
        this.debounceTimer = null;
        // Upload ids with a removal in flight. A re-render replaces the button with an
        // enabled one, so the guard has to live on the dashboard, not on the DOM node.
        this._pendingRemovals = new Set();
        // The button currently on screen per pending upload. A re-render replaces the
        // node removeDocument() was handed, and the finally block has to re-enable the
        // visible one or a failed removal cannot be retried.
        this._pendingRemovalButtons = new Map();

        // Authentication state
        this.authState = {
            isAuthenticated: false,
            authMethod: null, // 'api_key', 'oauth', 'anonymous', or null
            apiKey: localStorage.getItem('mcp_api_key') || null,
            oauthToken: localStorage.getItem('mcp_oauth_token') || null,
            requiresAuth: false,
            initComplete: false  // Guard against credential clearing during startup
        };

        // Internal state for reconnect/polling management
        this._sseReconnectAttempts = 0;
        this._syncMonitorInterval = null;
        this._lastAuthFailureToast = null;
        this._dashboardRefreshTimer = null;
        this._dashboardRefreshInterval = null;
        this._dashboardRefreshInFlight = false;
        this._syncCountdownInterval = null;

        // Settings with defaults
        this.settings = {
            theme: 'system',
            viewDensity: 'comfortable',
            previewLines: 3
        };

        // Documents upload state
        this.selectedFiles = [];
        this.documentsListenersSetup = false;
        this.processingMode = 'batch'; // 'batch' or 'individual'

        // Knowledge graph view state
        this.graphLayout = 'force';
        this.graphRingCenterId = null;
        this._graphFocusedNode = null;
        this._graphFocusNeighbors = new Set();
        this._graphFocusFullscreen = false;
        this._graphClickTimer = null;
        this._graph2dClickTimer = null;
        this.hiddenGraphEdgeTypes = new Set();
        this._loadHiddenGraphEdgeTypes();
        this.hiddenGraphTypes = new Set(this._loadStoredList('memoryDashboardGraphHiddenTypes'));
        this.showGraphHubLabels = this._loadGraphHubLabelsSetting();

        // Bind methods
        this.handleSearch = this.handleSearch.bind(this);
        this.handleQuickSearch = this.handleQuickSearch.bind(this);
        this.handleNavigation = this.handleNavigation.bind(this);
        this.handleAddMemory = this.handleAddMemory.bind(this);
        this.handleMemoryClick = this.handleMemoryClick.bind(this);

        this.init();
    }

    /**
     * Initialize the application
     */
    async init() {
        await this.initI18n();
        this.loadSettings();
        this.applyTheme();
        this.watchSystemColorScheme();
        this.setupEventListeners();
        this.setupMemoryDeepLinks();
        this.setupStatusIsland();
        this.setupAuthListeners();

        // Check for secure context
        if (location.protocol !== 'https:' && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') {
            console.warn('⚠️ Insecure connection detected. Credentials should be transmitted over HTTPS.');
            this.showToast(this.t('toast.connectionInsecure', 'Warning: Connection not secure. Please use HTTPS in production.'), 'warning');
        }

        // Detect authentication requirement before loading data or starting
        // background services. setupServerManagement and setupSSE are deferred
        // until after auth to prevent early 401s from clearing stored credentials.
        const needsAuth = await this.detectAuthRequirement();
        if (needsAuth && !this.authState.apiKey && !this.authState.oauthToken) {
            this.showAuthModal();
            return; // Don't load data until authenticated
        }

        // Auth established — safe to start background services and load data
        this.authState.initComplete = true;
        this.setupServerManagement();
        this.setupSSE();

        await this.loadVersion();
        await this.loadMemoryTypes();
        await this.loadDashboardData();
        this.restoreViewFromUrl();
        await this.openMemoryFromUrl();

        // Initialize sync status monitoring for hybrid mode
        await this.checkSyncStatus();
        this.startSyncStatusMonitoring();
    }

    /**
     * Detect if authentication is required
     */
    async detectAuthRequirement() {
        try {
            // Probe an authenticated endpoint — /health never requires auth
            // (GHSA-73hc-m4hx-79pj) so it cannot detect whether API key is needed.
            // Send stored credentials if available to verify they still work.
            const headers = {};
            if (this.authState.apiKey) {
                headers['X-API-Key'] = this.authState.apiKey;
            } else if (this.authState.oauthToken) {
                headers['Authorization'] = `Bearer ${this.authState.oauthToken}`;
            }
            const response = await fetch(`${this.apiBase}/health/detailed`, { headers });
            if (response.status === 401 || response.status === 403) {
                this.authState.requiresAuth = true;
                // Stored credentials are invalid — clear them
                if (this.authState.apiKey || this.authState.oauthToken) {
                    this._clearCredentials();
                }
                return true;
            } else if (response.ok) {
                this.authState.requiresAuth = false;
                this.authState.isAuthenticated = true;
                this.authState.authMethod = this.authState.apiKey ? 'api_key'
                    : this.authState.oauthToken ? 'oauth' : 'anonymous';
                return false;
            }
        } catch (error) {
            console.error('Failed to detect auth requirement:', error);
            return false;
        }
    }

    /**
     * 初始化国际化：检测语言，加载词典并应用
     */
    async initI18n() {
        await this.detectAvailableLanguages(); // Dynamically detect available languages
        await this.loadLanguageMetadata(); // Load metadata for all languages
        this.currentLang = this.detectLanguage();
        await this.ensureFallbackTranslations();
        await this.loadTranslations(this.currentLang);
        await this.buildLanguageSelector(); // Build dropdown dynamically
        await this.applyTranslations();
    }

    /**
     * 语言检测：localStorage > 浏览器语言前缀 > en
     */
    detectLanguage() {
        const stored = localStorage.getItem('memoryDashboardLang');
        if (stored && this.supportedLanguages.includes(stored)) {
            return stored;
        }
        const browserLang = (navigator.language || navigator.userLanguage || '').toLowerCase();
        if (browserLang.startsWith('zh')) return 'zh';
        return 'en';
    }

    /**
     * 确保英文词典作为回退存在
     */
    async ensureFallbackTranslations() {
        if (Object.keys(this.fallbackTranslations).length > 0) return;
        try {
            const response = await fetch('static/i18n/en.json');
            if (response.ok) {
                this.fallbackTranslations = await response.json();
            }
        } catch (error) {
            console.warn('Failed to load fallback translations', error);
            this.fallbackTranslations = {};
        }
    }

    /**
     * Dynamically detect available languages from API
     */
    async detectAvailableLanguages() {
        try {
            const response = await fetch('api/languages');
            if (response.ok) {
                const data = await response.json();
                this.supportedLanguages = data.languages || ['en'];
            }
        } catch (error) {
            console.warn('Failed to fetch language list, using defaults:', error);
            this.supportedLanguages = ['en', 'zh'];
        }
    }

    /**
     * Load language metadata (flags, native names) from translation files
     */
    async loadLanguageMetadata() {
        for (const lang of this.supportedLanguages) {
            try {
            const response = await fetch(`static/i18n/${lang}.json`);
                if (response.ok) {
                    const data = await response.json();
                    this.languageMetadata[lang] = {
                        code: data['meta.language.code'] || lang,
                        nativeName: data['meta.language.nativeName'] || lang.toUpperCase(),
                        englishName: data['meta.language.englishName'] || lang.toUpperCase(),
                        flag: data['meta.language.flag'] || '🌐'
                    };
                }
            } catch (error) {
                console.warn(`Failed to load metadata for ${lang}:`, error);
                // Fallback metadata
                this.languageMetadata[lang] = {
                    code: lang,
                    nativeName: lang.toUpperCase(),
                    englishName: lang.toUpperCase(),
                    flag: '🌐'
                };
            }
        }
    }

    /**
     * Build language selector dropdown dynamically
     */
    async buildLanguageSelector() {
        const dropdown = document.querySelector('.lang-dropdown-menu');
        if (!dropdown) return;

        // Clear existing options
        dropdown.innerHTML = '';

        // Create option for each language
        this.supportedLanguages.forEach(lang => {
            const meta = this.languageMetadata[lang];
            if (!meta) return;

            const option = document.createElement('button');
            option.className = 'lang-option';
            option.dataset.lang = lang;
            option.setAttribute('role', 'menuitem');
            option.setAttribute('type', 'button');

            // Build option HTML
            option.innerHTML = `
                <span class="lang-flag">${meta.flag}</span>
                <span class="lang-name">${meta.nativeName}</span>
                <svg class="lang-check" width="16" height="16" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"/>
                </svg>
            `;

            // Add click handler
            option.addEventListener('click', async (e) => {
                e.preventDefault();
                e.stopPropagation();
                await this.setLanguage(lang);
                this.toggleLanguageDropdown(false);
            });

            dropdown.appendChild(option);
        });
    }

    /**
     * Toggle language dropdown visibility
     */
    toggleLanguageDropdown(show) {
        const trigger = document.querySelector('.lang-dropdown-trigger');
        const dropdown = document.querySelector('.lang-dropdown-menu');

        if (!trigger || !dropdown) return;

        if (show === undefined) {
            // Toggle
            show = dropdown.hasAttribute('hidden');
        }

        if (show) {
            dropdown.removeAttribute('hidden');
            trigger.setAttribute('aria-expanded', 'true');
        } else {
            dropdown.setAttribute('hidden', '');
            trigger.setAttribute('aria-expanded', 'false');
        }
    }

    /**
     * 加载指定语言词典
     */
    async loadTranslations(lang) {
        try {
            const response = await fetch(`static/i18n/${lang}.json`);
            if (response.ok) {
                this.translations = await response.json();
                this.currentLang = lang;
                localStorage.setItem('memoryDashboardLang', lang);
                return;
            }
        } catch (error) {
            console.warn('Failed to load translations for', lang, error);
        }
        // 回退到英文
        this.translations = this.fallbackTranslations;
        this.currentLang = 'en';
        localStorage.setItem('memoryDashboardLang', 'en');
    }

    /**
     * 获取翻译，带占位符替换
     */
    t(key, fallback = '', vars = {}) {
        const fromCurrent = this.translations?.[key];
        const fromFallback = this.fallbackTranslations?.[key];
        const template = fromCurrent || fromFallback || fallback || key;
        return this.replacePlaceholders(template, vars);
    }

    replacePlaceholders(str, vars) {
        return str.replace(/\{(.*?)\}/g, (_, k) => vars[k] ?? `{${k}}`);
    }

    /**
     * Set an element's text from the catalog. Text without values keeps its
     * key in data-i18n, so applyTranslations() translates it again after a
     * language switch. Text with values drops the key, so a switch cannot put
     * back the element's earlier text.
     */
    setTranslatedText(el, key, fallback, vars) {
        if (!el) return;
        el.textContent = this.t(key, fallback, vars);
        if (vars) {
            delete el.dataset.i18n;
        } else {
            el.dataset.i18n = key;
        }
    }

    /**
     * Set text that is not a single catalog string (a date, a size, a value
     * from the server) and drop any data-i18n key, so a language switch
     * leaves it alone.
     */
    setValueText(el, text) {
        if (!el) return;
        el.textContent = text;
        delete el.dataset.i18n;
    }

    /**
     * Markup for an element whose whole text is one catalog string. It carries
     * the key, so a language switch translates it again without a re-render.
     */
    staticTextHtml(tag, className, key, fallback, style = '') {
        const classAttr = className ? ` class="${className}"` : '';
        const styleAttr = style ? ` style="${style}"` : '';
        return `<${tag}${classAttr}${styleAttr} data-i18n="${key}">${this.escapeHtml(this.t(key, fallback))}</${tag}>`;
    }

    /**
     * Set a {count} string and keep the key. data-count (and data-extra) let
     * the next applyTranslations() fill the same numbers in the new language
     * instead of leaving the {count} placeholder.
     */
    setCountedText(el, key, fallback, count, extra) {
        if (!el) return;
        const vars = { count };
        el.dataset.i18n = key;
        el.dataset.count = String(count);
        if (extra === undefined) {
            delete el.dataset.extra;
        } else {
            vars.extra = extra;
            el.dataset.extra = extra;
        }
        el.textContent = this.t(key, fallback, vars);
    }

    /**
     * 应用翻译到 DOM
     */
    async applyTranslations() {
        // 统一遍历带 i18n 属性的元素，减少多次 DOM 遍历
        document.querySelectorAll('[data-i18n], [data-i18n-html], [data-i18n-placeholder], [data-i18n-aria], [data-i18n-title]').forEach(el => {
            const { i18n, i18nHtml, i18nPlaceholder, i18nAria, i18nTitle } = el.dataset;

            if (i18n) {
                const fallback = el.textContent?.trim() || '';
                // A {count} string keeps its number in data-count. Without that,
                // this pass would write the placeholder, and on a parent it
                // would erase a child that held the number.
                const template = this.translations?.[i18n]
                    || this.fallbackTranslations?.[i18n]
                    || fallback;
                const vars = {};
                if (template.includes('{count}') && el.hasAttribute('data-count')) {
                    vars.count = el.getAttribute('data-count');
                }
                if (template.includes('{extra}') && el.hasAttribute('data-extra')) {
                    vars.extra = el.getAttribute('data-extra');
                }
                const text = this.t(i18n, fallback, vars);
                if (text) el.textContent = text;
            }

            if (i18nHtml) {
                const html = this.t(i18nHtml, el.innerHTML.trim() || '');
                if (html) el.innerHTML = html;
            }

            if (i18nPlaceholder) {
                const text = this.t(i18nPlaceholder, el.getAttribute('placeholder') || '');
                el.setAttribute('placeholder', text);
            }

            if (i18nAria) {
                const text = this.t(i18nAria, el.getAttribute('aria-label') || '');
                el.setAttribute('aria-label', text);
            }

            if (i18nTitle) {
                const text = this.t(i18nTitle, el.getAttribute('title') || '');
                el.setAttribute('title', text);
            }
        });

        // 文档标题
        document.title = this.t('meta.title', document.title);

        // 搜索模式文案
        const modeText = document.getElementById('searchModeText');
        if (modeText) {
            modeText.textContent = this.liveSearchEnabled
                ? this.t('search.modeLive', modeText.textContent)
                : this.t('search.modeManual', modeText.textContent);
        }

        this.statusIsland?.refresh();

        // 更新语言按钮状态
        this.updateLanguageSwitcher();
    }

    /**
     * 切换语言
     */
    async setLanguage(lang) {
        if (!this.supportedLanguages.includes(lang) || lang === this.currentLang) return;
        await this.loadTranslations(lang);
        await this.applyTranslations();
        await this.rerenderActiveView();
        this.showToast(this.t('toast.languageSwitched', 'Language switched'), 'success', 2000);
    }

    /**
     * Re-render the JavaScript-built text of the active view after a language
     * switch (#1807). applyTranslations() only reaches data-i18n elements.
     * Cached views re-render without a request; the others re-run the loader
     * they use on open. The knowledge graph is left alone to keep its camera.
     * Browse is skipped: its tag cloud has no translated text, and re-rendering
     * it would hide the memories of a selected tag. No scroll restore: every
     * renderer swaps its content in one step, so the page height holds.
     */
    async rerenderActiveView() {
        try {
            // The active-filter chips sit in the search view but keep their
            // text while another view is open, so rebuild them on every switch.
            this.updateActiveFilters();
            switch (this.currentView) {
                case 'dashboard':
                    this.renderRecentMemories(this.memories);
                    this.renderConsolidationRuns();
                    break;
                case 'search':
                    if (this.searchResults.length) this.renderSearchResults(this.searchResults);
                    break;
                case 'analytics':
                    await Promise.all([
                        this.loadAnalyticsOverview(),
                        this.loadMemoryGrowthChart(),
                        this.loadTagUsageChart(),
                        this.loadMemoryTypesChart(),
                        this.loadActivityHeatmapChart(),
                        this.loadTopTagsReport(),
                        this.loadRecentActivityReport(),
                        this.loadStorageReport(),
                        this.loadRelationshipTypesChart()
                    ]);
                    break;
                case 'documents':
                case 'manage':
                case 'qualityAnalytics':
                    await this.loadViewData(this.currentView);
                    break;
            }
        } catch (error) {
            console.warn('Re-render after language switch failed:', error);
        }
    }

    /**
     * 更新语言选择器状态
     * Update language selector (dropdown trigger text and active option)
     */
    updateLanguageSwitcher() {
        const trigger = document.querySelector('.lang-dropdown-trigger');
        const currentLangSpan = trigger?.querySelector('.lang-current');
        const options = document.querySelectorAll('.lang-option');

        // Update trigger text with current language native name
        if (currentLangSpan && this.languageMetadata[this.currentLang]) {
            const meta = this.languageMetadata[this.currentLang];
            currentLangSpan.textContent = meta.nativeName;
        }

        // Update active state for dropdown options
        options.forEach(option => {
            const isActive = option.dataset.lang === this.currentLang;
            option.classList.toggle('active', isActive);
        });
    }

    /**
     * Set up event listeners for UI interactions
     */
    setupEventListeners() {
        console.log('⚡ setupEventListeners() called');

        // Content expand/collapse delegation
        document.addEventListener('click', (e) => {
            if (e.target.matches('[data-action="toggle-content"]')) {
                const textDiv = e.target.previousElementSibling;
                if (textDiv && textDiv.classList.contains('detail-content-text')) {
                    textDiv.classList.toggle('detail-content-collapsed');
                    e.target.textContent = textDiv.classList.contains('detail-content-collapsed')
                        ? `▼ ${this.t('modal.memoryDetails.showFullContent', 'Show full content')}`
                        : `▲ ${this.t('modal.memoryDetails.collapse', 'Collapse')}`;
                }
            }
        });

        // The memory detail content is rendered dynamically, so delegate metadata toggles.
        document.getElementById('modalContent')?.addEventListener('click', (e) => {
            const toggle = e.target.closest('.metadata-toggle');
            if (toggle) {
                toggle.parentElement.classList.toggle('expanded');
            }
        });

        // The recent-memory empty state is rendered dynamically after startup.
        document.getElementById('recentMemoriesList')?.addEventListener('click', (e) => {
            const addMemoryLink = e.target.closest('[data-action="add-memory"]');
            if (addMemoryLink) {
                e.preventDefault();
                this.handleAddMemory();
            }
        });

        // Navigation
        document.querySelectorAll('.nav-item').forEach(item => {
            item.addEventListener('click', this.handleNavigation);
        });

        // Escape key clears knowledge graph focus mode if active (#1855)
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && this._graphFocusedNode) {
                const fsModal = document.getElementById('graphFullscreenModal');
                const isFs = (fsModal && (fsModal.style.display !== 'none' || fsModal.classList.contains('active'))) || this._graphFullscreenOpen;
                if (!isFs) {
                    this.clearGraphFocus(false);
                }
            }
        });

        // Language dropdown
        const langTrigger = document.querySelector('.lang-dropdown-trigger');
        const langDropdown = document.querySelector('.lang-dropdown-menu');

        if (langTrigger) {
            // Toggle dropdown on trigger click
            langTrigger.addEventListener('click', (e) => {
                e.stopPropagation();
                this.toggleLanguageDropdown();
            });

            // Keyboard navigation
            langTrigger.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    this.toggleLanguageDropdown();
                } else if (e.key === 'Escape') {
                    this.toggleLanguageDropdown(false);
                }
            });
        }

        // Close dropdown when clicking outside
        document.addEventListener('click', (e) => {
            if (langDropdown && !langDropdown.hasAttribute('hidden')) {
                const isClickInside = langTrigger?.contains(e.target) || langDropdown.contains(e.target);
                if (!isClickInside) {
                    this.toggleLanguageDropdown(false);
                }
            }
        });

        // Search functionality
        const quickSearch = document.getElementById('quickSearch');
        const searchBtn = document.querySelector('.search-btn');

        if (quickSearch) {
            quickSearch.addEventListener('input', this.debounce(this.handleQuickSearch, 300));
            quickSearch.addEventListener('keypress', (e) => {
                if (e.key === 'Enter') {
                    this.handleSearch(e.target.value);
                }
            });
        }

        if (searchBtn && quickSearch) {
            searchBtn.addEventListener('click', () => {
                this.handleSearch(quickSearch.value);
            });
        }

        // Add memory functionality
        const addMemoryBtn = document.getElementById('addMemoryBtn');
        if (addMemoryBtn) {
            addMemoryBtn.addEventListener('click', this.handleAddMemory);
        }
        document.querySelectorAll('[data-action="add-memory"]').forEach(btn => {
            btn.addEventListener('click', this.handleAddMemory);
        });

        // Modal close handlers
        document.querySelectorAll('.modal-close').forEach(btn => {
            btn.addEventListener('click', (e) => {
                this.closeModal(e.target.closest('.modal-overlay'));
            });
        });

        // Modal overlay click to close
        document.querySelectorAll('.modal-overlay').forEach(overlay => {
            overlay.addEventListener('click', (e) => {
                if (e.target === overlay) {
                    this.closeModal(overlay);
                }
            });
        });

        // Add memory form submission
        const saveMemoryBtn = document.getElementById('saveMemoryBtn');
        if (saveMemoryBtn) {
            saveMemoryBtn.addEventListener('click', this.handleSaveMemory.bind(this));
        }

        const cancelAddBtn = document.getElementById('cancelAddBtn');
        if (cancelAddBtn) {
            cancelAddBtn.addEventListener('click', () => {
                this.closeModal(document.getElementById('addMemoryModal'));
            });
        }

        // Quick action handlers
        document.querySelectorAll('.action-card').forEach(card => {
            card.addEventListener('click', (e) => {
                const action = e.currentTarget.dataset.action;
                this.handleQuickAction(action);
            });
        });

        // Live search toggle handler
        const liveSearchToggle = document.getElementById('liveSearchToggle');
        liveSearchToggle?.addEventListener('change', this.handleLiveSearchToggle.bind(this));

        // Filter handlers for search view
        const tagFilterInput = document.getElementById('tagFilter');
        tagFilterInput?.addEventListener('input', this.handleDebouncedFilterChange.bind(this));
        tagFilterInput?.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                this.handleFilterChange();
            }
        });
        document.getElementById('dateFilter')?.addEventListener('change', this.handleFilterChange.bind(this));
        document.getElementById('typeFilter')?.addEventListener('change', this.handleFilterChange.bind(this));

        // View option handlers
        document.querySelectorAll('.view-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                this.handleViewModeChange(e.target.dataset.view);
            });
        });

        // New filter action handlers
        document.getElementById('applyFiltersBtn')?.addEventListener('click', this.handleFilterChange.bind(this));
        document.getElementById('clearFiltersBtn')?.addEventListener('click', this.clearAllFilters.bind(this));

        // Theme toggle button
        document.getElementById('themeToggleBtn')?.addEventListener('click', () => {
            this.toggleTheme();
        });

        // Settings button
        document.getElementById('settingsBtn')?.addEventListener('click', () => {
            this.openSettingsModal();
        });

        // Settings modal handlers
        document.getElementById('saveSettingsBtn')?.addEventListener('click', () => {
            this.saveSettings();
        });

        document.getElementById('cancelSettingsBtn')?.addEventListener('click', () => {
            this.closeModal(document.getElementById('settingsModal'));
        });

        document.getElementById('backupNowButton')?.addEventListener('click', () => {
            this.createBackup();
        });

        document.getElementById('viewBackupsButton')?.addEventListener('click', () => {
            this.openViewBackupsModal();
        });

        document.getElementById('viewBackupsCloseButton')?.addEventListener('click', () => {
            this.closeModal(document.getElementById('viewBackupsModal'));
        });

        // Initialize settings tabs
        this.initializeSettingsTabs();
        this.initCredentialsTab();

        // Tag cloud event delegation
        document.getElementById('tagsCloudContainer')?.addEventListener('click', (e) => {
            if (e.target.classList.contains('tag-bubble') || e.target.closest('.tag-bubble')) {
                const tagButton = e.target.classList.contains('tag-bubble') ? e.target : e.target.closest('.tag-bubble');
                const tag = tagButton.dataset.tag;
                if (tag) {
                    this.filterByTag(tag);
                }
            }
        });

        // Manage tab event listeners
        document.getElementById('deleteByTagBtn')?.addEventListener('click', this.handleBulkDeleteByTag.bind(this));
        document.getElementById('cleanupDuplicatesBtn')?.addEventListener('click', this.handleCleanupDuplicates.bind(this));
        document.getElementById('deleteByDateBtn')?.addEventListener('click', this.handleBulkDeleteByDate.bind(this));
        document.getElementById('deleteUntaggedBtn')?.addEventListener('click', this.handleDeleteUntagged.bind(this));
        document.getElementById('ontologyAddTypeBtn')?.addEventListener('click', this.handleAddMemoryType.bind(this));
        document.getElementById('ontologySetRetentionBtn')?.addEventListener('click', this.handleSetRetention.bind(this));
        this.initializeManageTabs();

        // Analytics tab event listeners
        document.getElementById('growthPeriodSelect')?.addEventListener('change', this.handleGrowthPeriodChange.bind(this));
        document.getElementById('heatmapPeriodSelect')?.addEventListener('change', this.handleHeatmapPeriodChange.bind(this));
        document.getElementById('topTagsPeriodSelect')?.addEventListener('change', this.handleTopTagsPeriodChange.bind(this));
        document.getElementById('activityGranularitySelect')?.addEventListener('change', this.handleActivityGranularityChange.bind(this));

        // Knowledge Graph controls (v9.2.0)
        document.getElementById('refreshGraphBtn')?.addEventListener('click', this.handleGraphRefresh.bind(this));
        document.getElementById('graphLimitSelect')?.addEventListener('change', this.handleGraphRefresh.bind(this));

        // Consolidation card (#2097): filters reload it, a run with errors opens its error row.
        for (const id of ['consolidationRunsNode', 'consolidationRunsHorizon']) {
            document.getElementById(id)?.addEventListener('change', () => this.loadConsolidationRuns());
        }
        document.getElementById('consolidationRunsList')?.addEventListener('click', this.handleConsolidationRunsClick.bind(this));
        document.getElementById('graphMinConnectionsSelect')?.addEventListener('change', this.handleGraphRefresh.bind(this));
        document.getElementById('graphDegreeSlider')?.addEventListener('input', this.handleGraphDegreeChange.bind(this));
        document.querySelectorAll('[data-graph-temporal-links]').forEach(control => {
            control.addEventListener('change', this.handleGraphTemporalChange.bind(this));
        });
        document.getElementById('graphDimensionBtn')?.addEventListener('click', this.toggleGraphDimension.bind(this));
        document.querySelectorAll('[data-graph-layout]').forEach(button => {
            button.addEventListener('click', () => this.setGraphLayout(button.dataset.graphLayout));
        });
        document.getElementById('graphRotateBtn')?.addEventListener('click', this.toggleGraphRotation.bind(this));
        document.querySelectorAll('[data-graph-hub-labels]').forEach(control => {
            control.checked = this.showGraphHubLabels;
            control.addEventListener('change', this.handleGraphHubLabelsChange.bind(this));
        });
        document.getElementById('graphFullscreenRotateBtn')?.addEventListener('click', this.toggleGraphRotation.bind(this));
        document.getElementById('graphFullscreenLegendBtn')?.addEventListener('click', this.toggleGraphLegend.bind(this));
        // Type-filter pills are generated dynamically from the data; see _renderTypeFilterPills()
        document.getElementById('graphFullscreenBtn')?.addEventListener('click', this.enterGraphFullscreen.bind(this));
        document.getElementById('graphExitFullscreenBtn')?.addEventListener('click', this.exitGraphFullscreen.bind(this));
        this._initGraphSearch();

        // Keyboard shortcuts
        document.addEventListener('keydown', (e) => {
            if (quickSearch && (e.ctrlKey || e.metaKey) && e.key === 'k') {
                e.preventDefault();
                quickSearch.focus();
            }
            if ((e.ctrlKey || e.metaKey) && e.key === 'm') {
                e.preventDefault();
                this.handleAddMemory();
            }
        });
    }

    /**
     * Set up Server-Sent Events for real-time updates
     */
    setupSSE() {
        // Bump first: any in-flight ticket exchange from a previous call is now
        // stale and will refuse to open a stream (see _openSSEWithTicket).
        this._sseSetupGeneration = (this._sseSetupGeneration || 0) + 1;
        // Close any existing connection to prevent connection multiplication.
        // Without this, each failed reconnect spawns a new EventSource while
        // the old one may still be retrying, leading to exponential 401 spam.
        if (this.eventSource) {
            this.eventSource.close();
            this.eventSource = null;
        }

        // Don't attempt SSE if we know auth is required but we're not authenticated.
        // The auth flow (modal → authenticateWithApiKey) will call setupSSE after success.
        if (this.authState.requiresAuth && !this.authState.isAuthenticated) {
            return;
        }

        try {
            // EventSource cannot set an Authorization header. It used to carry
            // `?api_key=<long-lived key>`, which uvicorn wrote verbatim into the
            // access log on every reconnect (issue #1117) — TLS protects the wire,
            // not the log. Now we ask for a single-use ticket over POST: the real
            // credential travels in a body no access-log line contains, and the
            // ticket is dead within a minute and cannot be replayed.
            const sseUrl = new URL(`${this.apiBase}/events`, document.baseURI);
            this.updateConnectionStatus('connecting');
            if (this.authState.apiKey) {
                this._openSSEWithTicket(sseUrl);
                return;
            }
            if (this.authState.oauthToken) {
                // OAuth tokens are short-lived and revocable, so a URL carries far
                // less risk here. Unchanged by this fix.
                sseUrl.searchParams.set('token', this.authState.oauthToken);
            }
            this._connectSSE(sseUrl);
        } catch (error) {
            console.error('Failed to establish SSE connection:', error);
            this.updateConnectionStatus('disconnected');
        }
    }

    /**
     * Open the EventSource and bind handlers. One connection path so a retry
     * cannot leave a second socket behind (see the close() at the top of setupSSE).
     */
    _connectSSE(sseUrl) {
        this.eventSource = new EventSource(sseUrl.toString());
        let opened = false;

        this.eventSource.onopen = () => {
            // Reset backoff on successful connection
            this._sseReconnectAttempts = 0;
            this.updateConnectionStatus('connected');
            // #2011: a new EventSource carries no Last-Event-ID, so the end of a run
            // that finished while no stream was open is never replayed to it. The
            // browser's own retry of this same source does carry it and keeps the runs.
            if (!opened) {
                opened = true;
                this._forgetConsolidationRuns();
            }
            this._scheduleDashboardRefresh();
        };

        this.eventSource.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                this.handleRealtimeUpdate(data);
            } catch (error) {
                console.error('Error parsing SSE data:', error);
            }
        };

        // Add specific event listeners for sync progress
        this.eventSource.addEventListener('sync_progress', (event) => {
            try {
                const data = JSON.parse(event.data);
                this.handleSyncProgress(data);
            } catch (error) {
                console.error('Error parsing sync_progress event:', error);
            }
        });

        this.eventSource.addEventListener('sync_completed', (event) => {
            try {
                const data = JSON.parse(event.data);
                this.handleSyncCompleted(data);
            } catch (error) {
                console.error('Error parsing sync_completed event:', error);
            }
        });

        // Issue #1557: the scheduled delta-sync cycle emits a per-peer
        // completion event; refresh the dashboard and sync panel on receipt.
        this.eventSource.addEventListener('sync_delta_completed', (event) => {
            try {
                const data = JSON.parse(event.data);
                this.handleSyncDeltaCompleted(data);
            } catch (error) {
                console.error('Error parsing sync_delta_completed event:', error);
            }
        });

        // Issue #1557: memories stored/deleted by any client (GUI, MCP tools,
        // remote storage) previously left dashboard widgets stale until a
        // manual reload. The backend already broadcasts these events; now the
        // dashboard listens and refreshes itself (debounced).
        this.eventSource.addEventListener('memory_stored', () => {
            this._scheduleDashboardRefresh();
        });

        this.eventSource.addEventListener('memory_deleted', () => {
            this._scheduleDashboardRefresh();
        });

        // #2011: consolidate() announces a run's start and each phase it runs.
        this.eventSource.addEventListener('consolidation_started', (event) => {
            try {
                this.handleConsolidationStarted(JSON.parse(event.data));
            } catch (error) {
                console.error('Error parsing consolidation_started event:', error);
            }
        });

        this.eventSource.addEventListener('consolidation_phase', (event) => {
            try {
                this.handleConsolidationPhase(JSON.parse(event.data));
            } catch (error) {
                console.error('Error parsing consolidation_phase event:', error);
            }
        });

        this.eventSource.addEventListener('consolidation_completed', (event) => {
            try {
                const data = JSON.parse(event.data);
                this.handleConsolidationCompleted(data);
            } catch (error) {
                console.error('Error parsing consolidation_completed event:', error);
            }
        });

        this.eventSource.onerror = (error) => {
            console.error('SSE connection error:', error);
            this.updateConnectionStatus('disconnected');

            // Don't reconnect if we're not authenticated — avoids infinite
            // 401 loop when EventSource can't send auth headers and the
            // query-param fallback isn't accepted.
            if (!this.authState.isAuthenticated) {
                return;
            }

            // Exponential backoff: 5s → 10s → 20s → 40s → 60s max
            const attempts = this._sseReconnectAttempts || 0;
            const delay = Math.min(5000 * Math.pow(2, attempts), 60000);
            this._sseReconnectAttempts = attempts + 1;

            setTimeout(() => {
                if (this.eventSource && this.eventSource.readyState === EventSource.CLOSED) {
                    this.setupSSE();
                }
            }, delay);
        };

    }

    /**
     * Exchange the long-lived API key for a single-use SSE ticket, then connect.
     * The key travels in a POST body; only the ticket goes on the URL.
     */
    async _openSSEWithTicket(sseUrl) {
        // Greptile: a failed exchange used to leave the page disconnected with
        // no EventSource and therefore no onerror retry — a transient 429 or
        // blip killed live updates until a reload. Retry with backoff, and bail
        // out if the user signed out meanwhile.
        // The generation counter also stops a slow response from an earlier
        // setupSSE opening a second stream after a newer one is already live.
        const attempt = ++this._sseSetupGeneration;
        const maxAttempts = 4;
        for (let i = 0; i < maxAttempts; i++) {
            if (attempt !== this._sseSetupGeneration) return; // superseded
            if (this.authState.requiresAuth && !this.authState.isAuthenticated) return;
            try {
                const headers = { 'Content-Type': 'application/json' };
                if (this.authState.apiKey) headers['X-API-Key'] = this.authState.apiKey;
                const resp = await fetch(`${this.apiBase}/events/ticket`, {
                    method: 'POST',
                    headers,
                    body: '{}',
                    credentials: 'same-origin',
                });
                // 401 is not transient: the credential is wrong. Retry only
                // what a retry can fix.
                if (resp.status === 401 || resp.status === 403) {
                    console.error(`SSE ticket refused (${resp.status}); not retrying`);
                    this.updateConnectionStatus('unauthorized');
                    return;
                }
                if (!resp.ok) throw new Error(`ticket request failed: ${resp.status}`);
                const data = await resp.json();
                if (attempt !== this._sseSetupGeneration) return;
                sseUrl.searchParams.set(data.param_name || 'ticket', data.ticket);
                this._connectSSE(sseUrl);
                return;
            } catch (err) {
                if (attempt !== this._sseSetupGeneration) return;
                if (i === maxAttempts - 1) {
                    console.error('SSE ticket exchange failed:', err);
                    // Network or server trouble, not a refusal: the reader can try again.
                    this.updateConnectionStatus('disconnected');
                    return;
                }
                // 250ms, 500ms, 1000ms — short, because the user is waiting
                // for live updates, not for a background sync.
                await new Promise((r) => setTimeout(r, 250 * Math.pow(2, i)));
            }
        }
    }

    /**
     * Handle real-time updates from SSE
     */
    handleRealtimeUpdate(data) {
        switch (data.type) {
            case 'memory_added':
                this.handleMemoryAdded(data.memory);
                this.showToast(this.t('toast.memoryAdded', 'Memory added successfully'), 'success');
                break;
            case 'memory_deleted':
                this.handleMemoryDeleted(data.memory_id);
                this.showToast(this.t('toast.memoryDeleted', 'Memory deleted'), 'success');
                break;
            case 'memory_updated':
                this.handleMemoryUpdated(data.memory);
                this.showToast(this.t('toast.memoryUpdated', 'Memory updated'), 'success');
                break;
            case 'stats_updated':
                this.updateDashboardStats(data.stats);
                break;
            default:
                // Unknown event type - ignore silently
        }
    }

    /**
     * Handle sync progress updates from SSE
     */
    handleSyncProgress(data) {
        console.log('Sync progress:', data);

        // The event comes every ten memories; the island shows its percentage.
        this._syncProgressAt = Date.now();
        this._reportSync({
            state: 'busy',
            text: { key: 'sync.status.syncing', fallback: 'Syncing' },
            progress: data.progress_percentage,
            actions: this._syncEventActions('syncing'),
        });

        // Update memory count in real-time if on dashboard
        if (this.currentView === 'dashboard') {
            const memoryCountElement = document.getElementById('totalMemories');
            if (memoryCountElement && data.synced_count) {
                // Refresh the detailed health to get accurate count
                this._scheduleDashboardRefresh();
            }
        }
    }

    /**
     * Handle sync completion from SSE
     */
    handleSyncCompleted(data) {
        console.log('Sync completed:', data);

        // Inside a force sync this is only the pull: the upload follows in the same
        // request, so the row stays running and forceSync() settles it at the end.
        if (this._isForceSyncing) {
            this._reportSync({
                state: 'busy',
                text: { key: 'sync.status.syncing', fallback: 'Syncing' },
                progress: 'unknown',
                actions: this._syncEventActions('syncing'),
            });
            return;
        }

        const synced = { key: 'sync.status.synced', fallback: 'Synced' };
        // The poll that follows keeps this confirmation, so the row carries its own
        // actions: without them "Sync now" is gone until the next regular poll.
        const actions = this._syncEventActions('synced');
        this._reportSync({ state: 'success', text: synced, actions, settle: { state: 'ready', text: synced, actions } });

        // Refresh dashboard data to show updated counts
        if (this.currentView === 'dashboard') {
            this._scheduleDashboardRefresh();
        }

        // Also refresh sync status for hybrid mode
        this.checkSyncStatus().catch(err => console.error('Error checking sync status:', err));
    }

    /** Refresh dashboard and peer status once for a burst of cycle events. */
    handleSyncDeltaCompleted(data) {
        console.log('Delta-sync completed:', data);
        // The event is sent per peer, but the island shows one state for the whole
        // source: one peer finishing must not paper over another peer's error or its
        // non-synced state, so the confirmation is skipped while the source is red, and
        // it settles to the peers' combined state rather than a blanket "Synced"
        // (#2003).
        if (data?.success) {
            const current = this.statusIsland?.get?.('delta-sync') || null;
            const peers = this._deltaSyncPeers || [];
            const peerFailing = peers.some((peer) => peer?.health === 'error');
            if (current?.state !== 'error' && !peerFailing) {
                this.statusIsland?.report('delta-sync', {
                    state: 'success',
                    label: { key: 'sync.deltaSync', fallback: 'Delta sync' },
                    text: { key: 'island.deltaSync.completed', fallback: 'Delta sync finished' },
                    settle: this._deltaSyncSettle(peers),
                });
            }
        }
        this._scheduleDashboardRefresh();
    }

    /** What a confirmation becomes after five seconds: the peers' combined state. */
    _deltaSyncSettle(peers) {
        const entry = peers.length
            ? this._deltaSyncIslandEntry(peers, false)
            : { text: { key: 'sync.status.synced', fallback: 'Synced' } };
        return { state: 'ready', text: entry.text };
    }

    /**
     * Runs the server announced and has not ended yet, by run_id, oldest first (#2011).
     * Runs can overlap (a scheduled one and one started by hand), so the island shows
     * the newest, and the end of one run cannot clear another that is still going.
     */
    _consolidationRuns() {
        this._activeConsolidations ??= new Map();
        return this._activeConsolidations;
    }

    /**
     * A fresh stream cannot tell which tracked runs are still going (#2011): forget
     * them, so a run that ended unseen does not stay busy. A run that is still going
     * comes back with its next phase or its completion.
     */
    _forgetConsolidationRuns() {
        const runs = this._consolidationRuns();
        if (runs.size === 0) return;
        runs.clear();
        const shown = this.statusIsland?.get?.('consolidation');
        if (shown?.state === 'busy') {
            this.statusIsland.clear?.('consolidation');
        } else if (shown?.state === 'error' && shown.settle) {
            // Closing the failure must not reveal a run that may have ended.
            this.statusIsland.report('consolidation', {
                state: 'error', label: shown.label, text: shown.text, dismissible: shown.dismissible,
            });
        }
    }

    /** A run started: the island shows it as busy, without a percentage. */
    handleConsolidationStarted(data) {
        if (!data?.run_id) return;
        const runs = this._consolidationRuns();
        runs.delete(data.run_id);
        runs.set(data.run_id, { horizon: data.time_horizon, phase: null });
        this._reportConsolidationRunning();
    }

    /** A phase started. A dashboard opened mid-run learns of the run here. */
    handleConsolidationPhase(data) {
        if (!data?.run_id) return;
        const runs = this._consolidationRuns();
        const run = runs.get(data.run_id);
        if (run) run.phase = data.phase;
        else runs.set(data.run_id, { horizon: data.time_horizon, phase: data.phase });
        this._reportConsolidationRunning();
    }

    /** The island entry for the newest run still going, or null when none is. */
    _consolidationBusyEntry() {
        const run = [...this._consolidationRuns().values()].pop();
        if (!run) return null;
        const vars = { horizon: run.horizon };
        const phaseText = Object.hasOwn(MemoryDashboard.CONSOLIDATION_PHASE_TEXT, run.phase)
            ? MemoryDashboard.CONSOLIDATION_PHASE_TEXT[run.phase]
            : null;
        return {
            state: 'busy',
            label: { key: 'island.source.consolidation', fallback: 'Consolidation' },
            text: phaseText
                ? { key: `island.consolidation.phase.${run.phase}`, fallback: phaseText, vars }
                : { key: 'island.consolidation.running', fallback: 'Running ({horizon})', vars },
            // Phases differ too much in cost for a percentage to be true.
            progress: 'unknown',
        };
    }

    /**
     * Show the running run. A failure the reader has not closed stays in front, and
     * closing it reveals the run that is still going.
     */
    _reportConsolidationRunning() {
        const running = this._consolidationBusyEntry();
        if (!running || !this.statusIsland) return;
        const shown = this.statusIsland.get?.('consolidation');
        if (shown?.state === 'error') {
            this.statusIsland.report('consolidation', {
                state: 'error', label: shown.label, text: shown.text, dismissible: shown.dismissible, settle: running,
            });
            return;
        }
        this.statusIsland.report('consolidation', running);
    }

    /**
     * Handle the end of a run: a confirmation that goes after a few seconds, or a
     * failure that stays until the reader closes it or the next run ends. While
     * another run is still going, its busy state stays: a success only refreshes the
     * numbers, and a failure is shown in front of it.
     */
    handleConsolidationCompleted(data) {
        const vars = { horizon: data.time_horizon };
        const label = { key: 'island.source.consolidation', fallback: 'Consolidation' };
        if (data.run_id) this._consolidationRuns().delete(data.run_id);
        const running = this._consolidationBusyEntry();
        if (running) {
            if (data.success) {
                this._reportConsolidationRunning();
            } else {
                this.statusIsland?.report('consolidation', {
                    state: 'error',
                    label,
                    text: { key: 'island.consolidation.failed', fallback: 'Failed ({horizon})', vars },
                    dismissible: true,
                    settle: running,
                });
            }
            this._scheduleDashboardRefresh();
            return;
        }
        if (data.success) {
            this.statusIsland?.report('consolidation', {
                state: 'success',
                label,
                text: { key: 'island.consolidation.completed', fallback: 'Finished ({horizon})', vars },
            });
        } else {
            this.statusIsland?.report('consolidation', {
                state: 'error',
                label,
                text: { key: 'island.consolidation.failed', fallback: 'Failed ({horizon})', vars },
                dismissible: true,
            });
        }
        this._scheduleDashboardRefresh();
    }

    /**
     * Refresh dashboard widgets after accumulating real-time events (issue #1557).
     *
     * Multiple SSE events arriving in quick succession (e.g. one delta-sync
     * cycle touching several peers, or a store/delete burst) collapse into a
     * single refresh within ~1s of the first event, instead of one refetch each.
     */
    _scheduleDashboardRefresh(delayMs = 1000) {
        if (this._dashboardRefreshTimer) {
            return; // a refresh is already pending; it will pick up this event too
        }
        this._dashboardRefreshTimer = setTimeout(async () => {
            this._dashboardRefreshTimer = null;
            if (document.hidden) return;
            if (this._dashboardRefreshInFlight) {
                this._scheduleDashboardRefresh(delayMs);
                return;
            }
            this._dashboardRefreshInFlight = true;
            try {
                await Promise.all([
                    this.checkSyncStatus(),
                    this.currentView === 'dashboard' ? this.loadDashboardData({ silent: true }) : Promise.resolve()
                ]);
            } catch (error) {
                console.error('Error refreshing live data:', error);
            } finally {
                this._dashboardRefreshInFlight = false;
            }
        }, delayMs);
    }

    /**
     * Stop any pending dashboard refresh / countdown tickers (called on destroy).
     */
    stopLiveRefresh() {
        if (this._dashboardRefreshTimer) {
            clearTimeout(this._dashboardRefreshTimer);
            this._dashboardRefreshTimer = null;
        }
        clearInterval(this._dashboardRefreshInterval);
        this._dashboardRefreshInterval = null;
        this._stopSyncCountdown();
    }

    /**
     * Load application version from the authenticated /health/detailed endpoint.
     * Note: /health is intentionally minimal since v10.21.0 (GHSA-73hc-m4hx-79pj)
     * and no longer exposes version information without authentication.
     */
    async loadVersion() {
        try {
            const healthResponse = await this.apiCall('/health/detailed');
            const versionBadge = document.getElementById('versionBadge');
            if (versionBadge && healthResponse.version) {
                versionBadge.textContent = `v${healthResponse.version}`;
                // A version number is not translated. Drop data-i18n so a later
                // language switch does not overwrite it with "Loading...".
                versionBadge.removeAttribute('data-i18n');
            }
        } catch (error) {
            console.error('Error loading version:', error);
            const versionBadge = document.getElementById('versionBadge');
            if (versionBadge) {
                versionBadge.textContent = 'v?.?.?';
                versionBadge.removeAttribute('data-i18n');
            }
        }
    }

    /**
     * Load valid memory types from API and populate type selects/dropdowns
     */
    async loadMemoryTypes() {
        try {
            const types = await this.apiCall('/types');
            if (!Array.isArray(types)) return;

            // Populate typeFilter (search filter) - keep "All types" option
            const typeFilter = document.getElementById('typeFilter');
            if (typeFilter) {
                const selected = typeFilter.value;
                const allOpt = document.createElement('option');
                allOpt.value = '';
                allOpt.dataset.i18n = 'search.filters.type.all';
                allOpt.textContent = this.t('search.filters.type.all', 'All types');
                const typeOpts = types.map(t => {
                    const opt = document.createElement('option');
                    opt.value = t;
                    opt.textContent = t;
                    return opt;
                });
                typeFilter.replaceChildren(allOpt, ...typeOpts);
                // Keep the user's type filter. If that type was just removed, the filter
                // falls back to "All types" and the search reruns so results and badge match.
                if (types.includes(selected)) {
                    typeFilter.value = selected;
                } else if (selected) {
                    typeFilter.dispatchEvent(new Event('change'));
                }
            }

            // Populate all memoryType selects (document upload + add memory modal)
            document.querySelectorAll('select.memory-type-select, select#uploadMemoryType, select#memoryType').forEach(select => {
                const currentValue = select.value;
                const opts = types.map(t => {
                    const opt = document.createElement('option');
                    opt.value = t;
                    opt.textContent = t;
                    return opt;
                });
                select.replaceChildren(...opts);
                if (types.includes(currentValue)) select.value = currentValue;
            });
        } catch (error) {
            console.warn('Failed to load memory types:', error);
        }
    }

    /**
     * Load initial dashboard data
     */
    async loadDashboardData({ silent = false } = {}) {
        // The consolidation card shows its own load error, so it loads beside the rest.
        const consolidationRuns = this.loadConsolidationRuns();
        try {
            // Load recent memories for dashboard display
            const memoriesResponse = await this.apiCall('/memories?page=1&page_size=100');
            if (memoriesResponse.memories) {
                this.memories = memoriesResponse.memories;
                this.renderRecentMemories(memoriesResponse.memories);
            }

            // Load basic statistics
            const statsResponse = await this.apiCall('/health/detailed');
            if (statsResponse.storage) {
                this.updateDashboardStats(statsResponse.storage);
            }
        } catch (error) {
            console.error('Error loading dashboard data:', error);
            if (!silent) this.showToast(this.t('toast.loadDashboardFail', 'Failed to load dashboard data'), 'error');
        }
        await consolidationRuns;
    }

    /**
     * Load browse view data (tags)
     */
    async loadBrowseData() {
        try {
            // Load tags with counts from the dedicated endpoint
            const tagsResponse = await this.apiCall('/tags');
            if (tagsResponse.tags) {
                this.tags = tagsResponse.tags;
                this.renderTagsCloud();
            }
        } catch (error) {
            console.error('Error loading browse data:', error);
            this.showToast(this.t('toast.loadBrowseFail', 'Failed to load browse data'), 'error');
        }
    }

    /**
     * Load documents view data
     */
    async loadDocumentsData() {
        try {
            // Load upload history
            await this.loadUploadHistory();
            // Setup document upload event listeners
            this.setupDocumentsEventListeners();
        } catch (error) {
            console.error('Error loading documents data:', error);
            this.showToast(this.t('toast.loadDocumentsFail', 'Failed to load documents data'), 'error');
        }
    }

    /**
     * Load upload history from API
     */
    async loadUploadHistory() {
        console.log('Loading upload history...');
        try {
            const historyResponse = await this.apiCall('/documents/history');
            console.log('Upload history response:', historyResponse);
            if (historyResponse.uploads) {
                this.renderUploadHistory(historyResponse.uploads);
            } else {
                console.warn('No uploads property in response');
                this.renderUploadHistory([]);
            }
        } catch (error) {
            console.error('Error loading upload history:', error);
            // Show a message in the history container instead of just logging
            const historyContainer = document.getElementById('uploadHistory');
            if (historyContainer) {
                historyContainer.innerHTML = `<p style="text-align: center; color: var(--error);">${this.escapeHtml(this.t('documents.uploadHistoryError', 'Failed to load upload history. Please check the console for details.'))}</p>`;
            }
        }
    }

    /**
     * Render upload history
     */
    renderUploadHistory(uploads) {
        const historyContainer = document.getElementById('uploadHistory');
        if (!historyContainer) return;

        if (uploads.length === 0) {
            historyContainer.innerHTML = `<p style="text-align: center; color: var(--neutral-500);" data-i18n="documents.noUploads">${this.escapeHtml(this.t('documents.noUploads', 'No uploads yet'))}</p>`;
            return;
        }

        const historyHtml = uploads.map(upload => {
        const statusClass = upload.status.toLowerCase();
        const statusText = upload.status.charAt(0).toUpperCase() + upload.status.slice(1);
        const progressPercent = upload.progress || 0;
        const hasMemories = upload.chunks_stored > 0;

        return `
        <div class="upload-item ${statusClass}" data-upload-id="${upload.upload_id}" data-filename="${this.escapeHtml(upload.filename)}">
        <div class="upload-info">
        <div class="upload-filename">${this.escapeHtml(upload.filename)}</div>
                        <div class="upload-meta">
                            ${upload.chunks_stored || 0} chunks stored •
                            ${(upload.file_size / 1024).toFixed(1)} KB •
                            ${new Date(upload.created_at).toLocaleString()}
                        </div>
                        ${upload.status === 'processing' ? `
                            <div class="progress-bar">
                                <div class="progress-fill" style="width: ${progressPercent}%"></div>
                            </div>
                        ` : ''}
                    </div>
                    <div class="upload-actions-container">
                        <div class="upload-status ${statusClass}">
                            <span>${statusText}</span>
                            ${upload.errors && upload.errors.length > 0 ? `
                                <span class="upload-error-count" title="${this.escapeHtml(upload.errors.join('; '))}">${this.escapeHtml(this.t('documents.uploadErrorCount', 'Errors: {count}', { count: upload.errors.length }))}</span>
                            ` : ''}
                        </div>
                        ${upload.status === 'completed' && hasMemories ? `
                            <div class="upload-actions">
                                <button class="btn-icon btn-view-memory"
                                title="${this.escapeHtml(this.t('documents.viewChunksTip', 'View memory chunks'))}"
                                data-i18n-title="documents.viewChunksTip">
                                    <svg width="16" height="16" fill="currentColor" viewBox="0 0 24 24">
                                        <path d="M12 4.5C7 4.5 2.73 7.61 1 12c1.73 4.39 6 7.5 11 7.5s9.27-3.11 11-7.5c-1.73-4.39-6-7.5-11-7.5zM12 17c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5zm0-8c-1.66 0-3 1.34-3 3s1.34 3 3 3 3-1.34 3-3-1.34-3-3-3z"/>
                                    </svg>
                                    <span data-i18n="documents.view">${this.escapeHtml(this.t('documents.view', 'View'))}</span>
                                </button>
                                <button class="btn-icon btn-remove"
                                title="${this.escapeHtml(this.t('documents.removeWithMemoriesTip', 'Remove document and memories'))}"
                                data-i18n-title="documents.removeWithMemoriesTip">
                                    <svg width="16" height="16" fill="currentColor" viewBox="0 0 24 24">
                                        <path d="M6 19c0 1.1.9 2 2 2h8c1.1 0 2-.9 2-2V7H6v12zM19 4h-3.5l-1-1h-5l-1 1H5v2h14V4z"/>
                                    </svg>
                                    <span data-i18n="documents.remove">${this.escapeHtml(this.t('documents.remove', 'Remove'))}</span>
                                </button>
                            </div>
                        ` : ''}
                    </div>
                </div>
            `;
        }).join('');

        historyContainer.innerHTML = historyHtml;
        // A re-render during a removal rebuilds these buttons; keep the ones that
        // are on screen now disabled and reachable from the finally block.
        historyContainer.querySelectorAll('.upload-item').forEach((item) => {
            this._trackRemovalButton(item.dataset.uploadId, item.querySelector('.btn-remove'));
        });
    }

    /**
     * Setup event listeners for documents view
     */
    setupDocumentsEventListeners() {
        // Prevent duplicate event listener setup
        if (this.documentsListenersSetup) {
            console.log('Document listeners already set up, skipping...');
            return;
        }

        const dropZone = document.getElementById('dropZone');
        if (dropZone) {
            // Selection and upload replace the button and input inside the drop zone.
            dropZone.addEventListener('click', (e) => {
                if (e.target.closest('#fileSelectBtn')) {
                    dropZone.querySelector('#fileInput')?.click();
                }
            });

            dropZone.addEventListener('change', (e) => {
                if (e.target.id === 'fileInput') {
                    this.handleFileSelection(e.target.files);
                }
            });

            dropZone.addEventListener('dragover', (e) => {
                e.preventDefault();
                dropZone.classList.add('drag-over');
            });

            dropZone.addEventListener('dragleave', (e) => {
                e.preventDefault();
                dropZone.classList.remove('drag-over');
            });

            dropZone.addEventListener('drop', (e) => {
                e.preventDefault();
                dropZone.classList.remove('drag-over');
                const files = e.dataTransfer.files;
                this.handleFileSelection(files);
            });
        }

        // Configuration controls - cache for performance
        this.chunkSizeInput = document.getElementById('chunkSize');
        this.chunkOverlapInput = document.getElementById('chunkOverlap');
        this.memoryTypeInput = document.getElementById('uploadMemoryType');
        const chunkSizeValue = document.getElementById('chunkSizeValue');
        const chunkOverlapValue = document.getElementById('chunkOverlapValue');

        if (this.chunkSizeInput && chunkSizeValue) {
            this.chunkSizeInput.addEventListener('input', (e) => {
                chunkSizeValue.textContent = e.target.value;
                this.updateUploadButton();
            });
        }

        // Chunking help info icon
        const infoIcon = document.querySelector('.info-icon-chunk');
        if (infoIcon) {
            infoIcon.addEventListener('click', () => {
                this.toggleChunkingHelp();
            });
        }

        // Overlap help info icon
        const overlapInfoIcon = document.querySelector('.info-icon-overlap');
        if (overlapInfoIcon) {
            overlapInfoIcon.addEventListener('click', () => {
                this.toggleOverlapHelp();
            });
        }

        // Processing mode help info icon
        const processingModeInfoIcon = document.querySelector('.info-icon-processing');
        if (processingModeInfoIcon) {
            processingModeInfoIcon.addEventListener('click', () => {
                this.toggleProcessingModeHelp();
            });
        }

        if (this.chunkOverlapInput && chunkOverlapValue) {
            this.chunkOverlapInput.addEventListener('input', (e) => {
                chunkOverlapValue.textContent = e.target.value;
                this.updateUploadButton();
            });
        }

        // Processing mode toggle buttons - cache for performance
        this.batchModeBtn = document.getElementById('batchModeBtn');
        this.individualModeBtn = document.getElementById('individualModeBtn');
        this.modeDescription = document.getElementById('modeDescription');

        if (this.batchModeBtn) {
            this.batchModeBtn.addEventListener('click', () => {
                this.setProcessingMode('batch');
            });
        }

        if (this.individualModeBtn) {
            this.individualModeBtn.addEventListener('click', () => {
                this.setProcessingMode('individual');
            });
        }

        // Upload button
        const uploadBtn = document.getElementById('uploadBtn');
        if (uploadBtn) {
            uploadBtn.addEventListener('click', () => {
                this.handleDocumentUpload();
            });
        }

        // Add event listeners for buttons with data-action attribute
        document.querySelectorAll('[data-action]').forEach(button => {
            button.addEventListener('click', (e) => {
                const action = e.currentTarget.dataset.action;
                if (this[action] && typeof this[action] === 'function') {
                    this[action]();
                }
            });
        });

        // Sync buttons event listeners are attached in checkSyncStatus()
        // after buttons are confirmed to be accessible in the DOM

        // Document search button
        const docSearchBtn = document.getElementById('docSearchBtn');
        const docSearchInput = document.getElementById('docSearchInput');
        if (docSearchBtn && docSearchInput) {
            docSearchBtn.addEventListener('click', () => {
                const query = docSearchInput.value.trim();
                if (query) {
                    this.searchDocumentContent(query);
                } else {
                    this.showToast(this.t('toast.enterSearch', 'Please enter a search query'), 'warning');
                }
            });

            // Enter key to search
            docSearchInput.addEventListener('keypress', (e) => {
                if (e.key === 'Enter') {
                    const query = docSearchInput.value.trim();
                    if (query) {
                        this.searchDocumentContent(query);
                    }
                }
            });
        }

        // Upload history action buttons (event delegation)
        const uploadHistory = document.getElementById('uploadHistory');
        if (uploadHistory) {
            uploadHistory.addEventListener('click', (e) => {
                const button = e.target.closest('.btn-view-memory, .btn-remove');
                if (!button) return;

                const uploadItem = button.closest('.upload-item');
                const uploadId = uploadItem?.dataset.uploadId;
                const filename = uploadItem?.dataset.filename;

                if (!uploadId) return;

                if (button.classList.contains('btn-view-memory')) {
                    this.viewDocumentMemory(uploadId);
                } else if (button.classList.contains('btn-remove')) {
                    this.removeDocument(uploadId, filename, button);
                }
            });
        }

        // Close modal when clicking outside
        const memoryViewerModal = document.getElementById('memoryViewerModal');
        if (memoryViewerModal) {
            memoryViewerModal.addEventListener('click', (e) => {
                if (e.target === memoryViewerModal) {
                    this.closeMemoryViewer();
                }
            });
        }

        // Mark listeners as set up to prevent duplicates
        this.documentsListenersSetup = true;
        console.log('Document listeners setup complete');
    }

    /**
     * Handle file selection from input or drag-drop
     */
    handleFileSelection(files) {
        if (!files || files.length === 0) return;

        this.selectedFiles = Array.from(files);
        this.updateUploadButton();

        // Show file preview in drop zone
        const dropZone = document.getElementById('dropZone');
        if (dropZone) {
            const fileNames = this.selectedFiles.map(f => this.escapeHtml(f.name)).join(', ');
            const content = dropZone.querySelector('.drop-zone-content');
            if (content) {
                content.innerHTML = `
                    <svg width="48" height="48" fill="currentColor" viewBox="0 0 24 24">
                        <path d="M14,2H6A2,2 0 0,0 4,4V20A2,2 0 0,0 6,22H18A2,2 0 0,0 20,20V8L14,2M18,20H6V4H13V9H18V20Z"/>
                    </svg>
                    <h3>${files.length} file${files.length > 1 ? 's' : ''} selected</h3>
                    <p>${fileNames}</p>
                    <input type="file" id="fileInput" multiple accept=".pdf,.docx,.pptx,.txt,.md,.json" style="display: none;">
                `;
            }
        }
    }

    /**
     * Update upload button state based on selections
     */
    updateUploadButton() {
        const uploadBtn = document.getElementById('uploadBtn');
        const hasFiles = this.selectedFiles && this.selectedFiles.length > 0;

        if (uploadBtn) {
            uploadBtn.disabled = !hasFiles || this._uploading;
        }
        // Only the label: writing to the button would erase its icon (#2219).
        const uploadLabel = document.getElementById('uploadBtnLabel');
        if (uploadLabel) {
            uploadLabel.textContent = hasFiles ?
                `Upload & Ingest ${this.selectedFiles.length} file${this.selectedFiles.length > 1 ? 's' : ''}` :
                'Upload & Ingest';
        }

        // Show/hide processing mode section based on file count
        const processingModeSection = document.getElementById('processingModeSection');
        if (processingModeSection) {
            processingModeSection.style.display = (hasFiles && this.selectedFiles.length > 1) ? 'block' : 'none';
        }
    }

    /**
     * Set processing mode (batch or individual)
     */
    setProcessingMode(mode) {
        this.processingMode = mode;

        // Update button states (using cached DOM elements)
        if (this.batchModeBtn) {
            this.batchModeBtn.classList.toggle('active', mode === 'batch');
        }
        if (this.individualModeBtn) {
            this.individualModeBtn.classList.toggle('active', mode === 'individual');
        }
        if (this.modeDescription) {
            this.modeDescription.innerHTML = mode === 'batch'
                ? `<small data-i18n="documents.modeDescription">${this.escapeHtml(this.t('documents.modeDescription', 'All selected files will be processed together with the same tags.'))}</small>`
                : `<small data-i18n="documents.modeDescriptionIndividual">${this.escapeHtml(this.t('documents.modeDescriptionIndividual', 'Each file will be processed individually with the same tags.'))}</small>`;
        }

        console.log(`Processing mode set to: ${mode}`);
    }

    /**
     * Handle document upload
     */
    async handleDocumentUpload() {
        if (!this.selectedFiles || this.selectedFiles.length === 0) {
            this.showToast(this.t('toast.noFiles', 'No files selected'), 'error');
            return;
        }
        // The upload button is disabled while the request runs; this also covers a second trigger.
        if (this._uploading) return;

        const tags = document.getElementById('docTags')?.value || '';
        const chunkSize = this.chunkSizeInput?.value || 1000;
        const chunkOverlap = this.chunkOverlapInput?.value || 200;
        const memoryType = this.memoryTypeInput?.value || 'document';

        this._clearOperationError('upload-batch');
        // An explicit retry can switch modes; clear only the selected files.
        for (const file of this.selectedFiles) {
            this._clearOperationError(`upload-request-${JSON.stringify([file.name, file.size, file.lastModified])}`);
        }
        this._uploading = true;
        const uploadBtn = document.getElementById('uploadBtn');
        if (uploadBtn) uploadBtn.disabled = true;
        // No page overlay: the island shows the transfer, then each import by its own row.
        this.statusIsland?.report('upload-batch', {
            state: 'busy',
            progress: 'unknown',
            label: { key: 'nav.documents', fallback: 'Documents' },
            text: { key: 'island.upload.processing', fallback: 'Importing' },
        });
        try {
            if (this.selectedFiles.length === 1 || this.processingMode === 'individual') {
                // Individual file processing (single file or individual mode for multiple files)
                for (let i = 0; i < this.selectedFiles.length; i++) {
                    const file = this.selectedFiles[i];
                    const source = `upload-request-${JSON.stringify([file.name, file.size, file.lastModified])}`;
                    try {
                        await this.uploadSingleDocument(file, {
                            tags,
                            chunk_size: parseInt(chunkSize),
                            chunk_overlap: parseInt(chunkOverlap),
                            memory_type: memoryType
                        });

                        // Small delay between individual uploads to avoid overwhelming the server
                        if (i < this.selectedFiles.length - 1) {
                            await new Promise(resolve => setTimeout(resolve, this.constructor.INDIVIDUAL_UPLOAD_DELAY));
                        }
                    } catch (error) {
                        console.error(`Failed to upload ${file.name}:`, error);
                        this._reportOperationError(source, {
                            key: 'toast.uploadFileFail',
                            fallback: 'Failed to upload {name}: {message}',
                            vars: { name: file.name, message: error.message },
                        }, { fallback: file.name });
                        // Continue with remaining files
                    }
                }
            } else {
                // Batch upload
                await this.uploadBatchDocuments(this.selectedFiles, {
                    tags,
                    chunk_size: parseInt(chunkSize),
                    chunk_overlap: parseInt(chunkOverlap),
                    memory_type: memoryType
                });
            }

            this.statusIsland?.clear('upload-batch');

            // Clear selection and reload history
            this.selectedFiles = [];
            await this.loadUploadHistory();

            // Reset drop zone
            const dropZone = document.getElementById('dropZone');
            if (dropZone) {
                const content = dropZone.querySelector('.drop-zone-content');
                if (content) {
                    content.innerHTML = `
                        <svg width="48" height="48" fill="currentColor" viewBox="0 0 24 24">
                            <path d="M14,2H6A2,2 0 0,0 4,4V20A2,2 0 0,0 6,22H18A2,2 0 0,0 20,20V8L14,2M18,20H6V4H13V9H18V20Z"/>
                        </svg>
                        <h3 data-i18n="documents.dropTitle">${this.escapeHtml(this.t('documents.dropTitle', 'Drag & drop files here'))}</h3>
                        <p data-i18n-html="documents.dropSubtitle">${this.t('documents.dropSubtitle', 'or <button id="fileSelectBtn" class="link-button">browse to select files</button>')}</p>
                        <p class="supported-formats" data-i18n="documents.supported">${this.escapeHtml(this.t('documents.supported', 'Supported formats: PDF, DOCX, PPTX, TXT, MD, JSON'))}</p>
                        <input type="file" id="fileInput" multiple accept=".pdf,.docx,.pptx,.txt,.md,.json" style="display: none;">
                    `;
                }
            }

        } catch (error) {
            console.error('Upload error:', error);
            this._reportOperationError('upload-batch', {
                key: 'toast.uploadFailed', fallback: 'Upload failed: {message}', vars: { message: error.message },
            }, { key: 'nav.documents', fallback: 'Documents' });
        } finally {
            this._uploading = false;
            this.updateUploadButton();
        }
    }

    /**
     * Upload single document
     */
    async uploadSingleDocument(file, config) {
        console.log(`Uploading file: ${file.name}, size: ${file.size} bytes`);
        const formData = new FormData();
        formData.append('file', file);
        formData.append('tags', config.tags);
        formData.append('chunk_size', config.chunk_size.toString());
        formData.append('chunk_overlap', config.chunk_overlap.toString());
        formData.append('memory_type', config.memory_type);

        const headers = {};
        if (this.authState.apiKey) {
            headers['X-API-Key'] = this.authState.apiKey;
        } else if (this.authState.oauthToken) {
            headers['Authorization'] = `Bearer ${this.authState.oauthToken}`;
        }

        const response = await fetch(`${this.apiBase}/documents/upload`, {
            method: 'POST',
            headers: headers,
            body: formData
        });

        console.log(`Upload response status: ${response.status}`);

        if (!response.ok) {
            let errorMessage = this.t('documents.uploadStatusError', 'Upload failed with status {status}', { status: response.status });
            try {
                const error = await response.json();
                console.error('Upload error details:', error);
                errorMessage = error.detail || error.message || errorMessage;
            } catch (e) {
                console.error('Could not parse error response:', e);
                try {
                    const errorText = await response.text();
                    console.error('Error response text:', errorText);
                    errorMessage = errorText || errorMessage;
                } catch (e2) {
                    console.error('Could not read error response:', e2);
                }
            }
            throw new Error(errorMessage);
        }

        const result = await response.json();
        console.log('Upload result:', result);
        this.showToast(this.t('toast.uploadStartedSingle', 'Upload started for {name}', { name: file.name }), 'success');

        // Monitor progress if we have an upload ID
        if (result.upload_id) {
            this.monitorUploadProgress(result.upload_id);
        }

        return result;
    }

    /**
     * Upload batch documents
     */
    async uploadBatchDocuments(files, config) {
        const formData = new FormData();
        files.forEach(file => {
            formData.append('files', file);
        });
        formData.append('tags', config.tags);
        formData.append('chunk_size', config.chunk_size.toString());
        formData.append('chunk_overlap', config.chunk_overlap.toString());
        formData.append('memory_type', config.memory_type);

        const headers = {};
        if (this.authState.apiKey) {
            headers['X-API-Key'] = this.authState.apiKey;
        } else if (this.authState.oauthToken) {
            headers['Authorization'] = `Bearer ${this.authState.oauthToken}`;
        }

        const response = await fetch(`${this.apiBase}/documents/batch-upload`, {
            method: 'POST',
            headers: headers,
            body: formData
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || this.t('documents.batchUploadFailed', 'Batch upload failed'));
        }

        const result = await response.json();
        this.showToast(
            this.t('toast.uploadStartedBatch', 'Batch upload started for {count} files', { count: files.length }),
            'success'
        );

        // Monitor progress if we have an upload ID
        if (result.upload_id) {
            this.monitorUploadProgress(result.upload_id);
        }

        return result;
    }

    /**
     * Monitor upload progress by polling status endpoint
     */
    monitorUploadProgress(uploadId) {
        const pollStatus = async () => {
            try {
                const statusResponse = await this.apiCall(`/documents/status/${uploadId}`);
                this._reportUpload(uploadId, statusResponse);
                this.updateUploadProgress(uploadId, statusResponse);

                // Only an end state stops the poll: a batch reaches 100% before it is
                // marked completed, and the island has to see that answer.
                if (statusResponse.status === 'completed' || statusResponse.status === 'failed') {
                    // Imports send no memory_stored event, so the dashboard has to be
                    // told. A failed batch may still have stored some of its files.
                    this.loadUploadHistory();
                    this._scheduleDashboardRefresh();
                } else {
                    // Continue polling
                    setTimeout(pollStatus, 2000); // Poll every 2 seconds
                }
            } catch (error) {
                // If polling fails, try again with longer interval. The island keeps
                // the last answer: one failed poll is not a failed import.
                setTimeout(pollStatus, 5000);
            }
        };

        // Start polling after a short delay
        setTimeout(pollStatus, 1000);
    }

    /**
     * Update upload progress display
     */
    updateUploadProgress(uploadId, statusData) {
        // Find the upload item in history and update it
        const historyContainer = document.getElementById('uploadHistory');
        if (!historyContainer) return;

        const uploadItems = historyContainer.querySelectorAll('.upload-item');
        uploadItems.forEach(item => {
            const filename = item.querySelector('.upload-filename');
            if (filename && filename.textContent.includes(uploadId)) {
                // This is a simplified update - in practice you'd match by upload ID
                this.loadUploadHistory(); // For now, just refresh the entire history
            }
        });
    }

    /**
     * Report one document import to the status island as its own row, named after
     * the file, so it stays visible from every tab and parallel imports do not merge.
     */
    _reportUpload(uploadId, upload) {
        if (!this.statusIsland || !upload) return;
        // A file name is not translated, so the label has no catalog key.
        const label = { fallback: upload.filename || String(uploadId) };
        const reason = Array.isArray(upload.errors) && upload.errors.length ? String(upload.errors[0]) : '';
        let entry;
        switch (upload.status) {
            case 'queued':
                entry = { state: 'busy', progress: 'unknown', text: { key: 'island.upload.queued', fallback: 'Waiting to start' } };
                break;
            case 'processing':
                entry = { state: 'busy', progress: upload.progress, text: { key: 'island.upload.processing', fallback: 'Importing' } };
                break;
            case 'completed':
                if (reason) {
                    // A batch is "completed" once any chunk was stored, even when other
                    // chunks or files failed. That must stay until the reader closes it.
                    entry = {
                        state: 'error',
                        dismissible: true,
                        text: { key: 'island.upload.partial', fallback: 'Imported with errors: {error}', vars: { error: reason } },
                    };
                    break;
                }
                // No settle: the row leaves by itself after its confirmation.
                entry = { state: 'success', text: { key: 'island.upload.completed', fallback: 'Imported' } };
                break;
            case 'failed': {
                entry = {
                    state: 'error',
                    dismissible: true,
                    // The server's own message; without one, a catalog text.
                    text: reason ? { fallback: reason } : { key: 'island.upload.failed', fallback: 'Import failed' },
                };
                break;
            }
            default:
                return;
        }
        this.statusIsland.report(`upload-${uploadId}`, { ...entry, label });
    }

    /** Report hybrid sync to the status island as one source, named in its panel. */
    _reportSync(entry) {
        this.statusIsland?.report('sync', { ...entry, label: { key: 'island.source.sync', fallback: 'Cloud sync' } });
    }

    /**
     * Map a GET /sync/status answer to the status island. The poll runs every ten
     * seconds and after every progress event, so it must not undo what the SSE events
     * reported: a running sync keeps its percentage, and a confirmation keeps its time.
     * Only an error gets through.
     */
    _reportSyncStatus(syncStatus) {
        if (!this.statusIsland) return;
        const current = this.statusIsland.get?.('sync') || null;
        if (!syncStatus.is_hybrid) {
            if (current) this.statusIsland.clear('sync');
            return;
        }
        const entry = this._syncIslandEntry(syncStatus);
        // An explicit paused/stopped answer must replace a running row at once:
        // the progress guard otherwise keeps it for up to a minute and hides Resume.
        const paused = syncStatus.is_paused || !syncStatus.is_running;
        if (entry.state !== 'error' && !paused) {
            if (this._syncProgressRunning(current)) {
                // The percentage stays, but after a resume the row must offer Pause again.
                this._reportSync({ state: 'busy', text: current.text, progress: current.progress, actions: [this._syncPauseAction()] });
                return;
            }
            if (current?.state === 'success' && entry.state === 'ready') return;
        }
        this._reportSync(entry);
    }

    /**
     * The actions for a row an SSE event writes. The events carry no status, so the
     * last poll answer decides between pause and resume; its `status` is from before
     * the event and is replaced by what the event says.
     */
    _syncEventActions(status) {
        const last = this._lastSyncStatus;
        return last?.is_hybrid ? this._syncActions({ ...last, status }) : [];
    }

    /**
     * Whether the island shows a sync the progress events still describe. The poll
     * cannot tell: /sync/status says "syncing" only for `actively_syncing`, which the
     * storage never reports, so during a pull it answers "synced" or "pending". A
     * minute without an event (a dropped stream) hands the row back to the poll.
     */
    _syncProgressRunning(current) {
        return current?.state === 'busy' && typeof current.progress === 'number'
            && Date.now() - (this._syncProgressAt || 0) < 60000;
    }

    /**
     * The actions the sync row offers, from the status the poll holds (#2007):
     * pause while a sync runs, resume while paused, "sync now" the rest of the
     * time. They live where the status lives — on the island row — instead of the
     * compact dashboard control, which a node without hybrid sync never saw anyway.
     */
    _syncActions(syncStatus) {
        if (syncStatus.is_paused || !syncStatus.is_running) {
            return [{
                id: 'resume',
                label: { key: 'sync.resumeTitle', fallback: 'Resume sync' },
                run: () => this.resumeSync(),
            }];
        }
        // "pending" means queued background uploads; the worker is still running,
        // so Pause is the useful control there too. Only an idle queue gets Sync now.
        if (syncStatus.status === 'syncing' || syncStatus.status === 'pending') {
            return [this._syncPauseAction()];
        }
        return [{
            id: 'sync-now',
            label: { key: 'sync.nowTitle', fallback: 'Sync now' },
            run: () => this.forceSync(),
        }];
    }

    /** Pause rides on the running row; the SSE progress handler reuses it. */
    _syncPauseAction() {
        return {
            id: 'pause',
            label: { key: 'sync.pauseTitle', fallback: 'Pause sync' },
            run: () => this.pauseSync(),
        };
    }

    /** The island entry for a sync status; the poll carries no percentage. */
    _syncIslandEntry(syncStatus) {
        const actions = this._syncActions(syncStatus);
        if (syncStatus.is_paused || !syncStatus.is_running) {
            return { state: 'ready', text: { key: 'sync.status.paused', fallback: 'Paused' }, actions };
        }
        switch (syncStatus.status) {
            case 'syncing':
                return { state: 'busy', progress: 'unknown', text: { key: 'sync.status.syncing', fallback: 'Syncing' }, actions };
            case 'pending':
                return { state: 'ready', text: { key: 'sync.status.pending', fallback: 'Pending' }, actions };
            case 'error':
                return { state: 'error', text: { key: 'sync.status.error', fallback: 'Error' }, actions };
            default:
                return { state: 'ready', text: { key: 'sync.status.synced', fallback: 'Synced' }, actions };
        }
    }

    /**
     * Report the scheduled delta-sync cycles to the status island as their own
     * source, named after the panel they belong to.
     *
     * The island shows one state per source, while the delta-sync panel prints a
     * peer's error line next to the server's own verdict. So the island keys its
     * `error` on `peer.health`, the verdict the server already computed
     * (`_overall_sync_status` in consolidation/scheduler.py): `incomplete` means the
     * memories synced and only the ontology backlog is retried next cycle, so it is
     * not a failure a reader has to act on (#2003).
     *
     * There is no progress and no percentage: the server announces a cycle only once
     * it has ended. A cycle that is still running is shown as "Syncing" rather than
     * as the "Pending" a peer without a first cycle gets, because `last_cycle_at` is
     * reset while a cycle runs and "Pending" would misdescribe it.
     */
    _reportDeltaSyncStatus(delta) {
        if (!this.statusIsland) return;
        const peers = delta?.peers || [];
        if (!delta?.configured || !peers.length) {
            // No peers configured means nothing to report; a source that is gone is cleared.
            this.statusIsland.clear('delta-sync');
            return;
        }
        this._deltaSyncPeers = peers;
        const entry = this._deltaSyncIslandEntry(peers, delta.enabled === false);
        const current = this.statusIsland.get?.('delta-sync') || null;
        // The poll runs every ten seconds and must not replace the confirmation the
        // completed-cycle event reported a moment earlier. Only the plain "Synced"
        // entry is held back: "Incomplete", "Syncing" and "Pending" have to be able to
        // correct a confirmation that a single peer's completion produced (#2003).
        if (entry.state === 'ready' && entry.text.key === 'sync.status.synced' && current?.state === 'success') {
            // Keep the confirmation on screen, but refresh what it will step back to: the
            // settle was computed from the peers of the poll that reported it, which may
            // have caught a cycle still running. Re-reporting the same text updates the
            // settle without restarting the five-second timer (#2003).
            this.statusIsland.report('delta-sync', {
                state: 'success',
                label: current.label || { key: 'sync.deltaSync', fallback: 'Delta sync' },
                text: current.text,
                settle: this._deltaSyncSettle(peers),
            });
            return;
        }
        this.statusIsland.report('delta-sync', {
            ...entry,
            label: { key: 'sync.deltaSync', fallback: 'Delta sync' },
        });
    }

    /** The island entry for the delta-sync peers, in order of what a reader needs first. */
    _deltaSyncIslandEntry(peers, disabled) {
        const failed = peers.find((peer) => peer.health === 'error');
        if (failed) {
            // No dismiss: the next poll would report the same error again a few seconds
            // later, so closing it would only look like it worked (#2003).
            return {
                state: 'error',
                text: {
                    key: 'sync.deltaSync.failed',
                    fallback: 'Delta sync failed with {peer}',
                    vars: { peer: failed.peer_id },
                },
            };
        }
        // Peers configured but the schedule off: no cycle is coming, so "Pending" would
        // wait for something that never runs.
        if (disabled) {
            return { state: 'ready', text: { key: 'sync.status.disabled', fallback: 'Disabled' } };
        }
        if (peers.some((peer) => peer.health === 'syncing')) {
            return { state: 'ready', text: { key: 'sync.status.syncing', fallback: 'Syncing' } };
        }
        if (peers.some((peer) => peer.health === 'incomplete')) {
            return { state: 'ready', text: { key: 'sync.status.incomplete', fallback: 'Incomplete' } };
        }
        // A peer that has not finished a cycle yet is not "synced".
        if (peers.every((peer) => peer.last_cycle_at)) {
            return { state: 'ready', text: { key: 'sync.status.synced', fallback: 'Synced' } };
        }
        return { state: 'ready', text: { key: 'sync.status.pending', fallback: 'Pending' } };
    }

    /**
     * Check hybrid backend sync status
     */
    async checkSyncStatus(force = false) {
        // Skip UI updates during force sync to prevent periodic polling from overwriting the syncing state.
        // An explicit pause/resume must still refresh the row while the force request is in flight.
        if (this._isForceSyncing && !force) {
            return;
        }

        try {
            const syncStatus = await this.apiCall('/sync/status');
            this.updateDeltaSyncStatus(syncStatus.delta_sync);
            this._reportDeltaSyncStatus(syncStatus.delta_sync);
            this._reportSyncStatus(syncStatus);
            // The SSE progress handler rides on this to keep its pause action current.
            this._lastSyncStatus = syncStatus;
        } catch (error) {
            this._stopSyncCountdown();
            console.error('Error checking sync status:', error);
            const deltaControl = document.getElementById('deltaSyncControl');
            if (deltaControl && deltaControl.style.display !== 'none') {
                deltaControl.className = 'sync-control-compact delta-sync-control error';
                document.getElementById('deltaSyncStatus').textContent = this.t('sync.statusUnavailable', 'Status unavailable');
            }

        }
    }

    /**
     * Format time delta in human readable format
     */
    updateDeltaSyncStatus(delta) {
        this._stopSyncCountdown();
        const panel = document.getElementById('deltaSyncControl');
        if (!panel) return;
        panel.style.display = delta?.configured ? 'block' : 'none';
        if (!delta?.configured) return;
        const state = delta.status || 'disabled';
        panel.className = `sync-control-compact delta-sync-control ${state === 'disabled' ? 'paused' : state}`;
        document.getElementById('deltaSyncStatus').textContent = this.t(`sync.status.${state}`, state.charAt(0).toUpperCase() + state.slice(1));
        const next = delta.next_run_at ? new Date(delta.next_run_at) : null;
        const cadence = this.formatDuration(delta.interval_seconds);
        document.getElementById('deltaSyncSchedule').textContent = delta.enabled
            ? this.t('sync.scheduleEveryNext', 'Every {interval} · Next: {time}', { interval: cadence, time: next ? next.toLocaleTimeString() : this.t('sync.notScheduled', 'not scheduled') })
            : this.t('sync.automaticDisabled', 'Automatic sync disabled · Schedule: {schedule}', { schedule: delta.schedule });
        if (delta.enabled && delta.next_run_at) {
            this._startSyncCountdown(delta.next_run_at, this.t('sync.every', 'Every {interval} · ', { interval: cadence }));
        }
        const container = document.getElementById('deltaSyncPeers');
        // Keep the disclosure open across live refreshes, including keyboard focus.
        const openPeers = new Set([...container.querySelectorAll('details[open]')]
            .map(details => details.dataset.peerId));
        const focusedPeer = document.activeElement?.closest('details')?.dataset.peerId;
        container.replaceChildren();
        const text = (parent, tag, value, className, i18nKey) => {
            const el = document.createElement(tag);
            if (className) el.className = className;
            // Static labels carry their key so applyTranslations() re-translates
            // them after a language switch (#1806); dynamic values do not.
            if (i18nKey) el.dataset.i18n = i18nKey;
            el.textContent = value;
            parent.appendChild(el);
            return el;
        };
        const peers = delta.peers || [];
        if (!peers.length) text(container, 'p', this.t('sync.noPeers', 'No peers configured'), 'delta-sync-meta', 'sync.noPeers');
        for (const peer of peers) {
            const row = document.createElement('div');
            row.className = 'delta-sync-peer';
            const heading = document.createElement('div');
            heading.className = 'delta-sync-peer-heading';
            row.appendChild(heading);
            text(heading, 'span', peer.peer_id, 'delta-sync-destination');
            if (peers.length > 1) {
                text(heading, 'span', peer.health || peer.status, 'delta-sync-meta');
            }
            text(row, 'p', peer.url || this.t('sync.urlNotConfigured', 'URL not configured'), 'delta-sync-url');

            const metrics = document.createElement('dl');
            metrics.className = 'delta-sync-metrics';
            row.appendChild(metrics);
            const metric = (label, value, note, labelKey) => {
                const group = document.createElement('div');
                text(group, 'dt', label, undefined, labelKey);
                const result = text(group, 'dd', value);
                text(result, 'span', note, 'delta-sync-meta');
                metrics.appendChild(group);
            };
            metric(this.t('sync.pull', 'Pull'), peer.pull ? String(peer.pull.received ?? this.t('sync.unknown', 'Unknown')) : '—',
                peer.pull ? this.t('sync.pullReceived', 'received · {count} applied', { count: peer.pull.applied }) : this.t('sync.noCycleYet', 'No cycle yet'), 'sync.pull');
            metric(this.t('sync.push', 'Push'), peer.push ? String(peer.push.pushed) : '—',
                peer.push ? this.t('sync.pushSent', 'sent to peer') : this.t('sync.noCycleYet', 'No cycle yet'), 'sync.push');

            const completed = peer.last_cycle_at ? new Date(peer.last_cycle_at) : null;
            const lastCycle = text(row, 'p', completed
                ? this.t('sync.lastCycle', 'Last cycle {time}', { time: this.formatTimeDelta(Math.max(0, Math.floor((Date.now() - completed.getTime()) / 1000))) })
                : peer.cycle_status === 'syncing' ? this.t('sync.status.syncing', 'Syncing…') : this.t('sync.waitingFirstCycle', 'Waiting for first cycle'), 'delta-sync-meta');
            if (completed) lastCycle.title = completed.toLocaleString();
            if (peer.last_error || ['error', 'incompatible', 'unavailable'].includes(peer.status)) {
                text(row, 'p', peer.last_error || peer.message, 'delta-sync-error');
            }

            const details = document.createElement('details');
            details.className = 'delta-sync-details';
            details.dataset.peerId = peer.peer_id;
            details.open = openPeers.has(peer.peer_id);
            const summary = text(details, 'summary', this.t('sync.details', 'Sync details'), undefined, 'sync.details');
            const diagnostics = document.createElement('dl');
            for (const [labelKey, label, value] of [
                ['sync.pullCursor', this.t('sync.pullCursor', 'Pull cursor'), peer.pull?.cursor ?? this.t('sync.notAvailable', 'Not available')],
                ['sync.pushCursor', this.t('sync.pushCursor', 'Push cursor'), peer.push?.cursor ?? this.t('sync.notAvailable', 'Not available')],
                ['sync.backlog', this.t('sync.backlog', 'Backlog'), peer.backlog ?? this.t('sync.unknown', 'Unknown')]
            ]) {
                const group = document.createElement('div');
                text(group, 'dt', label, undefined, labelKey);
                text(group, 'dd', String(value));
                diagnostics.appendChild(group);
            }
            details.appendChild(diagnostics);
            row.appendChild(details);
            container.appendChild(row);
            if (focusedPeer === peer.peer_id) summary.focus({ preventScroll: true });
        }
    }

    /**
     * A duration in its largest whole unit: "45s", "5m", "3h", "2d". The sync
     * cadence shows it on its own; formatTimeDelta() wraps it in "{time} ago".
     */
    formatDuration(seconds) {
        if (seconds < 60) return this.t('time.seconds', '{count}s', { count: seconds });
        if (seconds < 3600) return this.t('time.minutes', '{count}m', { count: Math.floor(seconds / 60) });
        if (seconds < 86400) return this.t('time.hours', '{count}h', { count: Math.floor(seconds / 3600) });
        return this.t('time.days', '{count}d', { count: Math.floor(seconds / 86400) });
    }

    formatTimeDelta(seconds) {
        return this.t('time.ago', '{time} ago', { time: this.formatDuration(seconds) });
    }

    /**
     * Load the consolidation card (#2097): the run logs of every node from
     * GET /api/consolidation/runs, and this node's schedule from
     * GET /api/consolidation/status. It loads with the dashboard, so the
     * refresh after consolidation_completed (a local run) and
     * sync_delta_completed (a run that arrived from another node) reloads it.
     */
    async loadConsolidationRuns() {
        const node = document.getElementById('consolidationRunsNode')?.value || '';
        const horizon = document.getElementById('consolidationRunsHorizon')?.value || '';
        const params = new URLSearchParams({ limit: String(CONSOLIDATION_RUNS_LIMIT) });
        if (node) params.set('node', node);
        if (horizon) params.set('horizon', horizon);
        // A filter change can overtake a live refresh; only the newest request renders.
        const request = this._consolidationRunsRequest = (this._consolidationRunsRequest || 0) + 1;
        let state;
        try {
            const [response, status] = await Promise.all([
                this.apiCall(`/consolidation/runs?${params}`),
                // Without a schedule the card still lists the runs of other nodes.
                this.apiCall('/consolidation/status').catch(() => null),
            ]);
            state = { runs: response.runs || [], nodes: response.nodes || [], status, filtered: Boolean(node || horizon) };
        } catch (error) {
            console.error('Error loading consolidation runs:', error);
            state = { runs: [], nodes: this.consolidationRuns?.nodes || [], status: null, filtered: false, failed: true };
        }
        if (request !== this._consolidationRunsRequest) return;
        this.consolidationRuns = state;
        // Callers such as loadDashboardData() do not catch, so a render error must not reject.
        try {
            this.renderConsolidationRuns();
        } catch (error) {
            console.error('Error rendering consolidation runs:', error);
        }
    }

    /**
     * Render the consolidation card from the last load. Also called after a
     * language switch, so it builds every text from the catalog.
     */
    renderConsolidationRuns() {
        const list = document.getElementById('consolidationRunsList');
        if (!list || !this.consolidationRuns) return;
        const { runs, nodes, status, filtered, failed } = this.consolidationRuns;
        this._renderConsolidationNodeOptions(nodes);

        const schedule = document.getElementById('consolidationRunsSchedule');
        const next = this._nextConsolidationRun(status);
        if (!status) {
            this.setValueText(schedule, '');
        } else if (next) {
            this.setTranslatedText(schedule, 'consolidation.runs.nextRun', 'Next run on this node: {horizon}, {time}', {
                horizon: this._horizonLabel(next.horizon),
                time: next.time.toLocaleString(this.currentLang || undefined),
            });
        } else {
            // Consolidation is off by default (#808): MCP_SCHEDULE_* only takes effect with
            // MCP_CONSOLIDATION_ENABLED=true (web/app.py). `running` cannot tell the two
            // apart, since sync and harvest jobs start the scheduler too, so name both.
            this.setTranslatedText(schedule, 'consolidation.runs.notScheduled',
                'Consolidation is not scheduled on this node. Set MCP_CONSOLIDATION_ENABLED=true and MCP_SCHEDULE_DAILY (or another MCP_SCHEDULE_* variable) to run it automatically.');
        }

        // Keep open error rows open across live refreshes, including keyboard focus.
        const open = new Set([...list.querySelectorAll('button[aria-expanded="true"]')].map(button => button.dataset.runId));
        const focused = document.activeElement?.dataset?.runId;
        list.replaceChildren();
        const text = (parent, tag, value, className, i18nKey) => {
            const el = document.createElement(tag);
            if (className) el.className = className;
            if (i18nKey) el.dataset.i18n = i18nKey;
            el.textContent = value;
            parent.appendChild(el);
            return el;
        };

        if (failed) {
            text(list, 'p', this.t('consolidation.runs.loadFailed', 'Could not load the consolidation runs.'), 'consolidation-runs-error', 'consolidation.runs.loadFailed');
            return;
        }
        if (!runs.length) {
            const [key, fallback] = filtered
                ? ['consolidation.runs.noMatch', 'No runs match these filters.']
                : ['consolidation.runs.empty', 'No consolidation runs recorded yet.'];
            text(list, 'p', this.t(key, fallback), 'consolidation-runs-meta', key);
            return;
        }

        const wrapper = document.createElement('div');
        wrapper.className = 'consolidation-runs-scroll';
        const table = document.createElement('table');
        table.className = 'consolidation-runs-table';
        const head = document.createElement('tr');
        // [catalog key, fallback, numeric]: numeric columns align right, header included.
        const columns = [
            ['consolidation.runs.col.time', 'Time'],
            ['consolidation.runs.col.node', 'Node'],
            ['consolidation.runs.col.horizon', 'Horizon'],
            ['consolidation.runs.col.trigger', 'Trigger'],
            ['consolidation.runs.col.duration', 'Duration', true],
            ['consolidation.runs.col.processed', 'Processed', true],
            ['consolidation.runs.col.associations', 'Associations', true],
            ['consolidation.runs.col.clusters', 'Clusters', true],
            ['consolidation.runs.col.compressed', 'Compressed', true],
            ['consolidation.runs.col.archived', 'Archived', true],
            ['consolidation.runs.col.status', 'Status'],
        ];
        for (const [key, fallback, numeric] of columns) {
            text(head, 'th', this.t(key, fallback), numeric ? 'consolidation-run-number' : undefined, key).scope = 'col';
        }
        const thead = document.createElement('thead');
        thead.appendChild(head);
        const tbody = document.createElement('tbody');
        table.append(thead, tbody);

        runs.forEach((run, index) => {
            const row = document.createElement('tr');
            if (run.success === false) row.className = 'consolidation-run-failed';
            const started = Number.isFinite(run.started_at) ? new Date(run.started_at * 1000) : null;
            text(row, 'td', started ? started.toLocaleString(this.currentLang || undefined) : '—');
            text(row, 'td', run.node ?? '—', 'consolidation-run-node');
            text(row, 'td', run.horizon ? this._horizonLabel(run.horizon) : '—');
            text(row, 'td', run.trigger ? this.t(`consolidation.trigger.${run.trigger}`, run.trigger) : '—');
            text(row, 'td', Number.isFinite(run.duration_seconds) ? this.formatDuration(Math.round(run.duration_seconds)) : '—', 'consolidation-run-number');
            for (const field of ['memories_processed', 'associations_discovered', 'clusters_created', 'memories_compressed', 'memories_archived']) {
                text(row, 'td', String(run[field] ?? '—'), 'consolidation-run-number');
            }
            const statusCell = document.createElement('td');
            row.appendChild(statusCell);
            const [statusKey, statusFallback] = run.success === false
                ? ['consolidation.runs.failed', 'Failed']
                : ['consolidation.runs.ok', 'OK'];
            const errors = Array.isArray(run.errors) ? run.errors : [];
            tbody.appendChild(row);
            if (!errors.length) {
                text(statusCell, 'span', this.t(statusKey, statusFallback), 'consolidation-run-status', statusKey);
                return;
            }
            // A run with errors opens a row below it that lists them.
            const detailsId = `consolidationRunErrors${index}`;
            const runId = String(run.run_id ?? index);
            const [errorsKey, errorsFallback] = errors.length === 1
                ? ['consolidation.runs.statusOneError', '{status} · 1 error']
                : ['consolidation.runs.statusErrors', '{status} · {count} errors'];
            const button = text(statusCell, 'button',
                this.t(errorsKey, errorsFallback, { status: this.t(statusKey, statusFallback), count: errors.length }),
                'consolidation-run-toggle');
            button.type = 'button';
            button.dataset.runId = runId;
            button.setAttribute('aria-controls', detailsId);
            const details = document.createElement('tr');
            details.id = detailsId;
            details.className = 'consolidation-run-errors';
            const cell = document.createElement('td');
            cell.colSpan = columns.length;
            const items = document.createElement('ul');
            for (const error of errors) text(items, 'li', String(error));
            cell.appendChild(items);
            details.appendChild(cell);
            tbody.appendChild(details);
            // Set directly: the table is not in the document yet, so getElementById cannot find the row.
            button.setAttribute('aria-expanded', String(open.has(runId)));
            details.hidden = !open.has(runId);
        });
        wrapper.appendChild(table);
        list.appendChild(wrapper);
        // Only an element in the document can take focus, so restore it after attaching.
        if (focused) {
            [...list.querySelectorAll('button[aria-expanded]')]
                .find(button => button.dataset.runId === focused)
                ?.focus({ preventScroll: true });
        }
    }

    /** A click on a run's status button opens or closes its error row. */
    handleConsolidationRunsClick(event) {
        const button = event.target.closest?.('.consolidation-run-toggle');
        if (button) this._setConsolidationRunOpen(button, button.getAttribute('aria-expanded') !== 'true');
    }

    /** Open or close the error row that belongs to *button*. */
    _setConsolidationRunOpen(button, isOpen) {
        button.setAttribute('aria-expanded', String(isOpen));
        const details = document.getElementById(button.getAttribute('aria-controls'));
        if (details) details.hidden = !isOpen;
    }

    /**
     * Fill the node filter with the nodes the server reported. The selected
     * node stays even after its last run is gone, so the filter still matches
     * the table. An unchanged list is left alone, so a live refresh does not
     * rebuild a dropdown the reader has open.
     */
    _renderConsolidationNodeOptions(reported) {
        const select = document.getElementById('consolidationRunsNode');
        if (!select) return;
        const selected = select.value;
        const nodes = [...new Set([...reported, selected].filter(Boolean))].sort();
        const key = JSON.stringify(nodes);
        if (select.dataset.nodes === key) return;
        select.dataset.nodes = key;
        const all = document.createElement('option');
        all.value = '';
        all.dataset.i18n = 'consolidation.runs.allNodes';
        all.textContent = this.t('consolidation.runs.allNodes', 'All nodes');
        select.replaceChildren(all, ...nodes.map(node => {
            const option = document.createElement('option');
            option.value = node;
            option.textContent = node;
            return option;
        }));
        select.value = selected;
    }

    /** The earliest scheduled run in a /consolidation/status payload, or null. */
    _nextConsolidationRun(status) {
        const next = ['daily', 'weekly', 'monthly', 'quarterly', 'yearly']
            .filter(horizon => status?.[`next_${horizon}`])
            .map(horizon => ({ horizon, time: new Date(status[`next_${horizon}`]) }))
            .sort((a, b) => a.time - b.time);
        return next[0] || null;
    }

    _horizonLabel(horizon) {
        return this.t(`consolidation.horizon.${horizon}`, horizon);
    }

    /**
     * Format a time remaining as "Next sync in Xh XXm / Xm XXs / Xs" (issue #1557).
     */
    _formatSyncIn(remainingMs) {
        const total = Math.max(0, Math.round(remainingMs / 1000));
        const h = Math.floor(total / 3600);
        const m = Math.floor((total % 3600) / 60);
        const s = total % 60;
        if (h > 0) return this.t('sync.nextSyncInHm', 'Next sync in {hours}h {minutes}m', { hours: h, minutes: String(m).padStart(2, '0') });
        if (m > 0) return this.t('sync.nextSyncInMs', 'Next sync in {minutes}m {seconds}s', { minutes: m, seconds: String(s).padStart(2, '0') });
        return this.t('sync.nextSyncInS', 'Next sync in {seconds}s', { seconds: s });
    }

    /**
     * Show a live "next sync" countdown anchored to the server-provided
     * next_run_at of the scheduled delta-sync job (issue #1557).
     *
     * Anchoring on an absolute timestamp keeps the countdown accurate across
     * throttled intervals/interrupted tabs; the 10s checkSyncStatus poll
     * re-arms it with any schedule change (misfires, manual cycles).
     */
    _startSyncCountdown(nextRunAt, prefix = '') {
        const nextAt = new Date(nextRunAt).getTime();
        const progressEl = document.getElementById('deltaSyncSchedule');
        this._stopSyncCountdown();
        if (!progressEl) return;
        if (!nextRunAt || Number.isNaN(nextAt)) {
            progressEl.textContent = this.t('sync.schedulePaused', 'Schedule paused');
            return;
        }

        const render = () => {
            const remainingMs = nextAt - Date.now();
            if (remainingMs <= 0) {
                // A due timestamp does not prove that a cycle is running.
                // The next status response supplies the next scheduled run.
                progressEl.textContent = prefix + this.t('sync.scheduledDue', 'Scheduled sync due');
                this._stopSyncCountdown();
                return;
            }
            progressEl.textContent = prefix + this._formatSyncIn(remainingMs);
        };
        this._syncCountdownInterval = setInterval(render, 1000);
        render();
    }

    _stopSyncCountdown() {
        if (this._syncCountdownInterval) {
            clearInterval(this._syncCountdownInterval);
            this._syncCountdownInterval = null;
        }
    }

    /**
     * Pause background sync
     */
    async pauseSync() {
        try {
            const result = await this.apiCall('/sync/pause', 'POST');
            if (result.success) {
                this.showToast(this.t('toast.syncPaused', 'Sync paused'), 'success');

                // Small delay to allow backend state to propagate before checking status
                await new Promise(resolve => setTimeout(resolve, 200));
            } else {
                this.showToast(
                    this.t('toast.syncPauseFailWithReason', 'Failed to pause sync: {reason}', { reason: result.message }),
                    'error'
                );
            }
            await this.checkSyncStatus(true);
        } catch (error) {
            console.error('Error pausing sync:', error);
            this.showToast(this.t('toast.syncPauseFail', 'Failed to pause sync'), 'error');
        }
    }

    /**
     * Resume background sync
     */
    async resumeSync() {
        try {
            const result = await this.apiCall('/sync/resume', 'POST');
            if (result.success) {
                this.showToast(this.t('toast.syncResumed', 'Sync resumed'), 'success');

                // Small delay to allow backend state to propagate before checking status
                await new Promise(resolve => setTimeout(resolve, 200));
            } else {
                this.showToast(
                    this.t('toast.syncResumeFailWithReason', 'Failed to resume sync: {reason}', { reason: result.message }),
                    'error'
                );
            }
            await this.checkSyncStatus(true);
        } catch (error) {
            console.error('Error resuming sync:', error);
            this.showToast(this.t('toast.syncResumeFail', 'Failed to resume sync'), 'error');
        }
    }

    /**
     * Check backup status and update Settings modal
     */
    async checkBackupStatus() {
        try {
            const backupStatus = await this.apiCall('/backup/status');

            // Update backup elements in Settings modal
            const lastBackup = document.getElementById('settingsLastBackup');
            const backupCount = document.getElementById('settingsBackupCount');
            const nextBackup = document.getElementById('settingsNextBackup');

            if (!backupStatus.enabled) {
                this.setTranslatedText(lastBackup, 'modal.settings.backup.disabled', 'Backups disabled');
                if (backupCount) backupCount.textContent = '-';
                this.setValueText(nextBackup, '-');
                return;
            }

            // Update last backup time. formatTimeDelta() already says "ago".
            if (lastBackup) {
                if (backupStatus.time_since_last_seconds) {
                    this.setValueText(lastBackup, this.formatTimeDelta(Math.floor(backupStatus.time_since_last_seconds)));
                } else {
                    this.setTranslatedText(lastBackup, 'modal.settings.never', 'Never');
                }
            }

            // Update backup count with size
            if (backupCount) {
                const sizeMB = (backupStatus.total_size_bytes / 1024 / 1024).toFixed(1);
                backupCount.textContent = `${backupStatus.backup_count} (${sizeMB} MB)`;
            }

            // Update next scheduled backup
            if (nextBackup && backupStatus.next_backup_at) {
                const nextDate = new Date(backupStatus.next_backup_at);
                this.setValueText(nextBackup, nextDate.toLocaleString());
            } else if (backupStatus.scheduler_running) {
                this.setTranslatedText(nextBackup, 'modal.settings.backup.scheduled', 'Scheduled');
            } else {
                this.setTranslatedText(nextBackup, 'modal.settings.backup.notScheduled', 'Not scheduled');
            }

        } catch (error) {
            console.error('Error checking backup status:', error);
        }
    }

    /**
     * Create a backup manually
     */
    /** Report one backup run to the status island as the "Backup" source. */
    _reportBackup(entry) {
        this._reportOperation('backup', { ...entry, label: { key: 'island.source.backup', fallback: 'Backup' } });
    }

    async createBackup() {
        this._clearOperationError('backup');
        const backupButton = document.getElementById('backupNowButton');
        if (backupButton) backupButton.disabled = true;

        // The run reports to the header's status island, which the Settings modal
        // covers (modal-overlay sits above the header): close the modal first so
        // progress, the result and the retry action stay visible.
        this._revealOperationStatus();

        // The request answers only when the backup is written; until then the island
        // shows the run as busy without a percentage (the server sends no progress).
        this._reportBackup({
            state: 'busy',
            text: { key: 'toast.backupCreating', fallback: 'Creating backup...' },
            progress: 'unknown',
        });

        const retry = {
            id: 'retry',
            label: { key: 'island.action.retry', fallback: 'Retry' },
            run: () => this.createBackup(),
        };

        try {
            const result = await this.apiCall('/backup/now', 'POST');

            if (result.success) {
                const sizeMB = (result.size_bytes / 1024 / 1024).toFixed(2);
                this._reportBackup({
                    state: 'success',
                    text: {
                        key: 'toast.backupCreated',
                        fallback: 'Backup created: {name} ({size} MB)',
                        vars: { name: result.filename, size: sizeMB },
                    },
                });
            } else {
                this._reportBackup({
                    state: 'error',
                    text: {
                        key: 'toast.backupFailedWithReason',
                        fallback: 'Backup failed: {reason}',
                        vars: { reason: result.error },
                    },
                    dismissible: true,
                    actions: [retry],
                });
            }

            await this.checkBackupStatus();

        } catch (error) {
            console.error('Error creating backup:', error);
            this._reportBackup({
                state: 'error',
                text: { key: 'toast.backupFailed', fallback: 'Failed to create backup' },
                dismissible: true,
                actions: [retry],
            });
        } finally {
            if (backupButton) backupButton.disabled = false;
        }
    }

    /**
     * Open the View Backups modal and load backup list
     */
    async openViewBackupsModal() {
        const modal = document.getElementById('viewBackupsModal');
        if (!modal) return;

        // Show loading state
        const listEl = document.getElementById('backupsList');
        const summaryEl = document.getElementById('backupsSummary');
        if (listEl) listEl.innerHTML = this.staticTextHtml('p', 'loading-text', 'modal.backups.loading', 'Loading backups...');
        if (summaryEl) summaryEl.innerHTML = '';

        this.openModal(modal);
        await this.loadBackupsList();
    }

    /**
     * Load and render the backup list from the API
     */
    async loadBackupsList() {
        const listEl = document.getElementById('backupsList');
        const summaryEl = document.getElementById('backupsSummary');
        if (!listEl) return;

        try {
            const [data, status] = await Promise.all([
                this.apiCall('/backup/list'),
                this.apiCall('/backup/status').catch(() => null)
            ]);
            const backups = data.backups || [];
            const totalCount = data.total_count || backups.length;
            const totalSizeBytes = data.total_size_bytes || 0;
            const totalSizeMB = (totalSizeBytes / 1024 / 1024).toFixed(2);
            const backupDir = status?.backup_directory || '';

            // Render summary. The values are inserted as HTML after the
            // translated sentence is escaped, so they keep their <strong>.
            if (summaryEl) {
                const sentence = totalCount === 1
                    ? this.t('modal.backups.summaryOne', '{count} backup · {size} total')
                    : this.t('modal.backups.summaryMany', '{count} backups · {size} total');
                let html = this.replacePlaceholders(this.escapeHtml(sentence), {
                    count: `<strong>${this.escapeHtml(totalCount)}</strong>`,
                    size: `<strong>${this.escapeHtml(totalSizeMB)} MB</strong>`
                });
                if (backupDir) {
                    html += `<br><span class="backup-directory-path">${this.escapeHtml(backupDir)}</span>`;
                }
                summaryEl.innerHTML = html;
            }

            // Render backup list
            if (backups.length === 0) {
                const empty = this.t('modal.backups.empty', 'No backups found. Create one using "{button}".', {
                    button: this.t('modal.settings.backupNow', 'Create Backup Now')
                });
                listEl.innerHTML = `<p class="loading-text">${this.escapeHtml(empty)}</p>`;
                return;
            }

            listEl.innerHTML = backups.map(backup => {
                const sizeMB = (backup.size_bytes / 1024 / 1024).toFixed(2);
                const createdDate = backup.created_at
                    ? new Date(backup.created_at).toLocaleString()
                    : this.t('modal.backups.unknownDate', 'Unknown');
                const ageDays = backup.age_days != null ? backup.age_days : '?';
                const ageLabel = ageDays === 1
                    ? this.t('modal.backups.ageOne', '1 day ago')
                    : this.t('modal.backups.ageDays', '{days} days ago', { days: ageDays });

                return `
                    <div class="backup-item">
                        <div class="backup-filename">${this.escapeHtml(backup.filename)}</div>
                        <div class="backup-meta">
                            <span>${sizeMB} MB</span>
                            <span>${this.escapeHtml(createdDate)}</span>
                            <span>${this.escapeHtml(ageLabel)}</span>
                        </div>
                    </div>
                `;
            }).join('');

        } catch (error) {
            console.error('Error loading backups list:', error);
            listEl.innerHTML = this.staticTextHtml('p', 'loading-text', 'modal.backups.loadFailed', 'Failed to load backups.', 'color: var(--error);');
        }
    }

    /**
     * Start periodic sync status monitoring
     */
    startSyncStatusMonitoring() {
        // Clear any existing interval to prevent duplicate polling loops
        if (this._syncMonitorInterval) {
            clearInterval(this._syncMonitorInterval);
        }
        // Recover missed SSE events and writes from clients without notifications.
        clearInterval(this._dashboardRefreshInterval);
        this._dashboardRefreshInterval = setInterval(() => {
            if (this.currentView === 'dashboard' && !document.hidden) {
                this._scheduleDashboardRefresh(1000);
            }
        }, 30000);
        // Check sync status every 10 seconds
        this._syncMonitorInterval = setInterval(() => {
            this.checkSyncStatus();
        }, 10000);
    }

    /**
     * Manually force sync to Cloudflare
     */
    async forceSync() {
        // One force request at a time: a second one would repeat the work, and
        // whichever finished first would clear the flag under the other.
        if (this._isForceSyncing) return;
        // Also keeps periodic polling from overwriting the row during the request.
        this._isForceSyncing = true;
        this._clearOperationError('sync-request');

        try {
            // Check if sync was paused before force sync
            const statusBefore = await this.apiCall('/sync/status');
            const wasPaused = statusBefore.is_paused;

            // The island owns the feedback now: show the run at once, since a force
            // sync may finish without a single SSE progress event.
            this._reportSync({
                state: 'busy',
                text: { key: 'sync.status.syncing', fallback: 'Syncing' },
                progress: 'unknown',
                actions: [this._syncPauseAction()],
            });

            // Show toast when sync starts
            this.showToast(this.t('toast.syncStarting', 'Starting sync...'), 'info');

            const result = await this.apiCall('/sync/force', 'POST');

            if (result.success) {
                this.showToast(
                    this.t('toast.syncCompleted', 'Synced {count} operations in {seconds}s', {
                        count: result.operations_synced,
                        seconds: result.time_taken_seconds
                    }),
                    'success'
                );

                // Refresh dashboard data to show newly synced memories
                if (this.currentView === 'dashboard') {
                    await this.loadDashboardData();
                }

                // If sync was paused before, pause it again after force sync
                if (wasPaused) {
                    await this.apiCall('/sync/pause', 'POST');
                }
            } else {
                this._reportOperationError(
                    'sync-request',
                    { key: 'toast.syncFailedWithReason', fallback: 'Sync failed: {reason}', vars: { reason: result.message } },
                    { key: 'island.source.sync', fallback: 'Cloud sync' }
                );
            }

        } catch (error) {
            console.error('Error forcing sync:', error);
            this._reportOperationError(
                'sync-request',
                { key: 'toast.syncForceFailed', fallback: 'Failed to force sync: {reason}', vars: { reason: error.message } },
                { key: 'island.source.sync', fallback: 'Cloud sync' }
            );
        } finally {
            // Clear flag to allow periodic polling to resume
            this._isForceSyncing = false;

            // Refresh sync status immediately
            await this.checkSyncStatus();
        }
    }

    /**
     * Render tags cloud from API data
     */
    renderTagsCloud() {
        const container = document.getElementById('tagsCloudContainer');
        const taggedContainer = document.getElementById('taggedMemoriesContainer');

        // Hide the tagged memories view initially
        taggedContainer.style.display = 'none';

        if (!this.tags || this.tags.length === 0) {
            container.innerHTML = `<p class="text-neutral-600" data-i18n="browse.noTags">${this.escapeHtml(this.t('browse.noTags', 'No tags found. Start adding tags to your memories to see them here.'))}</p>`;
            return;
        }

        // Render tag bubbles (tags are already sorted by count from backend)
        container.innerHTML = this.tags.map(tagData => `
            <button class="tag-bubble" data-tag="${this.escapeHtml(tagData.tag)}">
                ${this.escapeHtml(tagData.tag)}
                <span class="count">${tagData.count}</span>
            </button>
        `).join('');
    }

    /**
     * Filter memories by selected tag
     */
    async filterByTag(tag) {
        const taggedContainer = document.getElementById('taggedMemoriesContainer');
        const tagNameSpan = document.getElementById('selectedTagName');
        const memoriesList = document.getElementById('taggedMemoriesList');

        try {
            // Fetch memories for this specific tag
            const memoriesResponse = await this.apiCall(`/memories?tag=${encodeURIComponent(tag)}&limit=100`);
            const filteredMemories = memoriesResponse.memories || [];

            // Show the tagged memories section
            tagNameSpan.textContent = tag;
            taggedContainer.style.display = 'block';

            // Smooth scroll to results section for better UX
            taggedContainer.scrollIntoView({
                behavior: 'smooth',
                block: 'start'
            });

            // Render filtered memories
            this.renderMemoriesInContainer(filteredMemories, memoriesList);

            // Add event listener for clear filter button
            const clearBtn = document.getElementById('clearTagFilter');
            clearBtn.onclick = () => this.clearTagFilter();
        } catch (error) {
            console.error('Error filtering by tag:', error);
            this.showToast(this.t('toast.loadTagFail', 'Failed to load memories for tag'), 'error');
        }
    }

    /**
     * Clear tag filter and show all tags
     */
    clearTagFilter() {
        const taggedContainer = document.getElementById('taggedMemoriesContainer');
        taggedContainer.style.display = 'none';
    }

    /**
     * Escape HTML to prevent XSS. Safe in element text and in quoted attribute
     * values: quotes are encoded too, since callers interpolate the result into
     * data-tag="..." and similar attributes (GHSA-j664-v823-6p9f).
     */
    escapeHtml(text) {
        return String(text ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    /**
     * Render a local time-of-day cue alongside the clock time for a timestamp
     * @param {number} timestamp - Unix timestamp in seconds
     * @returns {string} HTML span with the time-of-day icon and clock time
     */
    renderTimeIcon(timestamp) {
        if (!timestamp) return '';

        const date = new Date(timestamp * 1000);
        const segment = Math.floor(date.getHours() / 3);
        const icons = ['🌙', '🌅', '☕', '💻', '🍽️', '⛅', '🍷', '🛏️'];
        const time = date.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' });
        return `<span class="time-icon"><span aria-hidden="true">${icons[segment]}</span> ${time}</span>`;
    }

    /**
     * Toggle chunking help section visibility
     */
    toggleChunkingHelp() {
        const helpSection = document.getElementById('chunkingHelpSection');
        if (helpSection) {
            if (helpSection.style.display === 'none') {
                helpSection.style.display = 'block';
            } else {
                helpSection.style.display = 'none';
            }
        }
    }

    /**
     * Hide chunking help section
     */
    hideChunkingHelp() {
        const helpSection = document.getElementById('chunkingHelpSection');
        if (helpSection) {
            helpSection.style.display = 'none';
        }
    }

    /**
     * Toggle overlap help section visibility
     */
    toggleOverlapHelp() {
        const helpSection = document.getElementById('overlapHelpSection');
        if (helpSection) {
            if (helpSection.style.display === 'none') {
                helpSection.style.display = 'block';
            } else {
                helpSection.style.display = 'none';
            }
        }
    }

    /**
     * Hide overlap help section
     */
    hideOverlapHelp() {
        const helpSection = document.getElementById('overlapHelpSection');
        if (helpSection) {
            helpSection.style.display = 'none';
        }
    }

    /**
     * Toggle processing mode help section visibility
     */
    toggleProcessingModeHelp() {
        const helpSection = document.getElementById('processingModeHelpSection');
        if (helpSection) {
            helpSection.style.display = helpSection.style.display === 'block' ? 'none' : 'block';
        }
    }

    /**
     * Hide processing mode help section
     */
    hideProcessingModeHelp() {
        const helpSection = document.getElementById('processingModeHelpSection');
        if (helpSection) {
            helpSection.style.display = 'none';
        }
    }

    /**
     * Render memories in a specific container
     */
    renderMemoriesInContainer(memories, container) {
        if (!memories || memories.length === 0) {
            container.innerHTML = `<p class="empty-state" data-i18n="browse.noTaggedMemories">${this.escapeHtml(this.t('browse.noTaggedMemories', 'No memories found with this tag.'))}</p>`;
            return;
        }

        container.innerHTML = memories.map(memory => this.renderMemoryCard(memory)).join('');

        // Add click handlers
        container.querySelectorAll('.memory-card').forEach((card, index) => {
            card.addEventListener('click', () => this.handleMemoryClick(memories[index]));
        });
    }

    /**
     * Handle navigation between views
     */
    handleNavigation(e) {
        const viewName = e.currentTarget.dataset.view;
        this.switchView(viewName);
    }

    /**
     * Switch between different views
     */
    switchView(viewName, { updateUrl = true } = {}) {
        // Update navigation active state (if navigation exists)
        document.querySelectorAll('.nav-item').forEach(item => {
            item.classList.remove('active');
        });
        const navItem = document.querySelector(`[data-view="${viewName}"]`);
        if (navItem) {
            navItem.classList.add('active');
        }

        // Hide all views (if view containers exist)
        document.querySelectorAll('.view-container').forEach(view => {
            view.classList.remove('active');
        });

        // Show target view (if it exists)
        const targetView = document.getElementById(`${viewName}View`);
        if (targetView) {
            targetView.classList.add('active');
            this.currentView = viewName;
            if (updateUrl) {
                this.setViewUrl(viewName);
            }

            // Opening the Manage tab always starts on its first sub-tab (#1973)
            if (viewName === 'manage') {
                this.switchManageTab('manageTabBulk');
            }

            // Load view-specific data
            this.loadViewData(viewName);
        }
    }

    /**
     * Section named by the URL hash (#search, #browse, ...), or null when the
     * hash is empty or does not name a section (#2166).
     */
    getViewFromUrl() {
        const view = window.location.hash.slice(1);
        // Section ids are plain words; anything else is not ours (and must not
        // reach the selector below).
        if (!/^[A-Za-z]+$/.test(view)) return null;
        const navItem = document.querySelector(`.nav-item[data-view="${view}"]`);
        return navItem && document.getElementById(`${view}View`) ? view : null;
    }

    /**
     * Record the active section in the address so refresh, Back/Forward and
     * pasted links reopen it. The dashboard is the default, so it has no hash.
     */
    setViewUrl(viewName) {
        const hash = viewName === 'dashboard' ? '' : `#${viewName}`;
        if (window.location.hash === hash) return;
        const url = new URL(window.location.href);
        url.hash = hash;
        history.pushState({ view: viewName }, '', url.toString());
    }

    /**
     * Open the section named in the address, if any (page load and sign-in).
     */
    restoreViewFromUrl() {
        const view = this.getViewFromUrl();
        if (view && view !== this.currentView) {
            this.switchView(view, { updateUrl: false });
        }
    }

    /**
     * Load data specific to the current view
     */
    async loadViewData(viewName) {
        switch (viewName) {
            case 'search':
                // Initialize search view with recent search or empty state
                break;
            case 'browse':
                await this.loadBrowseData();
                break;
            case 'documents':
                await this.loadDocumentsData();
                break;
            case 'manage':
                await this.loadManageData();
                break;
            case 'analytics':
                await this.loadAnalyticsData();
                break;
            case 'qualityAnalytics':
                await this.loadQualityAnalytics();
                break;
            case 'apiDocs':
                // API docs view - static content, no additional loading needed
                break;
            case 'dashboard':
                // Changes made while another view was open are not on the page yet.
                this._scheduleDashboardRefresh(100);
                break;
            default:
                break;
        }
    }

    /**
     * Handle quick search input
     */
    async handleQuickSearch(e) {
        const query = e.target.value.trim();
        if (query.length >= 2) {
            try {
                const results = await this.searchMemories(query);
                // Could show dropdown suggestions here
            } catch (error) {
                console.error('Quick search error:', error);
            }
        }
    }

    /**
     * Handle full search
     */
    async handleSearch(query) {
        if (!query.trim()) return;

        if (this.debounceTimer) clearTimeout(this.debounceTimer);
        this.switchView('search');
        return this._runSearch({ source: 'header', query });
    }

    /**
     * Search memories using the API
     */
    async searchMemories(query, filters = {}) {
        // Detect tag search patterns: #tag, tag:value, or "tag:value"
        const tagPattern = /^(#|tag:)(.+)$/i;
        const tagMatch = query.match(tagPattern);

        if (tagMatch) {
            // Use tag search endpoint
            const tagValue = tagMatch[2].trim();
            const payload = {
                tags: [tagValue],
                match_all: false // ANY match by default
            };

            const response = await this.apiCall('/search/by-tag', 'POST', payload);
            return response.results || [];
        } else {
            // Use semantic search endpoint
            const payload = {
                query: query,
                n_results: filters.limit || 20,
                ...filters
            };

            // Only add similarity_threshold if explicitly set in filters
            if (filters.threshold !== undefined) {
                payload.similarity_threshold = filters.threshold;
            }

            const response = await this.apiCall('/search', 'POST', payload);
            return response.results || [];
        }
    }

    /**
     * Handle filter changes in search view
     */
    async handleFilterChange() {
        return this._runSearch({
            source: 'filters',
            query: document.getElementById('quickSearch')?.value?.trim() || '',
            tagFilter: document.getElementById('tagFilter')?.value,
            dateFilter: document.getElementById('dateFilter')?.value,
            typeFilter: document.getElementById('typeFilter')?.value,
        });
    }

    _setFilterLoading(loading) {
        const button = document.getElementById('applyFiltersBtn');
        if (!button) return;
        if (loading) button.classList.add('loading');
        else button.classList.remove('loading');
        button.disabled = loading;
    }

    /**
     * Header searches, filters and save refreshes share one results list.
     * Give even a replay of the same criteria its own request identity.
     */
    async _runSearch(criteria) {
        const request = { ...criteria };
        const { query, tagFilter, dateFilter, typeFilter } = request;
        this.pendingSearch = request;
        const isCurrent = () => this.pendingSearch === request;
        this._setFilterLoading(request.source === 'filters');

        try {
            let results = [];

            // Priority 1: If we have a semantic query, start with semantic search
            if (query) {
                const filters = {};
                if (typeFilter) filters.type = typeFilter;
                results = await this.searchMemories(query, filters);

                // Apply tag filtering to semantic search results if tags are specified
                if (tagFilter && tagFilter.trim()) {
                    const tags = tagFilter.split(',').map(t => t.trim()).filter(t => t);
                    if (tags.length > 0) {
                        results = results.filter(result => {
                            const memoryTags = result.memory.tags || [];
                            // Check if any of the specified tags match memory tags (case-insensitive)
                            return tags.some(filterTag =>
                                memoryTags.some(memoryTag =>
                                    memoryTag.toLowerCase().includes(filterTag.toLowerCase())
                                )
                            );
                        });
                    }
                }
            }
            // Priority 2: Tag-only search (when no semantic query)
            else if (tagFilter && tagFilter.trim()) {
                const tags = tagFilter.split(',').map(t => t.trim()).filter(t => t);

                if (tags.length > 0) {
                    const payload = {
                        tags: tags,
                        match_all: false // ANY match by default
                    };

                    const response = await this.apiCall('/search/by-tag', 'POST', payload);
                    results = response.results || [];

                    // Apply type filter if present
                    if (typeFilter && typeFilter.trim()) {
                        results = results.filter(result => {
                            const memoryType = result.memory.memory_type || 'note';
                            return memoryType === typeFilter;
                        });
                    }
                }
            }
            // Priority 3: Date-based search
            else if (dateFilter && dateFilter.trim()) {
                const payload = {
                    query: dateFilter,
                    n_results: 100
                };
                const response = await this.apiCall('/search/by-time', 'POST', payload);
                results = response.results || [];

                // Apply type filter if present
                if (typeFilter && typeFilter.trim()) {
                    results = results.filter(result => {
                        const memoryType = result.memory.memory_type || 'note';
                        return memoryType === typeFilter;
                    });
                }
            }
            // Priority 4: Type-only filter
            else if (typeFilter && typeFilter.trim()) {
                // Let the server filter by type and page through the result:
                // GET /memories caps page_size at 100 (#1971).
                const pageSize = 100;
                const memoryType = encodeURIComponent(typeFilter);
                let page = 1;
                let hasMore = true;
                while (hasMore) {
                    if (!isCurrent()) return;
                    const response = await this.apiCall(
                        `/memories?page=${page}&page_size=${pageSize}&memory_type=${memoryType}`
                    );
                    const memories = response.memories || [];
                    results.push(...memories.map(memory => ({ memory, similarity: 1.0 })));
                    hasMore = Boolean(response.has_more) && memories.length > 0;
                    page++;
                }
            } else {
                // No filters, clear results
                results = [];
            }

            if (!isCurrent()) return;
            this.activeSearch = request;
            this.searchResults = results;
            this.renderSearchResults(results);
            this.updateResultsCount(results.length);
            this.updateActiveFilters();

        } catch (error) {
            if (!isCurrent()) return;
            console.error('Search error:', error);
            const message = request.source === 'filters'
                ? this.t('toast.filterSearchFailed', 'Filter search failed')
                : this.t('toast.searchFailed', 'Search failed');
            this.showToast(message, 'error');
        } finally {
            if (isCurrent()) {
                this.pendingSearch = null;
                this._setFilterLoading(false);
            }
        }
    }

    /**
     * Handle view mode changes (grid/list)
     */
    handleViewModeChange(mode) {
        document.querySelectorAll('.view-btn').forEach(btn => {
            btn.classList.remove('active');
        });
        document.querySelector(`[data-view="${mode}"]`).classList.add('active');

        const resultsContainer = document.getElementById('searchResultsList');
        resultsContainer.className = mode === 'grid' ? 'memory-grid' : 'memory-list';
    }

    /**
     * Handle quick actions
     */
    handleQuickAction(action) {
        switch (action) {
            case 'quick-search':
                this.switchView('search');
                const searchInput = document.getElementById('quickSearch');
                if (searchInput) {
                    searchInput.focus();
                }
                break;
            case 'add-memory':
                this.handleAddMemory();
                break;
            case 'browse-tags':
                this.switchView('browse');
                break;
            case 'export-data':
                this.handleExportData();
                break;
        }
    }

    /**
     * Handle add memory action
     */
    handleAddMemory() {
        const modal = document.getElementById('addMemoryModal');

        // Reset modal for adding new memory
        this.resetAddMemoryModal();

        this.openModal(modal);
        document.getElementById('memoryContent').focus();
    }

    /**
     * Reset add memory modal to default state
     */
    resetAddMemoryModal() {
        const modal = document.getElementById('addMemoryModal');
        const title = modal.querySelector('.modal-header h3');
        const saveBtn = document.getElementById('saveMemoryBtn');

        // Reset modal title and button text
        this.setTranslatedText(title, 'modal.addMemory.title', 'Add New Memory');
        this.setTranslatedText(saveBtn, 'modal.addMemory.save', 'Save Memory');

        // Clear form
        document.getElementById('addMemoryForm').reset();

        // Clear editing state
        this.editingMemory = null;
    }

    /**
     * Handle save memory
     */
    async handleSaveMemory() {
        const content = document.getElementById('memoryContent').value.trim();
        const tags = document.getElementById('memoryTags').value.trim();
        const type = document.getElementById('memoryType').value;

        if (!content) {
            this.showToast(this.t('toast.enterMemoryContent', 'Please enter memory content'), 'warning');
            return;
        }

        const payload = {
            content: content,
            tags: tags ? tags.split(',').map(t => t.trim()) : [],
            memory_type: type,
            metadata: {
                created_via: 'dashboard',
                user_agent: navigator.userAgent,
                updated_via: this.editingMemory ? 'dashboard_edit' : 'dashboard_create'
            }
        };


        try {
            let response;
            let successMessage;

            if (this.editingMemory) {
                const originalContentHash = this.editingMemory.content_hash;
                const updatePayload = {
                    tags: payload.tags,
                    memory_type: payload.memory_type,
                    metadata: payload.metadata
                };
                // The form trims content, so outer whitespace alone is not an edit.
                if (this.editingMemory.content.trim() !== payload.content) {
                    updatePayload.content = payload.content;
                }

                response = await this.apiCall(`/memories/${originalContentHash}`, 'PUT', updatePayload);
                if (!response.success) {
                    throw new Error(response.message || 'Failed to update memory');
                }
                successMessage = this.t('toast.memoryUpdatedSuccess', 'Memory updated successfully');
            } else {
                // Create new memory
                response = await this.apiCall('/memories', 'POST', payload);
                successMessage = this.t('toast.memorySavedSuccess', 'Memory saved successfully');
            }

            this.closeModal(document.getElementById('addMemoryModal'));
            this.showToast(successMessage, 'success');

            // Reset editing state
            this.editingMemory = null;
            this.resetAddMemoryModal();
        } catch (error) {
            console.error('Error saving memory:', error);
            this.showToast(
                this.t('toast.saveMemoryFailed', 'Failed to save memory: {reason}', { reason: error.message }),
                'error'
            );
            return;
        }

        // A refresh failure must not be reported as a failed save.
        if (this.currentView === 'dashboard') {
            this.loadDashboardData();
        } else if (this.currentView === 'search') {
            // The inputs may contain edits the user hasn't submitted yet.
            const search = this.pendingSearch || this.activeSearch;
            if (search) await this._runSearch(search);
        } else if (this.currentView === 'browse') {
            this.loadBrowseData();
        }
    }

    /**
     * Handle memory click to show details
     */
    handleMemoryClick(memory) {
        this.showMemoryDetails(memory);
    }

    /**
     * Build a shareable deep link for a memory (?memory=<content_hash>).
     * Starts from the current URL so the origin, path and other params are kept.
     * `store` is carried only when the memory was loaded from that store: the
     * page's own ?store= says nothing about where a list-opened memory lives.
     */
    getMemoryUrl(contentHash, store = null) {
        const url = new URL(window.location.href);
        url.searchParams.set('memory', contentHash);
        if (store) {
            url.searchParams.set('store', store);
        } else {
            url.searchParams.delete('store');
        }
        // Drop the hash: the app doesn't use it for routing, and a stale
        // anchor could scroll or confuse the recipient's page.
        url.hash = '';
        return url.toString();
    }

    getMemoryIdFromUrl() {
        return new URL(window.location.href).searchParams.get('memory');
    }

    /**
     * Remove ?memory= from the address after the details modal closes.
     */
    clearMemoryUrl() {
        if (!this.getMemoryIdFromUrl()) return;
        if (history.state && history.state.pushed) {
            // We pushed this entry in showMemoryDetails: return to the preceding state
            history.back();
        } else {
            // Opened from a pasted link: no earlier in-app entry, so just strip the param
            const url = new URL(window.location.href);
            url.searchParams.delete('memory');
            history.replaceState(null, '', url.toString());
        }
    }

    /**
     * Open the memory named by ?memory= (deep link, refresh, Back/Forward).
     */
    async openMemoryFromUrl() {
        const id = this.getMemoryIdFromUrl();
        if (!id) return;

        // The address can change while the request is in flight (Back/Forward):
        // only act on the result if it still matches the current URL.
        const isCurrent = () => this.getMemoryIdFromUrl() === id;

        try {
            // Honor a non-default store carried in the page URL (e.g. ?store=work&memory=<hash>)
            const store = new URL(window.location.href).searchParams.get('store');
            const query = store ? `?store=${encodeURIComponent(store)}` : '';
            const memory = await this.apiCall(`/memories/${encodeURIComponent(id)}${query}`);
            if (!isCurrent()) return;
            this._pendingMemoryStore = store; // tell showMemoryDetails which store this came from
            this.showMemoryDetails(memory);
        } catch (error) {
            if (!isCurrent()) return; // a stale failure must not touch a newer URL

            // Keep the URL on auth failures so the link survives sign-in
            if (error.status === 401) return;

            if (error.status === 404) {
                this.showToast(this.t('toast.memoryNotFound', 'This memory could not be found. It may have been deleted or edited.'), 'warning');
            } else {
                this.showToast(this.t('toast.memoryLoadFailed', 'Failed to load memory'), 'error');
            }
            // Drop the dead param so the address matches what's on screen
            const url = new URL(window.location.href);
            url.searchParams.delete('memory');
            history.replaceState(null, '', url.toString());
        }
    }

    /**
     * Back/Forward support for memory deep links and the active section.
     */
    setupMemoryDeepLinks() {
        window.addEventListener('popstate', () => {
            if (!this.authState.initComplete) return;
            const view = this.getViewFromUrl() || 'dashboard';
            if (view !== this.currentView) {
                this.switchView(view, { updateUrl: false });
            }
            const modal = document.getElementById('memoryModal');
            if (this.getMemoryIdFromUrl()) {
                this.openMemoryFromUrl();
            } else if (modal && modal.classList.contains('active')) {
                this.closeModal(modal, { updateUrl: false });
            }
        });
    }
    /**
     * Show memory details in modal
     */
    showMemoryDetails(memory) {
        const modal = document.getElementById('memoryModal');
        const title = document.getElementById('modalTitle');
        const content = document.getElementById('modalContent');

        this.setTranslatedText(title, 'modal.memoryDetails.title', 'Memory Details');
        content.innerHTML = this.renderMemoryDetails(memory);

        // Set up action buttons
        document.getElementById('editMemoryBtn').onclick = () => this.editMemory(memory);
        document.getElementById('deleteMemoryBtn').onclick = () => this.deleteMemory(memory);
        document.getElementById('shareMemoryBtn').onclick = () => this.shareMemory(memory);
        const copyBtn = document.getElementById('copyMemoryContentBtn');
        if (copyBtn) copyBtn.onclick = () => this.copyMemoryContent(memory);

        this.openModal(modal);
        // Store this memory came from: only set by openMemoryFromUrl, otherwise the default store
        this.openMemoryStore = this._pendingMemoryStore || null;
        this._pendingMemoryStore = null;

        // Make the open memory addressable (skip if the URL already points at it)
        const id = memory.content_hash;
        const current = this.getMemoryIdFromUrl();
        if (current !== id) {
            // Keep the section hash (#2166): Back/Forward onto this entry must not
            // switch sections. Shared links (shareMemory) still drop it.
            const memoryUrl = new URL(this.getMemoryUrl(id, this.openMemoryStore));
            memoryUrl.hash = window.location.hash;
            const url = memoryUrl.toString();
            if (current) {
                // Another memory is already in the address: swap it in place, so history
                // never holds two memory entries in a row (closing would reopen the first).
                history.replaceState({ memory: id, pushed: !!(history.state && history.state.pushed) }, '', url);
            } else {
                history.pushState({ memory: id, pushed: true }, '', url);
            }
        }
    }
    /**
     * Render memory details HTML
     */
    renderMemoryDetails(memory) {
        const createdDate = new Date(memory.created_at * 1000).toLocaleString();
        const updatedDate = memory.updated_at ? new Date(memory.updated_at * 1000).toLocaleString() : null;

        return `
            <div class="memory-detail">
                <div class="memory-meta">
                    <p><strong data-i18n="modal.memoryDetails.created">${this.escapeHtml(this.t('modal.memoryDetails.created', 'Created:'))}</strong> ${createdDate}</p>
                    ${updatedDate ? `<p><strong data-i18n="modal.memoryDetails.updated">${this.escapeHtml(this.t('modal.memoryDetails.updated', 'Updated:'))}</strong> ${updatedDate}</p>` : ''}
                    <p><strong data-i18n="modal.memoryDetails.type">${this.escapeHtml(this.t('modal.memoryDetails.type', 'Type:'))}</strong> ${this.escapeHtml(memory.memory_type || 'note')}</p>
                    <p><strong data-i18n="modal.memoryDetails.id">${this.escapeHtml(this.t('modal.memoryDetails.id', 'ID:'))}</strong> ${this.escapeHtml(memory.content_hash)}</p>
                </div>

                <div class="memory-detail-section">
                    <h4 data-i18n="modal.memoryDetails.content">${this.escapeHtml(this.t('modal.memoryDetails.content', 'Content'))}</h4>
                    <div class="content-text detail-content-text${memory.content && memory.content.length > 200 ? ' detail-content-collapsed' : ''}">${this.escapeHtml(memory.content)}</div>
                    ${memory.content && memory.content.length > 200 ? '<button class="content-toggle-btn" data-action="toggle-content">▼ ' + this.escapeHtml(this.t('modal.memoryDetails.showFullContent', 'Show full content')) + '</button>' : ''}
                </div>

                ${memory.tags && memory.tags.length > 0 ? `
                    <div class="memory-tags-section">
                        <h4 data-i18n="modal.memoryDetails.tags">${this.escapeHtml(this.t('modal.memoryDetails.tags', 'Tags'))}</h4>
                        <div class="memory-tags">
                            ${memory.tags.map(tag => `<span class="tag">${this.escapeHtml(tag)}</span>`).join('')}
                        </div>
                    </div>
                ` : ''}

                ${memory.metadata ? `
                    <div class="memory-metadata">
                        <h4 class="metadata-toggle" style="cursor: pointer; user-select: none;">
                            <span class="toggle-icon">▶</span> <span data-i18n="modal.memoryDetails.metadata">${this.escapeHtml(this.t('modal.memoryDetails.metadata', 'Metadata'))}</span>
                        </h4>
                        <div class="metadata-content">
                            ${this.renderMetadata(memory.metadata)}
                        </div>
                    </div>
                ` : ''}
            </div>
        `;
    }

    /**
     * Render metadata in a prettier format
     */
    renderMetadata(metadata) {
        if (!metadata || typeof metadata !== 'object') {
            return `<p class="metadata-empty" data-i18n="modal.memoryDetails.noMetadata">${this.escapeHtml(this.t('modal.memoryDetails.noMetadata', 'No metadata available'))}</p>`;
        }

        let html = '<div class="metadata-items">';

        for (const [key, value] of Object.entries(metadata)) {
            let displayValue;

            if (typeof value === 'string') {
                displayValue = `<span class="metadata-string">"${this.escapeHtml(value)}"</span>`;
            } else if (typeof value === 'number') {
                displayValue = `<span class="metadata-number">${value}</span>`;
            } else if (typeof value === 'boolean') {
                displayValue = `<span class="metadata-boolean">${value}</span>`;
            } else if (Array.isArray(value)) {
                displayValue = `<span class="metadata-array">[${value.map(v =>
                    typeof v === 'string' ? `"${this.escapeHtml(v)}"` : (v !== null && typeof v === "object" ? this.escapeHtml(JSON.stringify(v)) : v)
                ).join(', ')}]</span>`;
            } else {
                displayValue = `<span class="metadata-object">${this.escapeHtml(JSON.stringify(value))}</span>`;
            }

            html += `
                <div class="metadata-item">
                    <span class="metadata-key">${this.escapeHtml(key)}:</span>
                    <span class="metadata-value">${displayValue}</span>
                </div>
            `;
        }

        html += '</div>';
        return html;
    }

    /**
     * Delete memory
     */
    async deleteMemory(memory) {
        if (!confirm(this.t('modal.memoryDetails.confirmDelete', 'Are you sure you want to delete this memory? This action cannot be undone.'))) {
            return;
        }

        try {
            await this.apiCall(`/memories/${memory.content_hash}`, 'DELETE');
            this.closeModal(document.getElementById('memoryModal'));
            this.showToast(this.t('toast.memoryDeletedSuccess', 'Memory deleted successfully'), 'success');

            // Refresh current view
            if (this.currentView === 'dashboard') {
                this.loadDashboardData();
            } else if (this.currentView === 'search') {
                this.searchResults = this.searchResults.filter(m => m.memory.content_hash !== memory.content_hash);
                this.renderSearchResults(this.searchResults);
            } else if (this.currentView === 'browse') {
                // Refresh browse view (tags cloud)
                this.loadBrowseData();
            }
        } catch (error) {
            console.error('Error deleting memory:', error);
            this.showToast(this.t('toast.memoryDeleteFailed', 'Failed to delete memory'), 'error');
        }
    }

    /**
     * Edit memory
     */
    editMemory(memory) {
        // Close the memory details modal first
        this.closeModal(document.getElementById('memoryModal'));

        // Open the add memory modal with pre-filled data
        const modal = document.getElementById('addMemoryModal');
        const title = modal.querySelector('.modal-header h3');
        const saveBtn = document.getElementById('saveMemoryBtn');

        // Update modal for editing
        this.setTranslatedText(title, 'modal.addMemory.editTitle', 'Edit Memory');
        this.setTranslatedText(saveBtn, 'modal.addMemory.update', 'Update Memory');

        // Pre-fill the form with existing data
        document.getElementById('memoryContent').value = memory.content || '';

        // Handle tags - ensure they're displayed correctly
        const tagsValue = memory.tags && Array.isArray(memory.tags) ? memory.tags.join(', ') : '';
        document.getElementById('memoryTags').value = tagsValue;

        document.getElementById('memoryType').value = memory.memory_type || 'note';


        // Store the memory being edited
        this.editingMemory = memory;

        this.openModal(modal);

        // Use setTimeout to ensure modal is fully rendered before setting values
        setTimeout(() => {
            document.getElementById('memoryContent').focus();
        }, 100);
    }

    /**
     * Share memory
     */
    shareMemory(memory) {
        const link = this.getMemoryUrl(memory.content_hash, this.openMemoryStore);

        if (navigator.share) {
            navigator.share({
                title: this.t('modal.memoryDetails.shareTitle', 'Memory from MCP Memory Service'),
                url: link
            }).catch(err => {
                if (err.name === 'AbortError') return; // user dismissed the share sheet
                this.copyMemoryLink(link);
            });
        } else {
            this.copyMemoryLink(link);
        }
    }

    copyMemoryLink(link) {
        navigator.clipboard.writeText(link).then(() => {
            this.showToast(this.t('toast.linkCopied', 'Memory link copied to clipboard'), 'success');
        }).catch(err => {
            console.error('Could not copy link: ', err);
            this.showToast(this.t('toast.copyFailed', 'Failed to copy to clipboard'), 'error');
        });
    }

    copyMemoryContent(memory) {
        this.fallbackShare({
            content: memory.content,
            tags: memory.tags || [],
            type: memory.memory_type || 'note',
            created: new Date(memory.created_at * 1000).toISOString(),
            id: memory.content_hash
        });
    }

    /**
     * Fallback share method (copy to clipboard)
     */
    fallbackShare(shareData) {
        const shareText = `Memory Content:\n${shareData.content}\n\nTags: ${shareData.tags.join(', ')}\nType: ${shareData.type}\nCreated: ${shareData.created}`;

        navigator.clipboard.writeText(shareText).then(() => {
            this.showToast(this.t('toast.copySuccess', 'Memory copied to clipboard'), 'success');
        }).catch(err => {
            console.error('Could not copy text: ', err);
            this.showToast(this.t('toast.copyFailed', 'Failed to copy to clipboard'), 'error');
        });
    }

    /**
     * Handle data export
     */
    async handleExportData() {
        this._clearOperationError('export');
        try {
        this.showToast(this.t('toast.exportPreparing', 'Preparing export...'), 'info');

            // Fetch all memories using pagination
            const allMemories = [];
            const pageSize = 100; // Reasonable batch size
            let page = 1;
            let hasMore = true;
            let totalMemories = 0;

            while (hasMore) {
                const response = await this.apiCall(`/memories?page=${page}&page_size=${pageSize}`);

                if (page === 1) {
                    totalMemories = response.total;
                }

                if (response.memories && response.memories.length > 0) {
                    allMemories.push(...response.memories);
                    hasMore = response.has_more;
                    page++;

                    // Update progress
                    this.showToast(
                        this.t('toast.exportFetching', 'Fetching memories... ({current}/{total})', {
                            current: allMemories.length,
                            total: totalMemories
                        }),
                        'info'
                    );
                } else {
                    hasMore = false;
                }
            }

            const data = {
                export_date: new Date().toISOString(),
                total_memories: totalMemories,
                exported_memories: allMemories.length,
                memories: allMemories
            };

            const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `mcp-memories-export-${new Date().toISOString().split('T')[0]}.json`;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);

            this.showToast(
                this.t('toast.exportSuccess', 'Successfully exported {count} memories', { count: allMemories.length }),
                'success'
            );
        } catch (error) {
            console.error('Export error:', error);
            this._reportOperationError(
                'export',
                { key: 'toast.exportFailed', fallback: 'Failed to export data' },
                { key: 'actions.exportData', fallback: 'Export Data' }
            );
        }
    }

    /**
    * Render recent memories
    */
    renderRecentMemories(memories) {
    const container = document.getElementById('recentMemoriesList');

    if (!container) {
    console.error('recentMemoriesList container not found');
    return;
    }

    if (!memories || memories.length === 0) {
    container.innerHTML = `<p class="empty-state"><span data-i18n="sections.recentMemoriesEmpty">${this.escapeHtml(this.t('sections.recentMemoriesEmpty', 'No memories found.'))}</span> <a href="#" data-action="add-memory" data-i18n="sections.addFirstMemory">${this.escapeHtml(this.t('sections.addFirstMemory', 'Add your first memory'))}</a></p>`;
    return;
    }

    // Group document chunks by upload_id
        const groupedMemories = this.groupMemoriesByUpload(memories);

    container.innerHTML = groupedMemories.map(group => {
    if (group.type === 'document') {
            return this.renderDocumentGroup(group);
            } else {
                return this.renderMemoryCard(group.memory);
            }
        }).join('');

        // Each selector returns only its own card type, in display order.
        const singles = groupedMemories.filter(group => group.type === 'single');
        const documents = groupedMemories.filter(group => group.type === 'document');
        container.querySelectorAll('.memory-card').forEach((card, index) => {
            const { memory } = singles[index];
            card.addEventListener('click', () => this.handleMemoryClick(memory));
        });

        // Add click handlers for document groups
        container.querySelectorAll('.document-group').forEach((groupEl, index) => {
            const group = documents[index];
            if (group) {
                groupEl.addEventListener('click', (e) => {
                    // Don't trigger if clicking on action buttons
                    if (e.target.closest('.document-actions')) return;
                    this.showDocumentChunks(group);
                });
            }
        });

        // Add click handlers for document action buttons
        container.querySelectorAll('.document-group').forEach((groupEl, index) => {
            const group = documents[index];
            if (group) {
                // View chunks button
                const viewBtn = groupEl.querySelector('.btn-view-chunks');
                if (viewBtn) {
                    viewBtn.addEventListener('click', (e) => {
                        e.stopPropagation();
                        this.showDocumentChunks(group);
                    });
                }

                // Remove button
                const removeBtn = groupEl.querySelector('.btn-remove');
                if (removeBtn) {
                    // A re-render during a removal must not hand out a fresh, enabled button.
                    this._trackRemovalButton(group.upload_id, removeBtn);
                    removeBtn.addEventListener('click', async (e) => {
                        e.stopPropagation();
                        await this.removeDocument(group.upload_id, group.source_file, removeBtn);
                        // removeDocument() already handles view refresh
                    });
                }
            }
        });
    }

    /**
     * Group memories by upload_id for document chunks
     */
    groupMemoriesByUpload(memories) {
        const groups = [];
        const documentGroups = new Map();
        const processedHashes = new Set();

        for (const memory of memories) {
            // Check if this is a document chunk
            const isDocumentChunk = memory.metadata && memory.metadata.upload_id;

            if (isDocumentChunk && !processedHashes.has(memory.content_hash)) {
                const uploadId = memory.metadata.upload_id;
                const sourceFile = memory.metadata.source_file || this.t('documents.unknownFile', 'Unknown file');

                if (!documentGroups.has(uploadId)) {
                    documentGroups.set(uploadId, {
                        upload_id: uploadId,
                        source_file: sourceFile,
                        memories: [],
                        created_at: memory.created_at,
                        tags: new Set()
                    });
                }

                const group = documentGroups.get(uploadId);
                group.memories.push(memory);
                for (const tag of memory.tags || []) {
                    group.tags.add(tag);
                }
                processedHashes.add(memory.content_hash);
            } else if (!processedHashes.has(memory.content_hash)) {
                // Regular memory
                groups.push({
                    type: 'single',
                    memory: memory
                });
                processedHashes.add(memory.content_hash);
            }
        }

        // Convert document groups to array format
        for (const group of documentGroups.values()) {
            groups.push({
                type: 'document',
                upload_id: group.upload_id,
                source_file: group.source_file,
                memories: group.memories,
                created_at: group.created_at,
                tags: Array.from(group.tags)
            });
        }

        // Sort by creation time (most recent first)
        groups.sort((a, b) => {
            const timeA = a.type === 'document' ? a.created_at : a.memory.created_at;
            const timeB = b.type === 'document' ? b.created_at : b.memory.created_at;
            return timeB - timeA;
        });

        return groups;
    }

    /**
     * Render a document group card
     */
    renderDocumentGroup(group) {
        const createdDate = new Date(group.created_at * 1000).toLocaleDateString();
        const fileName = this.escapeHtml(group.source_file);
        const chunkCount = group.memories.length;
        // Filter out metadata tags AND tags that are too long (likely corrupted/malformed)
        const uniqueTags = [...new Set(group.tags.filter(tag =>
            !tag.startsWith('upload_id:') &&
            !tag.startsWith('source_file:') &&
            !tag.startsWith('file_type:') &&
            tag.length < 100  // Reject tags longer than 100 chars (likely corrupted metadata)
        ))];

        return `
            <div class="document-group" data-upload-id="${this.escapeHtml(group.upload_id)}">
                <div class="document-header">
                    <div class="document-icon"><svg width="20" height="20" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true"><path d="M14 2H6c-1.1 0-2 .9-2 2v16c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2V8l-6-6zm2 16H8v-2h8v2zm0-4H8v-2h8v2zm-3-5V3.5L18.5 9H13z"/></svg></div>
                    <div class="document-info">
                        <div class="document-title">${fileName}</div>
                        <div class="document-meta">
                            ${chunkCount} chunks • ${createdDate} ${this.renderTimeIcon(group.created_at)}
                        </div>
                    </div>
                </div>
                <div class="document-preview">
                    ${group.memories[0] ? this.escapeHtml(group.memories[0].content.substring(0, 150)) + (group.memories[0].content.length > 150 ? '...' : '') : this.escapeHtml(this.t('documents.noPreview', 'No content preview available'))}
                </div>
                ${uniqueTags.length > 0 ? `
                    <div class="document-tags">
                        ${uniqueTags.slice(0, 3).map(tag => `<span class="tag">${this.escapeHtml(tag)}</span>`).join('')}
                        ${uniqueTags.length > 3 ? `<span class="tag more">+${uniqueTags.length - 3} more</span>` : ''}
                    </div>
                ` : ''}
                <div class="document-actions">
                    <button class="btn-icon btn-view-chunks" title="${this.escapeHtml(this.t('documents.viewAllChunksTip', 'View all chunks'))}"
                            data-i18n-title="documents.viewAllChunksTip">
                        <svg width="16" height="16" fill="currentColor" viewBox="0 0 24 24">
                            <path d="M12 4.5C7 4.5 2.73 7.61 1 12c1.73 4.39 6 7.5 11 7.5s9.27-3.11 11-7.5c-1.73-4.39-6-7.5-11-7.5zM12 17c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5zm0-8c-1.66 0-3 1.34-3 3s1.34 3 3 3 3-1.34 3-3-1.34-3-3-3z"/>
                        </svg>
                        <span data-i18n="documents.viewChunks">${this.escapeHtml(this.t('documents.viewChunks', 'View Chunks'))}</span>
                    </button>
                    <button class="btn-icon btn-remove" title="${this.escapeHtml(this.t('documents.removeTip', 'Remove document'))}"
                            data-i18n-title="documents.removeTip">
                        <svg width="16" height="16" fill="currentColor" viewBox="0 0 24 24">
                            <path d="M6 19c0 1.1.9 2 2 2h8c1.1 0 2-.9 2-2V7H6v12zM19 4h-3.5l-1-1h-5l-1 1H5v2h14V4z"/>
                        </svg>
                        <span data-i18n="documents.remove">${this.escapeHtml(this.t('documents.remove', 'Remove'))}</span>
                    </button>
                </div>
            </div>
        `;
    }

    /**
     * Show document chunks in a modal
     */
    showDocumentChunks(group) {
        const modal = document.createElement('div');
        modal.className = 'modal-overlay';
        modal.innerHTML = `
            <div class="modal-content large-modal">
                <div class="modal-header">
                    <h3>${this.escapeHtml(group.source_file)}</h3>
                    <button class="modal-close">&times;</button>
                </div>
                <div class="modal-body">
                    <div class="document-chunks">
                        ${group.memories.map((memory, index) => `
                            <div class="chunk-item">
                                <div class="chunk-header">
                                    <span class="chunk-number">Chunk ${index + 1}</span>
                                    <div class="chunk-meta">
                                        ${memory.metadata && memory.metadata.page ? `Page ${this.escapeHtml(memory.metadata.page)} • ` : ''}
                                        ${memory.content.length} chars
                                    </div>
                                </div>
                                <div class="chunk-content">
                                    ${this.escapeHtml(memory.content)}
                                </div>
                                ${memory.tags && memory.tags.length > 0 ? `
                                    <div class="chunk-tags">
                                        ${memory.tags.map(tag => `<span class="tag">${this.escapeHtml(tag)}</span>`).join('')}
                                    </div>
                                ` : ''}
                            </div>
                        `).join('')}
                    </div>
                </div>
            </div>
        `;

        document.body.appendChild(modal);

        // Add active class to show modal (required for display: flex)
        setTimeout(() => modal.classList.add('active'), 10);

        // Add close handlers
        const closeModal = () => {
            modal.classList.remove('active');
            setTimeout(() => document.body.removeChild(modal), 300);
        };
        modal.querySelector('.modal-close').addEventListener('click', closeModal);
        modal.addEventListener('click', (e) => {
            if (e.target === modal) closeModal();
        });
    }

    /**
     * Render tags in sidebar
     */
    renderTagsSidebar(tags) {
        const container = document.getElementById('tagsCloudContainer');

        if (!container) {
            console.warn('tagsCloudContainer element not found - skipping tags sidebar rendering');
            return;
        }

        if (!tags || tags.length === 0) {
            container.innerHTML = `<div class="no-tags" data-i18n="browse.noTagsShort">${this.escapeHtml(this.t('browse.noTagsShort', 'No tags found.'))}</div>`;
            return;
        }

        // Take top tags for sidebar display
        const topTags = tags.slice(0, 10);
        container.innerHTML = topTags.map(tagData => `
            <div class="tag-item" data-tag="${this.escapeHtml(tagData.tag)}">
                <span class="tag-name">${this.escapeHtml(tagData.tag)}</span>
                <span class="tag-count">${tagData.count}</span>
            </div>
        `).join('');

        // Add click handlers
        container.querySelectorAll('.tag-item').forEach(item => {
            item.addEventListener('click', () => {
                const tagName = item.dataset.tag;
                const searchInput = document.getElementById('searchInput');
                searchInput.value = `#${tagName}`;
                this.handleSearch(`#${tagName}`);
            });
        });
    }

    /**
     * Render search results
     */
    renderSearchResults(results) {
        const container = document.getElementById('searchResultsList');

        if (!results || results.length === 0) {
            container.innerHTML = `<p class="empty-state" data-i18n="search.results.none">${this.escapeHtml(this.t('search.results.none', 'No results found. Try a different search term.'))}</p>`;
            return;
        }

        container.innerHTML = results.map(result => this.renderMemoryCard(result.memory, result)).join('');

        // Add click handlers
        container.querySelectorAll('.memory-card').forEach((card, index) => {
            card.addEventListener('click', () => this.handleMemoryClick(results[index].memory));
        });
    }

    /**
    * Render a memory card
    */
    renderMemoryCard(memory, searchResult = null) {
    const createdDate = new Date(memory.created_at * 1000).toLocaleDateString();
    const relevanceScore = searchResult &&
    searchResult.similarity_score !== null &&
    searchResult.similarity_score !== undefined &&
    !isNaN(searchResult.similarity_score) &&
    searchResult.similarity_score > 0
    ? (searchResult.similarity_score * 100).toFixed(1)
    : null;

    // Truncate content to 150 characters for preview
    const truncatedContent = memory.content.length > 150
    ? memory.content.substring(0, 150) + '...'
    : memory.content;

    return `
    <div class="memory-card" data-memory-id="${this.escapeHtml(memory.content_hash)}">
        ${this.renderQualityBadge(memory)}
    <div class="memory-header">
        <div class="memory-meta">
            ${memory.memory_type ? `<span class="memory-type" data-type="${this.escapeHtml(memory.memory_type)}">${this.escapeHtml(memory.memory_type)}</span>` : ''}
            <span>${createdDate} ${this.renderTimeIcon(memory.created_at)}</span>
            ${relevanceScore ? `<span>${relevanceScore}% match</span>` : ''}
        </div>
                </div>

    <div class="memory-content">
    ${this.escapeHtml(truncatedContent)}
    </div>

        ${memory.tags && memory.tags.length > 0 ? `
                <div class="memory-tags">
                        ${memory.tags.map(tag => `<span class="tag">${this.escapeHtml(tag)}</span>`).join('')}
                    </div>
                ` : ''}
            </div>
        `;
    }

    /**
     * Update dashboard statistics
     */
    updateDashboardStats(stats) {
        const totalMemoriesEl = document.getElementById('totalMemories');
        if (totalMemoriesEl) {
            totalMemoriesEl.textContent = stats.total_memories || '0';
        }

        const recentMemoriesEl = document.getElementById('recentMemories');
        if (recentMemoriesEl) {
            recentMemoriesEl.textContent = stats.memories_this_week || '0';
        }

        const uniqueTagsEl = document.getElementById('uniqueTags');
        if (uniqueTagsEl) {
            uniqueTagsEl.textContent = stats.unique_tags || '0';
        }

        const storageBackendEl = document.getElementById('storageBackend');
        if (storageBackendEl) {
            storageBackendEl.textContent = stats.backend || 'unknown';
        }
    }

    /**
     * Update search results count
     */
    updateResultsCount(count) {
        // Same split as searchDocumentContent(): the stored key is what a
        // later language switch fills, so 1 and every other count stay apart.
        const key = count === 1 ? 'search.results.count.one' : 'search.results.count';
        const fallback = count === 1 ? '{count} result' : '{count} results';
        this.setCountedText(document.getElementById('resultsCount'), key, fallback, count);
    }

    /**
     * Update active filters display
     */
    updateActiveFilters() {
        const activeFiltersContainer = document.getElementById('activeFilters');
        const filtersList = document.getElementById('activeFiltersList');

        if (!activeFiltersContainer || !filtersList) return;

        const { tagFilter, dateFilter, typeFilter } = this.activeSearch ?? {
            tagFilter: document.getElementById('tagFilter')?.value,
            dateFilter: document.getElementById('dateFilter')?.value,
            typeFilter: document.getElementById('typeFilter')?.value,
        };

        const filters = [];

        if (tagFilter) {
            const tags = tagFilter.split(',').map(t => t.trim()).filter(t => t);
            tags.forEach(tag => {
                filters.push({
                    type: 'tag',
                    value: tag,
                    label: this.t('search.filters.activeTag', 'Tag: {tag}', { tag })
                });
            });
        }

        if (dateFilter) {
            const dateLabels = {
                'today': this.t('search.filters.date.today', 'Today'),
                'yesterday': this.t('search.filters.date.yesterday', 'Yesterday'),
                'week': this.t('search.filters.date.week', 'This week'),
                'month': this.t('search.filters.date.month', 'This month'),
                'quarter': this.t('search.filters.date.quarter', 'This quarter'),
                'year': this.t('search.filters.date.year', 'This year')
            };
            filters.push({
                type: 'date',
                value: dateFilter,
                label: this.t('search.filters.activeDate', 'Date: {date}', { date: dateLabels[dateFilter] || dateFilter })
            });
        }

        if (typeFilter) {
            const typeLabels = {
                'note': this.t('search.filters.type.note', 'Notes'),
                'code': this.t('search.filters.type.code', 'Code'),
                'reference': this.t('search.filters.type.reference', 'References'),
                'idea': this.t('search.filters.type.idea', 'Ideas')
            };
            filters.push({
                type: 'type',
                value: typeFilter,
                label: this.t('search.filters.activeType', 'Type: {type}', { type: typeLabels[typeFilter] || typeFilter })
            });
        }

        if (filters.length === 0) {
            activeFiltersContainer.style.display = 'none';
            return;
        }

        activeFiltersContainer.style.display = 'block';
        filtersList.innerHTML = filters.map(filter => `
            <div class="filter-pill">
                ${this.escapeHtml(filter.label)}
                <button class="remove-filter" data-filter-type="${this.escapeHtml(filter.type)}" data-filter-value="${this.escapeHtml(filter.value)}">
                    ×
                </button>
            </div>
        `).join('');

        // Assigned, not added: this runs on every filter change and language
        // switch, and each added listener would remove the filter once more.
        filtersList.onclick = (e) => {
            const button = e.target.closest('.remove-filter');
            if (!button) return;

            const type = button.dataset.filterType;
            const value = button.dataset.filterValue;
            this.removeFilter(type, value);
        };
    }

    /**
     * Remove a specific filter
     */
    removeFilter(type, value) {
        switch (type) {
            case 'tag':
                const tagInput = document.getElementById('tagFilter');
                if (tagInput) {
                    const tags = tagInput.value.split(',').map(t => t.trim()).filter(t => t && t !== value);
                    tagInput.value = tags.join(', ');
                }
                break;
            case 'date':
                const dateSelect = document.getElementById('dateFilter');
                if (dateSelect) {
                    dateSelect.value = '';
                }
                break;
            case 'type':
                const typeSelect = document.getElementById('typeFilter');
                if (typeSelect) {
                    typeSelect.value = '';
                }
                break;
        }
        this.handleFilterChange();
    }

    /**
     * Clear all filters
     */
    clearAllFilters() {
        const tagFilter = document.getElementById('tagFilter');
        const dateFilter = document.getElementById('dateFilter');
        const typeFilter = document.getElementById('typeFilter');

        if (tagFilter) tagFilter.value = '';
        if (dateFilter) dateFilter.value = '';
        if (typeFilter) typeFilter.value = '';

        if (this.debounceTimer) clearTimeout(this.debounceTimer);
        this.pendingSearch = null;
        this.activeSearch = null;
        this._setFilterLoading(false);

        this.searchResults = [];
        this.renderSearchResults([]);
        this.updateResultsCount(0);
        this.updateActiveFilters();

        this.showToast(this.t('toast.filtersCleared', 'All filters cleared'), 'info');
    }

    /**
     * Handle live search toggle
     */
    handleLiveSearchToggle(event) {
        this.liveSearchEnabled = event.target.checked;
        const modeText = document.getElementById('searchModeText');
        if (modeText) {
            modeText.textContent = this.liveSearchEnabled
                ? this.t('search.modeLive', 'Live Search')
                : this.t('search.modeManual', 'Manual Search');
        }

        // Show a toast to indicate the mode change
        this.showToast(
            this.liveSearchEnabled
                ? this.t('toast.searchModeLive', 'Search mode: Live (searches as you type)')
                : this.t('toast.searchModeManual', 'Search mode: Manual (click Search button)'),
            'info'
        );
    }

    /**
     * Handle debounced filter changes for live search
     */
    handleDebouncedFilterChange() {
        // Clear any existing timer
        if (this.debounceTimer) {
            clearTimeout(this.debounceTimer);
        }

        // Only trigger search if live search is enabled
        if (this.liveSearchEnabled) {
            this.debounceTimer = setTimeout(() => {
                this.handleFilterChange();
            }, 300); // 300ms debounce
        }
    }

    /**
     * Handle memory added via SSE
     */
    handleMemoryAdded(memory) {
        if (this.currentView === 'dashboard') {
            this.loadDashboardData();
        }
    }

    /**
     * Handle memory deleted via SSE
     */
    handleMemoryDeleted(memoryId) {
        // Remove from current view
        const cards = document.querySelectorAll(`[data-memory-id="${memoryId}"]`);
        cards.forEach(card => card.remove());

        // Update search results if in search view
        if (this.currentView === 'search') {
            this.searchResults = this.searchResults.filter(r => r.memory.content_hash !== memoryId);
            this.updateResultsCount(this.searchResults.length);
        }
    }

    /**
     * Handle memory updated via SSE
     */
    handleMemoryUpdated(memory) {
        // Refresh relevant views
        if (this.currentView === 'dashboard') {
            this.loadDashboardData();
        }
    }

    /**
     * Update connection status indicator
     */
    updateConnectionStatus(status) {
        if (!this.statusIsland) return;
        // The island keeps the key, not the text, so a language switch re-renders it.
        const text = (key, fallback) => ({ key, fallback });
        let entry;
        switch (status) {
            case 'connected':
                entry = { state: 'ready', text: text('status.connected', 'Connected') };
                break;
            case 'connecting':
                entry = { state: 'busy', progress: 'unknown', text: text('status.connecting', 'Connecting...') };
                break;
            case 'disconnected':
                // The stream retries by itself with a growing delay; the action skips the wait.
                // It is offered only where a new attempt can help, not while signed out.
                entry = {
                    state: 'error',
                    text: text('status.disconnected', 'Disconnected'),
                    actions: this.authState.requiresAuth && !this.authState.isAuthenticated ? [] : [{
                        id: 'reconnect',
                        label: text('island.reconnect', 'Reconnect'),
                        run: () => this.setupSSE(),
                    }],
                };
                break;
            case 'unauthorized':
                // The server refused the stream ticket (401/403): trying again cannot help.
                entry = { state: 'error', text: text('error.authRequired', 'Authentication required') };
                break;
            default:
                entry = { state: 'error', text: text('status.unknown', 'Unknown') };
        }
        entry.label = text('island.source.connection', 'Live updates');
        // A connection failure is not dismissible: it ends with the next report of this source.
        this.statusIsland.report('connection', entry);
    }

    /**
     * Create the header's status island. It is an addition: if the script is missing
     * or the island throws, the dashboard works without it.
     */
    setupStatusIsland() {
        this.statusIsland = null;
        try {
            const root = document.getElementById('statusIsland');
            if (root && typeof StatusIsland === 'function') {
                this.statusIsland = new StatusIsland({ root, t: (key, fallback, vars) => this.t(key, fallback, vars) });
            }
        } catch (error) {
            console.warn('Status island unavailable:', error);
        }
    }

    /**
     * Generic API call wrapper
     */
    async apiCall(endpoint, method = 'GET', data = null) {
        const options = {
            method: method,
            headers: {
                'Content-Type': 'application/json',
            }
        };

        // Add authentication headers
        if (this.authState.apiKey) {
            options.headers['X-API-Key'] = this.authState.apiKey;
        } else if (this.authState.oauthToken) {
            options.headers['Authorization'] = `Bearer ${this.authState.oauthToken}`;
        }

        if (data) {
            options.body = JSON.stringify(data);
        }

        const response = await fetch(`${this.apiBase}${endpoint}`, options);

        // Handle 401 responses
        if (response.status === 401) {
            this.handleAuthFailure();
            const authError = new Error(this.t('error.authRequired', 'Authentication required'));
            authError.status = 401;
            throw authError;
        }

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            // Preserve the HTTP status + parsed detail on the thrown Error so
            // callers can branch on machine-readable values instead of
            // substring-matching the human-readable message (which breaks on
            // wording / translation changes — see PR #807 review).
            // `detail` is not always a string: the OAuth scope checks send
            // {error, error_description} and request validation sends a list.
            // Error() stringified those to "[object Object]" in every toast
            // (#1743), so only non-empty strings become the message.
            const detail = errorData.detail;
            const text = (value) => (typeof value === 'string' && value) || null;
            const message = text(detail) || text(detail?.error_description)
                || text(detail?.error) || `HTTP ${response.status}`;
            const err = new Error(message);
            err.status = response.status;
            err.detail = errorData.detail;
            err.body = errorData;
            throw err;
        }

        return await response.json();
    }

    /**
     * Handle authentication failure (401 response)
     */
    handleAuthFailure() {
        // During startup, various components (setupServerManagement, SSE) may
        // fire API calls before auth is established. Don't clear stored
        // credentials for those early 401s — they'll be validated properly
        // by detectAuthRequirement.
        if (!this.authState.initComplete) {
            console.debug('Ignoring 401 during init — auth not yet established');
            return;
        }

        // After init, a 401 on an already-authenticated session means
        // credentials are no longer valid (e.g., server restarted with a new
        // key, token expired). Notify the user so they can re-authenticate.
        // Debounce: only show the toast once per 30 seconds to avoid spam from
        // polling loops (sync status, SSE reconnect) all hitting 401 at once.
        if (this.authState.isAuthenticated) {
            const now = Date.now();
            if (!this._lastAuthFailureToast || (now - this._lastAuthFailureToast) > 30000) {
                this._lastAuthFailureToast = now;
                console.warn('Got 401 despite being authenticated — credentials may have been invalidated');
                this.showToast(this.t('toast.authSessionExpired', 'Session expired or credentials changed. Please refresh the page.'), 'warning');
            }
            // Mark as unauthenticated so the next 401 triggers the full
            // re-auth flow (clear credentials + show modal) instead of
            // toasting indefinitely with invalid credentials.
            this.authState.isAuthenticated = false;
            return;
        }

        // Genuinely unauthenticated after init — clear and re-prompt.
        this._clearCredentials();
        this.showAuthModal();
    }

    /**
     * Clear stored credentials from both in-memory state and localStorage.
     */
    _clearCredentials() {
        this.authState.apiKey = null;
        this.authState.oauthToken = null;
        localStorage.removeItem('mcp_api_key');
        localStorage.removeItem('mcp_oauth_token');
    }

    /**
     * Show authentication modal
     */
    showAuthModal() {
        const modal = document.getElementById('authModal');
        if (modal) {
            this.openModal(modal);
        }
    }

    /**
     * Authenticate with API key
     */
    async authenticateWithApiKey(apiKey) {
        // Set API key in state temporarily for the validation call
        this.authState.apiKey = apiKey;

        // Validate against an authenticated endpoint — /health never requires
        // auth so it would accept any key (see issue #591)
        try {
            await this.apiCall('/health/detailed');

            // Key is valid — persist it and complete initialization
            localStorage.setItem('mcp_api_key', apiKey);
            this.authState.isAuthenticated = true;
            this.authState.authMethod = 'api_key';
            this.authState.initComplete = true;

            // Close modal
            const modal = document.getElementById('authModal');
            if (modal) {
                this.closeModal(modal);
            }

            // Start deferred background services now that auth is ready
            this.setupServerManagement();
            this.setupSSE();

            // Load dashboard data
            await this.loadVersion();
            await this.loadDashboardData();
            this.restoreViewFromUrl();
            await this.openMemoryFromUrl();
            this.checkSyncStatus();
            this.startSyncStatusMonitoring();
            this.showToast(this.t('toast.authSuccess', 'Authentication successful'), 'success');

            return true;
        } catch (error) {
            // Key is invalid — clean up
            this.showToast(this.t('toast.authFailed', 'Authentication failed. Please check your API key.'), 'error');
            this._clearCredentials();
            return false;
        }
    }

    /**
     * Setup authentication event listeners
     */
    setupAuthListeners() {
        const apiKeyBtn = document.getElementById('authWithApiKey');
        const apiKeyInput = document.getElementById('apiKeyInput');

        if (apiKeyBtn && apiKeyInput) {
            apiKeyBtn.addEventListener('click', async () => {
                const apiKey = apiKeyInput.value.trim();
                if (apiKey) {
                    await this.authenticateWithApiKey(apiKey);
                }
            });

            // Allow Enter key to submit
            apiKeyInput.addEventListener('keypress', async (e) => {
                if (e.key === 'Enter') {
                    const apiKey = apiKeyInput.value.trim();
                    if (apiKey) {
                        await this.authenticateWithApiKey(apiKey);
                    }
                }
            });
        }

        const oauthBtn = document.getElementById('authWithOAuth');
        if (oauthBtn) {
            oauthBtn.addEventListener('click', () => {
                // Redirect to OAuth authorization endpoint
                window.location.href = 'oauth/authorize';
            });
        }
    }

    /**
     * Setup server management event listeners
     */
    setupServerManagement() {
        const checkBtn = document.getElementById('checkUpdatesBtn');
        const updateBtn = document.getElementById('updateServerBtn');
        const restartBtn = document.getElementById('restartServerBtn');

        if (checkBtn) {
            checkBtn.addEventListener('click', () => this.checkForUpdates());
        }
        if (updateBtn) {
            updateBtn.addEventListener('click', () => this.updateAndRestart());
        }
        if (restartBtn) {
            restartBtn.addEventListener('click', () => this.restartServer());
        }

        // Load server status when settings open
        this.loadServerStatus();
    }

    /**
     * Load server status information
     */
    async loadServerStatus() {
        try {
            const data = await this.apiCall('/server/status');
            const pidEl = document.getElementById('settingsServerPid');
            const platformEl = document.getElementById('settingsServerPlatform');
            if (pidEl) pidEl.textContent = data.pid || '-';
            if (platformEl) platformEl.textContent = `${data.platform || '-'} / Python ${data.python_version || '-'}`;
        } catch (error) {
            console.error('Failed to load server status:', error);
        }
    }

    /**
     * Check for available updates
     */
    async checkForUpdates() {
        const statusEl = document.getElementById('settingsUpdateAvailable');
        const updateBtn = document.getElementById('updateServerBtn');
        const actionStatus = document.getElementById('serverActionStatus');
        const actionText = document.getElementById('serverActionText');

        if (actionStatus) { actionStatus.style.display = 'flex'; }
        this.setTranslatedText(actionText, 'modal.settings.server.checking', 'Checking for updates...');

        try {
            const data = await this.apiCall('/server/version/check');
            if (actionStatus) { actionStatus.style.display = 'none'; }

            if (data.update_available) {
                if (statusEl) {
                    this.setTranslatedText(statusEl, 'modal.settings.server.commitsAvailable', 'Yes - {count} commit(s) available', { count: data.commits_behind });
                    statusEl.style.color = 'var(--success, #10b981)';
                    statusEl.style.fontWeight = '600';
                }
                if (updateBtn) { updateBtn.style.display = 'inline-flex'; }
                this.showToast(this.t('modal.settings.server.updatesAvailable', '{count} update(s) available', { count: data.commits_behind }), 'info');
            } else {
                if (statusEl) {
                    this.setTranslatedText(statusEl, 'modal.settings.server.upToDate', 'Up to date');
                    statusEl.style.color = 'var(--text-secondary)';
                }
                if (updateBtn) { updateBtn.style.display = 'none'; }
                this.showToast(this.t('modal.settings.server.alreadyUpToDate', 'Already up to date.'), 'success');
            }
        } catch (error) {
            if (actionStatus) { actionStatus.style.display = 'none'; }
            this.setTranslatedText(statusEl, 'modal.settings.server.checkFailed', 'Check failed');
            this.showToast(this.t('modal.settings.server.checkFailedWithError', 'Failed to check for updates: {error}', { error: error.message }), 'error');
        }
    }

    /**
     * Update and restart the server.
     *
     * Backend may refuse with HTTP 409 if the working tree is dirty (#729);
     * we surface the detail and offer a force-retry confirmation. On success
     * we capture pre-restart pid + version so pollServerHealth can verify
     * the process actually rolled over instead of trusting /api/health.
     */
    async updateAndRestart(force = false) {
        if (!force && !confirm(this.t('modal.settings.server.confirmUpdate', 'This will pull the latest code, install dependencies, and restart the server. Continue?'))) {
            return;
        }

        this._clearOperationError('server-update');
        const actionStatus = document.getElementById('serverActionStatus');
        const actionText = document.getElementById('serverActionText');

        if (actionStatus) { actionStatus.style.display = 'flex'; }
        this.setTranslatedText(actionText, 'modal.settings.server.pulling', 'Pulling updates and installing...');

        try {
            const data = await this.apiCall('/server/update', 'POST', { confirm: true, force });

            this.setTranslatedText(actionText, 'modal.settings.server.updateComplete', 'Update complete. Server restarting...');
            // Show captured git/pip output in console for diagnostics
            if (data.git_output) { console.info('git pull:\n' + data.git_output); }
            if (data.pip_output) { console.info('pip install:\n' + data.pip_output); }
            this.showRestartOverlay(data.pre_restart_pid, data.pre_restart_version);
        } catch (error) {
            if (actionStatus) { actionStatus.style.display = 'none'; }
            const msg = error.message || String(error);

            // 409 Conflict → dirty working tree. Offer force retry.
            // Gate on the HTTP status code (set by apiCall) instead of
            // substring-matching the message — error wording can change
            // between releases and gets translated, status codes don't.
            if (error.status === 409) {
                // Keep Settings visible while the force retry reports progress.
                // Only close it to reveal a persistent final/declined error.
                if (confirm(this.t('modal.settings.server.confirmForcePull', 'The server has uncommitted local changes that will block the pull.\n\n{error}\n\nForce-pull anyway? (Local changes may be overwritten.)', { error: msg }))) {
                    return this.updateAndRestart(true);
                }
                this._reportOperationError(
                    'server-update',
                    { key: 'modal.settings.server.updateBlocked', fallback: 'Update blocked: {error}', vars: { error: msg } },
                    { key: 'modal.settings.tabs.server', fallback: 'Server' }
                );
                return;
            }

            this._reportOperationError(
                'server-update',
                { key: 'modal.settings.server.updateFailed', fallback: 'Update failed: {error}', vars: { error: msg } },
                { key: 'modal.settings.tabs.server', fallback: 'Server' }
            );
        }
    }

    /**
     * Restart the server (no update). Captures pre-restart pid + version
     * so pollServerHealth can verify the process actually rolled over.
     */
    async restartServer() {
        if (!confirm(this.t('modal.settings.server.confirmRestart', 'Are you sure you want to restart the server? This will temporarily disconnect all clients.'))) {
            return;
        }

        this._clearOperationError('server-restart');
        try {
            const data = await this.apiCall('/server/restart', 'POST', { confirm: true });
            this.showRestartOverlay(data.pre_restart_pid, data.pre_restart_version);
        } catch (error) {
            // Server may have already started shutting down before responding
            if (error.message && error.message.includes('fetch')) {
                this.showRestartOverlay(null, null);
            } else {
                this._reportOperationError(
                    'server-restart',
                    { key: 'modal.settings.server.restartFailed', fallback: 'Restart failed: {error}', vars: { error: error.message } },
                    { key: 'modal.settings.tabs.server', fallback: 'Server' }
                );
            }
        }
    }

    /**
     * Show restart overlay and poll for server recovery.
     *
     * preRestartPid / preRestartVersion are captured before we kicked off
     * the restart so we can detect the silent-no-op case (#729): the server
     * answers /api/health (process never died) but pid+version are unchanged
     * → user thinks the update worked but is still on the old build.
     */
    showRestartOverlay(preRestartPid, preRestartVersion) {
        const overlay = document.getElementById('restartOverlay');
        const countdownEl = document.getElementById('restartCountdown');
        const statusEl = document.getElementById('restartStatus');

        if (overlay) { overlay.style.display = 'flex'; }
        // "Reconnecting in {seconds}s": the countdown span moves to wherever
        // the language puts {seconds}, and the interval below keeps updating it.
        const countdownLine = countdownEl ? countdownEl.parentElement : null;
        if (countdownLine) {
            const [before, after = ''] = this.t('modal.settings.server.reconnectingIn', 'Reconnecting in {seconds}s').split('{seconds}');
            countdownLine.replaceChildren(before, countdownEl, after);
        }

        let countdown = 5;
        let attempts = 0;
        const maxAttempts = 30;

        const countdownInterval = setInterval(() => {
            countdown--;
            if (countdownEl) { countdownEl.textContent = countdown; }
            if (countdown <= 0) {
                clearInterval(countdownInterval);
                this.pollServerHealth(statusEl, overlay, attempts, maxAttempts, preRestartPid, preRestartVersion);
            }
        }, 1000);
    }

    /**
     * Poll /server/status after restart and verify the process actually
     * rolled over (pid changed OR version changed). /api/health alone is
     * not enough because it answers OK on the original stale process.
     */
    async pollServerHealth(statusEl, overlay, attempts, maxAttempts, preRestartPid, preRestartVersion) {
        if (attempts >= maxAttempts) {
            this.setTranslatedText(statusEl, 'modal.settings.server.notBackOnline', 'Server did not come back online. Please check manually.');
            setTimeout(() => {
                if (overlay) { overlay.style.display = 'none'; }
            }, 5000);
            return;
        }

        this.setTranslatedText(statusEl, 'modal.settings.server.attempt', 'Attempt {attempt}/{max} - Waiting for server...', { attempt: attempts + 1, max: maxAttempts });

        try {
            // Probe /server/status (auth-protected); fall back to /api/health
            // if the call fails (e.g. before auth is re-established) so the
            // overlay still progresses for unauthenticated dashboards.
            let restarted = false;
            try {
                const status = await this.apiCall('/server/status');
                if (preRestartPid != null || preRestartVersion != null) {
                    const pidChanged = preRestartPid != null && status.pid !== preRestartPid;
                    const versionChanged = preRestartVersion != null && status.version !== preRestartVersion;
                    restarted = pidChanged || versionChanged;
                } else {
                    // No pre-restart baseline (e.g. shutdown before response) — accept any status response as recovery
                    restarted = true;
                }

                if (restarted) {
                    this.setTranslatedText(statusEl, 'modal.settings.server.backOnline', 'Server is back online (v{version}, pid {pid})! Reloading...', { version: status.version, pid: status.pid });
                    setTimeout(() => {
                        window.location.reload();
                    }, 1500);
                    return;
                }
                // Status responded but pid+version unchanged — process didn't actually restart.
                // Keep polling; on the final attempt we surface a warning below.
                if (attempts === maxAttempts - 1) {
                    this.setTranslatedText(statusEl, 'modal.settings.server.didNotRestart', 'Process did not restart (still pid {pid}, v{version}). The update may have failed silently — check server logs.', { pid: status.pid, version: status.version });
                    setTimeout(() => {
                        if (overlay) { overlay.style.display = 'none'; }
                    }, 8000);
                    return;
                }
            } catch (apiErr) {
                // /server/status unavailable (server still down or auth-gated) — try /api/health as a liveness probe
                const response = await fetch('api/health');
                if (response.ok && preRestartPid == null && preRestartVersion == null) {
                    this.setTranslatedText(statusEl, 'modal.settings.server.backOnlineReloading', 'Server is back online, reloading');
                    setTimeout(() => { window.location.reload(); }, 1500);
                    return;
                }
                // /api/health up but we have a baseline to compare — keep polling /server/status
            }
        } catch (e) {
            // Server not ready yet
        }

        setTimeout(() => {
            this.pollServerHealth(statusEl, overlay, attempts + 1, maxAttempts, preRestartPid, preRestartVersion);
        }, 2000);
    }

    /**
     * Modal management
     */
    openModal(modal) {
        modal.classList.add('active');
        document.body.style.overflow = 'hidden';

        // Focus first input
        const firstInput = modal.querySelector('input, textarea');
        if (firstInput) {
            firstInput.focus();
        }
    }

    closeModal(modal, { updateUrl = true } = {}) {
        const wasActive = modal.classList.contains('active');
        modal.classList.remove('active');
        document.body.style.overflow = '';

        // Closing the details modal also restores the address (only once per open)
        if (wasActive && updateUrl && modal.id === 'memoryModal') {
            this.clearMemoryUrl();
        }
    }

    /**
     * View document memory chunks
     */
    async viewDocumentMemory(uploadId) {
        try {
            const response = await this.apiCall(`/documents/search-content/${uploadId}`);

            if (response.status === 'success' || response.status === 'partial') {
                // Show modal
                const modal = document.getElementById('memoryViewerModal');
                const filename = document.getElementById('memoryViewerFilename');
                const stats = document.getElementById('memoryViewerStats');
                const chunksList = document.getElementById('memoryChunksList');

                filename.textContent = response.filename || this.t('documents.untitled', 'Document');
                const found = response.total_found;
                const key = found === 1
                    ? 'modal.memoryViewer.chunksFound.one'
                    : 'modal.memoryViewer.chunksFound';
                const fallback = found === 1 ? '{count} chunk found' : '{count} chunks found';
                this.setCountedText(stats, key, fallback, found);

                // Render chunks
                if (response.memories && response.memories.length > 0) {
                    const chunksHtml = response.memories.map((memory, index) => {
                        const chunkIndex = Number.isSafeInteger(memory.chunk_index) && memory.chunk_index >= 0
                            ? memory.chunk_index : index;
                        const page = memory.page ? ` • Page ${this.escapeHtml(memory.page)}` : '';
                        const contentPreview = memory.content.length > 300
                            ? memory.content.substring(0, 300) + '...'
                            : memory.content;

                        return `
                            <div class="memory-chunk-item">
                                <div class="chunk-header">
                                    <span class="chunk-number">Chunk ${chunkIndex + 1}${page}</span>
                                    <span class="chunk-hash" title="${this.escapeHtml(memory.content_hash)}">${this.escapeHtml(memory.content_hash.substring(0, 12))}...</span>
                                </div>
                                <div class="chunk-content">${this.escapeHtml(contentPreview)}</div>
                                <div class="chunk-tags">
                                    ${memory.tags.map(tag => `<span class="tag">${this.escapeHtml(tag)}</span>`).join('')}
                                </div>
                            </div>
                        `;
                    }).join('');

                    chunksList.innerHTML = chunksHtml;
                } else {
                    chunksList.innerHTML = `<p class="text-muted" data-i18n="documents.noChunks">${this.escapeHtml(this.t('documents.noChunks', 'No memory chunks found for this document.'))}</p>`;
                }

                modal.style.display = 'flex';

                if (response.status === 'partial') {
                    this.showToast(
                        this.t('toast.documentChunksPartial', 'Found {count} chunks (partial results)', {
                            count: response.total_found
                        }),
                        'warning'
                    );
                }
            } else {
                this.showToast(this.t('toast.loadDocumentMemoriesFail', 'Failed to load document memories'), 'error');
            }
        } catch (error) {
            console.error('Error viewing document memory:', error);
            this.showToast(this.t('toast.errorLoadingDocumentMemories', 'Error loading document memories'), 'error');
        }
    }

    /**
     * Close memory viewer modal
     */
    closeMemoryViewer() {
        const modal = document.getElementById('memoryViewerModal');
        if (modal) {
            modal.style.display = 'none';
        }
    }

    /**
     * Remove document and its memories
     */
    async removeDocument(uploadId, filename, button = null) {
        console.log('removeDocument called with:', { uploadId, filename, currentView: this.currentView });

        // One removal per upload: a second click after a re-render (Dashboard or
        // Documents) must not start another DELETE, and it must not clear the island
        // row that the running removal owns.
        if (this._pendingRemovals.has(uploadId)) {
            console.log('Removal already in flight for:', uploadId);
            return;
        }

        if (!confirm(this.t('documents.removeConfirm', 'Remove "{filename}" and all its memory chunks?\n\nThis action cannot be undone.', { filename }))) {
            console.log('User cancelled removal');
            return;
        }

        this._clearOperationError(`document-remove-${uploadId}`);
        this._pendingRemovals.add(uploadId);
        this._pendingRemovalButtons.set(uploadId, button);
        // No page overlay: the island shows the removal, the button shows it is running.
        if (button) button.disabled = true;
        this._reportOperation(`document-remove-${uploadId}`, {
            state: 'busy',
            progress: 'unknown',
            label: { fallback: filename },
            text: { key: 'island.document.removing', fallback: 'Removing document' },
        });
        try {
            console.log('Making DELETE request to:', `/documents/remove/${uploadId}`);

            const response = await this.apiCall(`/documents/remove/${uploadId}`, 'DELETE');

            console.log('Delete response:', response);

            if (response.status === 'success') {
                this.showToast(
                    this.t('toast.documentRemoved', 'Removed "{name}" ({count} memories deleted)', {
                        name: filename,
                        count: response.memories_deleted
                    }),
                    'success'
                );
                this.statusIsland?.clear(`document-remove-${uploadId}`);
                // Refresh the current view (Dashboard or Documents tab)
                console.log('Refreshing view:', this.currentView);
                if (this.currentView === 'dashboard') {
                    await this.loadDashboardData();
                } else if (this.currentView === 'documents') {
                    await this.loadUploadHistory();
                }
            } else {
                console.error('Removal failed with response:', response);
                this._reportOperationError(
                    `document-remove-${uploadId}`,
                    { key: 'toast.removeDocumentFailed', fallback: 'Failed to remove document' },
                    { fallback: filename }
                );
            }
        } catch (error) {
            console.error('Error removing document:', error);
            console.error('Error stack:', error.stack);
            this._reportOperationError(
                `document-remove-${uploadId}`,
                { key: 'toast.errorRemovingDocument', fallback: 'Error removing document' },
                { fallback: filename }
            );
        } finally {
            // A re-render while the request ran replaced the button we were handed;
            // re-enable the one that is on screen now so a failed removal can be
            // retried without waiting for the next render.
            const current = this._pendingRemovalButtons.get(uploadId) || button;
            this._pendingRemovals.delete(uploadId);
            this._pendingRemovalButtons.delete(uploadId);
            if (current) current.disabled = false;
        }
    }

    /**
     * Track the button that is currently on screen for an upload and keep it
     * disabled while a removal for that upload is in flight.
     */
    _trackRemovalButton(uploadId, button) {
        if (!button || !uploadId || !this._pendingRemovals.has(uploadId)) return;
        this._pendingRemovalButtons.set(uploadId, button);
        button.disabled = true;
    }

    /**
     * Search document content
     */
    async searchDocumentContent(query) {
        try {
            const resultsContainer = document.getElementById('docSearchResults');
            const resultsList = document.getElementById('docSearchResultsList');
            const resultsCount = document.getElementById('docSearchCount');

            // Use the regular search endpoint but filter for document memories
            // Higher n_results to ensure we get enough document results after filtering
            const response = await this.apiCall('/search', 'POST', {
                query: query,
                n_results: 100
            });

            if (response.results) {
                // Filter results to only show document-type memories
                const documentResults = response.results.filter(r =>
                    r.memory?.memory_type === 'document' || (r.memory?.tags && r.memory.tags.some(tag => tag.startsWith('upload_id:')))
                );

                // Limit display to top 20 most relevant document results
                const displayResults = documentResults.slice(0, 20);

                const count = documentResults.length;
                const extra = count > 20 ? ' (showing top 20)' : '';
                const key = count === 1 ? 'documents.search.count.one' : 'documents.search.count.other';
                const fallback = count === 1 ? '{count} result{extra}' : '{count} results{extra}';
                // Replaces the idle search.results.count label. One element, one count.
                this.setCountedText(resultsCount, key, fallback, count, extra);

                if (displayResults.length > 0) {
                    const resultsHtml = displayResults.map(result => {
                        const mem = result.memory;
                        const uploadIdTag = mem.tags?.find(tag => tag.startsWith('upload_id:'));
                        const sourceFile = mem.metadata?.source_file || this.t('documents.unknownFile', 'Unknown file');
                        const contentPreview = mem.content.length > 200
                            ? mem.content.substring(0, 200) + '...'
                            : mem.content;

                        return `
                            <div class="search-result-item">
                                <div class="result-header">
                                    <strong>${this.escapeHtml(sourceFile)}</strong>
                                    <span class="similarity-score">${Math.round((result.similarity_score || 0) * 100)}% match</span>
                                </div>
                                <div class="result-content">${this.escapeHtml(contentPreview)}</div>
                                <div class="result-tags">
                                    ${(mem.tags || []).slice(0, 5).map(tag => `<span class="tag">${this.escapeHtml(tag)}</span>`).join('')}
                                </div>
                            </div>
                        `;
                    }).join('');

                    resultsList.innerHTML = resultsHtml;
                } else {
                    resultsList.innerHTML = `<p class="text-muted">${this.t('documents.search.noMatch', 'No matching document content found. Try different search terms.')}</p>`;
                }

                resultsContainer.style.display = 'block';
            } else {
                this.showToast(this.t('toast.searchFailed', 'Search failed'), 'error');
            }
        } catch (error) {
            console.error('Error searching documents:', error);
            this.showToast(this.t('toast.errorPerformingSearch', 'Error performing search'), 'error');
        }
    }

    /** Reveal the header without discarding an unsaved Settings draft. */
    _revealOperationStatus() {
        const settingsModal = document.getElementById('settingsModal');
        if (settingsModal && settingsModal.classList.contains('active')) {
            // Closing the modal would discard unsaved preference edits, since
            // openSettingsModal repopulates from this.settings: stash the values
            // that differ from the saved preferences and restore them the next
            // time Settings opens. Untouched fields are not stashed, so a newer
            // choice saved in the meantime (e.g. the header theme toggle) is not
            // silently overwritten on the next save.
            const preferenceKeys = { themeSelect: 'theme', viewDensity: 'viewDensity', previewLines: 'previewLines' };
            const draft = {};
            Object.entries(preferenceKeys).forEach(([id, key]) => {
                const field = document.getElementById(id);
                if (field && field.value !== String(this.settings[key])) draft[id] = field.value;
            });
            this._settingsDraft = Object.keys(draft).length > 0 ? draft : null;
            this.closeModal(settingsModal);
        }
    }

    /** Clear a previous failure only when that operation is explicitly retried. */
    _clearOperationError(source) {
        this._operationErrorToasts?.get(source)?.remove();
        this._operationErrorToasts?.delete(source);
        try {
            this.statusIsland?.clear(source);
        } catch (error) {
            console.warn('Could not clear operation status:', error);
        }
    }

    /** Keep a long operation's failure until dismissal or another attempt. */
    _reportOperationError(source, text, label) {
        this._revealOperationStatus();
        this._reportOperation(source, { state: 'error', text, label, dismissible: true });
    }

    /** Preserve error feedback even if the optional island could not initialize. */
    _reportOperation(source, entry) {
        try {
            if (this.statusIsland) {
                this.statusIsland.report(source, entry);
                // The view guards its own exceptions. A missing model entry means
                // reporting failed silently, so retain the fallback as well.
                if (!this.statusIsland.get || this.statusIsland.get(source)) return;
            }
        } catch (error) {
            console.warn('Could not report operation status:', error);
        }
        if (entry.state === 'error') {
            const text = entry.text;
            this._operationErrorToasts ??= new Map();
            this._operationErrorToasts.get(source)?.remove();
            const toast = this.showToast(text.key ? this.t(text.key, text.fallback, text.vars) : text.fallback, 'error', 0);
            if (toast) this._operationErrorToasts.set(source, toast);
        }
    }

    /**
     * Toast notification system
     */
    showToast(message, type = 'info', duration = 5000) {
        const container = document.getElementById('toastContainer');
        const toast = document.createElement('div');
        toast.className = `toast ${type}`;
        toast.textContent = message;

        container.appendChild(toast);

        // A duration of zero keeps long-operation fallback errors until clicked.
        if (duration > 0) {
            setTimeout(() => {
                toast.remove();
            }, duration);
        }

        // Click to remove
        toast.addEventListener('click', () => {
            toast.remove();
        });
        return toast;
    }

    /**
     * Utility: Debounce function
     */
    debounce(func, wait) {
        let timeout;
        return function executedFunction(...args) {
            const later = () => {
                clearTimeout(timeout);
                func(...args);
            };
            clearTimeout(timeout);
            timeout = setTimeout(later, wait);
        };
    }

    /**
     * Load settings from localStorage
     */
    loadSettings() {
        try {
            const saved = localStorage.getItem('memoryDashboardSettings');
            if (saved) {
                this.settings = { ...this.settings, ...JSON.parse(saved) };
            }
        } catch (error) {
            console.warn('Failed to load settings:', error);
        }
    }

    /**
     * Save settings to localStorage
     */
    saveSettingsToStorage() {
        try {
            localStorage.setItem('memoryDashboardSettings', JSON.stringify(this.settings));
        } catch (error) {
            console.error('Failed to save settings:', error);
            this.showToast(
                this.t('toast.saveSettingsFailed', 'Failed to save settings. Your preferences will not be persisted.'),
                'error'
            );
        }
    }

    /**
     * The OS dark-mode media query, or null where matchMedia is unavailable.
     */
    systemColorSchemeQuery() {
        if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
            return null;
        }
        return window.matchMedia('(prefers-color-scheme: dark)');
    }

    /**
     * Resolve a theme setting ('light', 'dark' or 'system') to 'light' or 'dark'.
     */
    resolveTheme(theme = this.settings.theme) {
        if (theme === 'dark' || theme === 'light') {
            return theme;
        }
        const query = this.systemColorSchemeQuery();
        return query && query.matches ? 'dark' : 'light';
    }

    /**
     * Re-apply the theme when the OS scheme changes, as long as the user follows it.
     */
    watchSystemColorScheme() {
        const query = this.systemColorSchemeQuery();
        if (!query || typeof query.addEventListener !== 'function') {
            return;
        }
        query.addEventListener('change', () => {
            if (this.settings.theme === 'system') {
                this.applyTheme();
            }
        });
    }

    /**
     * Apply theme to the page
     */
    applyTheme(theme = this.settings.theme) {
        const isDark = this.resolveTheme(theme) === 'dark';
        document.body.classList.toggle('dark-mode', isDark);

        // Configure Chart.js colors for dark mode
        if (typeof Chart !== 'undefined' && Chart.defaults) {
            // Set global defaults for text and borders
            if (Chart.defaults.color !== undefined) {
                Chart.defaults.color = isDark ? '#f9fafb' : '#374151';
            }
            if (Chart.defaults.borderColor !== undefined) {
                Chart.defaults.borderColor = isDark ? '#4b5563' : '#e5e7eb';
            }

            // Redraw existing charts if Quality tab is visible
            if (this.qualityDistributionChart) {
                this.qualityDistributionChart.options.scales.y.ticks = {
                    ...this.qualityDistributionChart.options.scales.y.ticks,
                    color: isDark ? '#f9fafb' : '#374151'
                };
                this.qualityDistributionChart.options.scales.y.grid = {
                    ...this.qualityDistributionChart.options.scales.y.grid,
                    color: isDark ? '#374151' : '#e5e7eb'
                };
                this.qualityDistributionChart.options.scales.x = {
                    ...this.qualityDistributionChart.options.scales.x,
                    ticks: { color: isDark ? '#f9fafb' : '#374151' },
                    grid: { color: isDark ? '#374151' : '#e5e7eb' }
                };
                this.qualityDistributionChart.update();
            }

            if (this.qualityProviderChart) {
                this.qualityProviderChart.options.plugins.legend.labels = {
                    ...this.qualityProviderChart.options.plugins.legend.labels,
                    color: isDark ? '#f9fafb' : '#374151'
                };
                this.qualityProviderChart.update();
            }
        }

        // Toggle icon visibility using CSS classes
        const sunIcon = document.getElementById('sunIcon');
        const moonIcon = document.getElementById('moonIcon');
        if (sunIcon && moonIcon) {
            sunIcon.classList.toggle('hidden', isDark);
            moonIcon.classList.toggle('hidden', !isDark);
        }
    }

    /**
     * Toggle between light and dark theme. The result is saved as an explicit
     * choice, so the dashboard stops following the system until 'system' is
     * picked again in settings.
     */
    toggleTheme() {
        const newTheme = this.resolveTheme() === 'dark' ? 'light' : 'dark';
        this.settings.theme = newTheme;
        this.applyTheme(newTheme);
        this.saveSettingsToStorage();
        this.showToast(
            this.t('toast.themeSwitched', 'Switched to {theme} mode', { theme: newTheme }),
            'success'
        );
    }

    /**
     * Open settings modal
     */
    async openSettingsModal() {
        // Ignore overlapping opens while the first one is loading.
        if (this._settingsOpening) return;
        this._settingsOpening = true;
        try {
            const modal = document.getElementById('settingsModal');

            // Populate form with current settings
            document.getElementById('themeSelect').value = this.settings.theme;
            document.getElementById('viewDensity').value = this.settings.viewDensity;
            document.getElementById('previewLines').value = this.settings.previewLines;

            // A backup started from Settings closes the modal; unsaved edits stashed
            // at that point are restored here instead of being lost. The stash is
            // cleared only once the modal is visible: a second open during the
            // loading wait below repopulates the form and would otherwise find no
            // stash to re-apply.
            if (this._settingsDraft) {
                Object.entries(this._settingsDraft).forEach(([id, value]) => {
                    const field = document.getElementById(id);
                    if (field) field.value = value;
                });
            }

            // Reset system info to loading state
            this.resetSystemInfoLoadingState();

            // Load system information and backup status
            await Promise.all([
                this.loadSystemInfo(),
                this.checkBackupStatus()
            ]);

            this.openModal(modal);
            this._settingsDraft = null;
        } finally {
            this._settingsOpening = false;
        }
    }

    /**
     * Reset system info fields to loading state. data-loading marks a field
     * that has no value yet; the text cannot, since it is translated.
     */
    resetSystemInfoLoadingState() {
        Object.keys(MemoryDashboard.SYSTEM_INFO_CONFIG).forEach(id => {
            const element = document.getElementById(id);
            if (element) {
                this.setTranslatedText(element, 'status.loading', 'Loading...');
                element.dataset.loading = 'true';
            }
        });
    }

    /**
     * Load system information for settings modal
     */
    async loadSystemInfo() {
        try {
            // Use Promise.allSettled for robust error handling
            const [healthResult, detailedHealthResult, oauthStatusResult] = await Promise.allSettled([
                this.apiCall('/health'),
                this.apiCall('/health/detailed'),
                this.apiCall('/oauth/status')
            ]);

            const apiData = {
                health: healthResult.status === 'fulfilled' ? healthResult.value : null,
                detailedHealth: detailedHealthResult.status === 'fulfilled' ? detailedHealthResult.value : null,
                oauthStatus: oauthStatusResult.status === 'fulfilled' ? oauthStatusResult.value : null
            };

            // Update fields using configuration
            Object.entries(MemoryDashboard.SYSTEM_INFO_CONFIG).forEach(([fieldId, config]) => {
                const element = document.getElementById(fieldId);
                if (!element) return;

                let value = null;
                for (const source of config.sources) {
                    const apiResponse = apiData[source.api];
                    if (apiResponse) {
                        value = this.getNestedValue(apiResponse, source.path);
                        if (value !== undefined && value !== null) break;
                    }
                }

                this.setValueText(element, config.formatter(value, this));
                delete element.dataset.loading;
            });

            // Populate OAuth detail fields (conditionally shown when enabled)
            const oauthData = apiData.oauthStatus;
            if (oauthData && oauthData.oauth_enabled) {
                const showRow = (id) => { const el = document.getElementById(id); if (el) el.style.display = ''; };
                showRow('oauthBackendRow');
                showRow('oauthClientsRow');
                showRow('oauthTokensRow');
                const notAvailable = this.t('modal.settings.system.notAvailable', 'N/A');
                const setVal = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val; };
                setVal('settingsOAuthBackend', oauthData.storage_backend || notAvailable);
                setVal('settingsOAuthClients', oauthData.registered_clients_count ?? notAvailable);
                setVal('settingsOAuthTokens', oauthData.active_tokens_count ?? notAvailable);
            }

            // Log warnings for failed API calls
            if (healthResult.status === 'rejected') {
                console.warn('Failed to load health endpoint:', healthResult.reason);
            }
            if (detailedHealthResult.status === 'rejected') {
                console.warn('Failed to load detailed health endpoint:', detailedHealthResult.reason);
            }
            if (oauthStatusResult.status === 'rejected') {
                console.warn('Failed to load OAuth status endpoint:', oauthStatusResult.reason);
            }
        } catch (error) {
            console.error('Unexpected error loading system info:', error);
            // Set all system info fields that are still in loading state to error
            Object.keys(MemoryDashboard.SYSTEM_INFO_CONFIG).forEach(id => {
                const element = document.getElementById(id);
                if (element && element.dataset.loading === 'true') {
                    this.setTranslatedText(element, 'modal.settings.system.error', 'Error');
                    delete element.dataset.loading;
                }
            });
        }
    }

    /**
     * Get nested object value by path string
     * @param {Object} obj - Object to traverse
     * @param {string} path - Dot-separated path (e.g., 'storage.primary_stats.embedding_model')
     * @returns {*} Value at path or undefined
     */
    getNestedValue(obj, path) {
        return path.split('.').reduce((current, key) => current?.[key], obj);
    }

    /**
     * Format uptime seconds into human readable string
     * @param {number} seconds - Uptime in seconds
     * @returns {string} Formatted uptime string
     */
    formatUptime(seconds) {
        const days = Math.floor(seconds / 86400);
        const hours = Math.floor((seconds % 86400) / 3600);
        const minutes = Math.floor((seconds % 3600) / 60);

        const parts = [];
        if (days > 0) parts.push(this.t('time.days', '{count}d', { count: days }));
        if (hours > 0) parts.push(this.t('time.hours', '{count}h', { count: hours }));
        if (minutes > 0) parts.push(this.t('time.minutes', '{count}m', { count: minutes }));

        return parts.length > 0 ? parts.join(' ') : this.t('time.underAMinute', '< 1m');
    }

    /**
     * Save settings from modal
     */
    saveSettings() {
        // Get values from form
        const theme = document.getElementById('themeSelect').value;
        const viewDensity = document.getElementById('viewDensity').value;
        const previewLines = parseInt(document.getElementById('previewLines').value, 10);

        // Update settings
        this.settings.theme = theme;
        this.settings.viewDensity = viewDensity;
        this.settings.previewLines = previewLines;

        // Apply changes
        this.applyTheme(theme);
        this.saveSettingsToStorage();

        // Close modal and show confirmation
        this.closeModal(document.getElementById('settingsModal'));
        this.showToast(this.t('toast.settingsSaved', 'Settings saved successfully'), 'success');
    }

    /**
     * Initialize settings tabs
     */
    initializeSettingsTabs() {
        const tabs = document.querySelectorAll('.settings-tab');
        tabs.forEach(tab => {
            tab.addEventListener('click', (e) => {
                const targetTab = e.target.dataset.tab;
                this.switchSettingsTab(targetTab);
            });
        });

        // Initialize copy button for environment config
        document.getElementById('copyEnvBtn')?.addEventListener('click', () => {
            this.copyEnvironmentConfig();
        });
    }

    /**
     * Initialize the Manage tab's sub-tabs (#1973): a click or the arrow,
     * Home and End keys select a sub-tab.
     */
    initializeManageTabs() {
        const tabs = Array.from(document.querySelectorAll('#manageView [role="tab"]'));
        tabs.forEach((tab, index) => {
            tab.addEventListener('click', () => this.switchManageTab(tab.id));
            tab.addEventListener('keydown', (e) => {
                let next = null;
                if (e.key === 'ArrowRight') next = tabs[(index + 1) % tabs.length];
                else if (e.key === 'ArrowLeft') next = tabs[(index - 1 + tabs.length) % tabs.length];
                else if (e.key === 'Home') next = tabs[0];
                else if (e.key === 'End') next = tabs[tabs.length - 1];
                if (!next) return;
                e.preventDefault();
                this.switchManageTab(next.id);
                next.focus();
            });
        });
    }

    /**
     * Show one Manage section and hide the others.
     * @param {string} tabId - id of the sub-tab button to select
     */
    switchManageTab(tabId) {
        document.querySelectorAll('#manageView [role="tab"]').forEach(tab => {
            const selected = tab.id === tabId;
            tab.classList.toggle('active', selected);
            tab.setAttribute('aria-selected', String(selected));
            tab.tabIndex = selected ? 0 : -1;
            const panel = document.getElementById(tab.getAttribute('aria-controls'));
            if (panel) panel.hidden = !selected;
        });
    }

    /**
     * Switch settings tab
     * @param {string} tabName - Tab name (preferences, environment, system, backup)
     */
    switchSettingsTab(tabName) {
        // Hide all tab contents
        document.querySelectorAll('.settings-tab-content').forEach(content => {
            content.style.display = 'none';
        });

        // Remove active class from all tabs
        document.querySelectorAll('.settings-tab').forEach(tab => {
            tab.classList.remove('active');
        });

        // Show selected tab
        const tabContent = document.getElementById(`${tabName}Tab`);
        if (tabContent) {
            tabContent.style.display = 'block';
        }

        // Add active class to selected tab
        const activeTab = document.querySelector(`[data-tab="${tabName}"]`);
        if (activeTab) {
            activeTab.classList.add('active');
        }

        // Load environment config when switching to environment tab
        if (tabName === 'environment') {
            this.loadEnvironmentConfig();
        }

        // Load credentials when switching to credentials tab
        if (tabName === 'credentials') {
            this.loadCredentials();
        }

        // Load the configured quality settings when switching to quality tab
        if (tabName === 'quality') {
            this.loadQualitySettings();
        }

        // Load server status + auto-check for updates when switching to server tab
        // (runs once per modal open to avoid repeated git fetches)
        if (tabName === 'server') {
            this.loadServerStatus();
            if (!this._serverUpdateChecked) {
                this._serverUpdateChecked = true;
                this.checkForUpdates();
            }
        }
    }

    /**
     * Load current Cloudflare credentials into the Credentials tab.
     * Token shown as partial reveal; full value loaded on toggle.
     */
    async loadCredentials() {
        try {
            const data = await this.apiCall('/config/credentials');
            const tokenInput = document.getElementById('cred-api-token');
            const accountInput = document.getElementById('cred-account-id');
            const d1Input = document.getElementById('cred-d1-id');
            const vectorizeInput = document.getElementById('cred-vectorize');

            if (tokenInput) tokenInput.value = data.api_token_partial || '';
            if (accountInput) accountInput.value = data.account_id || '';
            if (d1Input) d1Input.value = data.d1_database_id || '';
            if (vectorizeInput) vectorizeInput.value = data.vectorize_index || '';
            const syncOwnerSelect = document.getElementById('cred-sync-owner');
            if (syncOwnerSelect) syncOwnerSelect.value = data.sync_owner || 'http';

            // Store partial for change detection
            this._credOriginalToken = data.api_token_partial || '';
            this._credTestedToken = null;

            this._updateCredSaveBtn();
        } catch (e) {
            console.warn('Failed to load credentials:', e);
        }
    }

    /**
     * Enable Save button only when a successful test matches the current token value.
     */
    _updateCredSaveBtn() {
        const saveBtn = document.getElementById('credSaveBtn');
        if (!saveBtn) return;
        const tokenVal = (document.getElementById('cred-api-token')?.value || '').trim();
        saveBtn.disabled = !(this._credTestedToken && this._credTestedToken === tokenVal);
    }

    /**
     * Initialize the Credentials tab event listeners (called once on app init).
     */
    initCredentialsTab() {
        // Toggle reveal for password fields
        document.querySelectorAll('.toggle-reveal').forEach(btn => {
            btn.addEventListener('click', async () => {
                const targetId = btn.dataset.target;
                const input = document.getElementById(targetId);
                if (!input) return;

                if (input.type === 'password') {
                    // Reveal: fetch full value if it looks like a partial
                    if (targetId === 'cred-api-token' && input.value.includes('...')) {
                        try {
                            const data = await this.apiCall('/config/credentials?reveal=true');
                            if (data.api_token_full) input.value = data.api_token_full;
                        } catch (e) { /* show what we have */ }
                    }
                    if (targetId === 'cred-account-id' && input.value.includes('...')) {
                        // account_id is not masked but keep consistent UX
                    }
                    input.type = 'text';
                    btn.dataset.i18n = 'common.hide'; // keeps the label right across language switches
                    btn.textContent = this.t('common.hide', 'Hide');
                } else {
                    input.type = 'password';
                    btn.dataset.i18n = 'common.show';
                    btn.textContent = this.t('common.show', 'Show');
                }
            });
        });

        // Invalidate tested token when the token field changes
        const tokenInput = document.getElementById('cred-api-token');
        if (tokenInput) {
            tokenInput.addEventListener('input', () => {
                this._credTestedToken = null;
                this._updateCredSaveBtn();
                // Reset test result
                const result = document.getElementById('credTestResult');
                if (result) result.style.display = 'none';
            });
        }

        // Test Connection button
        const testBtn = document.getElementById('credTestBtn');
        if (testBtn) {
            testBtn.addEventListener('click', () => this.testCloudflareCredentials());
        }

        // Save & Restart button
        const saveBtn = document.getElementById('credSaveBtn');
        if (saveBtn) {
            saveBtn.addEventListener('click', () => this.saveCloudflareCredentials());
        }

        // Quality tab Save & Restart button
        document.getElementById('qualitySaveBtn')?.addEventListener('click', () => {
            this.saveQualitySettings();
        });
    }

    /**
     * POST /api/config/credentials/test — validate token against Cloudflare.
     */
    async testCloudflareCredentials() {
        const tokenVal = (document.getElementById('cred-api-token')?.value || '').trim();
        const accountVal = (document.getElementById('cred-account-id')?.value || '').trim();
        const resultEl = document.getElementById('credTestResult');
        const testBtn = document.getElementById('credTestBtn');

        if (!tokenVal || !accountVal) {
            this._showCredResult('error', this.t('settings.credentials.required', 'API Token and Account ID are required.'));
            return;
        }

        testBtn.disabled = true;
        testBtn.textContent = this.t('settings.credentials.testing', 'Testing…');
        if (resultEl) { resultEl.style.display = 'none'; }

        try {
            // apiCall(endpoint, method, data) — not a fetch-style options object (#1839).
            const data = await this.apiCall('/config/credentials/test', 'POST', {
                api_token: tokenVal,
                account_id: accountVal,
            });

            if (data.valid) {
                const message = data.expires_on
                    ? this.t(
                        'settings.credentials.tokenActiveExpires',
                        '✓ Token active · Expires {date}',
                        { date: new Date(data.expires_on).toLocaleDateString() }
                    )
                    : this.t('settings.credentials.tokenActive', '✓ Token active');
                this._showCredResult('success', message);
                this._credTestedToken = tokenVal;
            } else {
                this._showCredResult('error', `✗ ${data.error || this.t('settings.credentials.invalidToken', 'Invalid token')}`);
                this._credTestedToken = null;
            }
        } catch (e) {
            this._showCredResult('error', this.t('settings.credentials.requestFailed', '✗ Request failed: {error}', { error: e.message }));
            this._credTestedToken = null;
        } finally {
            testBtn.disabled = false;
            testBtn.textContent = this.t('settings.credentials.testButton', 'Test Connection');
            this._updateCredSaveBtn();
        }
    }

    /**
     * POST /api/config/credentials — persist and restart.
     */
    async saveCloudflareCredentials() {
        const tokenVal = (document.getElementById('cred-api-token')?.value || '').trim();
        const accountVal = (document.getElementById('cred-account-id')?.value || '').trim();
        const d1Val = (document.getElementById('cred-d1-id')?.value || '').trim();
        const vectorizeVal = (document.getElementById('cred-vectorize')?.value || '').trim();
        const saveBtn = document.getElementById('credSaveBtn');

        if (!this._credTestedToken || this._credTestedToken !== tokenVal) {
            this._showCredResult('error', this.t('settings.credentials.testFirst', 'Run "Test Connection" first.'));
            return;
        }

        saveBtn.disabled = true;
        saveBtn.textContent = this.t('settings.quality.saving', 'Saving…');

        try {
            const syncOwnerVal = (document.getElementById('cred-sync-owner')?.value || 'http');
            await this.apiCall('/config/credentials', 'POST', {
                api_token: tokenVal,
                account_id: accountVal,
                d1_database_id: d1Val,
                vectorize_index: vectorizeVal,
                sync_owner: syncOwnerVal,
                tested_token: this._credTestedToken,
            });
            this._showCredResult('success', this.t('settings.credentials.saved', '✓ Credentials saved. Server restarting…'));
            this.closeModal(document.getElementById('settingsModal'));
            this.showRestartOverlay();
        } catch (e) {
            this._showCredResult('error', this.t('settings.quality.saveFailed', '✗ Save failed: {error}', { error: e.message }));
            saveBtn.disabled = false;
            saveBtn.textContent = this.t('settings.quality.save', 'Save & Restart');
        }
    }

    _showCredResult(type, message) {
        const el = document.getElementById('credTestResult');
        if (!el) return;
        el.className = `cred-test-result cred-test-${type}`;
        el.textContent = message;
        el.style.display = 'block';
    }

    /**
     * Load the configured quality provider and boost flag into the Quality tab.
     * Values come from GET /api/config/env, so the tab shows what the server runs with.
     */
    async loadQualitySettings() {
        const resultEl = document.getElementById('qualitySaveResult');
        if (resultEl) resultEl.style.display = 'none';

        // Nothing can be edited or saved until the configured values are in,
        // otherwise Save would write the HTML defaults over them
        const providerSelect = document.getElementById('quality-provider');
        const boostCheckbox = document.getElementById('quality-boost-enabled');
        const saveBtn = document.getElementById('qualitySaveBtn');
        [providerSelect, boostCheckbox, saveBtn].forEach(el => { if (el) el.disabled = true; });

        try {
            const config = await this.apiCall('/config/env');
            const params = Object.fromEntries(
                config.categories.flatMap(category => category.parameters).map(param => [param.key, param])
            );
            const provider = params.MCP_QUALITY_AI_PROVIDER;
            const boost = params.MCP_QUALITY_BOOST_ENABLED;

            const providerValue = (provider?.value || 'local').toLowerCase();
            const option = Array.from(providerSelect?.options || []).find(opt => opt.value === providerValue);
            if (providerSelect) {
                // A provider the dropdown does not offer (e.g. gemini set in .env) is left as it is on save
                providerSelect.disabled = !option;
                providerSelect.value = providerValue;
            }

            // Same spellings as safe_get_bool_env(); unset means off, the server default
            if (boostCheckbox) {
                boostCheckbox.checked = ['true', '1', 'yes', 'on', 'enabled']
                    .includes((boost?.value || '').toLowerCase().trim());
                boostCheckbox.disabled = false;
            }
            if (saveBtn) saveBtn.disabled = false;

            const info = document.getElementById('current-provider-info');
            if (info) info.textContent = option ? option.textContent : providerValue;
        } catch (e) {
            console.warn('Failed to load quality settings:', e);
            this._showQualityResult('error', this.t(
                'settings.quality.loadFailed',
                '✗ Could not load the current settings: {error}. Reopen this tab to retry.',
                { error: e.message }
            ));
        }
    }

    /**
     * POST /api/config/quality — persist the Quality tab and restart.
     */
    async saveQualitySettings() {
        const saveBtn = document.getElementById('qualitySaveBtn');
        const providerSelect = document.getElementById('quality-provider');
        const settings = {
            MCP_QUALITY_BOOST_ENABLED: document.getElementById('quality-boost-enabled')?.checked ? 'true' : 'false',
        };
        if (providerSelect && !providerSelect.disabled) {
            settings.MCP_QUALITY_AI_PROVIDER = providerSelect.value || 'local';
        }

        saveBtn.disabled = true;
        saveBtn.textContent = this.t('settings.quality.saving', 'Saving…');

        try {
            await this.apiCall('/config/quality', 'POST', { settings });
            this.closeModal(document.getElementById('settingsModal'));
            this.showRestartOverlay();
        } catch (e) {
            this._showQualityResult('error', this.t(
                'settings.quality.saveFailed',
                '✗ Save failed: {error}',
                { error: e.message }
            ));
        } finally {
            saveBtn.disabled = false;
            saveBtn.textContent = this.t('settings.quality.save', 'Save & Restart');
        }
    }

    _showQualityResult(type, message) {
        const el = document.getElementById('qualitySaveResult');
        if (!el) return;
        el.className = `cred-test-result cred-test-${type}`;
        el.textContent = message;
        el.style.display = 'block';
    }

    /**
     * Load environment configuration
     */
    async loadEnvironmentConfig() {
        const container = document.getElementById('envConfigContainer');
        if (!container) return;

        try {
            container.innerHTML = '<div class="loading-spinner"></div>';

            const config = await this.apiCall('/config/env');

            container.innerHTML = '';

            config.categories.forEach(category => {
                const categoryDiv = document.createElement('div');
                categoryDiv.className = 'env-category';

                categoryDiv.innerHTML = `
                    <h4 class="env-category-title">${this.escapeHtml(category.name)}</h4>
                    <p class="env-param-description">${this.escapeHtml(category.description)}</p>
                    <div class="env-params">
                        ${category.parameters.map(param => `
                            <div class="env-param-row">
                                <div class="env-param-key">
                                    <strong>${this.escapeHtml(param.key)}</strong>
                                    ${param.sensitive ? this.staticTextHtml('span', 'sensitive-badge', 'modal.settings.env.sensitive', 'Sensitive') : ''}
                                </div>
                                <div class="env-param-value ${param.sensitive ? 'masked' : ''}">
                                    ${this.renderParamValue(param)}
                                </div>
                                ${param.description ? `
                                    <div class="env-param-description">${this.escapeHtml(param.description)}</div>
                                ` : ''}
                            </div>
                        `).join('')}
                    </div>
                `;

                container.appendChild(categoryDiv);
            });

            // Store config for copy functionality
            this.currentEnvConfig = config;

        } catch (error) {
            console.error('Failed to load environment config:', error);
            container.innerHTML = this.staticTextHtml('p', 'error', 'modal.settings.env.loadFailed', 'Failed to load configuration');
        }
    }

    /**
     * Render parameter value with appropriate formatting
     * @param {Object} param - Parameter object
     * @returns {string} HTML string for parameter value
     */
    renderParamValue(param) {
        if (!param.value) {
            return this.staticTextHtml('span', 'env-value-empty', 'modal.settings.env.notSet', '(not set)');
        }

        if (param.sensitive) {
            return `<code class="env-value">${this.escapeHtml(param.value)}</code>`;
        }

        if (param.type === 'boolean') {
            const isTrue = param.value === 'true' || param.value === true;
            return isTrue
                ? this.staticTextHtml('span', 'env-value-boolean true', 'modal.settings.env.enabled', '✓ Enabled')
                : this.staticTextHtml('span', 'env-value-boolean false', 'modal.settings.env.disabled', '✗ Disabled');
        }

        if (param.choices && param.choices.length > 0) {
            const options = this.t('modal.settings.env.options', '(options: {options})', { options: param.choices.join(', ') });
            return `<code class="env-value">${this.escapeHtml(param.value)}</code> <span class="env-choices">${this.escapeHtml(options)}</span>`;
        }

        return `<code class="env-value">${this.escapeHtml(param.value)}</code>`;
    }

    /**
     * Copy environment configuration to clipboard
     */
    async copyEnvironmentConfig() {
        if (!this.currentEnvConfig) {
            this.showToast(this.t('modal.settings.env.noConfig', 'No configuration loaded'), 'error');
            return;
        }

        let configText = '# MCP Memory Service Configuration\n';
        configText += `# Exported: ${new Date().toISOString()}\n\n`;

        this.currentEnvConfig.categories.forEach(category => {
            configText += `# ========================================\n`;
            configText += `# ${category.name}\n`;
            configText += `# ========================================\n`;
            if (category.description) {
                configText += `# ${category.description}\n`;
            }
            configText += '\n';

            category.parameters.forEach(param => {
                if (param.description) {
                    configText += `# ${param.description}\n`;
                }
                if (param.value && !param.sensitive) {
                    configText += `${param.key}=${param.value}\n`;
                } else {
                    configText += `# ${param.key}=\n`;
                }
            });
            configText += '\n';
        });

        try {
            await navigator.clipboard.writeText(configText);
            this.showToast(this.t('modal.settings.env.copied', 'Configuration copied to clipboard'), 'success');
        } catch (error) {
            console.error('Failed to copy:', error);
            this.showToast(this.t('toast.copyFailed', 'Failed to copy to clipboard'), 'error');
        }
    }

    // ===== MANAGE TAB METHODS =====

    /**
     * Load manage tab data
    */
    async loadManageData() {
    try {
            // Load tag statistics for bulk operations
            await this.loadTagSelectOptions();
            await this.loadTagManagementStats();
            await this.loadUntaggedCount();
            await this.loadOntology();
        } catch (error) {
            console.error('Failed to load manage data:', error);
            this.showToast(this.t('toast.loadManageFail', 'Failed to load management data'), 'error');
        }
    }

    /**
     * Load the ontology overlay (#1897): the type selects and the stored-entries table.
     */
    async loadOntology() {
        const container = document.getElementById('ontologyStoredContainer');
        if (!container) return;
        try {
            const data = await this.apiCall('/ontology');
            document.getElementById('ontologyForms').style.display = data.writable ? '' : 'none';
            document.getElementById('ontologyReadOnly').style.display = data.writable ? 'none' : '';
            const types = data.memory_types.map(t => t.name);
            this.fillOntologySelect('ontologyTypeParent', data.memory_types.filter(t => !t.parent).map(t => t.name));
            this.fillOntologySelect('ontologyRetentionType', types);
            this.renderOntologyStored(data.stored, data.writable);
        } catch (error) {
            console.error('Failed to load ontology:', error);
            container.innerHTML = `<p class="error" data-i18n="manage.ontology.loadFailed">${this.escapeHtml(this.t('manage.ontology.loadFailed', 'Failed to load the ontology'))}</p>`;
        }
    }

    /**
     * Replace a select's options after its first (placeholder) option.
     */
    fillOntologySelect(id, names) {
        const select = document.getElementById(id);
        if (!select) return;
        // Keep the user's choice across reloads (a language switch re-renders the section).
        const selected = select.value;
        while (select.options.length > 1) select.remove(1);
        names.forEach(name => select.add(new Option(name, name)));
        if (names.includes(selected)) select.value = selected;
    }

    /**
     * One line of detail for a stored overlay row.
     */
    ontologyDetail(row) {
        const p = row.payload || {};
        if (row.kind === 'memory_type') return row.parent || '';
        if (row.kind === 'retention') return this.t('manage.ontology.days', '{days} days', { days: p.days });
        if (row.kind === 'relationship') return Array.isArray(p.valid_patterns) ? p.valid_patterns.join(', ') : '';
        return `${p.relationship} (${p.confidence})`;
    }

    renderOntologyStored(rows, writable) {
        const container = document.getElementById('ontologyStoredContainer');
        if (!rows.length) {
            container.innerHTML = `<p class="text-neutral-600" data-i18n="manage.ontology.empty">${this.escapeHtml(this.t('manage.ontology.empty', 'Nothing stored yet. Built-in types and types from MCP_CUSTOM_MEMORY_TYPES are not listed here.'))}</p>`;
            return;
        }
        const th = (key, fallback) => `<th data-i18n="${key}">${this.escapeHtml(this.t(key, fallback))}</th>`;
        let html = '<table class="tag-stats-table"><thead><tr>';
        html += th('manage.ontology.column.kind', 'Kind') + th('manage.ontology.column.name', 'Name')
            + th('manage.ontology.column.detail', 'Details');
        if (writable) html += th('manage.tags.column.actions', 'Actions');
        html += '</tr></thead><tbody>';
        rows.forEach(row => {
            html += `<tr><td>${this.escapeHtml(row.kind)}</td><td class="tag-name">${this.escapeHtml(row.key)}</td>`;
            html += `<td>${this.escapeHtml(this.ontologyDetail(row))}</td>`;
            if (writable) {
                html += `<td class="tag-actions"><button class="tag-action-btn danger" data-kind="${this.escapeHtml(row.kind)}" data-key="${this.escapeHtml(row.key)}" data-i18n="manage.ontology.remove">${this.escapeHtml(this.t('manage.ontology.remove', 'Remove'))}</button></td>`;
            }
            html += '</tr>';
        });
        container.innerHTML = html + '</tbody></table>';
        // Assigned, not added: the table re-renders on every visit and language switch.
        container.onclick = (e) => {
            const button = e.target.closest('[data-kind]');
            if (button) this.handleRemoveOntologyEntry(button.dataset.kind, button.dataset.key);
        };
    }

    async ontologyWrite(endpoint, method, body) {
        try {
            await this.apiCall(endpoint, method, body);
            this.showToast(this.t('toast.ontologyUpdated', 'Ontology updated'), 'success');
            await this.loadOntology();
            // The search filter and memory forms list the types too (loaded at startup).
            await this.loadMemoryTypes();
            return true;
        } catch (error) {
            console.error('Ontology write failed:', error);
            this.showToast(error.message || this.t('toast.operationFailed', 'Operation failed'), 'error');
            return false;
        }
    }

    async handleAddMemoryType() {
        const name = document.getElementById('ontologyTypeName');
        const parent = document.getElementById('ontologyTypeParent').value || null;
        if (!name.value.trim()) return;
        if (await this.ontologyWrite('/ontology/memory-types', 'POST', { name: name.value.trim(), parent })) {
            name.value = '';
        }
    }

    async handleSetRetention() {
        const type = document.getElementById('ontologyRetentionType').value;
        const raw = document.getElementById('ontologyRetentionDays').value.trim();
        const days = Number(raw);
        if (!type || !raw) return;
        // Number(), not parseInt(): "30.5" and "1e2" must not turn into 30 and 1.
        if (!Number.isInteger(days) || days < 1 || days > 3650) {
            this.showToast(this.t('manage.ontology.retention.invalid', 'Enter a whole number of days from 1 to 3650.'), 'error');
            return;
        }
        await this.ontologyWrite(`/ontology/retention/${encodeURIComponent(type)}`, 'PUT', { days });
    }

    async handleRemoveOntologyEntry(kind, key) {
        const paths = {
            memory_type: () => `/ontology/memory-types/${encodeURIComponent(key)}`,
            retention: () => `/ontology/retention/${encodeURIComponent(key)}`,
            relationship: () => `/ontology/relationships/${encodeURIComponent(key)}`,
            type_pattern: () => '/ontology/type-patterns/' + key.split(' → ').map(encodeURIComponent).join('/'),
        };
        if (!paths[kind]) return;
        if (!confirm(this.t('manage.ontology.removeConfirm', 'Remove {name}? Stored memories and edges keep it.', { name: key }))) return;
        await this.ontologyWrite(paths[kind](), 'DELETE');
    }

    /**
     * Load count of untagged memories
     */
    async loadUntaggedCount() {
        try {
            const data = await this.apiCall('/manage/untagged/count');
            const count = data.count || 0;
            const card = document.getElementById('deleteUntaggedCard');
            this.setCountedText(
                document.getElementById('untaggedCount'),
                'manage.bulk.deleteUntagged.desc',
                'Remove memories without any tags ({count} found)',
                count
            );
            if (card) {
                card.style.display = count > 0 ? '' : 'none';
            }
        } catch (error) {
            console.error('Failed to load untagged count:', error);
        }
    }

    /**
     * Load tag options for bulk delete select
     */
    async loadTagSelectOptions() {
        try {
            const data = await this.apiCall('/manage/tags/stats');
            const select = document.getElementById('deleteTagSelect');
            if (!select) return;
            const selected = select.value;

            // Clear existing options except the first
            while (select.children.length > 1) {
                select.removeChild(select.lastChild);
            }

            // Add tag options
            data.tags.forEach(tagStat => {
                const option = document.createElement('option');
                option.value = tagStat.tag;
                option.textContent = `${tagStat.tag} (${tagStat.count} memories)`;
                option.dataset.count = tagStat.count;  // Store count in data attribute
                select.appendChild(option);
            });
            if (data.tags.some(tagStat => tagStat.tag === selected)) select.value = selected;
        } catch (error) {
            console.error('Failed to load tag options:', error);
        }
    }

    /**
     * Load tag management statistics
     */
    async loadTagManagementStats() {
        const container = document.getElementById('tagManagementContainer');
        if (!container) return;

        try {
            const data = await this.apiCall('/manage/tags/stats');
            this.renderTagManagementTable(data);
        } catch (error) {
            console.error('Failed to load tag management stats:', error);
            container.innerHTML = `<p class="error" data-i18n="manage.tags.loadFailed">${this.escapeHtml(this.t('manage.tags.loadFailed', 'Failed to load tag statistics'))}</p>`;
        }
    }

    /**
     * Render tag management table
     */
    renderTagManagementTable(data) {
        const container = document.getElementById('tagManagementContainer');
        if (!container) return;

        const minimum = this.tagManagementMinCount ?? 2;
        let html = '<div class="tag-management-filter">';
        html += `<label for="tagManagementMinCount" data-i18n="manage.tags.minimumCount">${this.escapeHtml(this.t('manage.tags.minimumCount', 'Show tags used at least N times'))}</label> `;
        html += `<input id="tagManagementMinCount" class="form-control" style="max-width: 6rem; display: inline-block;" type="number" min="1" step="1" value="${minimum}">`;
        html += '<p class="tag-management-count" aria-live="polite"></p></div>';
        html += '<table class="tag-stats-table">';
        html += '<thead><tr>';
        html += `<th data-i18n="manage.tags.column.tag">${this.escapeHtml(this.t('manage.tags.column.tag', 'Tag'))}</th>`;
        html += `<th data-i18n="manage.tags.column.count">${this.escapeHtml(this.t('manage.tags.column.count', 'Count'))}</th>`;
        html += `<th data-i18n="manage.tags.column.actions">${this.escapeHtml(this.t('manage.tags.column.actions', 'Actions'))}</th>`;
        html += '</tr></thead><tbody></tbody></table>';
        container.innerHTML = html;

        const input = container.querySelector('#tagManagementMinCount');
        const body = container.querySelector('tbody');
        const summary = container.querySelector('.tag-management-count');
        const renderRows = () => {
            const tags = data.tags.filter(tagStat => tagStat.count >= (this.tagManagementMinCount ?? 2));
            body.innerHTML = tags.map(tagStat => {
                let row = '<tr>';
                row += `<td class="tag-name">${this.escapeHtml(tagStat.tag)}</td>`;
                row += `<td class="tag-count">${tagStat.count}</td>`;
                row += '<td class="tag-actions">';
                row += `<button class="tag-action-btn" data-action="rename-tag" data-tag="${this.escapeHtml(tagStat.tag)}" data-i18n="manage.tags.rename">${this.escapeHtml(this.t('manage.tags.rename', 'Rename'))}</button>`;
                row += `<button class="tag-action-btn danger" data-action="delete-tag" data-tag="${this.escapeHtml(tagStat.tag)}" data-count="${tagStat.count}" data-i18n="manage.tags.delete">${this.escapeHtml(this.t('manage.tags.delete', 'Delete'))}</button>`;
                return row + '</td></tr>';
            }).join('');
            summary.textContent = this.t('manage.tags.showingCount', 'Showing {shown} of {total} tags', { shown: tags.length, total: data.tags.length });
        };
        // Update just the rows while typing, so the input keeps its focus.
        input.oninput = () => {
            const value = Number(input.value);
            if (!Number.isInteger(value) || value < 1) return;
            this.tagManagementMinCount = value;
            renderRows();
        };
        input.onchange = () => {
            const value = Number(input.value);
            const minimum = Number.isFinite(value) ? Math.max(1, Math.floor(value)) : 1;
            input.value = String(minimum);
            // Leaving the field for a button fires this between mouse down and up:
            // new rows would swallow the click.
            if (minimum === this.tagManagementMinCount) return;
            this.tagManagementMinCount = minimum;
            renderRows();
        };
        renderRows();

        // Assigned, not added: the table re-renders on every visit and language switch.
        container.onclick = (e) => {
            const button = e.target.closest('[data-action]');
            if (!button) return;

            const action = button.dataset.action;
            const tag = button.dataset.tag;

            if (action === 'rename-tag') {
                this.renameTag(tag);
            } else if (action === 'delete-tag') {
                const count = parseInt(button.dataset.count, 10);
                this.deleteTag(tag, count);
            }
        };
    }

    /**
     * Handle bulk delete by tag
     */
    async handleBulkDeleteByTag() {
        const select = document.getElementById('deleteTagSelect');
        const tag = select.value;

        if (!tag) {
            this.showToast(this.t('toast.selectTagToDelete', 'Please select a tag to delete'), 'warning');
            return;
        }

        // Extract count from data attribute
        const option = select.querySelector(`option[value="${tag}"]`);
        const count = parseInt(option.dataset.count, 10) || 0;

        if (!await this.confirmBulkOperation(`Delete ${count} memories with tag "${tag}"?`)) {
            return;
        }

        this._clearOperationError('bulk-delete-tag');
        // No page overlay: the island shows the deletion, the button shows it is running.
        const deleteBtn = document.getElementById('deleteByTagBtn');
        if (deleteBtn) deleteBtn.disabled = true;
        this._reportOperation('bulk-delete-tag', {
            state: 'busy',
            progress: 'unknown',
            label: { key: 'manage.bulk.deleteTag.title', fallback: 'Delete by Tag' },
            text: { key: 'manage.bulk.deleting', fallback: 'Deleting memories' },
        });
        try {
            const result = await this.apiCall('/manage/bulk-delete', 'POST', {
                    tag: tag,
                    confirm_count: count
                });

            if (result.success) {
                this.showToast(result.message, 'success');
                this.statusIsland?.clear('bulk-delete-tag');
                await this.loadManageData(); // Refresh data
                await this.loadDashboardData(); // Refresh dashboard stats
            } else {
                this._reportOperationError(
                    'bulk-delete-tag',
                    (result.message ? { fallback: result.message } : { key: 'toast.operationFailed', fallback: 'Operation failed' }),
                    { key: 'manage.bulk.deleteTag.title', fallback: 'Delete by Tag' }
                );
            }
        } catch (error) {
            console.error('Bulk delete failed:', error);
            this._reportOperationError(
                'bulk-delete-tag',
                { key: 'toast.bulkDeleteFailed', fallback: 'Bulk delete operation failed' },
                { key: 'manage.bulk.deleteTag.title', fallback: 'Delete by Tag' }
            );
        } finally {
            if (deleteBtn) deleteBtn.disabled = false;
        }
    }

    /**
     * Handle cleanup duplicates
     */
    async handleCleanupDuplicates() {
        if (!await this.confirmBulkOperation('Remove all duplicate memories?')) {
            return;
        }

        this._clearOperationError('cleanup-duplicates');
        // No page overlay: the island shows the cleanup, the button shows it is running.
        const cleanupBtn = document.getElementById('cleanupDuplicatesBtn');
        if (cleanupBtn) cleanupBtn.disabled = true;
        this._reportOperation('cleanup-duplicates', {
            state: 'busy',
            progress: 'unknown',
            label: { key: 'manage.bulk.cleanup.title', fallback: 'Cleanup Duplicates' },
            text: { key: 'manage.bulk.deleting', fallback: 'Deleting memories' },
        });
        try {
            const result = await this.apiCall('/manage/cleanup-duplicates', 'POST');

            if (result.success) {
                this.showToast(result.message, 'success');
                this.statusIsland?.clear('cleanup-duplicates');
                await this.loadManageData();
                await this.loadDashboardData();
            } else {
                this._reportOperationError(
                    'cleanup-duplicates',
                    (result.message ? { fallback: result.message } : { key: 'toast.operationFailed', fallback: 'Operation failed' }),
                    { key: 'manage.bulk.cleanup.title', fallback: 'Cleanup Duplicates' }
                );
            }
        } catch (error) {
            console.error('Cleanup duplicates failed:', error);
            this._reportOperationError(
                'cleanup-duplicates',
                { key: 'toast.cleanupFailed', fallback: 'Cleanup operation failed' },
                { key: 'manage.bulk.cleanup.title', fallback: 'Cleanup Duplicates' }
            );
        } finally {
            if (cleanupBtn) cleanupBtn.disabled = false;
        }
    }

    /**
     * Handle bulk delete by date
     */
    async handleBulkDeleteByDate() {
        const dateInput = document.getElementById('deleteDateInput');
        const date = dateInput.value;

        if (!date) {
            this.showToast(this.t('toast.selectDate', 'Please select a date'), 'warning');
            return;
        }

        this._clearOperationError('bulk-delete-date');
        const deleteDateBtn = document.getElementById('deleteByDateBtn');
        if (deleteDateBtn) deleteDateBtn.disabled = true;
        try {
            const { count } = await this.apiCall(`/manage/before-date/count?before_date=${encodeURIComponent(date)}`);
            if (count === 0) {
                this.showToast(this.t('toast.noMemoriesBeforeDate', 'No memories before {date}', { date }), 'info');
                return;
            }
            if (!await this.confirmBulkOperation(this.t('manage.bulk.deleteDate.confirm', 'Delete {count} memories created before {date}?', { count, date }))) {
                return;
            }

            // No page overlay: the island shows the deletion, the button shows it is running.
            this._reportOperation('bulk-delete-date', {
                state: 'busy',
                progress: 'unknown',
                label: { key: 'manage.bulk.deleteDate.title', fallback: 'Delete by Date' },
                text: { key: 'manage.bulk.deleting', fallback: 'Deleting memories' },
            });
            const result = await this.apiCall('/manage/bulk-delete', 'POST', {
                before_date: date,
                confirm_count: count
            }).catch((error) => {
                console.error('Bulk delete by date failed:', error);
                return { success: false };
            });

            if (result.success) {
                this.showToast(result.message, 'success');
                this.statusIsland?.clear('bulk-delete-date');
            } else {
                this._reportOperationError(
                    'bulk-delete-date',
                    (result.message ? { fallback: result.message } : { key: 'toast.bulkDeleteFailed', fallback: 'Bulk delete operation failed' }),
                    { key: 'manage.bulk.deleteDate.title', fallback: 'Delete by Date' }
                );
            }
            // Also after a failure: part of the memories may be gone.
            await this.loadManageData();
            await this.loadDashboardData();
        } catch (error) {
            console.error('Bulk delete by date failed:', error);
            this._reportOperationError(
                'bulk-delete-date',
                { key: 'toast.bulkDeleteFailed', fallback: 'Bulk delete operation failed' },
                { key: 'manage.bulk.deleteDate.title', fallback: 'Delete by Date' }
            );
        } finally {
            if (deleteDateBtn) deleteDateBtn.disabled = false;
        }
    }

    /**
     * Handle delete untagged memories
     */
    async handleDeleteUntagged() {
        // Get current count
        const countEl = document.getElementById('untaggedCount');
        const count = parseInt(countEl?.dataset.count || '0', 10);

        if (count === 0) {
            this.showToast(this.t('toast.noUntaggedMemories', 'No untagged memories to delete'), 'info');
            return;
        }

        if (!await this.confirmBulkOperation(this.t('manage.bulk.deleteUntagged.confirm', 'Delete {count} memories without tags?', { count }))) {
            return;
        }

        this._clearOperationError('delete-untagged');
        // No page overlay: the island shows the deletion, the button shows it is running.
        const untaggedBtn = document.getElementById('deleteUntaggedBtn');
        if (untaggedBtn) untaggedBtn.disabled = true;
        this._reportOperation('delete-untagged', {
            state: 'busy',
            progress: 'unknown',
            label: { key: 'manage.bulk.deleteUntagged.title', fallback: 'Delete Untagged' },
            text: { key: 'manage.bulk.deleting', fallback: 'Deleting memories' },
        });
        try {
            const result = await this.apiCall(`/manage/delete-untagged?confirm_count=${count}`, 'POST');

            if (result.success) {
                this.showToast(result.message, 'success');
                this.statusIsland?.clear('delete-untagged');
                await this.loadManageData();
                await this.loadDashboardData();
            } else {
                this._reportOperationError(
                    'delete-untagged',
                    (result.message ? { fallback: result.message } : { key: 'toast.operationFailed', fallback: 'Operation failed' }),
                    { key: 'manage.bulk.deleteUntagged.title', fallback: 'Delete Untagged' }
                );
            }
        } catch (error) {
            console.error('Delete untagged failed:', error);
            this._reportOperationError(
                'delete-untagged',
                { key: 'toast.deleteUntaggedFailed', fallback: 'Delete untagged operation failed' },
                { key: 'manage.bulk.deleteUntagged.title', fallback: 'Delete Untagged' }
            );
        } finally {
            if (untaggedBtn) untaggedBtn.disabled = false;
        }
    }

    /**
     * Rename a tag
     */
    async renameTag(oldTag) {
        const input = prompt(this.t('manage.tags.renamePrompt', 'Rename tag "{tag}" to:', { tag: oldTag }), oldTag);
        // The server stores tags in lower case; compare the same way.
        const newTag = (input || '').trim().toLowerCase();
        if (!newTag || newTag === oldTag) return;

        const endpoint = `/manage/tags/${encodeURIComponent(oldTag)}?new_tag=${encodeURIComponent(newTag)}`;
        const usedTag = await this._changeTag(endpoint, 'PUT');
        if (usedTag && await this.confirmBulkOperation(this.t('manage.tags.mergeConfirm', 'Tag "{tag}" already exists. Merge both tags?', { tag: usedTag }))) {
            await this._changeTag(`${endpoint}&merge=true`, 'PUT');
        }
    }

    /**
     * Delete a tag
     */
    async deleteTag(tag, count) {
        if (!await this.confirmBulkOperation(this.t('manage.tags.deleteConfirm', 'Remove tag "{tag}" from {count} memories? The memories themselves are kept.', { tag, count }))) {
            return;
        }

        await this._changeTag(`/manage/tags/${encodeURIComponent(tag)}`, 'DELETE');
    }

    /**
     * Send a tag change and refresh the tag table and the statistics.
     * Returns the name the server refused because that tag is already in use.
     */
    async _changeTag(endpoint, method) {
        try {
            const result = await this.apiCall(endpoint, method);
            const message = result.success
                ? this.t('toast.tagChanged', 'Tag changed in {count} memories', { count: result.affected_count })
                : result.message;
            this.showToast(message, result.success ? 'success' : 'error');
            await this.loadManageData();
            await this.loadDashboardData();
        } catch (error) {
            if (error.detail?.error === 'tag_exists') return error.detail.tag;
            console.error('Tag change failed:', error);
            this.showToast(error.message || this.t('toast.operationFailed', 'Operation failed'), 'error');
        }
    }

    // ===== ANALYTICS TAB METHODS =====

    /**
     * Load analytics tab data
     */
    async loadAnalyticsData() {
        try {
            await Promise.all([
                this.loadAnalyticsOverview(),
                this.loadMemoryGrowthChart(),
                this.loadTagUsageChart(),
                this.loadMemoryTypesChart(),
                this.loadActivityHeatmapChart(),
                this.loadTopTagsReport(),
                this.loadRecentActivityReport(),
                this.loadStorageReport(),
                this.loadRelationshipTypesChart(),
                this.loadGraphVisualization()
            ]);
        } catch (error) {
            console.error('Failed to load analytics data:', error);
            this.showToast(this.t('toast.loadAnalyticsFail', 'Failed to load analytics data'), 'error');
        }
    }

    /**
     * Load analytics overview metrics
     */
    async loadAnalyticsOverview() {
        try {
            const data = await this.apiCall('/analytics/overview');

            // Update metric cards
            this.updateElementText('analyticsTotalMemories', data.total_memories || 0);
            this.updateElementText('analyticsThisWeek', data.memories_this_week || 0);
            this.updateElementText('analyticsUniqueTags', data.unique_tags || 0);
            // 0.0 is a real size for a near-empty database and rounds down to 0;
            // only null/undefined mean the backend did not report a size.
            this.updateElementText('analyticsDbSize', data.database_size_mb != null ?
                `${data.database_size_mb.toFixed(1)} MB` : 'N/A');
        } catch (error) {
            console.error('Failed to load analytics overview:', error);
        }
    }

    /**
     * Load memory growth chart
     */
    async loadMemoryGrowthChart() {
        const container = document.getElementById('memoryGrowthChart');
        const period = document.getElementById('growthPeriodSelect').value;

        if (!container) return;

        try {
            const data = await this.apiCall(`/analytics/memory-growth?period=${period}`);
            this.renderMemoryGrowthChart(container, data);
        } catch (error) {
            console.error('Failed to load memory growth:', error);
            container.innerHTML = `<p class="error" data-i18n="analytics.growthLoadFailed">${this.t('analytics.growthLoadFailed', 'Failed to load growth chart')}</p>`;
        }
    }

    /**
     * Render memory growth chart
     */
    renderMemoryGrowthChart(container, data) {
        if (!data.data_points || data.data_points.length === 0) {
            container.innerHTML = `<p data-i18n="analytics.noGrowthData">${this.t('analytics.noGrowthData', 'No growth data available')}</p>`;
            return;
        }

        // One line: the running total per period, the latest point carries the accent.
        const points = data.data_points.slice(-12);
        const totals = points.map(p => Number(p.cumulative) || 0);
        const max = Math.max(...totals, 1);
        // Draw at the container's content width (no padding, no floor) so the SVG is not
        // scaled and the 11px axis labels stay 11px on phones too. 600 only if hidden.
        const cs = getComputedStyle(container);
        const contentWidth = container.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
        const W = contentWidth > 0 ? Math.round(contentWidth) : 600, H = 220, L = 8, R = 48, T = 16, B = 28;
        // Below ~360px the two period labels would overlap; keep only the current one.
        const showFirstLabel = W >= 360 && points.length > 1;
        const x = i => L + (points.length === 1 ? (W - L - R) : i * (W - L - R) / (points.length - 1));
        const y = v => T + (H - T - B) * (1 - v / max);
        const label = p => this.escapeHtml(p.label || p.date || '');

        const path = totals.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ');
        const grid = [0, 0.5, 1].map(f => {
            const gy = y(max * f).toFixed(1);
            return `<line class="growth-grid" x1="${L}" x2="${W - R}" y1="${gy}" y2="${gy}"/>`
                + `<text class="growth-axis" x="${W - R + 8}" y="${(+gy + 4).toFixed(1)}">${Math.round(max * f)}</text>`;
        }).join('');
        const last = points.length - 1;
        const current = points[last];

        container.innerHTML = `
            <div class="growth-summary">
                <span class="growth-figure">${totals[last]}</span>
                <span class="growth-delta">+${Number(current.count) || 0} · ${label(current)}</span>
            </div>
            <svg class="growth-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${label(points[0])} – ${label(current)}">
                ${grid}
                <path class="growth-line" d="${path}"/>
                <circle class="growth-dot" cx="${x(last).toFixed(1)}" cy="${y(totals[last]).toFixed(1)}" r="4"/>
                ${showFirstLabel ? `<text class="growth-axis" x="${L}" y="${H - 6}">${label(points[0])}</text>` : ''}
                <text class="growth-axis" x="${W - R}" y="${H - 6}" text-anchor="end">${label(current)}</text>
            </svg>`;
    }

    /**
     * Load tag usage chart
     */
    async loadTagUsageChart() {
        const container = document.getElementById('tagUsageChart');
        if (!container) return;

        try {
            const data = await this.apiCall('/analytics/tag-usage');
            this.renderTagUsageChart(container, data);
        } catch (error) {
            console.error('Failed to load tag usage:', error);
            container.innerHTML = `<p class="error" data-i18n="analytics.tagUsageLoadFailed">${this.t('analytics.tagUsageLoadFailed', 'Failed to load tag usage chart')}</p>`;
        }
    }

    /**
     * Render tag usage chart
     */
    renderTagUsageChart(container, data) {
        if (!data.tags || data.tags.length === 0) {
            container.innerHTML = `<p data-i18n="analytics.noTagUsage">${this.t('analytics.noTagUsage', 'No tags found')}</p>`;
            return;
        }

        // Filter tags with >10 memories, aggregate the rest
        const significantTags = data.tags.filter(t => t.count > 10);
        const minorTags = data.tags.filter(t => t.count <= 10);

        let html = '<div class="simple-chart">';

        // Render significant tags
        significantTags.forEach(tag => {
            const barWidthPx = (Math.min(tag.percentage, 100) / 100) * 200; // percentage to px, clamped to the 200px scale
            html += `<div class="chart-row">
                <div class="chart-bar" style="width: ${barWidthPx}px"></div>
                <span class="chart-value">${tag.count} (${tag.percentage}%)</span>
                <span class="chart-label">${this.escapeHtml(tag.tag)}</span>
            </div>`;
        });

        // Add an aggregate row for the minor tags.
        //
        // These counts are tag assignments, not memories: one memory can carry
        // several tags, so summing the per-tag percentages goes past 100% as soon
        // as anything is multiply tagged, and the bar (percentage / 100 * 200) runs
        // past the 200px scale. Report how many tags were folded in and leave the
        // percentage out; there is no honest percentage for a set of overlapping tags.
        if (minorTags.length > 0) {
            const assignmentCount = minorTags.reduce((sum, t) => sum + t.count, 0);
            const minorTagsTip = this.t('analytics.minorTagsTip',
                '{assignments} tag assignments across {count} tags with 10 or fewer memories each',
                { assignments: assignmentCount, count: minorTags.length });
            html += `<div class="chart-row">
                <span class="chart-value">${this.escapeHtml(this.t('analytics.minorTagsCount', '{count} tags', { count: minorTags.length }))}</span>
                <span class="chart-label" title="${this.escapeHtml(minorTagsTip)}" data-i18n="analytics.minorTagsLabel">${this.escapeHtml(this.t('analytics.minorTagsLabel', 'more tags (≤10 memories each)'))}</span>
            </div>`;
        }

        html += '</div>';
        container.innerHTML = html;
    }

    /**
     * Load memory types chart
     */
    async loadMemoryTypesChart() {
        const container = document.getElementById('memoryTypesChart');
        if (!container) return;

        try {
            const data = await this.apiCall('/analytics/memory-types');
            this.renderMemoryTypesChart(container, data);
        } catch (error) {
            console.error('Failed to load memory types:', error);
            container.innerHTML = `<p class="error" data-i18n="analytics.memoryTypesLoadFailed">${this.t('analytics.memoryTypesLoadFailed', 'Failed to load memory types chart')}</p>`;
        }
    }

    /**
     * Render memory types chart
     */
    renderMemoryTypesChart(container, data) {
        if (!data.types || data.types.length === 0) {
            container.innerHTML = `<p data-i18n="analytics.noMemoryTypes">${this.t('analytics.noMemoryTypes', 'No memory types found')}</p>`;
            return;
        }

        // Filter types with >10 memories, aggregate the rest
        const significantTypes = data.types.filter(t => t.count > 10);
        const minorTypes = data.types.filter(t => t.count <= 10);

        let html = '<div class="simple-chart">';

        // Render significant types
        significantTypes.forEach(type => {
            const barWidthPx = (type.percentage / 100) * 200; // Convert percentage to pixels (200px scale)
            const typeName = this.escapeHtml(type.memory_type || 'untyped');
            html += `<div class="chart-row">
                <div class="chart-bar" style="width: ${barWidthPx}px"></div>
                <span class="chart-value">${type.count} (${type.percentage.toFixed(1)}%)</span>
                <span class="chart-label" title="${typeName}">${typeName}</span>
            </div>`;
        });

        // Add "diverse" category if there are minor types
        if (minorTypes.length > 0) {
            const diverseCount = minorTypes.reduce((sum, t) => sum + t.count, 0);
            const diversePercentage = minorTypes.reduce((sum, t) => sum + t.percentage, 0);
            const barWidthPx = (diversePercentage / 100) * 200;
            html += `<div class="chart-row">
                <div class="chart-bar" style="width: ${barWidthPx}px"></div>
                <span class="chart-value">${diverseCount} (${diversePercentage.toFixed(1)}%)</span>
                <span class="chart-label" title="${this.escapeHtml(this.t('analytics.minorTypesTip', '{count} types with ≤10 memories each', { count: minorTypes.length }))}">${this.escapeHtml(this.t('analytics.minorTypesLabel', 'diverse ({count} types)', { count: minorTypes.length }))}</span>
            </div>`;
        }

        html += '</div>';
        container.innerHTML = html;
    }

    /**
    * Load top tags report
    */
    async loadTopTagsReport() {
    const container = document.getElementById('topTagsList');
    const period = document.getElementById('topTagsPeriodSelect')?.value || '30d';
        if (!container) return;

    try {
    const data = await this.apiCall(`/analytics/top-tags?period=${period}`);
        this.renderTopTagsReport(container, data);
    } catch (error) {
    console.error('Failed to load top tags:', error);
        container.innerHTML = this.staticTextHtml('p', 'error', 'analytics.topTagsLoadFailed', 'Failed to load top tags');
        }
    }

    /**
    * Render top tags report
    */
    renderTopTagsReport(container, data) {
    if (!data.tags || data.tags.length === 0) {
    container.innerHTML = this.staticTextHtml('p', '', 'analytics.topTagsEmpty', 'No tags found');
    return;
    }

    let html = '<div class="enhanced-tags-report">';
    const periodLabel = this.t(`analytics.period.${data.period}`, data.period);
    html += `<div class="report-period">${this.escapeHtml(this.t('analytics.reportPeriod', 'Period: {period}', { period: periodLabel }))}</div>`;
    html += '<ul class="tags-list">';
    data.tags.slice(0, 10).forEach(tag => {
        const trendIcon = tag.trending ? ` <span class="tag-trending">${this.escapeHtml(this.t('analytics.trending', 'trending'))}</span>` : '';
            const growthText = tag.growth_rate !== null ? ` (${tag.growth_rate > 0 ? '+' : ''}${tag.growth_rate}%)` : '';
        html += `<li>
                <div class="tag-header">
                    <strong>${this.escapeHtml(tag.tag)}</strong>${trendIcon}
                    <span class="tag-count">${this.escapeHtml(this.t('analytics.memoriesPercent', '{count} memories ({percent}%)', { count: tag.count, percent: tag.percentage }))}${growthText}</span>
                </div>`;
            if (tag.co_occurring_tags && tag.co_occurring_tags.length > 0) {
                html += `<div class="tag-cooccurrence">${this.escapeHtml(this.t('analytics.oftenWith', 'Often with:'))} `;
                html += tag.co_occurring_tags.slice(0, 3).map(co => `${this.escapeHtml(co.tag)} (${co.strength.toFixed(2)})`).join(', ');
                html += '</div>';
            }
            html += '</li>';
        });
        html += '</ul></div>';

        container.innerHTML = html;
    }

    /**
    * Load recent activity report
    */
    async loadRecentActivityReport() {
    const container = document.getElementById('recentActivityList');
    const granularity = document.getElementById('activityGranularitySelect')?.value || 'daily';
        if (!container) return;

    try {
    const data = await this.apiCall(`/analytics/activity-breakdown?granularity=${granularity}`);
    this.renderRecentActivityReport(container, data);
    } catch (error) {
    console.error('Failed to load recent activity:', error);
    container.innerHTML = this.staticTextHtml('p', 'error', 'analytics.recentActivityLoadFailed', 'Failed to load recent activity');
    }
    }

    /**
    * Render an activity period in the dashboard language. The API sends English
    * labels plus the hour, weekday or ISO week; older servers send labels only.
    */
    formatActivityPeriod(item) {
        const lang = this.currentLang || undefined;
        if (item.hour != null) {
            return new Intl.DateTimeFormat(lang, { hour: 'numeric', timeZone: 'UTC' })
                .format(Date.UTC(2024, 0, 1, item.hour));
        }
        if (item.weekday != null) {
            // 2024-01-01 is a Monday, matching the API's 0 = Monday.
            return new Intl.DateTimeFormat(lang, { weekday: 'long', timeZone: 'UTC' })
                .format(Date.UTC(2024, 0, 1 + item.weekday));
        }
        if (item.iso_week != null) {
            return this.t('analytics.weekLabel', 'Week {week} ({year})', { week: item.iso_week, year: item.iso_year });
        }
        return item.label;
    }

    /**
    * Render recent activity report
    */
    renderRecentActivityReport(container, data) {
    let html = '<div class="activity-breakdown">';

    // Summary stats
    html += '<div class="activity-summary">';
        html += `<div class="activity-stat">${this.staticTextHtml('strong', '', 'analytics.activeDays', 'Active Days:')} ${data.active_days}/${data.total_days}</div>`;
    html += `<div class="activity-stat">${this.staticTextHtml('strong', '', 'analytics.currentStreak', 'Current Streak:')} ${this.escapeHtml(this.t('analytics.streakDays', '{count} days', { count: data.current_streak }))}</div>`;
    html += `<div class="activity-stat">${this.staticTextHtml('strong', '', 'analytics.longestStreak', 'Longest Streak:')} ${this.escapeHtml(this.t('analytics.streakDays', '{count} days', { count: data.longest_streak }))}</div>`;
    html += '</div>';

    if (data.peak_times && data.peak_times.length > 0) {
    html += '<div class="peak-times">';
        html += `${this.staticTextHtml('strong', '', 'analytics.peakTimes', 'Peak Times:')} `;
        html += (data.peak_periods?.length ? data.peak_periods.map(p => this.formatActivityPeriod(p)) : data.peak_times).join(', ');
            html += '</div>';
    }

        // Activity breakdown chart
        if (data.breakdown && data.breakdown.length > 0) {
            html += '<div class="activity-chart">';
            // Calculate total count for percentage-based distribution
            const totalCount = data.breakdown.reduce((sum, d) => sum + d.count, 0);
            const maxCount = Math.max(...data.breakdown.map(d => d.count));

            data.breakdown.forEach(item => {
                // Show percentage of total activity, with minimum width for visibility
                const percentage = totalCount > 0 ? (item.count / totalCount * 100) : 0;
                // Use percentage for bar width, but scale up for better visualization
                // Use max count for scaling to ensure largest bar reaches reasonable width
                const barWidth = totalCount > 0 ? (item.count / maxCount * 100) : 0;

                html += `<div class="activity-bar-row">
                    <span class="activity-label">${this.formatActivityPeriod(item)}</span>
                    <div class="activity-bar" style="width: ${barWidth}%" title="${this.escapeHtml(this.t('analytics.memoriesPercent', '{count} memories ({percent}%)', { count: item.count, percent: percentage.toFixed(1) }))}"></div>
                    <span class="activity-count">${item.count} (${percentage.toFixed(1)}%)</span>
                </div>`;
            });

            html += '</div>';
        }

        html += '</div>';
        container.innerHTML = html;
    }

    /**
    * Load activity heatmap chart
    */
    async loadActivityHeatmapChart() {
    const container = document.getElementById('activityHeatmapChart');
        const period = document.getElementById('heatmapPeriodSelect').value;

        if (!container) return;

        try {
            const data = await this.apiCall(`/analytics/activity-heatmap?days=${period}`);
            this.renderActivityHeatmapChart(container, data);
        } catch (error) {
            console.error('Failed to load activity heatmap:', error);
            container.innerHTML = this.staticTextHtml('p', 'error', 'analytics.heatmapLoadFailed', 'Failed to load activity heatmap');
        }
    }

    /**
     * Render activity heatmap chart
     */
    renderActivityHeatmapChart(container, data) {
        if (!data.data || data.data.length === 0) {
            container.innerHTML = this.staticTextHtml('p', '', 'analytics.heatmapEmpty', 'No activity data available');
            return;
        }

        // Create calendar grid
        let html = '<div class="activity-heatmap">';
        html += '<div class="heatmap-stats">';
        html += `<span>${this.escapeHtml(this.t('analytics.heatmapActiveDays', '{count} active days', { count: data.total_days }))}</span>`;
        html += `<span>${this.escapeHtml(this.t('analytics.heatmapMaxPerDay', 'Max: {count} memories/day', { count: data.max_count }))}</span>`;
        html += '</div>';

        // Group by months
        const months = {};
        data.data.forEach(day => {
            const date = new Date(day.date);
            const monthKey = `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}`;
            if (!months[monthKey]) {
                months[monthKey] = [];
            }
            months[monthKey].push(day);
        });

        // Render each month
        Object.keys(months).sort().reverse().forEach(monthKey => {
            const [year, month] = monthKey.split('-');
            const monthName = new Date(year, month - 1).toLocaleString(this.currentLang || undefined, { month: 'short' });

            html += `<div class="heatmap-month">`;
            html += `<div class="month-label">${monthName} ${year}</div>`;
            html += '<div class="month-grid">';

            // Create 7x6 grid (weeks x days)
            const monthData = months[monthKey];
            // Parse date in local timezone to avoid day-of-week shifting near timezone boundaries
            const [fYear, fMonth, fDay] = monthData[0].date.split('-').map(Number);
            const firstDay = new Date(fYear, fMonth - 1, fDay).getDay();

            // Add empty cells for days before month starts
            for (let i = 0; i < firstDay; i++) {
                html += '<div class="heatmap-cell empty"></div>';
            }

            // Add cells for each day
            monthData.forEach(day => {
                const level = day.level;
                const tooltip = this.escapeHtml(this.t('analytics.heatmapDayTip', '{date}: {count} memories', { date: day.date, count: day.count }));
                html += `<div class="heatmap-cell level-${level}" title="${tooltip}"></div>`;
            });

            html += '</div></div>';
        });

        // Legend
        html += '<div class="heatmap-legend">';
        html += this.staticTextHtml('span', '', 'analytics.heatmapLess', 'Less');
        for (let i = 0; i <= 4; i++) {
            html += `<div class="legend-cell level-${i}"></div>`;
        }
        html += this.staticTextHtml('span', '', 'analytics.heatmapMore', 'More');
        html += '</div>';

        html += '</div>';
        container.innerHTML = html;
    }

    /**
     * Handle heatmap period change
     */
    async handleHeatmapPeriodChange() {
        await this.loadActivityHeatmapChart();
    }

    /**
     * Handle top tags period change
     */
    async handleTopTagsPeriodChange() {
        await this.loadTopTagsReport();
    }

    /**
     * Handle activity granularity change
     */
    async handleActivityGranularityChange() {
        await this.loadRecentActivityReport();
    }

    /**
     * Load storage report
     */
    async loadStorageReport() {
        const container = document.getElementById('storageReport');
        if (!container) return;

        try {
            const data = await this.apiCall('/analytics/storage-stats');
            this.renderStorageReport(container, data);
        } catch (error) {
            console.error('Failed to load storage report:', error);
            container.innerHTML = `<p class="error" data-i18n="analytics.storageLoadFailed">${this.t('analytics.storageLoadFailed', 'Failed to load storage report')}</p>`;
        }
    }

    /**
     * Render storage report
     */
    renderStorageReport(container, data) {
        let html = '<div class="storage-report">';

        // Summary stats
        html += '<div class="storage-summary">';
        html += `<div class="storage-stat"><strong data-i18n="analytics.storageTotalSize">${this.t('analytics.storageTotalSize', 'Total Size:')}</strong> ${this.t('analytics.storageSizeMb', '{size} MB', { size: data.total_size_mb })}</div>`;
        html += `<div class="storage-stat"><strong data-i18n="analytics.storageAverageMemory">${this.t('analytics.storageAverageMemory', 'Average Memory:')}</strong> ${this.t('analytics.storageAverageChars', '{count} chars', { count: data.average_memory_size })}</div>`;
        html += `<div class="storage-stat"><strong data-i18n="analytics.storageEfficiency">${this.t('analytics.storageEfficiency', 'Efficiency:')}</strong> ${data.storage_efficiency}%</div>`;
        html += '</div>';

        // Largest memories
        if (data.largest_memories && data.largest_memories.length > 0) {
            html += `<h4 data-i18n="analytics.largestMemories">${this.t('analytics.largestMemories', 'Largest Memories')}</h4>`;
            html += '<ul class="largest-memories">';
            data.largest_memories.slice(0, 5).forEach(memory => {
                // Backend provides created_at as ISO string, not timestamp
                const date = memory.created_at ? new Date(memory.created_at).toLocaleDateString() : this.t('analytics.storageUnknownDate', 'Unknown');
                // Backend provides size_kb and preview (not size and content_preview)
                const sizeDisplay = memory.size_kb
                    ? this.t('analytics.storageSizeKb', '{size} KB', { size: memory.size_kb })
                    : this.t('analytics.storageSizeBytes', '{size} bytes', { size: memory.size_bytes || 0 });
                const tagList = memory.tags.join(', ') || this.t('analytics.storageNoTags', 'none');
                html += `<li>
                    <div class="memory-size">${sizeDisplay}</div>
                    <div class="memory-preview">${this.escapeHtml(memory.preview || '')}</div>
                    <div class="memory-meta">${date} • ${this.escapeHtml(this.t('analytics.storageTags', 'Tags: {tags}', { tags: tagList }))}</div>
                </li>`;
            });
            html += '</ul>';
        }

        html += '</div>';
        container.innerHTML = html;
    }

    /**
     * Handle growth period change
     */
    async handleGrowthPeriodChange() {
        await this.loadMemoryGrowthChart();
    }

    // ===== KNOWLEDGE GRAPH METHODS (v9.2.0) =====

    /**
     * Load relationship types chart
     */
    async loadRelationshipTypesChart() {
        const container = document.getElementById('relationshipTypesChart');
        if (!container) return;

        try {
            const data = await this.apiCall('/analytics/relationship-types');
            this.renderRelationshipTypesChart(container, data);
        } catch (error) {
            console.error('Failed to load relationship types:', error);
            container.innerHTML = `<p class="error" data-i18n="analytics.relationshipTypesLoadFailed">${this.t('analytics.relationshipTypesLoadFailed', 'Failed to load relationship types chart')}</p>`;
        }
    }

    /**
     * Render relationship types chart
     */
    renderRelationshipTypesChart(container, data) {
        if (!data || Object.keys(data).length === 0) {
            container.innerHTML = `<p data-i18n="analytics.noRelationshipTypes">${this.t('analytics.noRelationshipTypes', 'No relationships found')}</p>`;
            return;
        }

        // Convert object to array and sort by count
        const types = Object.entries(data)
            .map(([type, count]) => ({ type, count }))
            .sort((a, b) => b.count - a.count);

        const total = types.reduce((sum, t) => sum + t.count, 0);

        // Color mapping for relationship types
        const colors = {
            'causes': '#E74C3C',
            'fixes': '#27AE60',
            'contradicts': '#E67E22',
            'supports': '#3498DB',
            'follows': '#9B59B6',
            'related': '#95A5A6',
            'untyped': '#BDC3C7'
        };

        let html = '<div class="simple-chart">';

        types.forEach(item => {
            const percentage = ((item.count / total) * 100).toFixed(1);
            const barWidthPx = (percentage / 100) * 200;
            const color = colors[item.type] || '#95A5A6';

            html += `<div class="chart-row">
                <div class="chart-bar" style="width: ${barWidthPx}px; background: ${color}"></div>
                <span class="chart-value">${item.count} (${percentage}%)</span>
                <span class="chart-label" title="${item.type}">${item.type}</span>
            </div>`;
        });

        html += '</div>';
        container.innerHTML = html;
    }

    /**
     * Load graph visualization
     */
    async loadGraphVisualization() {
        const container = document.getElementById('graphVisualizationContainer');
        if (!container) return;

        // Loads can overlap (Refresh clicked twice, or a select changed mid-load).
        // Only the most recent one may touch the graph; a slower, older response
        // must not render over it or clear its state.
        const requestId = (this._graphLoadId = (this._graphLoadId || 0) + 1);

        try {
            const limit = document.getElementById('graphLimitSelect')?.value || 100;
            const minConnections = document.getElementById('graphMinConnectionsSelect')?.value || 1;

            // The 3D (WebGL) renderer handles large graphs comfortably; only the
            // legacy 2D SVG fallback struggles, so warn just for that case.
            if (!this.use3DGraph && Number(limit) >= 750) {
                this.showToast(`2D mode with ${limit} nodes may be slow — switch to 3D for large graphs.`, 'warning', 5000);
            }

            const data = await this.apiCall(`/analytics/graph-visualization?limit=${limit}&min_connections=${minConnections}`);
            if (requestId !== this._graphLoadId) return;

            if (!data || !data.nodes || data.nodes.length === 0) {
                this._clearGraphData();
                container.innerHTML = `<p data-i18n="analytics.noConnectedMemories">${this.t('analytics.noConnectedMemories', 'No connected memories found. Try lowering the minimum connections filter.')}</p>`;
                return;
            }

            // Store data for fullscreen use
            this.currentGraphData = data;
            this.graphRingCenterId = null;

            // A reload brings a new node set, so the degree filter starts over.
            this.minGraphDegree = 1;

            // Build the type->color map from the actual data and (re)render the
            // filter pills so every present type is filterable (no orphan "other").
            this._buildGraphTypeColors(data.nodes);
            this._syncGraphVisibility();
            this._renderTypeFilterPills();
            this._renderEdgeFilterPills();

            this.renderGraphVisualization(container, data);
        } catch (error) {
            console.error('Failed to load graph visualization:', error);
            if (requestId !== this._graphLoadId) return;
            this._clearGraphData();
            container.innerHTML = `<p class="error" data-i18n="analytics.graphLoadFailed">${this.t('analytics.graphLoadFailed', 'Failed to load graph visualization')}</p>`;
        }
    }

    /**
     * Render graph visualization using D3.js force-directed graph
     */
    renderGraphVisualization(container, data) {
        if (!data.nodes || data.nodes.length === 0) {
            container.innerHTML = `<p data-i18n="analytics.noConnectedMemories">${this.t('analytics.noConnectedMemories', 'No connected memories found. Try lowering the minimum connections filter.')}</p>`;
            return;
        }

        // Clear previous content
        container.innerHTML = '';

        // Get container dimensions
        const width = container.clientWidth;
        const height = 600;

        this.renderGraphVisualizationInContainer(container, data, width, height, false);
    }

    /**
     * Render graph in a specific container with custom dimensions
     */
    renderGraphVisualizationInContainer(container, data, width, height, isFullscreen) {
        this._disposeConcentricRingView(isFullscreen);
        // The 2D renderers below record their zoom behavior here for the search jump.
        this['graphZoom' + (isFullscreen ? '_fs' : '_main')] = null;

        // PoC (Orrery-style): tear down any prior 3D instance bound to this slot
        this._disposeGraph3D(isFullscreen);

        // Likewise stop the previous 2D simulation for this slot: every re-render
        // builds a new one, and the old one would keep ticking against detached
        // nodes until it cooled on its own.
        const previousSimulation = isFullscreen ? this.fullscreenSimulation : this.graphSimulation;
        if (previousSimulation) previousSimulation.stop();
        container.innerHTML = '';

        // Default to 3D once the (ESM, deferred) 3d-force-graph module has set
        // window.ForceGraph3D. Don't cache `false` — the module may still be
        // loading on a very early render; leaving use3DGraph undefined lets the
        // next render upgrade to 3D. An explicit user toggle (true/false) sticks.
        if (this.use3DGraph === undefined && typeof window.ForceGraph3D !== 'undefined') {
            this.use3DGraph = true;
        }
        if (this.graphLayout !== 'rings' && this.use3DGraph && typeof window.ForceGraph3D !== 'undefined') {
            this.render3DGraph(container, data, width, height, isFullscreen);
            return;
        }

        // Edge-dedup on fresh copies (D3 mutates node/link objects, so never run
        // it on the shared currentGraphData). Filtered nodes are laid out too.
        data = this._graphLayoutData(data);
        if (this.graphLayout === 'rings') {
            this.renderConcentricRingGraph(container, data, width, height, isFullscreen);
            return;
        }

        // ----- Legacy 2D D3.js force-directed fallback -----
        // Create SVG
        const svg = d3.select(container)
            .append('svg')
            .attr('width', width)
            .attr('height', height)
            .attr('viewBox', [0, 0, width, height])
            .on('click', (event) => {
                if (event.target === svg.node()) {
                    this.clearGraphFocus(isFullscreen);
                }
            });

        // Add zoom behavior
        const g = svg.append('g');
        const zoom = d3.zoom()
            .scaleExtent([0.1, 4])
            .on('zoom', (event) => {
                g.attr('transform', event.transform);
            });
        svg.call(zoom);
        this['graphZoom' + (isFullscreen ? '_fs' : '_main')] = { svg, zoom, width, height };

        // Color mapping for memory types (dynamic, shared with pills/legend)
        const nodeColors = this.graphTypeColors || { 'untyped': '#9B59B6' };

        // Color mapping for relationship types
        const edgeColors = {
            'causes': '#E74C3C',
            'fixes': '#27AE60',
            'contradicts': '#E67E22',
            'supports': '#3498DB',
            'follows': '#9B59B6',
            'related': '#95A5A6'
        };

        // Adjust force parameters based on node count for performance
        const nodeCount = data.nodes.length;
        const chargeStrength = nodeCount > 500 ? -200 : -300;
        const linkDistance = nodeCount > 500 ? 80 : 100;

        // Create force simulation
        const simulation = d3.forceSimulation(data.nodes)
            .force('link', d3.forceLink(data.edges).id(d => d.id).distance(linkDistance))
            .force('charge', d3.forceManyBody().strength(chargeStrength))
            .force('center', d3.forceCenter(width / 2, height / 2))
            .force('collision', d3.forceCollide().radius(30));

        // Create links (edges)
        const link = g.append('g')
            .selectAll('line')
            .data(data.edges)
            .join('line')
            .attr('class', d => `graph-link link-${d.relationship_type || 'related'}`)
            .attr('stroke-width', 1.5)
            .style('stroke-opacity', d => this._isGraphEdgeVisible(d) ? 0.6 : 0)
            .style('stroke-width', d => this._isGraphEdgeVisible(d) ? 1.5 : 0)
            .style('pointer-events', d => this._isGraphEdgeVisible(d) ? null : 'none');

        // Create nodes
        const node = g.append('g')
            .selectAll('circle')
            .data(data.nodes)
            .join('circle')
            .attr('class', 'graph-node')
            .attr('r', d => Math.min(20, 8 + Math.sqrt(d.connections) * 2))
            .attr('fill', d => nodeColors[d.type] || nodeColors['untyped'])
            .style('display', d => this._graphNodeDisplay(d))
            .style('cursor', 'pointer')
            .on('click', (event, d) => {
                if (event.defaultPrevented) return;
                event.stopPropagation();
                if (this._graph2dClickTimer) clearTimeout(this._graph2dClickTimer);
                this._graph2dClickTimer = setTimeout(() => {
                    this._graph2dClickTimer = null;
                    this.setGraphFocus(d, isFullscreen);
                }, 250);
            })
            .on('dblclick', (event, d) => {
                event.preventDefault();
                event.stopPropagation();
                if (this._graph2dClickTimer) {
                    clearTimeout(this._graph2dClickTimer);
                    this._graph2dClickTimer = null;
                }
                this.handleGraphNodeClick(event, d);
            })
            .call(this.dragBehavior(simulation));

        // Adjust text size for large graphs
        const fontSize = nodeCount > 750 ? '8px' : nodeCount > 500 ? '10px' : '12px';

        // Add labels
        const label = g.append('g')
            .selectAll('text')
            .data(data.nodes)
            .join('text')
            .attr('class', 'graph-label')
            .style('display', d => this._graphNodeDisplay(d))
            .attr('font-size', fontSize)
            .attr('fill', isFullscreen ? '#ffffff' : 'currentColor')
            .attr('dy', -15)
            .text(d => {
                const content = d.content || '';
                return content.length > 20 ? content.substring(0, 20) + '...' : content;
            });

        // Create tooltip
        const tooltip = d3.select(container)
            .append('div')
            .attr('class', 'graph-tooltip')
            .style('position', 'absolute')
            .style('opacity', 0);

        // Add hover behavior
        node.on('mouseover', (event, d) => {
            tooltip.transition()
                .duration(200)
                .style('opacity', 1);

            tooltip.html(this.formatGraphTooltip(d, this.t('analytics.graphFocusHint', 'Click node to focus; double-click for details')))
                .style('left', (event.pageX + 10) + 'px')
                .style('top', (event.pageY - 28) + 'px');
        })
        .on('mouseout', () => {
            tooltip.transition()
                .duration(500)
                .style('opacity', 0);
        });

        // Update positions on each tick
        simulation.on('tick', () => {
            link
                .attr('x1', d => d.source.x)
                .attr('y1', d => d.source.y)
                .attr('x2', d => d.target.x)
                .attr('y2', d => d.target.y);

            node
                .attr('cx', d => d.x)
                .attr('cy', d => d.y);

            label
                .attr('x', d => d.x)
                .attr('y', d => d.y);
        });

        // Store references for cleanup
        if (isFullscreen) {
            this.fullscreenSimulation = simulation;
        } else {
            this.graphSimulation = simulation;
            this.graphSvg = svg;
        }
    }

    /**
     * Render the filtered graph in BFS-distance rings around the selected node.
     */
    _concentricRingNodeRadius(item) {
        return Math.min(20, 8 + Math.sqrt(item.connections || 1) * 2);
    }

    renderConcentricRingGraph(container, data, width, height, isFullscreen) {
        const slot = isFullscreen ? '_fs' : '_main';
        const svg = d3.select(container)
            .append('svg')
            .attr('width', width)
            .attr('height', height)
            .attr('viewBox', [0, 0, width, height])
            .attr('class', 'graph-ring-canvas');

        const g = svg.append('g');
        const zoom = d3.zoom()
            .scaleExtent([0.1, 4])
            .on('zoom', event => g.attr('transform', event.transform));
        svg.call(zoom);

        const nodes = data.nodes.map(node => ({ ...node }));
        const nodeById = new Map(nodes.map(node => [node.id, node]));
        const idOf = value => (value && typeof value === 'object') ? value.id : value;
        const edges = data.edges
            .map(edge => ({ ...edge, source: idOf(edge.source), target: idOf(edge.target) }))
            .filter(edge => nodeById.has(edge.source) && nodeById.has(edge.target));
        const layout = this._calculateConcentricRingLayout(
            nodes,
            edges,
            this.graphRingCenterId,
            width,
            height
        );
        this.graphRingCenterId = layout.centerId;

        const ringLayer = g.append('g').attr('class', 'graph-ring-guides');
        const link = g.append('g')
            .selectAll('line')
            .data(edges)
            .join('line')
            .attr('class', edge => `graph-link link-${edge.relationship_type || 'related'}`)
            .attr('stroke-width', 1.5)
            .style('stroke-opacity', edge => this._isGraphEdgeVisible(edge) ? 0.6 : 0)
            .style('stroke-width', edge => this._isGraphEdgeVisible(edge) ? 1.5 : 0)
            .style('pointer-events', edge => this._isGraphEdgeVisible(edge) ? null : 'none');
        const nodeColors = this.graphTypeColors || { 'untyped': '#9B59B6' };
        const node = g.append('g')
            .selectAll('circle')
            .data(nodes)
            .join('circle')
            .attr('class', 'graph-node')
            .attr('r', item => this._concentricRingNodeRadius(item))
            .attr('fill', item => nodeColors[item.type] || nodeColors.untyped)
            .style('display', item => this._graphNodeDisplay(item))
            .style('cursor', 'pointer');
        const fontSize = nodes.length > 750 ? '8px' : nodes.length > 500 ? '10px' : '12px';
        const label = g.append('g')
            .selectAll('text')
            .data(nodes)
            .join('text')
            .attr('class', 'graph-label')
            .style('display', item => this._graphNodeDisplay(item))
            .attr('font-size', fontSize)
            .attr('fill', isFullscreen ? '#ffffff' : 'currentColor')
            .attr('dy', -15)
            .text(item => {
                const content = item.content || '';
                return content.length > 20 ? content.substring(0, 20) + '...' : content;
            });
        const tooltip = d3.select(container)
            .append('div')
            .attr('class', 'graph-tooltip')
            .style('position', 'absolute')
            .style('opacity', 0);

        const view = {
            clickTimer: null,
            edges,
            height,
            isFullscreen,
            label,
            link,
            node,
            nodeById,
            nodes,
            ringLayer,
            svg,
            width,
            zoom
        };
        this['ringGraph' + slot] = view;
        // The ring view keeps its live size on resize, so the search jump reads it here.
        this['graphZoom' + slot] = view;
        this._applyConcentricRingLayout(view, layout, false);

        node
            .on('click', (event, item) => {
                if (event.defaultPrevented) return;
                event.stopPropagation();
                if (view.clickTimer) window.clearTimeout(view.clickTimer);
                view.clickTimer = window.setTimeout(() => {
                    view.clickTimer = null;
                    this.recenterConcentricRingGraph(item.id);
                }, 250);
            })
            .on('dblclick', (event, item) => {
                event.preventDefault();
                event.stopPropagation();
                if (view.clickTimer) {
                    window.clearTimeout(view.clickTimer);
                    view.clickTimer = null;
                }
                this.handleGraphNodeClick(event, item);
            })
            .on('mouseover', (event, item) => {
                tooltip.transition().duration(200).style('opacity', 1);
                tooltip
                    .html(this.formatGraphTooltip(item, this.t('analytics.graphRingHint', 'Click to center; double-click for details')))
                    .style('left', (event.pageX + 10) + 'px')
                    .style('top', (event.pageY - 28) + 'px');
            })
            .on('mouseout', () => tooltip.transition().duration(500).style('opacity', 0))
            .call(this.concentricRingDragBehavior(view));
    }

    /**
     * Calculate stable node coordinates by shortest-path distance from a center node.
     */
    _calculateConcentricRingLayout(nodes, edges, requestedCenterId, width, height) {
        const adjacency = new Map(nodes.map(node => [node.id, new Set()]));
        const nodeById = new Map(nodes.map(node => [node.id, node]));
        edges.forEach(edge => {
            adjacency.get(edge.source)?.add(edge.target);
            adjacency.get(edge.target)?.add(edge.source);
        });
        const degree = node => adjacency.get(node.id)?.size || 0;
        const byDegree = [...nodes].sort((a, b) => degree(b) - degree(a) || String(a.id).localeCompare(String(b.id)));
        const center = nodes.find(node => node.id === requestedCenterId)
            || byDegree.find(node => this._isGraphNodeVisible(node.id)) || byDegree[0];
        if (!center) return { centerId: null, outerRadius: 0, positions: new Map(), radii: [] };

        const depths = new Map([[center.id, 0]]);
        const queue = [center.id];
        for (let cursor = 0; cursor < queue.length; cursor += 1) {
            const current = queue[cursor];
            const nextDepth = depths.get(current) + 1;
            const neighbors = [...(adjacency.get(current) || [])]
                .map(id => nodeById.get(id))
                .filter(Boolean)
                .sort((a, b) => degree(b) - degree(a) || String(a.id).localeCompare(String(b.id)));
            neighbors.forEach(neighbor => {
                if (depths.has(neighbor.id)) return;
                depths.set(neighbor.id, nextDepth);
                queue.push(neighbor.id);
            });
        }

        let maxDepth = Math.max(0, ...depths.values());
        const disconnected = byDegree.filter(node => !depths.has(node.id));
        if (disconnected.length) {
            maxDepth += 1;
            disconnected.forEach(node => depths.set(node.id, maxDepth));
        }

        const rings = new Map();
        nodes.forEach(node => {
            const depth = depths.get(node.id);
            if (!rings.has(depth)) rings.set(depth, []);
            rings.get(depth).push(node);
        });
        rings.forEach(ring => ring.sort(
            (a, b) => degree(b) - degree(a) || String(a.id).localeCompare(String(b.id))
        ));

        const cx = width / 2;
        const cy = height / 2;
        const nominalRadius = Math.max(0, Math.min(width, height) / 2 - 48);
        const nominalStep = Math.max(72, nominalRadius / Math.max(1, maxDepth + 0.35));
        const nodeRadius = node => this._concentricRingNodeRadius(node);
        const positions = new Map([[center.id, { x: cx, y: cy, depth: 0 }]]);
        const radii = [];
        let outerRadius = nodeRadius(center);
        let previousNodeRadius = nodeRadius(center);
        let previousRadius = 0;
        for (let depth = 1; depth <= maxDepth; depth += 1) {
            const ring = rings.get(depth) || [];
            const ringNodeRadius = Math.max(10, ...ring.map(nodeRadius));
            const circumferenceRadius = ring.reduce(
                (length, node) => length + nodeRadius(node) * 2 + 12,
                0
            ) / (2 * Math.PI);
            const radialRadius = previousRadius + Math.max(
                nominalStep,
                previousNodeRadius + ringNodeRadius + 24
            );
            const radius = Math.max(circumferenceRadius, radialRadius);
            radii.push(radius);
            ring.forEach((node, index) => {
                const angle = -Math.PI / 2 + (2 * Math.PI * index / Math.max(1, ring.length));
                positions.set(node.id, {
                    x: cx + radius * Math.cos(angle),
                    y: cy + radius * Math.sin(angle),
                    depth
                });
            });
            previousNodeRadius = ringNodeRadius;
            previousRadius = radius;
            outerRadius = Math.max(outerRadius, radius + ringNodeRadius + 28);
        }
        return { centerId: center.id, outerRadius, positions, radii };
    }

    /**
     * Move both rendered ring views to a new center without another API request.
     */
    recenterConcentricRingGraph(centerId) {
        if (!this._isGraphNodeVisible(centerId)) return;
        this.graphRingCenterId = centerId;
        ['_main', '_fs'].forEach(slot => {
            const view = this['ringGraph' + slot];
            if (!view) return;
            const layout = this._calculateConcentricRingLayout(
                view.nodes,
                view.edges,
                centerId,
                view.width,
                view.height
            );
            this._applyConcentricRingLayout(view, layout, true);
        });
    }

    _applyConcentricRingLayout(view, layout, animate) {
        view.nodes.forEach(node => {
            const position = layout.positions.get(node.id);
            if (position) {
                node.x = position.x;
                node.y = position.y;
                node.ringDepth = position.depth;
            }
        });
        const transition = animate ? d3.transition().duration(650).ease(d3.easeCubicInOut) : null;
        const move = selection => transition ? selection.transition(transition) : selection;

        const guides = view.ringLayer
            .selectAll('circle')
            .data(layout.radii);
        guides.exit().remove();
        const mergedGuides = guides.enter()
            .append('circle')
            .attr('class', 'graph-ring-guide')
            .attr('cx', view.width / 2)
            .attr('cy', view.height / 2)
            .attr('r', 0)
            .merge(guides);
        move(mergedGuides)
            .attr('cx', view.width / 2)
            .attr('cy', view.height / 2)
            .attr('r', radius => radius);

        view.node.classed('ring-center', node => node.id === layout.centerId);
        const nodeMove = move(view.node)
            .attr('cx', node => node.x)
            .attr('cy', node => node.y);
        // node.x/node.y already hold the final layout; remember that the drawn
        // circles are still on their way there until this move ends.
        view.ringMove = null;
        if (transition) {
            const ringMove = {};
            view.ringMove = ringMove;
            nodeMove.on('end.ringMove', () => {
                if (view.ringMove === ringMove) view.ringMove = null;
            });
        }
        move(view.label)
            .attr('x', node => node.x)
            .attr('y', node => node.y);
        move(view.link)
            .attr('x1', edge => view.nodeById.get(edge.source).x)
            .attr('y1', edge => view.nodeById.get(edge.source).y)
            .attr('x2', edge => view.nodeById.get(edge.target).x)
            .attr('y2', edge => view.nodeById.get(edge.target).y);

        const availableDiameter = Math.max(1, Math.min(view.width, view.height) - 64);
        const contentDiameter = Math.max(1, layout.outerRadius * 2);
        const scale = Math.min(1, availableDiameter / contentDiameter);
        view.zoom.scaleExtent([Math.min(0.1, scale), 4]);
        const fitTransform = d3.zoomIdentity
            .translate(view.width / 2, view.height / 2)
            .scale(scale)
            .translate(-view.width / 2, -view.height / 2);
        const zoomTarget = transition ? view.svg.transition(transition) : view.svg;
        zoomTarget.call(view.zoom.transform, fitTransform);
    }

    _disposeConcentricRingView(isFullscreen) {
        const slot = isFullscreen ? '_fs' : '_main';
        const view = this['ringGraph' + slot];
        if (!view) return;
        if (view.clickTimer) window.clearTimeout(view.clickTimer);
        this._interruptConcentricRingTransitions(view);
        this['ringGraph' + slot] = null;
    }

    _interruptConcentricRingTransitions(view) {
        view.ringMove = null;
        view.svg.interrupt();
        view.ringLayer.selectAll('circle').interrupt();
        view.node.interrupt().each(function (node) {
            const circle = d3.select(this);
            const x = Number(circle.attr('cx'));
            const y = Number(circle.attr('cy'));
            if (Number.isFinite(x)) node.x = x;
            if (Number.isFinite(y)) node.y = y;
        });
        view.label.interrupt()
            .attr('x', node => node.x)
            .attr('y', node => node.y);
        view.link.interrupt()
            .attr('x1', edge => view.nodeById.get(edge.source).x)
            .attr('y1', edge => view.nodeById.get(edge.source).y)
            .attr('x2', edge => view.nodeById.get(edge.target).x)
            .attr('y2', edge => view.nodeById.get(edge.target).y);
    }

    /**
     * Finish a running ring move at once: guide rings, circles, labels and
     * links jump to the final layout that node.x/node.y already hold. Without
     * this, the unnamed focus transitions would cut the move off part-way and
     * the search camera would center a spot the node never reached. Does
     * nothing when no move is running, so dragged nodes stay where they are.
     */
    _settleConcentricRingMove(view) {
        if (!view || !view.ringMove) return;
        view.ringMove = null;
        view.ringLayer.selectAll('circle').interrupt()
            .attr('cx', view.width / 2)
            .attr('cy', view.height / 2)
            .attr('r', radius => radius);
        view.node.interrupt()
            .attr('cx', node => node.x)
            .attr('cy', node => node.y);
        view.label.interrupt()
            .attr('x', node => node.x)
            .attr('y', node => node.y);
        view.link.interrupt()
            .attr('x1', edge => view.nodeById.get(edge.source).x)
            .attr('y1', edge => view.nodeById.get(edge.source).y)
            .attr('x2', edge => view.nodeById.get(edge.target).x)
            .attr('y2', edge => view.nodeById.get(edge.target).y);
    }

    _resizeConcentricRingView(view, width, height) {
        width = Math.max(1, Math.round(width));
        height = Math.max(1, Math.round(height));
        if (view.width === width && view.height === height) return;
        this._interruptConcentricRingTransitions(view);
        view.width = width;
        view.height = height;
        view.svg
            .attr('width', width)
            .attr('height', height)
            .attr('viewBox', [0, 0, width, height]);
        const layout = this._calculateConcentricRingLayout(
            view.nodes,
            view.edges,
            this.graphRingCenterId,
            width,
            height
        );
        this._applyConcentricRingLayout(view, layout, false);
    }

    /**
     * Keep node dragging available in ring mode. Re-centering restores the calculated positions.
     */
    concentricRingDragBehavior(view) {
        const dashboard = this;
        const update = () => {
            view.node.attr('cx', node => node.x).attr('cy', node => node.y);
            view.label.attr('x', node => node.x).attr('y', node => node.y);
            view.link
                .attr('x1', edge => view.nodeById.get(edge.source).x)
                .attr('y1', edge => view.nodeById.get(edge.source).y)
                .attr('x2', edge => view.nodeById.get(edge.target).x)
                .attr('y2', edge => view.nodeById.get(edge.target).y);
        };
        return d3.drag()
            .on('start', function () {
                dashboard._interruptConcentricRingTransitions(view);
                d3.select(this).classed('dragging', true);
            })
            .on('drag', (event, node) => {
                node.x = event.x;
                node.y = event.y;
                update();
            })
            .on('end', function () {
                d3.select(this).classed('dragging', false);
            });
    }

    /**
     * Create drag behavior for graph nodes
     */
    dragBehavior(simulation) {
        function dragstarted(event) {
            if (!event.active) simulation.alphaTarget(0.3).restart();
            event.subject.fx = event.subject.x;
            event.subject.fy = event.subject.y;
        }

        function dragged(event) {
            event.subject.fx = event.x;
            event.subject.fy = event.y;
        }

        function dragended(event) {
            if (!event.active) simulation.alphaTarget(0);
            event.subject.fx = null;
            event.subject.fy = null;
        }

        return d3.drag()
            .on('start', dragstarted)
            .on('drag', dragged)
            .on('end', dragended);
    }

    /**
     * Render graph as a cinematic 3D force-directed galaxy (Orrery-style PoC).
     * Uses the global ForceGraph3D (3d-force-graph, bundles three.js).
     * Same data contract as the 2D renderer: nodes + edges from
     * /analytics/graph-visualization.
     */
    render3DGraph(container, data, width, height, isFullscreen) {
        const slot = isFullscreen ? '_fs' : '_main';

        // Reset container (removes loading spinner / previous canvas)
        container.innerHTML = '';

        // Color maps mirror the 2D renderer for visual consistency.
        // nodeColors is built dynamically from the data (see _buildGraphTypeColors)
        // so every memory type present gets a distinct, filterable color.
        const nodeColors = this.graphTypeColors || { 'untyped': '#9B59B6' };
        const edgeColors = {
            'causes': '#E74C3C',
            'fixes': '#27AE60',
            'contradicts': '#E67E22',
            'supports': '#3498DB',
            'follows': '#9B59B6',
            'related': '#95A5A6'
        };

        // Fresh copies — 3d-force-graph mutates node + link objects (positions,
        // source/target refs), so the main view, fullscreen, and the source
        // currentGraphData must not share object identity.
        const { nodes, links } = this._build3DGraphData(this._graphLayoutData(data), data);

        let highlightNode = null;
        const linkEndId = (end) => (end && end.id !== undefined) ? end.id : end;

        const Graph = window.ForceGraph3D()(container)
            .width(width)
            .height(height)
            .backgroundColor('#01010a')
            .showNavInfo(false)
            .graphData({ nodes, links })
            .nodeVisibility(d => this._isGraphNodeVisible(d.id))
            .nodeLabel(d => this.formatGraphTooltip(d, this.t('analytics.graphFocusHint', 'Click node to focus; double-click for details')))
            // Soft glowing sprites (not hard spheres) for smooth Orrery-style
            // halos; bloom amplifies the additive falloff.
            .nodeThreeObjectExtend(false)
            .nodeThreeObject(node => {
                const THREE = window.THREE;
                if (!THREE) return null; // fall back to default sphere
                const baseHex = nodeColors[node.type || 'untyped'] || '#9B59B6';
                const mat = new THREE.SpriteMaterial({
                    map: this._getNodeGlowTexture(THREE),
                    color: new THREE.Color(baseHex),
                    blending: THREE.AdditiveBlending,
                    transparent: true,
                    depthWrite: false,
                    opacity: 0.6
                });
                const sprite = new THREE.Sprite(mat);
                const s = 3 + Math.sqrt(node.connections || 1) * 1.5;
                sprite.scale.set(s, s, 1);
                node.__mat = mat;
                node.__baseColor = baseHex;
                // The renderer builds a new sprite when a filter shows the node
                // again, which may happen while another node is focused.
                if (this._graphFocusFullscreen === Boolean(isFullscreen)) this._tintGraphNode(node);
                if (!node.__hubLabel) return sprite;
                // Hubs get a persistent label above the glow (#2294).
                const group = new THREE.Group();
                group.add(sprite);
                const label = this._makeGraphHubLabel(THREE, node.__hubLabel, mat);
                label.position.y = s * 0.4;
                label.visible = this._isGraphHubLabelShown(node);
                group.add(label);
                node.__hubLabelSprite = label;
                return group;
            })
            // linkOpacity accepts a number, not an accessor. Per-link alpha
            // belongs in linkColor; passing a function produces NaN opacity.
            .linkOpacity(1)
            .linkColor(d => {
                const color = edgeColors[d.relationship_type] || edgeColors['related'];
                let opacity = 0.12;
                if (!this._isGraphEdgeVisible(d)) {
                    opacity = 0;
                } else if (this._graphFocusedNode) {
                    const s = linkEndId(d.source);
                    const t = linkEndId(d.target);
                    const fId = this._graphFocusedNode.id;
                    if (s === fId || t === fId) opacity = 0.55;
                    else if (this._graphFocusNeighbors.has(s) && this._graphFocusNeighbors.has(t)) opacity = 0.12;
                    else opacity = 0.015;
                }
                const r = parseInt(color.slice(1, 3), 16);
                const g = parseInt(color.slice(3, 5), 16);
                const b = parseInt(color.slice(5, 7), 16);
                return `rgba(${r},${g},${b},${opacity})`;
            })
            .linkCurvature(0.25)
            .linkWidth(d => {
                if (!this._isGraphEdgeVisible(d)) return 0;
                if (this._graphFocusedNode) {
                    const s = linkEndId(d.source);
                    const t = linkEndId(d.target);
                    const fId = this._graphFocusedNode.id;
                    if (s === fId || t === fId) return 1.8;
                    if (this._graphFocusNeighbors.has(s) && this._graphFocusNeighbors.has(t)) return 0.8;
                    return 0.15;
                }
                const hNode = Graph.__highlightNode !== undefined ? Graph.__highlightNode : highlightNode;
                if (!hNode) return 0.4;
                const hit = linkEndId(d.source) === hNode || linkEndId(d.target) === hNode;
                return hit ? 1.5 : 0.15;
            })
            .linkDirectionalParticles(d => {
                if (!this._isGraphEdgeVisible(d)) return 0;
                if (this._graphFocusedNode) {
                    const s = linkEndId(d.source);
                    const t = linkEndId(d.target);
                    const fId = this._graphFocusedNode.id;
                    return (s === fId || t === fId) ? 3 : 0;
                }
                const hNode = Graph.__highlightNode !== undefined ? Graph.__highlightNode : highlightNode;
                if (!hNode) return 0;
                const hit = linkEndId(d.source) === hNode || linkEndId(d.target) === hNode;
                return hit ? 3 : 0;
            })
            .linkDirectionalParticleSpeed(0.01)
            .onNodeHover(node => {
                container.style.cursor = node ? 'pointer' : '';
                highlightNode = node ? node.id : null;
                Graph.__highlightNode = highlightNode;
                if (this._graphFocusedNode) {
                    return; // Retain focus opacities while focus mode is active
                }
                // Filters replace the renderer's data in place. Use the live
                // nodes and edges so newly shown neighbours highlight too.
                const liveData = Graph.graphData();
                const nearIds = new Set(highlightNode ? [highlightNode] : []);
                if (highlightNode) {
                    liveData.links.forEach(link => {
                        if (!this._isGraphEdgeVisible(link)) return;
                        const s = linkEndId(link.source), t = linkEndId(link.target);
                        if (s === highlightNode) nearIds.add(t);
                        if (t === highlightNode) nearIds.add(s);
                    });
                }
                // Dim non-neighbor sprites; relight neighbors
                liveData.nodes.forEach(n => {
                    if (!n.__mat) return;
                    const near = !highlightNode || nearIds.has(n.id);
                    n.__mat.opacity = near ? 0.6 : 0.1;
                    n.__mat.color.set(near ? n.__baseColor : '#223047');
                });
                Graph.linkWidth(Graph.linkWidth())
                    .linkDirectionalParticles(Graph.linkDirectionalParticles());
            })
            .onNodeClick(node => {
                const now = Date.now();
                if (node.__lastClick && (now - node.__lastClick) < 300) {
                    if (this._graphClickTimer) {
                        clearTimeout(this._graphClickTimer);
                        this._graphClickTimer = null;
                    }
                    node.__lastClick = 0;
                    this.handleGraph3DNodeClick(node);
                    return;
                }
                node.__lastClick = now;
                if (this._graphClickTimer) clearTimeout(this._graphClickTimer);
                this._graphClickTimer = setTimeout(() => {
                    this._graphClickTimer = null;
                    this.setGraphFocus(node, isFullscreen);
                }, 250);
            })
            .onBackgroundClick(() => {
                this.clearGraphFocus(isFullscreen);
            });

        this['graph3d' + slot] = Graph;

        // Starfield + nebula + bloom glow (best-effort; never blocks the graph)
        try {
            this._addGraphCosmos(Graph, width, height);
        } catch (e) {
            console.warn('Graph cosmos/bloom skipped:', e);
        }

        // Orrery-style auto-rotation. The rAF loop stays alive; `active` gates
        // whether it advances, so the Pause/Play button and user drag can
        // toggle rotation without restarting the loop. The angle is re-derived
        // from the live camera each frame, so resuming after a manual drag
        // never snaps the view.
        const distance = isFullscreen ? 600 : 420;
        Graph.cameraPosition({ z: distance });
        const rotateState = { alive: true, active: !this.graphRotationPaused, angle: 0 };
        this['graph3dRotate' + slot] = rotateState;
        const rotate = () => {
            if (!rotateState.alive) return;
            if (rotateState.active) {
                const cam = Graph.cameraPosition();
                const r = Math.hypot(cam.x, cam.z) || distance;
                rotateState.angle = Math.atan2(cam.x, cam.z) + 0.0016;
                Graph.cameraPosition({ x: r * Math.sin(rotateState.angle), z: r * Math.cos(rotateState.angle) });
            }
            requestAnimationFrame(rotate);
        };
        requestAnimationFrame(rotate);
        // Grabbing the graph pauses rotation and syncs the Pause/Play label
        const userPause = () => {
            rotateState.active = false;
            this.graphRotationPaused = true;
            this._updateRotateButton();
        };
        container.addEventListener('pointerdown', userPause, { once: true });
        container.addEventListener('wheel', userPause, { once: true });
    }

    /**
     * What the renderers lay out: every loaded node, also those a type pill or
     * the degree slider hides. The filters only fade nodes, so the others keep
     * their place (#1855).
     */
    _graphLayoutData(data) {
        return this._filterGraphData(data, true);
    }

    /**
     * Filter the raw graph data ({nodes, edges}) down to what is visible: type
     * pills, temporal links and degree slider. With `forLayout` only the
     * temporal links are dropped, see _graphLayoutData.
     */
    _filterGraphData(data, forLayout = false) {
        if (!data || !data.nodes) return { nodes: [], edges: [] };
        const hidden = (!forLayout && this.hiddenGraphTypes) || new Set();
        // d3-force / 3d-force-graph rewrite link source/target into node objects
        // in place. Normalize back to a string id so a 2D->3D toggle (or any
        // re-render) still matches the node set, and return fresh copies so no
        // renderer mutates the shared currentGraphData.
        const idOf = (x) => (x && typeof x === 'object' && x.id !== undefined) ? x.id : x;

        const nodes = data.nodes
            .filter(n => !hidden.has(n.type || 'untyped'))
            .map(n => {
                const { x, y, z, vx, vy, vz, fx, fy, fz, ...clean } = n;
                return clean; // drop any layout state a previous render wrote
            });
        const ids = new Set(nodes.map(n => n.id));

        // Symmetric relationships are stored as two directed rows (A->B and
        // B->A); collapse each unordered pair to a single edge so we draw one
        // curve, not two mirrored ones. Also drop self-loops.
        const seen = new Set();
        const edges = [];
        for (const e of (data.edges || [])) {
            const s = idOf(e.source), t = idOf(e.target);
            if (!ids.has(s) || !ids.has(t) || s === t) continue;
            if (!this.showGraphTemporalLinks && this._isTemporalOnlyGraphEdge(e)) continue;
            const key = s < t ? `${s}|${t}` : `${t}|${s}`;
            if (seen.has(key)) continue;
            seen.add(key);
            edges.push({
                source: s,
                target: t,
                relationship_type: e.relationship_type || 'related',
                similarity: e.similarity,
                connection_types: e.connection_types
            });
        }

        if (forLayout) return { nodes, edges };

        // Degree = number of distinct neighbours, counted on the collapsed,
        // type-filtered edges so it describes the graph that is actually drawn
        // (a mutual A<->B pair counts once; hidden types do not count).
        const neighbours = new Map();
        for (const e of edges) {
            if (!neighbours.has(e.source)) neighbours.set(e.source, new Set());
            if (!neighbours.has(e.target)) neighbours.set(e.target, new Set());
            neighbours.get(e.source).add(e.target);
            neighbours.get(e.target).add(e.source);
        }
        let maxDegree = 1;
        neighbours.forEach(s => { if (s.size > maxDegree) maxDegree = s.size; });

        // Clamp to the current range (e.g. a type was hidden and the top degree
        // dropped); the slider shows the value that is actually applied.
        const minDegree = Math.min(this.minGraphDegree || 1, maxDegree);
        this._syncDegreeSlider(maxDegree, minDegree);

        // At 1 the filter is off, so nodes whose only neighbours were hidden by
        // a type pill still show up exactly as before this slider existed.
        if (minDegree <= 1) return { nodes, edges };

        const degreeOf = (id) => neighbours.has(id) ? neighbours.get(id).size : 0;
        const keptNodes = nodes.filter(n => degreeOf(n.id) >= minDegree);
        const keptIds = new Set(keptNodes.map(n => n.id));
        return {
            nodes: keptNodes,
            edges: edges.filter(e => keptIds.has(e.source) && keptIds.has(e.target))
        };
    }

    /** Identify generic links supported only by temporal proximity. */
    _isTemporalOnlyGraphEdge(edge) {
        // Preserve typed relationships even when their provenance is temporal.
        if ((edge.relationship_type || 'related') !== 'related') return false;
        let types = edge.connection_types;
        if (typeof types === 'string') {
            try {
                types = JSON.parse(types);
            } catch (_error) {
                types = [types]; // Legacy rows can contain a bare type name.
            }
        }
        return Array.isArray(types) && types.length > 0
            && types.every(type => type === 'temporal_proximity');
    }

    /** Synchronize normal/fullscreen controls and apply the local edge filter. */
    handleGraphTemporalChange(event) {
        this.showGraphTemporalLinks = event.target.checked;
        document.querySelectorAll('[data-graph-temporal-links]').forEach(control => {
            control.checked = this.showGraphTemporalLinks;
        });
        this.applyGraphTypeFilter();
    }

    /**
     * Reflect the degree filter's range and value in the slider. Setting
     * .value/.max from script does not fire 'input', so this cannot re-enter
     * the render path.
     */
    _syncDegreeSlider(maxDegree, value) {
        const slider = document.getElementById('graphDegreeSlider');
        if (!slider) return;
        slider.max = String(maxDegree);
        slider.value = String(value);
        slider.disabled = maxDegree <= 1;
        const label = document.getElementById('graphDegreeValue');
        if (label) label.textContent = String(value);
    }

    /**
     * Slider handler: set the minimum degree and fade client-side, the same
     * way the type pills do (no API call).
     */
    handleGraphDegreeChange(event) {
        this.minGraphDegree = Number(event.target.value) || 1;
        const label = document.getElementById('graphDegreeValue');
        if (label) label.textContent = String(this.minGraphDegree);
        this.applyGraphNodeFilter();
    }

    /**
     * Drop the loaded graph and put the degree filter back to idle. Used when a
     * reload returns nothing or fails, so the slider and the type pills cannot
     * redraw the previous graph over the empty-result or error message.
     */
    _clearGraphData() {
        this.clearGraphFocus(false);
        this.clearGraphFocus(true);
        this._disposeConcentricRingView(false);
        if (this._graphFullscreenOpen) {
            this.exitGraphFullscreen();
        } else {
            this._disposeConcentricRingView(true);
        }
        this.currentGraphData = null;
        this._graphVisibleNodeIds = null;
        ['_main', '_fs'].forEach(slot => {
            const search = this['graphSearch' + slot];
            if (search) this._closeGraphSearch(search);
        });
        this.minGraphDegree = 1;
        this.graphRingCenterId = null;
        this._syncDegreeSlider(1, 1);
        this._updateEdgeFilterCounts([]);
    }

    /** Recompute which loaded nodes pass the filters and return that subset. */
    _syncGraphVisibility() {
        const visible = this._filterGraphData(this.currentGraphData);
        this._graphVisibleNodeIds = new Set(visible.nodes.map(n => n.id));
        return visible;
    }

    _isGraphNodeVisible(id) {
        return !this._graphVisibleNodeIds || this._graphVisibleNodeIds.has(id);
    }

    /** CSS display of a 2D node or label; null keeps the stylesheet's value. */
    _graphNodeDisplay(node) {
        return this._isGraphNodeVisible(node.id) ? null : 'none';
    }

    /**
     * Apply the filters with a fresh layout, for a change of the edges that
     * shape it (temporal links). Pills and slider use applyGraphNodeFilter.
     * 3D instances update in place (camera + rotation preserved); the 2D
     * renderer is re-run.
     */
    applyGraphTypeFilter() {
        if (!this.currentGraphData) return;
        this.clearGraphFocus(false);
        this.clearGraphFocus(true);
        const visible = this._syncGraphVisibility();
        this._updateFullscreenGraphCount(visible);
        this._updateEdgeFilterCounts(visible.edges);
        if (this.use3DGraph && this.graphLayout !== 'rings') {
            const layout = this._graphLayoutData(this.currentGraphData);
            ['_main', '_fs'].forEach(slot => {
                const g = this['graph3d' + slot];
                // Each force simulation mutates its own nodes and links.
                if (g) g.graphData(this._build3DGraphData(layout, this.currentGraphData));
            });
        } else {
            this._renderCurrentGraphViews();
        }
    }

    /**
     * Show or hide nodes in place after a type pill or the degree slider
     * changed. No layout runs, so the visible nodes keep their positions.
     */
    applyGraphNodeFilter() {
        if (!this.currentGraphData) return;
        const visible = this._syncGraphVisibility();
        if (this._graphFocusedNode && !this._isGraphNodeVisible(this._graphFocusedNode.id)) {
            this.clearGraphFocus(this._graphFocusFullscreen);
        }
        this._updateEdgeFilterCounts(visible.edges);
        ['_main', '_fs'].forEach(slot => {
            const g = this['graph3d' + slot];
            if (g && typeof g.nodeVisibility === 'function') g.nodeVisibility(g.nodeVisibility());
            this._apply2DNodeFilterState(slot === '_fs');
        });
        this.applyGraphEdgeFilter();
    }

    _apply2DNodeFilterState(isFullscreen) {
        const container = document.getElementById(
            isFullscreen ? 'graphFullscreenContainer' : 'graphVisualizationContainer');
        if (!container || typeof d3 === 'undefined') return;
        d3.select(container).selectAll('.graph-node, .graph-label')
            .style('display', d => this._graphNodeDisplay(d));
    }

    /**
     * Toggle visibility of a memory type (filter bar button). The type of the
     * focused node stays, or the focus would sit on an invisible node.
     */
    toggleGraphTypeFilter(type) {
        if (!this.hiddenGraphTypes) this.hiddenGraphTypes = new Set();
        const focused = this._graphFocusedNode;
        if (this.hiddenGraphTypes.has(type)) {
            this.hiddenGraphTypes.delete(type);
        } else if (focused && (focused.type || 'untyped') === type) {
            this.showToast(this.t('analytics.graphTypeInFocus',
                'The focused memory has this type. Clear the focus to hide it.'), 'info');
            return;
        } else {
            this.hiddenGraphTypes.add(type);
        }
        this._saveStoredList('memoryDashboardGraphHiddenTypes', this.hiddenGraphTypes);
        this._syncTypeFilterButtons();
        this.applyGraphNodeFilter();
    }

    /**
     * Build a stable type -> color map from the data. The five canonical types
     * keep their fixed colors; any other type present (note, configuration,
     * reference, ...) gets a distinct color from a fallback palette so it is
     * both visible and filterable. Ordered by frequency for nicer pills.
     */
    _buildGraphTypeColors(nodes) {
        const canonical = {
            observation: '#4A90E2', decision: '#E24A4A', learning: '#50C878',
            error: '#F39C12', untyped: '#9B59B6'
        };
        const palette = [
            '#16A085', '#E84393', '#0984E3', '#00B894', '#E17055', '#6C5CE7',
            '#D63031', '#00CEC9', '#FDCB6E', '#636E72', '#A29BFE', '#55EFC4'
        ];
        const counts = new Map();
        (nodes || []).forEach(n => {
            const t = n.type || 'untyped';
            counts.set(t, (counts.get(t) || 0) + 1);
        });
        const ordered = [...counts.entries()].sort((a, b) => b[1] - a[1]).map(e => e[0]);
        const map = {};
        let p = 0;
        ordered.forEach(t => { map[t] = canonical[t] || palette[p++ % palette.length]; });
        if (!map['untyped']) map['untyped'] = canonical.untyped;
        this.graphTypeColors = map;
        this.graphTypeCounts = counts; // node count per type, shown on pill hover
    }

    /**
     * (Re)render the type filter pills into the main + fullscreen bars from the
     * current type->color map. Pills reflect the active hidden set.
     */
    _renderTypeFilterPills() {
        const types = Object.keys(this.graphTypeColors || {});
        if (!this.hiddenGraphTypes) this.hiddenGraphTypes = new Set();
        const build = (container) => {
            if (!container) return;
            container.innerHTML = '';
            types.forEach(t => {
                const btn = document.createElement('button');
                btn.className = 'graph-type-filter' + (this.hiddenGraphTypes.has(t) ? '' : ' active');
                btn.dataset.type = t;
                const count = this.graphTypeCounts ? (this.graphTypeCounts.get(t) || 0) : 0;
                btn.dataset.count = `${count} node${count === 1 ? '' : 's'}`;
                const dot = document.createElement('span');
                dot.className = 'legend-color';
                dot.style.background = this.graphTypeColors[t];
                btn.appendChild(dot);
                btn.appendChild(document.createTextNode(' ' + t));
                btn.addEventListener('click', () => this.toggleGraphTypeFilter(t));
                btn.addEventListener('mouseenter', () => this._showPillTip(btn));
                btn.addEventListener('mouseleave', () => this._hidePillTip());
                container.appendChild(btn);
            });
        };
        build(document.getElementById('graphTypeFilterBar'));
        build(document.getElementById('graphFullscreenFilterBar'));
    }

    /**
     * Keep every pill's active state in sync with the hidden set (both bars).
     */
    _syncTypeFilterButtons() {
        document.querySelectorAll('#graphTypeFilterBar .graph-type-filter, #graphFullscreenFilterBar .graph-type-filter')
            .forEach(b => b.classList.toggle('active', !this.hiddenGraphTypes.has(b.dataset.type)));
    }

    /**
     * Canonical relationship types represented by the filter pills.
     */
    _graphRelationshipTypes() {
        return GRAPH_RELATIONSHIP_TYPES;
    }

    _graphEdgeColors() {
        return {
            causes: '#E74C3C',
            fixes: '#27AE60',
            contradicts: '#E67E22',
            supports: '#3498DB',
            follows: '#9B59B6',
            related: '#95A5A6'
        };
    }

    _graphEdgeType(edge) {
        const rel = (edge && edge.relationship_type) || 'related';
        // Ontology links such as shares_entity and derived_from share the
        // Related / other pill, so every edge can be hidden or soloed.
        return GRAPH_RELATIONSHIP_TYPES.includes(rel) ? rel : 'related';
    }

    /**
     * Check whether an edge passes the active relationship-type filter and
     * both its ends are visible.
     *
     * Adapted from second-brain-os (MIT License) by undefined-ui:
     * layer visibility checks (`visible()`) paired with opacity retargeting so
     * toggled layers fade in place without restarting the force layout.
     */
    _isGraphEdgeVisible(edge) {
        const idOf = (end) => (end && end.id !== undefined) ? end.id : end;
        if (!this._isGraphNodeVisible(idOf(edge.source)) || !this._isGraphNodeVisible(idOf(edge.target))) {
            return false;
        }
        const hidden = this.hiddenGraphEdgeTypes;
        if (!hidden || hidden.size === 0) return true;
        return !hidden.has(this._graphEdgeType(edge));
    }

    _loadHiddenGraphEdgeTypes() {
        const valid = new Set(this._graphRelationshipTypes());
        this.hiddenGraphEdgeTypes = new Set(
            this._loadStoredList('memoryDashboardGraphHiddenEdgeTypes').filter(rel => valid.has(rel)));
    }

    _saveHiddenGraphEdgeTypes() {
        this._saveStoredList('memoryDashboardGraphHiddenEdgeTypes', this.hiddenGraphEdgeTypes);
    }

    /** Read a list of strings from localStorage; anything unusable is empty. */
    _loadStoredList(key) {
        try {
            if (typeof localStorage === 'undefined') return [];
            const parsed = JSON.parse(localStorage.getItem(key));
            return Array.isArray(parsed) ? parsed.filter(item => typeof item === 'string') : [];
        } catch (_error) {
            return [];
        }
    }

    _saveStoredList(key, items) {
        try {
            if (typeof localStorage === 'undefined') return;
            localStorage.setItem(key, JSON.stringify([...(items || [])]));
        } catch (_error) {
            // Storage may be unavailable in private browsing or restricted contexts.
        }
    }

    _refresh3DGraphLinks(slot) {
        const graph3d = this['graph3d' + slot];
        if (!graph3d || typeof graph3d.linkColor !== 'function') return;
        graph3d.linkColor(graph3d.linkColor())
               .linkWidth(graph3d.linkWidth())
               .linkDirectionalParticles(graph3d.linkDirectionalParticles());
        this._syncGraphHubLabels(slot);
    }

    /**
     * Copy filtered graph data for 3d-force-graph (it mutates nodes and links)
     * and mark the hubs among them with their label text (#2294). Hubs are
     * picked from all loaded data, so a filter never moves the landmarks to
     * other nodes. A hub the filters hide is not drawn, and neither is its label.
     */
    _build3DGraphData(filtered, loaded) {
        const labels = this._graphHubLabels(loaded.nodes, loaded.edges);
        const nodes = filtered.nodes.map(n => {
            const copy = { ...n };
            if (labels.has(n.id)) {
                copy.__hubLabel = labels.get(n.id);
                copy.__hubLabelShown = this._graphNodeHasVisibleEdge(n.id, filtered.edges);
            }
            return copy;
        });
        const links = filtered.edges.map(e => ({
            source: e.source,
            target: e.target,
            relationship_type: e.relationship_type || 'related'
        }));
        return { nodes, links };
    }

    /**
     * Pick the GRAPH_HUB_LABEL_COUNT nodes with the most connections and name
     * each one: the most frequent tag of the hub and its
     * direct neighbours, skipping tags more than half the loaded nodes share
     * and tags a bigger hub already shows, else the start of the hub's
     * content. Every label is cut to 24 characters. Returns Map(node id -> text).
     */
    _graphHubLabels(nodes, edges) {
        const labels = new Map();
        const hubs = [...(nodes || [])]
            .sort((a, b) => (b.connections || 0) - (a.connections || 0)
                || String(a.id).localeCompare(String(b.id)))
            .slice(0, GRAPH_HUB_LABEL_COUNT);
        if (!hubs.length) return labels;
        const common = this._graphCommonTags(nodes);
        const byId = new Map(nodes.map(n => [n.id, n]));
        // Hub first, then each distinct neighbour once (a symmetric link is
        // stored as two directed rows).
        const groups = new Map(hubs.map(h => [h.id, new Map([[h.id, h]])]));
        const idOf = (x) => (x && typeof x === 'object' && x.id !== undefined) ? x.id : x;
        (edges || []).forEach(e => {
            const s = idOf(e.source), t = idOf(e.target);
            if (groups.has(s) && byId.has(t)) groups.get(s).set(t, byId.get(t));
            if (groups.has(t) && byId.has(s)) groups.get(t).set(s, byId.get(s));
        });
        // Biggest hub first, so it gets its best tag; a smaller hub with the
        // same best tag takes its next one instead of a duplicate landmark.
        const used = new Set(common);
        const shown = new Set();
        hubs.forEach(hub => {
            const text = this._graphShortLabel(
                this._graphHubLabelText([...groups.get(hub.id).values()], used));
            // A content fallback can match a bigger hub's label too (shared
            // boilerplate): a second copy names nothing, so leave it out. Only
            // labels already shown count here, not the skipped common tags.
            if (!text || shown.has(text)) return;
            labels.set(hub.id, text);
            shown.add(text);
            used.add(text);
        });
        return labels;
    }

    /** Tags carried by more than half of the given nodes. */
    _graphCommonTags(nodes) {
        const counts = new Map();
        nodes.forEach(n => {
            new Set(Array.isArray(n.tags) ? n.tags : []).forEach(tag => {
                counts.set(tag, (counts.get(tag) || 0) + 1);
            });
        });
        const common = new Set();
        counts.forEach((count, tag) => { if (count * 2 > nodes.length) common.add(tag); });
        return common;
    }

    /** Label text for a hub; group[0] is the hub, the rest its neighbours. */
    _graphHubLabelText(group, skipTags) {
        const counts = new Map();
        group.forEach(n => {
            new Set(Array.isArray(n.tags) ? n.tags : []).forEach(tag => {
                // A tag is skipped when its cut text is taken too: two long
                // tags with the same start would otherwise read the same.
                if (tag && !skipTags.has(tag) && !skipTags.has(this._graphShortLabel(tag))) counts.set(tag, (counts.get(tag) || 0) + 1);
            });
        });
        let best = '';
        let bestCount = 0;
        counts.forEach((count, tag) => {
            if (count > bestCount || (count === bestCount && tag < best)) {
                best = tag;
                bestCount = count;
            }
        });
        return best || String(group[0].content || '');
    }

    /** Label text as drawn: whitespace collapsed, cut to 24 characters. */
    _graphShortLabel(text) {
        const flat = String(text || '').replace(/\s+/g, ' ').trim();
        return flat.length > 24 ? flat.substring(0, 24).trimEnd() + '...' : flat;
    }

    /** True when the node keeps at least one edge under the relationship filter. */
    _graphNodeHasVisibleEdge(id, links) {
        const hidden = this.hiddenGraphEdgeTypes;
        if (!hidden || hidden.size === 0) return true;
        const idOf = (x) => (x && typeof x === 'object' && x.id !== undefined) ? x.id : x;
        return (links || []).some(l => (idOf(l.source) === id || idOf(l.target) === id)
            && this._isGraphEdgeVisible(l));
    }

    _isGraphHubLabelShown(node) {
        return Boolean(this.showGraphHubLabels && node.__hubLabelShown);
    }

    /**
     * Re-apply the toggle and the relationship filter to the hub labels of a
     * 3D slot. Their opacity follows the node glow by itself (see
     * _makeGraphHubLabel), so focus and hover need no call here.
     */
    _syncGraphHubLabels(slot) {
        const graph3d = this['graph3d' + slot];
        if (!graph3d || typeof graph3d.graphData !== 'function') return;
        const { nodes, links } = graph3d.graphData();
        (nodes || []).forEach(n => {
            if (!n.__hubLabel) return;
            n.__hubLabelShown = this._graphNodeHasVisibleEdge(n.id, links);
            if (n.__hubLabelSprite) n.__hubLabelSprite.visible = this._isGraphHubLabelShown(n);
        });
    }

    /**
     * Camera-facing text sprite for a hub label, drawn on a 2D canvas the way
     * _getNodeGlowTexture builds its texture. Before each render its opacity is
     * matched to the node's glow material, so a label fades with its node when
     * another node is focused or hovered.
     */
    _makeGraphHubLabel(THREE, text, glowMaterial) {
        const font = '600 40px system-ui, -apple-system, "Segoe UI", sans-serif';
        const canvas = document.createElement('canvas');
        let ctx = canvas.getContext('2d');
        ctx.font = font;
        const pad = 16;
        canvas.width = Math.ceil(ctx.measureText(text).width) + pad * 2;
        canvas.height = 56;
        ctx = canvas.getContext('2d'); // resizing resets the context state
        ctx.font = font;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.shadowColor = 'rgba(0, 0, 0, 0.9)';
        ctx.shadowBlur = 8;
        ctx.fillStyle = 'rgba(226, 232, 255, 0.92)';
        ctx.fillText(text, canvas.width / 2, canvas.height / 2);
        const material = new THREE.SpriteMaterial({
            map: new THREE.CanvasTexture(canvas),
            transparent: true,
            depthWrite: false,
            depthTest: false,
            // Same size on screen at any zoom, so far hubs stay readable.
            sizeAttenuation: false
        });
        const label = new THREE.Sprite(material);
        const height = 0.03; // fraction of the view height
        label.scale.set(height * canvas.width / canvas.height, height, 1);
        label.center.set(0.5, 0); // anchored at its bottom edge, above the node
        label.renderOrder = 20;
        // 0.6 is the glow's resting opacity; dimmed nodes go to 0.1-0.12.
        label.onBeforeRender = () => {
            material.opacity = Math.min(1, glowMaterial.opacity / 0.6);
        };
        return label;
    }

    _loadGraphHubLabelsSetting() {
        try {
            if (typeof localStorage === 'undefined') return true;
            return localStorage.getItem('memoryDashboardGraphHubLabels') !== 'off';
        } catch (_error) {
            return true;
        }
    }

    /** Hub labels checkbox: sync both toolbars, persist, update both 3D views. */
    handleGraphHubLabelsChange(event) {
        this.showGraphHubLabels = Boolean(event.target.checked);
        document.querySelectorAll('[data-graph-hub-labels]').forEach(control => {
            control.checked = this.showGraphHubLabels;
        });
        try {
            if (typeof localStorage !== 'undefined') {
                localStorage.setItem('memoryDashboardGraphHubLabels', this.showGraphHubLabels ? 'on' : 'off');
            }
        } catch (_error) {
            // Storage may be unavailable in private browsing or restricted contexts.
        }
        this._syncGraphHubLabels('_main');
        this._syncGraphHubLabels('_fs');
    }

    _updateFullscreenGraphCount(filteredData) {
        const nodeCount = document.getElementById('graphFullscreenNodeCount');
        if (!nodeCount) return;
        const data = filteredData || (this.currentGraphData ? this._filterGraphData(this.currentGraphData) : null);
        if (!data) return;
        const visibleEdges = (data.edges || []).filter(edge => this._isGraphEdgeVisible(edge)).length;
        let text = `${data.nodes.length} nodes, ${visibleEdges} edges`;
        // Memories without a memory-to-memory edge are never nodes, so say how
        // much of the store the graph covers. Absent on backends that cannot count.
        const meta = (this.currentGraphData && this.currentGraphData.meta) || {};
        if (Number.isFinite(meta.connected_memories) && Number.isFinite(meta.total_memories)) {
            text += ' · ' + this.t('analytics.graphConnectedOf', '{connected} of {total} memories connected',
                { connected: meta.connected_memories, total: meta.total_memories });
        }
        nodeCount.textContent = text;
    }

    _apply2DEdgeFilterState(isFullscreen, animate = true) {
        if (typeof d3 === 'undefined') return;
        const container = isFullscreen
            ? document.getElementById('graphFullscreenContainer')
            : document.getElementById('graphVisualizationContainer');
        if (!container) return;
        const svg = d3.select(container).select('svg');
        if (svg.empty()) return;

        const links = svg.selectAll('.graph-link')
            .style('pointer-events', d => this._isGraphEdgeVisible(d) ? null : 'none');
        const target = animate ? links.transition().duration(200) : links;
        target
            .style('stroke-opacity', d => this._isGraphEdgeVisible(d) ? 0.6 : 0)
            .style('stroke-width', d => this._isGraphEdgeVisible(d) ? 1.5 : 0);
    }

    /**
     * Fade relationship edges in place without modifying graphData or restarting
     * any 2D/3D/ring layout simulation.
     *
     * Adapted from second-brain-os (MIT License) by undefined-ui (`retarget()`).
     */
    applyGraphEdgeFilter() {
        this._syncEdgeFilterButtons();
        this._updateFullscreenGraphCount();
        // The fade would cut a running ring move off for the links only.
        this._settleConcentricRingMove(this.ringGraph_main);
        this._settleConcentricRingMove(this.ringGraph_fs);
        if (this._graphFocusedNode) {
            const focusSlot = Boolean(this._graphFocusFullscreen);
            this.setGraphFocus(this._graphFocusedNode, focusSlot);
            const otherSlot = !focusSlot;
            this._refresh3DGraphLinks(otherSlot ? '_fs' : '_main');
            this._apply2DEdgeFilterState(otherSlot, true);
            return;
        }
        this._refresh3DGraphLinks('_main');
        this._refresh3DGraphLinks('_fs');
        this._apply2DEdgeFilterState(false, true);
        this._apply2DEdgeFilterState(true, true);
    }

    _formatGraphEdgeCount(count) {
        const key = count === 1 ? 'analytics.edgeCountSingle' : 'analytics.edgeCount';
        const fallback = count === 1 ? '{count} edge' : '{count} edges';
        return this.t(key, fallback, { count });
    }

    _buildEdgeFilterButton(rel, edgeColors, isAll) {
        const hidden = this.hiddenGraphEdgeTypes || new Set();
        const active = isAll ? hidden.size === 0 : !hidden.has(rel);
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'graph-type-filter graph-edge-filter'
            + (isAll ? ' graph-edge-filter-all' : '')
            + (active ? ' active' : '');
        btn.dataset.rel = isAll ? 'all' : rel;
        btn.setAttribute('aria-pressed', String(active));

        if (isAll) {
            btn.title = this.t('analytics.edgeFilterAllTip', 'Show all relationship types');
            btn.dataset.i18nTitle = 'analytics.edgeFilterAllTip';
            const label = document.createElement('span');
            label.dataset.i18n = 'analytics.edgeFilterAll';
            label.textContent = this.t('analytics.edgeFilterAll', 'All');
            btn.appendChild(label);
            btn.addEventListener('click', () => this.resetGraphEdgeFilter());
        } else {
            const swatch = document.createElement('span');
            swatch.className = `legend-line edge-${rel}`;
            swatch.style.background = edgeColors[rel] || edgeColors.related;
            btn.appendChild(swatch);
            const label = document.createElement('span');
            const labelKey = rel === 'related'
                ? 'analytics.edgeFilterRelated' : `analytics.${rel}`;
            label.dataset.i18n = labelKey;
            label.textContent = this.t(labelKey, rel === 'related' ? 'Related / other' : rel);
            btn.appendChild(label);
            btn.addEventListener('click', (e) => {
                if (e && (e.shiftKey || e.altKey)) {
                    this.soloGraphEdgeFilter(rel);
                    return;
                }
                this.toggleGraphEdgeFilter(rel);
            });
            btn.addEventListener('dblclick', (e) => {
                if (e && typeof e.preventDefault === 'function') e.preventDefault();
                this.soloGraphEdgeFilter(rel);
            });
        }

        const badge = document.createElement('span');
        badge.className = 'graph-edge-count';
        badge.textContent = '0';
        btn.appendChild(badge);
        btn.addEventListener('mouseenter', () => this._showPillTip(btn));
        btn.addEventListener('mouseleave', () => this._hidePillTip());
        return btn;
    }

    /**
     * Render the relationship-type filter pill row in both normal and fullscreen
     * graph views, keeping counts and active state synchronized.
     */
    _renderEdgeFilterPills(filteredEdges) {
        if (!this.hiddenGraphEdgeTypes) this.hiddenGraphEdgeTypes = new Set();
        const edgeColors = this._graphEdgeColors();
        const rels = this._graphRelationshipTypes();
        const build = (container) => {
            if (!container) return;
            container.innerHTML = '';
            container.appendChild(this._buildEdgeFilterButton('all', edgeColors, true));
            rels.forEach(rel => {
                container.appendChild(this._buildEdgeFilterButton(rel, edgeColors, false));
            });
        };
        build(document.getElementById('graphEdgeFilterBar'));
        build(document.getElementById('graphFullscreenEdgeFilterBar'));
        this._updateEdgeFilterCounts(filteredEdges);
    }

    _edgeFilterButtons() {
        const buttons = [];
        ['graphEdgeFilterBar', 'graphFullscreenEdgeFilterBar'].forEach(id => {
            const bar = document.getElementById(id);
            if (bar && typeof bar.querySelectorAll === 'function') {
                bar.querySelectorAll('.graph-edge-filter').forEach(btn => buttons.push(btn));
            }
        });
        return buttons;
    }

    _syncEdgeFilterButtons() {
        const hidden = this.hiddenGraphEdgeTypes || new Set();
        this._edgeFilterButtons().forEach(btn => {
            const rel = btn && btn.dataset && btn.dataset.rel;
            if (!rel) return;
            const active = rel === 'all' ? hidden.size === 0 : !hidden.has(rel);
            btn.classList.toggle('active', active);
            btn.setAttribute('aria-pressed', String(active));
        });
    }

    _updateEdgeFilterCounts(filteredEdges) {
        const edges = Array.isArray(filteredEdges)
            ? filteredEdges
            : (this.currentGraphData ? this._filterGraphData(this.currentGraphData).edges : []);
        const counts = new Map();
        edges.forEach(edge => {
            const rel = this._graphEdgeType(edge);
            counts.set(rel, (counts.get(rel) || 0) + 1);
        });
        this._edgeFilterButtons().forEach(btn => {
            const rel = btn && btn.dataset && btn.dataset.rel;
            if (!rel) return;
            const count = rel === 'all' ? edges.length : (counts.get(rel) || 0);
            btn.dataset.count = String(count);
            const badge = btn.querySelector('.graph-edge-count');
            if (badge) badge.textContent = String(count);
        });
    }

    /**
     * Toggle a relationship type and synchronize both graph views in place.
     * @param {string} rel Relationship type represented by the clicked pill.
     */
    toggleGraphEdgeFilter(rel) {
        if (!this.hiddenGraphEdgeTypes) this.hiddenGraphEdgeTypes = new Set();
        if (this.hiddenGraphEdgeTypes.has(rel)) this.hiddenGraphEdgeTypes.delete(rel);
        else this.hiddenGraphEdgeTypes.add(rel);
        this._saveHiddenGraphEdgeTypes();
        this.applyGraphEdgeFilter();
    }

    /** Show only one relationship type; All restores the other types. */
    soloGraphEdgeFilter(rel) {
        const all = this._graphRelationshipTypes();
        if (!this.hiddenGraphEdgeTypes) this.hiddenGraphEdgeTypes = new Set();
        this.hiddenGraphEdgeTypes.clear();
        all.forEach(other => {
            if (other !== rel) this.hiddenGraphEdgeTypes.add(other);
        });
        this._saveHiddenGraphEdgeTypes();
        this.applyGraphEdgeFilter();
    }

    /** Show all relationship types and synchronize both graph views in place. */
    resetGraphEdgeFilter() {
        if (!this.hiddenGraphEdgeTypes) this.hiddenGraphEdgeTypes = new Set();
        this.hiddenGraphEdgeTypes.clear();
        this._saveHiddenGraphEdgeTypes();
        this.applyGraphEdgeFilter();
    }

    /**
     * Instant, always-on-top count tooltip for a filter pill. Uses a single
     * position:fixed element reparented into the active fullscreen element (or
     * body) so it escapes the filter bar's stacking context and is visible in
     * both normal and OS-fullscreen views.
     */
    _showPillTip(btn) {
        if (!this._pillTip) {
            this._pillTip = document.createElement('div');
            this._pillTip.className = 'pill-tip';
            document.body.appendChild(this._pillTip);
        }
        const tip = this._pillTip;
        tip.textContent = btn.dataset.rel
            ? this._formatGraphEdgeCount(Number(btn.dataset.count) || 0)
            : (btn.dataset.count || '');
        const host = document.fullscreenElement || document.body;
        if (tip.parentNode !== host) host.appendChild(tip);
        const r = btn.getBoundingClientRect();
        tip.style.left = `${r.left + r.width / 2}px`;
        tip.style.top = `${r.bottom + 6}px`;
        tip.style.display = 'block';
    }

    _hidePillTip() {
        if (this._pillTip) this._pillTip.style.display = 'none';
    }

    /**
     * Show / hide the fullscreen legend overlay.
     */
    toggleGraphLegend() {
        const legend = document.getElementById('graphFullscreenLegend');
        if (legend) legend.classList.toggle('hidden');
    }

    /**
     * Pause / resume the 3D auto-rotation (button handler).
     */
    toggleGraphRotation() {
        this.graphRotationPaused = !this.graphRotationPaused;
        ['_main', '_fs'].forEach(slot => {
            const rs = this['graph3dRotate' + slot];
            if (rs) rs.active = !this.graphRotationPaused;
        });
        this._updateRotateButton();
    }

    _updateRotateButton() {
        const [key, fallback] = this.graphRotationPaused
            ? ['analytics.rotatePlay', 'Play']
            : ['analytics.rotatePause', 'Pause'];
        ['graphRotateLabel', 'graphFullscreenRotateLabel'].forEach(id => {
            this.setTranslatedText(document.getElementById(id), key, fallback);
        });
        const enabled = Boolean(this.use3DGraph) && this.graphLayout !== 'rings';
        ['graphRotateBtn', 'graphFullscreenRotateBtn'].forEach(id => {
            const button = document.getElementById(id);
            if (button) button.disabled = !enabled;
        });
    }

    /**
     * Add the cinematic backdrop to a 3D graph scene: a starfield, soft additive
     * nebula clouds, and an UnrealBloomPass glow (Orrery-style). Uses the shared
     * three instance + bloom pass exposed on window by the ESM module loader.
     * Each render builds a fresh ForceGraph3D (own scene), so there is nothing to
     * clean up across renders. No-op if three / bloom are unavailable.
     */
    _addGraphCosmos(Graph, width, height) {
        const THREE = window.THREE;
        if (!THREE || typeof Graph.scene !== 'function') return;
        const scene = Graph.scene();
        if (!scene) return;

        // Starfield — points scattered in a large sphere around the graph
        const starCount = 1500;
        const positions = new Float32Array(starCount * 3);
        for (let i = 0; i < positions.length; i++) positions[i] = (Math.random() - 0.5) * 4000;
        const starGeo = new THREE.BufferGeometry();
        starGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({
            color: 0xffffff, size: 1.4, sizeAttenuation: true, transparent: true, opacity: 0.85
        })));

        // Nebula clouds — large additive sprites with a soft radial-gradient texture
        const tex = this._getNebulaTexture(THREE);
        const palette = [0x3a1f6e, 0x1f3a6e, 0x6e1f4f, 0x244a6e];
        for (let i = 0; i < 6; i++) {
            const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
                map: tex, color: palette[i % palette.length],
                blending: THREE.AdditiveBlending, transparent: true, opacity: 0.16, depthWrite: false
            }));
            sprite.position.set((Math.random() - 0.5) * 1600, (Math.random() - 0.5) * 1600, (Math.random() - 0.5) * 1600);
            const s = 700 + Math.random() * 700;
            sprite.scale.set(s, s, 1);
            scene.add(sprite);
        }

        // Bloom glow via the post-processing composer (same three instance)
        const Bloom = window.__UnrealBloomPass;
        const composer = typeof Graph.postProcessingComposer === 'function' ? Graph.postProcessingComposer() : null;
        if (Bloom && composer) {
            // Keep faint links below the bloom threshold in dense graphs.
            const bloom = new Bloom(new THREE.Vector2(width, height), 0.3, 0.5, 0.5);
            composer.addPass(bloom);
        }
    }

    /**
     * Lazily build + cache the soft radial-gradient texture used for node glow
     * sprites. A smooth white core fading to transparent gives the fluid Orrery
     * halo once tinted per type and amplified by bloom.
     */
    _getNodeGlowTexture(THREE) {
        if (this._nodeGlowTexture) return this._nodeGlowTexture;
        const canvas = document.createElement('canvas');
        canvas.width = canvas.height = 128;
        const ctx = canvas.getContext('2d');
        const grad = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
        grad.addColorStop(0.0, 'rgba(255,255,255,1)');
        grad.addColorStop(0.18, 'rgba(255,255,255,0.9)');
        grad.addColorStop(0.45, 'rgba(255,255,255,0.32)');
        grad.addColorStop(1.0, 'rgba(255,255,255,0)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, 128, 128);
        this._nodeGlowTexture = new THREE.CanvasTexture(canvas);
        return this._nodeGlowTexture;
    }

    /**
     * Lazily build + cache a soft circular gradient texture used for nebula sprites.
     */
    _getNebulaTexture(THREE) {
        if (this._nebulaTexture) return this._nebulaTexture;
        const canvas = document.createElement('canvas');
        canvas.width = canvas.height = 256;
        const ctx = canvas.getContext('2d');
        const grad = ctx.createRadialGradient(128, 128, 0, 128, 128, 128);
        grad.addColorStop(0, 'rgba(255,255,255,0.9)');
        grad.addColorStop(0.3, 'rgba(255,255,255,0.35)');
        grad.addColorStop(1, 'rgba(255,255,255,0)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, 256, 256);
        this._nebulaTexture = new THREE.CanvasTexture(canvas);
        return this._nebulaTexture;
    }

    /**
     * Tear down the 3D graph instance for a given slot (main / fullscreen),
     * stopping its render loop and our auto-rotation rAF.
     */
    _disposeGraph3D(isFullscreen) {
        this.clearGraphFocus(isFullscreen);
        const slot = isFullscreen ? '_fs' : '_main';
        if (this['graph3dRotate' + slot]) {
            this['graph3dRotate' + slot].alive = false;
            this['graph3dRotate' + slot].active = false;
            this['graph3dRotate' + slot] = null;
        }
        const g = this['graph3d' + slot];
        if (g) {
            try { g.pauseAnimation(); } catch (e) { /* noop */ }
            try { if (g._destructor) g._destructor(); } catch (e) { /* noop */ }
            this['graph3d' + slot] = null;
        }
    }

    /**
     * Jump-to-node search (#1855). One field above the inline graph and one in
     * the fullscreen header; both live outside the graph containers, so graph
     * re-renders never replace them. Matching is client-side over the nodes the
     * slot currently draws, so the type pills and degree filter apply as is.
     */
    _initGraphSearch() {
        const fields = [
            ['graphSearchInput', 'graphSearchResults', false],
            ['graphFullscreenSearchInput', 'graphFullscreenSearchResults', true]
        ];
        fields.forEach(([inputId, listId, isFullscreen]) => {
            const input = document.getElementById(inputId);
            const list = document.getElementById(listId);
            if (!input || !list) return;
            const state = { input, list, isFullscreen, hits: [], active: -1 };
            this['graphSearch' + (isFullscreen ? '_fs' : '_main')] = state;
            input.addEventListener('input', () => this._updateGraphSearch(state));
            input.addEventListener('focus', () => {
                if (input.value.trim()) this._updateGraphSearch(state);
            });
            input.addEventListener('keydown', event => this._handleGraphSearchKeydown(event, state));
            // Keep focus in the field while a hit is clicked.
            list.addEventListener('mousedown', event => event.preventDefault());
            list.addEventListener('click', event => {
                const item = event.target.closest?.('[data-graph-search-index]');
                if (item) this._pickGraphSearchHit(state, Number(item.dataset.graphSearchIndex));
            });
        });
        // Capture phase: the focus HUD and the graph canvases stop click propagation.
        document.addEventListener('pointerdown', event => {
            ['_main', '_fs'].forEach(slot => {
                const state = this['graphSearch' + slot];
                if (!state || state.list.hidden) return;
                const box = state.input.closest?.('.graph-search') || state.input.parentNode;
                if (!box || !box.contains(event.target)) this._closeGraphSearch(state);
            });
        }, true);
    }

    /**
     * Rank nodes for a query, case-insensitively, against the content preview
     * (or title) and the tags: an exact tag match first, then a label or tag
     * that starts with the query, then a plain substring match. Ties go to the
     * better connected node, then to load order. Returns at most `limit` hits,
     * each with the best matching tag (or null) for the badge.
     *
     * Search, ranking and dropdown adapted from second-brain-os (MIT License)
     * by undefined-ui, search().
     */
    _searchGraphNodes(nodes, query, limit = GRAPH_SEARCH_LIMIT) {
        const q = String(query ?? '').trim().toLowerCase();
        if (!q) return [];
        const rankText = (text) => {
            if (text === q) return 3;
            if (text.startsWith(q)) return 2;
            return text.includes(q) ? 1 : 0;
        };
        const hits = [];
        (nodes || []).forEach((node, order) => {
            if (!node) return;
            let tagRank = 0;
            let tag = null;
            this._graphNodeTags(node).forEach(candidate => {
                const rank = rankText(candidate.toLowerCase());
                if (rank > tagRank) {
                    tagRank = rank;
                    tag = candidate;
                }
            });
            // A label equal to the query is still a prefix match: only tags rank as exact.
            const labelRank = Math.min(2, Math.max(0, ...[node.title, node.content]
                .filter(text => typeof text === 'string' && text)
                .map(text => rankText(text.toLowerCase()))));
            const rank = Math.max(tagRank, labelRank);
            if (rank > 0) hits.push({ node, rank, tag, order, label: this._graphNodeLabel(node) });
        });
        hits.sort((a, b) => (b.rank - a.rank)
            || ((b.node.connections || 0) - (a.node.connections || 0))
            || (a.order - b.order));
        return hits.slice(0, limit);
    }

    _graphNodeTags(node) {
        const tags = node && node.tags;
        const list = Array.isArray(tags) ? tags : (typeof tags === 'string' ? tags.split(',') : []);
        return list.map(tag => String(tag ?? '').trim()).filter(Boolean);
    }

    _graphNodeLabel(node) {
        return String(node.title || node.content || node.id || '').replace(/\s+/g, ' ').trim();
    }

    /**
     * The nodes the slot draws right now: the live 3D data, the ring view, or
     * the 2D simulation. Their positions are what the camera has to reach.
     */
    _graphSearchNodes(isFullscreen) {
        // A failed or empty reload drops the data but not the renderer behind the message.
        if (!this.currentGraphData) return [];
        const slot = isFullscreen ? '_fs' : '_main';
        const graph3d = this['graph3d' + slot];
        const ring = this['ringGraph' + slot];
        const simulation = isFullscreen ? this.fullscreenSimulation : this.graphSimulation;
        let drawn = [];
        if (graph3d && typeof graph3d.graphData === 'function') {
            drawn = graph3d.graphData().nodes || [];
        } else if (ring) {
            drawn = ring.nodes || [];
        } else if (this['graphZoom' + slot] && simulation && typeof simulation.nodes === 'function') {
            drawn = simulation.nodes();
        }
        return drawn.filter(node => this._isGraphNodeVisible(node.id));
    }

    _updateGraphSearch(state) {
        const query = state.input.value.trim();
        if (!query) {
            this._closeGraphSearch(state);
            return;
        }
        state.hits = this._searchGraphNodes(this._graphSearchNodes(state.isFullscreen), query);
        state.active = state.hits.length ? 0 : -1;
        this._renderGraphSearchResults(state);
    }

    /**
     * Fill the dropdown with DOM nodes and textContent only, so stored content
     * and tags can never become markup.
     */
    _renderGraphSearchResults(state) {
        const { input, list } = state;
        list.replaceChildren();
        if (!state.hits.length) {
            const empty = document.createElement('li');
            empty.className = 'graph-search-empty';
            empty.setAttribute('role', 'option');
            empty.setAttribute('aria-disabled', 'true');
            empty.dataset.i18n = 'analytics.graphSearchNoMatches';
            empty.textContent = this.t('analytics.graphSearchNoMatches', 'No matching nodes');
            list.appendChild(empty);
        }
        const colors = this.graphTypeColors || { untyped: '#9B59B6' };
        state.hits.forEach((hit, index) => {
            const item = document.createElement('li');
            item.id = `${list.id}-${index}`;
            item.className = 'graph-search-item';
            item.setAttribute('role', 'option');
            item.setAttribute('aria-selected', 'false');
            item.dataset.graphSearchIndex = String(index);
            item.title = hit.label;
            const dot = document.createElement('span');
            dot.className = 'graph-search-dot';
            dot.style.background = colors[hit.node.type || 'untyped'] || colors.untyped || '#9B59B6';
            const label = document.createElement('span');
            label.className = 'graph-search-label';
            label.textContent = hit.label.length > 80 ? hit.label.slice(0, 80) + '...' : hit.label;
            item.append(dot, label);
            if (hit.tag) {
                const badge = document.createElement('span');
                badge.className = 'graph-search-tag';
                badge.textContent = hit.tag;
                item.appendChild(badge);
            }
            list.appendChild(item);
        });
        list.hidden = false;
        input.setAttribute('aria-expanded', 'true');
        this._renderGraphSearchActive(state);
    }

    _renderGraphSearchActive(state) {
        let activeId = null;
        Array.from(state.list.children).forEach(item => {
            if (item.dataset.graphSearchIndex === undefined) return; // the "no matches" row
            const selected = Number(item.dataset.graphSearchIndex) === state.active;
            item.classList.toggle('active', selected);
            item.setAttribute('aria-selected', selected ? 'true' : 'false');
            if (selected) {
                activeId = item.id;
                item.scrollIntoView?.({ block: 'nearest' });
            }
        });
        if (activeId) state.input.setAttribute('aria-activedescendant', activeId);
        else state.input.removeAttribute('aria-activedescendant');
    }

    _closeGraphSearch(state, { clear = false } = {}) {
        state.hits = [];
        state.active = -1;
        state.list.replaceChildren();
        state.list.hidden = true;
        state.input.setAttribute('aria-expanded', 'false');
        state.input.removeAttribute('aria-activedescendant');
        if (clear) state.input.value = '';
    }

    /**
     * Arrow keys move through the hits (wrapping), Enter picks the highlighted
     * one. Escape only closes and leaves the field: it is stopped here so the
     * graph-focus and fullscreen Escape handlers do not also run. A second
     * Escape, outside the field, clears the graph focus as before.
     */
    _handleGraphSearchKeydown(event, state) {
        if (event.isComposing || event.keyCode === 229) {
            // The key belongs to the IME. An Escape that cancels a composition
            // must not reach the graph-focus and fullscreen handlers either.
            if (event.key === 'Escape') event.stopPropagation();
            return;
        }
        if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
            if (!state.hits.length && state.input.value.trim()) this._updateGraphSearch(state);
            if (!state.hits.length) return;
            event.preventDefault();
            const count = state.hits.length;
            const step = event.key === 'ArrowDown' ? 1 : -1;
            state.active = state.active < 0
                ? (step > 0 ? 0 : count - 1)
                : (state.active + step + count) % count;
            this._renderGraphSearchActive(state);
        } else if (event.key === 'Enter') {
            if (!state.hits.length) return;
            event.preventDefault();
            this._pickGraphSearchHit(state, state.active >= 0 ? state.active : 0);
        } else if (event.key === 'Escape') {
            event.preventDefault();
            event.stopPropagation();
            this._closeGraphSearch(state, { clear: true });
            state.input.blur();
        }
    }

    _pickGraphSearchHit(state, index) {
        const hit = state.hits[index];
        this._closeGraphSearch(state, { clear: true });
        state.input.blur();
        if (hit) this.jumpToGraphNode(hit.node.id, state.isFullscreen);
    }

    /**
     * Focus a node by id in the given slot and bring it into view. The id is
     * looked up again because a re-render since the search replaced the node
     * objects. Returns false when the node is no longer drawn.
     */
    jumpToGraphNode(id, isFullscreen) {
        const node = this._graphSearchNodes(isFullscreen).find(candidate => candidate.id === id);
        if (!node) return false;
        this._settleConcentricRingMove(this['ringGraph' + (isFullscreen ? '_fs' : '_main')]);
        this.setGraphFocus(node, isFullscreen);
        this._moveGraphCameraTo(node, isFullscreen);
        return true;
    }

    /**
     * 3D: fly the camera to a point in front of the node and look at it, after
     * pausing the auto-rotation that would otherwise steer it away. 2D (force
     * and rings): a d3.zoom transition that centers the node in the SVG.
     */
    _moveGraphCameraTo(node, isFullscreen) {
        const slot = isFullscreen ? '_fs' : '_main';
        const graph3d = this['graph3d' + slot];
        if (graph3d && typeof graph3d.cameraPosition === 'function') {
            // One flag and one label cover both views, so pause both: the inline
            // graph keeps running behind the fullscreen one.
            ['_main', '_fs'].forEach(name => {
                const rotateState = this['graph3dRotate' + name];
                if (rotateState) rotateState.active = false;
            });
            this.graphRotationPaused = true;
            this._updateRotateButton();
            const x = Number(node.x) || 0;
            const y = Number(node.y) || 0;
            const z = Number(node.z) || 0;
            const distance = Math.hypot(x, y, z);
            const ratio = 1 + GRAPH_SEARCH_CAMERA_DISTANCE / (distance || 1);
            const position = distance > 0
                ? { x: x * ratio, y: y * ratio, z: z * ratio }
                : { x: 0, y: 0, z: GRAPH_SEARCH_CAMERA_DISTANCE };
            graph3d.cameraPosition(position, { x, y, z }, GRAPH_SEARCH_TRANSITION_MS);
            return true;
        }
        const view = this['graphZoom' + slot];
        if (!view || !view.svg || !view.zoom) return false;
        if (!Number.isFinite(node.x) || !Number.isFinite(node.y)) return false;
        const current = d3.zoomTransform(view.svg.node());
        const scale = Math.min(4, Math.max(current.k, 1.5));
        const target = d3.zoomIdentity
            .translate(view.width / 2, view.height / 2)
            .scale(scale)
            .translate(-node.x, -node.y);
        view.svg.transition().duration(GRAPH_SEARCH_TRANSITION_MS).call(view.zoom.transform, target);
        return true;
    }

    /**
     * Focus mode on node click: highlight the node and its immediate neighbors,
     * dim background elements, retarget edge tiers, and display a floating HUD.
     *
     * Adapted from second-brain-os (MIT License) by undefined-ui:
     * focusSet neighborhood filtering, multi-tier edge opacity retargeting,
     * and floating inspector HUD.
     */
    setGraphFocus(node, isFullscreen) {
        // A click waits 250 ms for a double click; a filter may hide the node meanwhile.
        if (!node || !this._isGraphNodeVisible(node.id)) return;
        this._graphFocusedNode = node;
        this._graphFocusFullscreen = Boolean(isFullscreen);
        const slot = isFullscreen ? '_fs' : '_main';
        const graph3d = this['graph3d' + slot];
        const linkEndId = (end) => (end && end.id !== undefined) ? end.id : end;

        // Build neighbor set and categorized groups
        const focusSet = new Set([node.id]);
        const neighborGroups = {};
        const nodeColors = this.graphTypeColors || { 'untyped': '#9B59B6' };

        // Determine source data (use active 3D data or filtered 2D data)
        const gData = graph3d ? graph3d.graphData() : null;
        const filtered2d = this.currentGraphData ? this._filterGraphData(this.currentGraphData) : { nodes: [], edges: [] };
        const nodes = (gData && gData.nodes) || filtered2d.nodes || [];
        const links = (gData && gData.links) || filtered2d.edges || [];
        const nodesById = new Map((nodes || []).map(n => [n.id, n]));

        (links || []).forEach(l => {
            if (!this._isGraphEdgeVisible(l)) return;
            const sId = linkEndId(l.source);
            const tId = linkEndId(l.target);
            const rel = l.relationship_type || 'related';

            if (sId === node.id) {
                focusSet.add(tId);
                if (!neighborGroups[rel]) neighborGroups[rel] = [];
                const targetNode = nodesById.get(tId);
                if (targetNode) {
                    neighborGroups[rel].push({ node: targetNode, direction: 'out' });
                }
            } else if (tId === node.id) {
                focusSet.add(sId);
                if (!neighborGroups[rel]) neighborGroups[rel] = [];
                const sourceNode = nodesById.get(sId);
                if (sourceNode) {
                    neighborGroups[rel].push({ node: sourceNode, direction: 'in' });
                }
            }
        });

        this._graphFocusNeighbors = focusSet;

        // Update 3D materials if 3D graph is active
        if (graph3d && gData) {
            (gData.nodes || []).forEach(n => this._tintGraphNode(n));
            this._refresh3DGraphLinks(slot);
        }

        // Update 2D SVG if 2D graph is active
        this._apply2DFocusState(node, focusSet, isFullscreen);

        // Render HUD
        this._renderFocusHUD(node, neighborGroups, nodeColors, isFullscreen);
    }

    /** Glow of a 3D node under the current focus, or its resting look without one. */
    _tintGraphNode(n) {
        if (!n.__mat) return;
        const focused = this._graphFocusedNode;
        const inFocus = !focused || this._graphFocusNeighbors.has(n.id);
        let opacity = 0.6;
        if (focused) opacity = n.id === focused.id ? 1.0 : (inFocus ? 0.85 : 0.12);
        n.__mat.opacity = opacity;
        n.__mat.color.set(inFocus ? n.__baseColor : '#223047');
    }

    /**
     * Clear active graph focus mode and remove floating HUD.
     */
    clearGraphFocus(_isFullscreen) {
        this._graphFocusedNode = null;
        this._graphFocusNeighbors.clear();
        if (this._graphClickTimer) {
            clearTimeout(this._graphClickTimer);
            this._graphClickTimer = null;
        }
        if (this._graph2dClickTimer) {
            clearTimeout(this._graph2dClickTimer);
            this._graph2dClickTimer = null;
        }

        // Re-evaluate 3D link and particle accessors across both views with focus cleared
        ['_main', '_fs'].forEach(slot => {
            const graph3d = this['graph3d' + slot];
            if (graph3d && typeof graph3d.graphData === 'function') {
                graph3d.__highlightNode = null;
                const gData = graph3d.graphData();
                (gData.nodes || []).forEach(n => this._tintGraphNode(n));
                graph3d.linkColor(graph3d.linkColor())
                       .linkWidth(graph3d.linkWidth())
                       .linkDirectionalParticles(graph3d.linkDirectionalParticles());
            }
        });

        this._clear2DFocusState(false);
        this._clear2DFocusState(true);
        this._removeFocusHUD(false);
        this._removeFocusHUD(true);
    }

    /**
     * Render floating neighbor HUD in the active graph container.
     */
    _renderFocusHUD(node, neighborGroups, nodeColors, isFullscreen) {
        const container = isFullscreen
            ? document.getElementById('graphFullscreenContainer')
            : document.getElementById('graphVisualizationContainer');
        if (!container) return;

        this._removeFocusHUD(isFullscreen);

        const hud = document.createElement('div');
        hud.className = 'graph-focus-hud';
        hud.id = isFullscreen ? 'graphFocusHUDFullscreen' : 'graphFocusHUD';
        hud.addEventListener('click', (e) => e.stopPropagation());

        const typeColor = nodeColors[node.type || 'untyped'] || '#9B59B6';
        const titleText = node.title || node.content || node.id;
        const displayTitle = titleText.length > 70 ? titleText.substring(0, 67) + '...' : titleText;

        let totalNeighbors = 0;
        Object.values(neighborGroups).forEach(arr => { totalNeighbors += arr.length; });

        let groupsHtml = '';
        const edgeColors = {
            'causes': '#E74C3C',
            'fixes': '#27AE60',
            'contradicts': '#E67E22',
            'supports': '#3498DB',
            'follows': '#9B59B6',
            'related': '#95A5A6'
        };

        if (totalNeighbors === 0) {
            groupsHtml = `<div class="graph-focus-hud-empty">${this.escapeHtml(this.t('analytics.graphNoNeighbors', 'No direct neighbors in current filter'))}</div>`;
        } else {
            for (const [rel, items] of Object.entries(neighborGroups)) {
                const relColor = edgeColors[rel] || edgeColors['related'];
                const relLabel = this.t(`analytics.${rel}`, rel);
                groupsHtml += `
                    <div class="graph-focus-hud-group">
                        <div class="graph-focus-hud-group-title">
                            <span><span style="color: ${relColor};">●</span> ${this.escapeHtml(relLabel)}</span>
                            <span>(${items.length})</span>
                        </div>
                        ${items.map(item => {
                            const nColor = nodeColors[item.node.type || 'untyped'] || '#9B59B6';
                            const arrow = item.direction === 'out' ? '→' : '←';
                            const label = item.node.title || item.node.content || item.node.id;
                            const shortLabel = label.length > 35 ? label.substring(0, 32) + '...' : label;
                            return `
                                <button type="button" class="graph-focus-hud-item" data-node-id="${this.escapeHtml(item.node.id)}" title="${this.escapeHtml(label)}">
                                    <span style="color: var(--text-muted); font-size: 0.8rem;">${arrow}</span>
                                    <span style="color: ${nColor}; font-size: 0.75rem;">●</span>
                                    <span class="graph-focus-hud-item-label">${this.escapeHtml(shortLabel)}</span>
                                </button>
                            `;
                        }).join('')}
                    </div>
                `;
            }
        }

        const minLabel = this.t('analytics.minimize', 'Minimize');
        hud.innerHTML = `
            <div class="graph-focus-hud-header">
                <div class="graph-focus-hud-header-info">
                    <h4 class="graph-focus-hud-title">${this.escapeHtml(displayTitle)}</h4>
                    <span class="graph-focus-hud-type" style="background: ${typeColor}22; color: ${typeColor}; border: 1px solid ${typeColor}44;">
                        ${this.escapeHtml(node.type || 'untyped')}
                    </span>
                </div>
                <div class="graph-focus-hud-header-btns">
                    <button type="button" class="graph-focus-hud-toggle" title="${this.escapeHtml(minLabel)}" aria-label="${this.escapeHtml(minLabel)}">─</button>
                    <button type="button" class="graph-focus-hud-close" title="${this.escapeHtml(this.t('analytics.graphCloseFocus', 'Exit Focus Mode (Esc)'))}" aria-label="Close">&times;</button>
                </div>
            </div>
            <div class="graph-focus-hud-actions">
                <button type="button" class="graph-focus-hud-btn" id="graphFocusViewDetailsBtn">
                    ${this.escapeHtml(this.t('analytics.graphViewDetails', 'View Full Details'))}
                </button>
            </div>
            <div class="graph-focus-hud-body">
                <div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); margin-bottom: 0.35rem; font-weight: 600;">
                    ${this.escapeHtml(this.t('analytics.graphConnectedNeighbors', 'Connected Neighbors ({count})', { count: totalNeighbors }))}
                </div>
                ${groupsHtml}
            </div>
        `;

        const toggleBtn = hud.querySelector('.graph-focus-hud-toggle');
        const updateToggleIcon = () => {
            const isCollapsed = hud.classList.contains('collapsed');
            if (toggleBtn) {
                toggleBtn.textContent = isCollapsed ? '▲' : '─';
                const label = isCollapsed
                    ? this.t('analytics.expand', 'Expand')
                    : this.t('analytics.minimize', 'Minimize');
                toggleBtn.title = label;
                toggleBtn.setAttribute('aria-label', label);
            }
        };

        toggleBtn?.addEventListener('click', (e) => {
            e.stopPropagation();
            hud.classList.toggle('collapsed');
            updateToggleIcon();
        });

        hud.querySelector('.graph-focus-hud-header')?.addEventListener('click', (e) => {
            if (hud.classList.contains('collapsed') && !e.target.closest('.graph-focus-hud-close')) {
                e.stopPropagation();
                hud.classList.remove('collapsed');
                updateToggleIcon();
            }
        });

        hud.querySelector('.graph-focus-hud-close')?.addEventListener('click', (e) => {
            e.stopPropagation();
            this.clearGraphFocus(isFullscreen);
        });

        hud.querySelector('#graphFocusViewDetailsBtn')?.addEventListener('click', (e) => {
            e.stopPropagation();
            this.handleGraph3DNodeClick(node);
        });

        hud.querySelectorAll('.graph-focus-hud-item').forEach(itemEl => {
            itemEl.addEventListener('click', (e) => {
                e.stopPropagation();
                const targetId = itemEl.getAttribute('data-node-id');
                const slot = isFullscreen ? '_fs' : '_main';
                const gData = this['graph3d' + slot]?.graphData();
                const filtered2d = this.currentGraphData ? this._filterGraphData(this.currentGraphData) : { nodes: [], edges: [] };
                const nodes = (gData && gData.nodes) || filtered2d.nodes || [];
                const targetNode = nodes.find(n => n.id === targetId);
                if (targetNode) {
                    this.setGraphFocus(targetNode, isFullscreen);
                }
            });
        });

        container.appendChild(hud);
    }

    _removeFocusHUD(isFullscreen) {
        const id = isFullscreen ? 'graphFocusHUDFullscreen' : 'graphFocusHUD';
        const existing = document.getElementById(id);
        if (existing) existing.remove();
    }

    _apply2DFocusState(node, focusSet, isFullscreen) {
        const container = isFullscreen
            ? document.getElementById('graphFullscreenContainer')
            : document.getElementById('graphVisualizationContainer');
        if (!container) return;
        const svg = d3.select(container).select('svg');
        if (svg.empty()) return;

        const linkEndId = (end) => (end && end.id !== undefined) ? end.id : end;

        svg.selectAll('.graph-node')
            .transition().duration(200)
            .style('opacity', d => (d.id === node.id ? 1.0 : (focusSet.has(d.id) ? 0.85 : 0.12)));

        svg.selectAll('.graph-label')
            .transition().duration(200)
            .style('opacity', d => (focusSet.has(d.id) ? 1.0 : 0.12));

        svg.selectAll('.graph-link')
            .style('pointer-events', d => this._isGraphEdgeVisible(d) ? null : 'none')
            .transition().duration(200)
            .style('stroke-opacity', d => {
                if (!this._isGraphEdgeVisible(d)) return 0;
                const s = linkEndId(d.source), t = linkEndId(d.target);
                if (s === node.id || t === node.id) return 0.55;
                if (focusSet.has(s) && focusSet.has(t)) return 0.16;
                return 0.025;
            })
            .style('stroke-width', d => {
                if (!this._isGraphEdgeVisible(d)) return 0;
                const s = linkEndId(d.source), t = linkEndId(d.target);
                if (s === node.id || t === node.id) return 2.5;
                if (focusSet.has(s) && focusSet.has(t)) return 1.2;
                return 0.4;
            });
    }

    _clear2DFocusState(isFullscreen) {
        const container = isFullscreen
            ? document.getElementById('graphFullscreenContainer')
            : document.getElementById('graphVisualizationContainer');
        if (!container) return;
        const svg = d3.select(container).select('svg');
        if (svg.empty()) return;

        svg.selectAll('.graph-node')
            .transition().duration(200)
            .style('opacity', 1.0);

        svg.selectAll('.graph-label')
            .transition().duration(200)
            .style('opacity', 1.0);

        svg.selectAll('.graph-link')
            .style('pointer-events', d => this._isGraphEdgeVisible(d) ? null : 'none')
            .transition().duration(200)
            .style('stroke-opacity', d => this._isGraphEdgeVisible(d) ? 0.6 : 0)
            .style('stroke-width', d => this._isGraphEdgeVisible(d) ? 1.5 : 0);
    }

    /**
     * Open the memory detail modal for a clicked 3D node.
     */
    async handleGraph3DNodeClick(node) {
        if (!node) return;
        try {
            this.showToast(this.t('toast.memoryDetailsLoading', 'Loading memory details...'), 'info');
            const memory = await this.apiCall(`/memories/${node.id}`);
            this.showMemoryDetails(memory);
        } catch (error) {
            console.error('Failed to load memory:', error);
            this.showToast(this.t('toast.memoryDetailsLoadFailed', 'Failed to load memory details'), 'error');
        }
    }

    /**
     * Toggle between the 3D (Orrery-style) and 2D D3 renderers, then re-render.
     */
    toggleGraphDimension() {
        this.use3DGraph = !this.use3DGraph;
        if (this.use3DGraph) {
            this.graphLayout = 'force';
            this._updateGraphLayoutButtons();
        }
        const label = document.getElementById('graphDimensionLabel');
        if (label) label.textContent = this.use3DGraph ? '3D' : '2D';
        this._updateRotateButton();
        this._renderCurrentGraphViews();
    }

    /**
     * Switch between the force-directed and concentric-ring 2D layouts.
     */
    setGraphLayout(layout) {
        if (layout !== 'force' && layout !== 'rings') return;
        this.graphLayout = layout;
        if (layout === 'rings') {
            this.use3DGraph = false;
            const dimensionLabel = document.getElementById('graphDimensionLabel');
            if (dimensionLabel) dimensionLabel.textContent = '2D';
        }
        this._updateGraphLayoutButtons();
        this._updateRotateButton();
        this._renderCurrentGraphViews();
    }

    _updateGraphLayoutButtons() {
        document.querySelectorAll('[data-graph-layout]').forEach(button => {
            const active = button.dataset.graphLayout === this.graphLayout;
            button.classList.toggle('active', active);
            button.setAttribute('aria-pressed', String(active));
        });
    }

    _renderCurrentGraphViews() {
        if (!this.currentGraphData) return;
        const container = document.getElementById('graphVisualizationContainer');
        if (container) this.renderGraphVisualization(container, this.currentGraphData);
        if (this._graphFullscreenOpen) {
            const fullscreen = document.getElementById('graphFullscreenContainer');
            if (fullscreen) {
                this.renderGraphVisualizationInContainer(
                    fullscreen,
                    this.currentGraphData,
                    fullscreen.clientWidth || window.innerWidth,
                    fullscreen.clientHeight || Math.max(200, window.innerHeight - 64),
                    true
                );
            }
        }
    }

    /**
     * Handle graph refresh button click
     */
    async handleGraphRefresh() {
        await this.loadGraphVisualization();
    }

    /**
     * Format enhanced tooltip with quality score, timestamps, and metadata
     */
    formatGraphTooltip(d, interactionHint = this.t('analytics.graphNodeHint', 'Click node to view full memory')) {
        const qualityClass = d.quality_score >= 0.7 ? 'high' : d.quality_score >= 0.4 ? 'medium' : 'low';
        const qualityColor = qualityClass === 'high' ? '#50C878' : qualityClass === 'medium' ? '#F39C12' : '#E24A4A';

        const createdDate = new Date(d.created_at * 1000);
        const updatedDate = d.updated_at ? new Date(d.updated_at * 1000) : null;
        const now = new Date();

        const formatRelativeTime = (date) => {
            const seconds = Math.floor((now - date) / 1000);
            if (seconds < 60) return `${seconds}s ago`;
            if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
            if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`;
            return `${Math.floor(seconds / 86400)}d ago`;
        };

        return `
            <div class="graph-tooltip-title">${this.escapeHtml(d.type || 'untyped')}</div>
            <div class="graph-tooltip-content">${this.escapeHtml(d.content || '')}</div>
            <div class="graph-tooltip-meta">
                <div class="tooltip-row">
                    <span>${d.connections} connection${d.connections !== 1 ? 's' : ''}</span>
                </div>
                <div class="tooltip-row">
                    <span style="color: ${qualityColor}">Quality: ${(d.quality_score * 100).toFixed(0)}%</span>
                </div>
                <div class="tooltip-row">
                    <span>Created ${formatRelativeTime(createdDate)}</span>
                </div>
                ${updatedDate ? `
                <div class="tooltip-row">
                    <span>Updated ${formatRelativeTime(updatedDate)}</span>
                </div>
                ` : ''}
                ${d.tags && d.tags.length > 0 ? `
                <div class="tooltip-row">
                    <span>Tags: ${this.escapeHtml(d.tags.join(', '))}</span>
                </div>
                ` : ''}
                <div class="tooltip-row tooltip-id">
                    <span title="${d.id}">ID ${d.id.substring(0, 12)}...</span>
                </div>
                <div class="tooltip-hint">${this.escapeHtml(interactionHint)}</div>
            </div>
        `;
    }

    /**
     * Handle click on graph node to show memory details
     */
    async handleGraphNodeClick(event, nodeData) {
        event.stopPropagation();

        // Visual feedback - highlight selected node
        d3.selectAll('.graph-node').classed('selected', false);
        d3.select(event.currentTarget).classed('selected', true);

        try {
            // Show loading indicator
            this.showToast(this.t('toast.memoryDetailsLoading', 'Loading memory details...'), 'info');

            // Fetch full memory details
            const memory = await this.apiCall(`/memories/${nodeData.id}`);

            // Open existing memory detail modal
            this.showMemoryDetails(memory);

        } catch (error) {
            console.error('Failed to load memory:', error);
            this.showToast(this.t('toast.memoryDetailsLoadFailed', 'Failed to load memory details'), 'error');
        }
    }

    /**
     * Enter fullscreen mode for graph visualization
     */
    enterGraphFullscreen() {
        const modal = document.getElementById('graphFullscreenModal');
        const container = document.getElementById('graphFullscreenContainer');
        const legend = document.getElementById('graphFullscreenLegend');
        const nodeCount = document.getElementById('graphFullscreenNodeCount');

        // Clone legend from main graph
        const originalLegend = document.getElementById('graphLegend');
        legend.innerHTML = originalLegend.innerHTML;
        legend.classList.remove('hidden');

        // Show modal + populate the fullscreen filter pills
        modal.style.display = 'flex';
        this._graphFullscreenOpen = true;
        this._renderTypeFilterPills();
        this._renderEdgeFilterPills();
        this._updateRotateButton();

        // Request real OS-level fullscreen (falls back to the overlay if denied)
        if (modal.requestFullscreen) {
            modal.requestFullscreen().catch(() => {});
        }

        // In OS fullscreen the browser only paints the fullscreen element's
        // subtree, so a node click would open the memory-detail modal off-screen.
        // Relocate #memoryModal inside the fullscreen element while open; it is
        // restored to its original parent in exitGraphFullscreen().
        const memModal = document.getElementById('memoryModal');
        if (memModal) {
            this._memoryModalHome = memModal.parentNode;
            modal.appendChild(memModal);
        }

        // Size the canvas to the container (fills the screen below the header)
        const dims = () => {
            const c = document.getElementById('graphFullscreenContainer');
            return {
                w: (c && c.clientWidth) || window.innerWidth,
                h: (c && c.clientHeight) || Math.max(200, window.innerHeight - 64)
            };
        };
        const { w, h } = dims();

        // Show node count (deduped, matching what is actually drawn)
        if (this.currentGraphData) {
            const shown = this._filterGraphData(this.currentGraphData);
            this._updateFullscreenGraphCount(shown);
            this.renderGraphVisualizationInContainer(container, this.currentGraphData, w, h, true);
        }

        // Resize the live 3D instance as fullscreen settles / the window resizes
        this._fsResizeHandler = () => {
            const d = dims();
            const g = this.graph3d_fs;
            if (g) { g.width(d.w); g.height(d.h); }
            if (this.ringGraph_fs) {
                this._resizeConcentricRingView(this.ringGraph_fs, d.w, d.h);
            }
        };
        if (typeof ResizeObserver !== 'undefined') {
            this._fsResizeObserver = new ResizeObserver(entries => {
                const entry = entries[0];
                if (!entry || !this.ringGraph_fs) return;
                this._resizeConcentricRingView(
                    this.ringGraph_fs,
                    entry.contentRect.width,
                    entry.contentRect.height
                );
            });
            this._fsResizeObserver.observe(container);
        }
        this._fsChangeHandler = () => {
            this._fsResizeHandler();
            // User left OS fullscreen (Esc / gesture) -> close the overlay too
            if (!document.fullscreenElement && this._graphFullscreenOpen) {
                this.exitGraphFullscreen();
            }
        };
        window.addEventListener('resize', this._fsResizeHandler);
        document.addEventListener('fullscreenchange', this._fsChangeHandler);

        // Escape key (for the non-OS-fullscreen fallback path)
        this.fullscreenEscapeHandler = (e) => {
            if (e.key === 'Escape') {
                if (this._graphFocusedNode) {
                    this.clearGraphFocus(true);
                    e.stopImmediatePropagation();
                    return;
                }
                this.exitGraphFullscreen();
            }
            // Typing an "l" into a field (the node search) must not toggle the legend.
            if (e.key === 'l' && !e.target?.closest?.('input, textarea, select, [contenteditable="true"]')) {
                e.preventDefault();
                this.toggleGraphLegend();
            }
        };
        document.addEventListener('keydown', this.fullscreenEscapeHandler);
    }

    /**
     * Exit fullscreen mode
     */
    exitGraphFullscreen() {
        this._graphFullscreenOpen = false;
        const modal = document.getElementById('graphFullscreenModal');
        modal.style.display = 'none';

        // Leave OS fullscreen if we're still in it
        if (document.fullscreenElement) {
            document.exitFullscreen().catch(() => {});
        }

        // Restore the memory-detail modal to its original parent
        const memModal = document.getElementById('memoryModal');
        if (memModal && this._memoryModalHome) {
            this._memoryModalHome.appendChild(memModal);
            this._memoryModalHome = null;
        }

        // Clear container
        this._disposeConcentricRingView(true);
        document.getElementById('graphFullscreenContainer').innerHTML = '';

        // Remove resize / fullscreenchange handlers
        if (this._fsResizeHandler) {
            window.removeEventListener('resize', this._fsResizeHandler);
            this._fsResizeHandler = null;
        }
        if (this._fsChangeHandler) {
            document.removeEventListener('fullscreenchange', this._fsChangeHandler);
            this._fsChangeHandler = null;
        }
        if (this._fsResizeObserver) {
            this._fsResizeObserver.disconnect();
            this._fsResizeObserver = null;
        }

        // Remove escape listener
        if (this.fullscreenEscapeHandler) {
            document.removeEventListener('keydown', this.fullscreenEscapeHandler);
            this.fullscreenEscapeHandler = null;
        }

        // Stop any running simulation
        if (this.fullscreenSimulation) {
            this.fullscreenSimulation.stop();
            this.fullscreenSimulation = null;
        }

        // Tear down the fullscreen 3D instance, if any (Orrery-style PoC)
        this._disposeGraph3D(true);
    }

    // ===== QUALITY ANALYTICS METHODS =====

    /**
     * Load quality analytics dashboard
     */
    async loadQualityAnalytics() {
        try {
            const data = await this.apiCall('/quality/distribution');

            // Update summary stats
            this.updateElementText('quality-total-memories', data.total_memories.toLocaleString());
            this.updateElementText('quality-high-count', data.high_quality_count.toLocaleString());
            this.updateElementText('quality-medium-count', data.medium_quality_count.toLocaleString());
            this.updateElementText('quality-low-count', data.low_quality_count.toLocaleString());
            this.updateElementText('quality-average-score', data.average_score.toFixed(2));

            // Render charts
            this.renderQualityDistributionChart(data);
            this.renderQualityProviderChart(data.provider_breakdown);

            // Render top/bottom memories
            this.renderTopQualityMemories(data.top_memories);
            this.renderBottomQualityMemories(data.bottom_memories);

        } catch (error) {
            console.error('Failed to load quality analytics:', error);
            this.showToast(this.t('quality.analytics.loadFailed', 'Failed to load quality analytics'), 'error');
        }
    }

    /**
     * Render quality distribution bar chart
     */
    renderQualityDistributionChart(data) {
        const canvas = document.getElementById('quality-distribution-chart');
        if (!canvas) return;

        // Destroy existing chart if present
        if (this.qualityDistributionChart) {
            this.qualityDistributionChart.destroy();
        }

        const ctx = canvas.getContext('2d');
        const isDark = document.body.classList.contains('dark-mode');
        const textColor = isDark ? '#f9fafb' : '#374151';
        const gridColor = isDark ? '#374151' : '#e5e7eb';

        this.qualityDistributionChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: [
                    this.t('quality.chart.distribution.low', 'Low (<0.5)'),
                    this.t('quality.chart.distribution.medium', 'Medium (0.5-0.7)'),
                    this.t('quality.chart.distribution.high', 'High (≥0.7)')
                ],
                datasets: [{
                    label: this.t('quality.chart.distribution.memoriesLabel', 'Number of Memories'),
                    data: [
                        data.low_quality_count,
                        data.medium_quality_count,
                        data.high_quality_count
                    ],
                    backgroundColor: [
                        '#F8D7DA',  // Low
                        '#FFF3CD',  // Medium
                        '#D4EDDA'   // High
                    ],
                    borderColor: [
                        '#F5C6CB',
                        '#FFEAA7',
                        '#C3E6CB'
                    ],
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                scales: {
                    y: {
                        beginAtZero: true,
                        title: {
                            display: true,
                            text: this.t('quality.chart.distribution.countLabel', 'Count'),
                            color: textColor
                        },
                        ticks: {
                            color: textColor
                        },
                        grid: {
                            color: gridColor
                        }
                    },
                    x: {
                        ticks: {
                            color: textColor
                        },
                        grid: {
                            color: gridColor
                        }
                    }
                },
                plugins: {
                    legend: {
                        display: false
                    }
                }
            }
        });
    }

    /**
     * Render quality provider pie chart
     */
    renderQualityProviderChart(providerData) {
        const canvas = document.getElementById('quality-provider-chart');
        if (!canvas) return;

        // Destroy existing chart if present
        if (this.qualityProviderChart) {
            this.qualityProviderChart.destroy();
        }

        const labels = Object.keys(providerData);
        const values = Object.values(providerData);

        // Friendly provider names
        const friendlyLabels = labels.map(label => {
            switch(label) {
                case 'ONNXRankerModel': return this.t('quality.chart.providers.local', 'Local SLM');
                case 'GroqEvaluator': return 'Groq API';
                case 'GeminiEvaluator': return 'Gemini API';
                case 'ImplicitSignalsEvaluator': return this.t('quality.chart.providers.implicit', 'Implicit Only');
                case 'local': return this.t('quality.chart.providers.local', 'Local SLM');
                case 'groq': return 'Groq API';
                case 'gemini': return 'Gemini API';
                case 'implicit': return this.t('quality.chart.providers.implicit', 'Implicit Only');
                default: return label;
            }
        });

        const ctx = canvas.getContext('2d');
        const isDark = document.body.classList.contains('dark-mode');
        const textColor = isDark ? '#f9fafb' : '#374151';

        this.qualityProviderChart = new Chart(ctx, {
            type: 'pie',
            data: {
                labels: friendlyLabels,
                datasets: [{
                    data: values,
                    backgroundColor: [
                        '#4CAF50',  // Local (primary)
                        '#2196F3',  // Groq
                        '#FF9800',  // Gemini
                        '#9E9E9E'   // Implicit
                    ]
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: {
                            color: textColor
                        }
                    }
                }
            }
        });
    }

    /**
     * Attach click handlers to memory preview elements
     * @param {HTMLElement} container - Container with .memory-preview elements
     * @param {Array} memories - Array of memory objects corresponding to preview elements
     */
    _attachMemoryClickHandlers(container, memories) {
        container.querySelectorAll('.memory-preview').forEach((el, index) => {
            el.addEventListener('click', async () => {
                if (el.dataset.loading === 'true') return;
                el.dataset.loading = 'true';
                const mem = memories[index];
                try {
                    const full = await this.apiCall('/memories/' + mem.content_hash);
                    this.showMemoryDetails(full);
                } catch (e) {
                    this.showMemoryDetails(mem);
                } finally {
                    el.dataset.loading = 'false';
                }
            });
        });
    }

    /**
     * Render top quality memories list
     */
    renderTopQualityMemories(memories) {
        const container = document.getElementById('quality-top-memories-list');
        if (!container) return;

        if (!memories || memories.length === 0) {
            container.innerHTML = `<p class="text-muted" data-i18n="quality.noMemories">${this.escapeHtml(this.t('quality.noMemories', 'No memories available'))}</p>`;
            return;
        }

        const html = memories.map(memory => `
            <div class="memory-preview" data-content-hash="${this.escapeHtml(memory.content_hash)}">
                <div class="quality-badge quality-tier-high">
                    <span class="quality-score">${memory.quality_score.toFixed(2)}</span>
                </div>
                <div class="memory-content">${this.escapeHtml(memory.content)}</div>
            </div>
        `).join('');

        container.innerHTML = html;
        this._attachMemoryClickHandlers(container, memories);
    }

    /**
     * Render bottom quality memories list (for improvement)
     */
    renderBottomQualityMemories(memories) {
        const container = document.getElementById('quality-bottom-memories-list');
        if (!container) return;

        if (!memories || memories.length === 0) {
            container.innerHTML = `<p class="text-muted" data-i18n="quality.noMemories">${this.escapeHtml(this.t('quality.noMemories', 'No memories available'))}</p>`;
            return;
        }

        const html = memories.map(memory => `
            <div class="memory-preview" data-content-hash="${this.escapeHtml(memory.content_hash)}">
                <div class="quality-badge quality-tier-low">
                    <span class="quality-score">${memory.quality_score.toFixed(2)}</span>
                </div>
                <div class="memory-content">${this.escapeHtml(memory.content)}</div>
            </div>
        `).join('');

        container.innerHTML = html;
        this._attachMemoryClickHandlers(container, memories);
    }

    /**
     * Render quality badge for a memory
     */
    renderQualityBadge(memory) {
        const score = memory.quality_score || memory.metadata?.quality_score || 0.5;
        const provider = memory.quality_provider || memory.metadata?.quality_provider || 'none';

        // Determine tier
        let tier = 'low';
        if (score >= 0.7) tier = 'high';
        else if (score >= 0.5) tier = 'medium';

        return `
            <div class="quality-badge quality-tier-${tier}"
                 data-quality-score="${score.toFixed(2)}"
                 title="${this.escapeHtml(this.t('quality.badgeTitle', 'Quality score {score} ({provider})', { score: score.toFixed(2), provider }))}">
                <span class="quality-score">${score.toFixed(2)}</span>
            </div>
        `;
    }

    /**
     * Rate a memory manually
     */
    async rateMemory(contentHash, rating) {
        try {
            const result = await this.apiCall(`/quality/memories/${contentHash}/rate`, 'POST', {
                    rating: rating,
                    feedback: ''
                });
            this.showToast(this.t('toast.ratingSaved', 'Rating saved, quality score is now {score}', { score: result.new_quality_score.toFixed(2) }), 'success');

            // Refresh memory display if viewing details
            // This would refresh the modal or current view

        } catch (error) {
            console.error('Failed to rate memory:', error);
            this.showToast(this.t('toast.ratingSaveFailed', 'Failed to save rating'), 'error');
        }
    }

    // ===== UTILITY METHODS =====

    /**
     * Show confirmation dialog for bulk operations
     */
    async confirmBulkOperation(message) {
        return confirm(`Warning: ${message}

This action cannot be undone. Are you sure?`);
    }

    /**
     * Update element text content
     */
    updateElementText(elementId, text) {
        const element = document.getElementById(elementId);
        if (element) {
            element.textContent = text;
        }
    }

    /**
     * Cleanup when page unloads
     */
    destroy() {
        if (this.eventSource) {
            this.eventSource.close();
            this.eventSource = null;
        }
        if (this._syncMonitorInterval) {
            clearInterval(this._syncMonitorInterval);
            this._syncMonitorInterval = null;
        }
        this.stopLiveRefresh();
    }
}

// Initialize the application when DOM is ready
console.log('⚡ Registering DOMContentLoaded listener');
document.addEventListener('DOMContentLoaded', () => {
    console.log('⚡ DOMContentLoaded fired - Creating MemoryDashboard instance');
    window.app = new MemoryDashboard();
    console.log('⚡ MemoryDashboard created, window.app =', window.app);
});

// Cleanup on page unload
window.addEventListener('beforeunload', () => {
    if (window.app) {
        window.app.destroy();
    }
});
