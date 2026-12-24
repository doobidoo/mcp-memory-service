"""
AI-powered quality evaluator with multi-tier fallback.
Coordinates between local SLM, Groq, Gemini, and implicit signals.
"""

import asyncio
import logging
from typing import List, Optional, TYPE_CHECKING
import httpx
import re
from .config import QualityConfig
from .implicit_signals import ImplicitSignalsEvaluator
from .ranker_loader import get_onnx_ranker_model
from ..compat import _sanitize_log_value
from ..models.memory import Memory

if TYPE_CHECKING:
    from .onnx_ranker import ONNXRankerModel

logger = logging.getLogger(__name__)

# Roughly approximates the local ranker's 512-token input window without
# depending on a provider-specific tokenizer.
OPENAI_COMPAT_CONTENT_PREVIEW_CHARS = 2000

# Groq calls in flight at once, per evaluator. The bridge is synchronous and
# used to run on the event loop; it now runs on a worker thread, and this bound
# keeps one evaluator's store batch (MCP_QUALITY_BATCH_SIZE, default 32) from
# bursting into Groq's rate limit. Separate evaluators (the async scorer, and
# each /evaluate request's QualityScorer) each have their own.
GROQ_MAX_CONCURRENT_CALLS = 1

_SCORE_NUMBER_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def _parse_score_response(response_text: str) -> float:
    """
    Parse a quality score from an endpoint response.

    Accepts a bare number, an explicitly labelled score at the end of the
    response, a number wrapped in a text code fence, or a bare number with
    trailing punctuation. Raises RuntimeError when no number is found or the
    salvaged value is outside [0, 1]. Shared by every endpoint scorer so the
    recovery behavior stays identical across tiers (#1102).
    """
    try:
        return max(0.0, min(1.0, float(response_text)))
    except ValueError:
        pass

    # Accept an explicitly labelled score at the end of a response.
    # Preceding explanatory text is allowed, but the complete numeric
    # token must be consumed.
    match = re.search(
        rf"\bscore\s*:\s*({_SCORE_NUMBER_PATTERN})\s*[.!]?\s*$",
        response_text,
        re.IGNORECASE,
    )

    # Accept a numeric response wrapped in a text code fence.
    if match is None:
        match = re.fullmatch(
            rf"\s*```(?:text)?\s*({_SCORE_NUMBER_PATTERN})\s*```\s*",
            response_text,
            re.IGNORECASE,
        )

    # Accept a bare numeric response with a trailing period.
    if match is None:
        match = re.fullmatch(
            rf"\s*({_SCORE_NUMBER_PATTERN})\s*\.\s*",
            response_text,
        )

    if match is None:
        raise RuntimeError(
            f"Could not parse score from endpoint response: {response_text!r}"
        )

    score = float(match.group(1))
    if not 0.0 <= score <= 1.0:
        raise RuntimeError(
            f"Could not parse score from endpoint response: {response_text!r}"
        )
    return score


def _ranker_lacks_its_query(ranker: "ONNXRankerModel", query: str) -> bool:
    """True when ``ranker`` scores query relevance and there is no query to score.

    A cross-encoder (ms-marco-MiniLM-L-6-v2, the default local model) rates how
    well a document answers a query, so without one it has nothing to score:
    score_quality returns 0.0, and the CPU batch path substitutes " " and
    returns a near-zero relevance. Callers that evaluate a memory on its own
    pass "" (the /evaluate endpoint without a body since #797, store-time async
    scoring), so with the model loaded such memories scored at or near 0.0
    (#2155). Treating the model as unavailable for that call lets the next
    configured tier (Groq under 'auto'), otherwise implicit signals, score it.
    A classifier (nvidia-quality-classifier-deberta) ignores the query and is
    unaffected.
    """
    # Anything not declared a cross-encoder keeps the old path; getattr covers
    # test doubles that define no model_config at all.
    model_type = getattr(ranker, 'model_config', {}).get('type')
    is_cross_encoder = model_type == 'cross-encoder'
    return is_cross_encoder and not (query and query.strip())


class QualityEvaluator:
    """
    Multi-tier AI quality evaluator with fallback chain.
    Tries: Local ONNX → OpenAI-compatible → Groq → Gemini → Implicit Signals
    """

    def __init__(self, config: Optional[QualityConfig] = None):
        """
        Initialize quality evaluator with configuration.

        Args:
            config: Quality configuration (defaults to env-based config)
        """
        self.config = config or QualityConfig.from_env()
        self.config.validate()

        # Initialize tier components
        self._onnx_ranker: Optional["ONNXRankerModel"] = None
        self._onnx_models: dict = {}  # For fallback mode (multiple models)
        self._implicit_evaluator = ImplicitSignalsEvaluator()
        self._groq_bridge = None
        self._groq_semaphore = asyncio.Semaphore(GROQ_MAX_CONCURRENT_CALLS)
        self._httpx_client: Optional[httpx.AsyncClient] = None
        self._initialized = False
        self._init_lock = asyncio.Lock()

    def _load_fallback_rankers(self):
        """Load the comma-separated model list used by fallback scoring."""
        try:
            self._load_fallback_rankers_inner()
        except Exception as e:
            logger.error("Failed to initialize fallback models: %s", _sanitize_log_value(str(e)))
            self._onnx_ranker = None

    def _load_fallback_rankers_inner(self):
        """Load each configured fallback model, skipping the ones that fail."""
        model_names = [m.strip() for m in self.config.local_model.split(',')]
        logger.info("Loading %d models for fallback mode", len(model_names))

        for model_name in model_names:
            try:
                model = get_onnx_ranker_model(
                    model_name=model_name,
                    device=self.config.local_device
                )
                if model:
                    self._onnx_models[model_name] = model
                    logger.info("Loaded fallback model: %s", _sanitize_log_value(model_name))
            except Exception as e:
                logger.warning(
                    "Failed to load model %s: %s",
                    _sanitize_log_value(model_name), _sanitize_log_value(str(e))
                )

        if len(self._onnx_models) < 2:
            logger.warning(
                "Fallback mode enabled but only %d models loaded. "
                "Falling back to single model mode.", len(self._onnx_models)
            )
            # Use first available model as single model fallback
            if self._onnx_models:
                self._onnx_ranker = list(self._onnx_models.values())[0]

    def _load_single_ranker(self):
        """Load the one model used when fallback scoring is off."""
        try:
            self._onnx_ranker = get_onnx_ranker_model(
                model_name=self.config.local_model,
                device=self.config.local_device
            )
            if self._onnx_ranker:
                logger.info(
                    "ONNX ranker model initialized: %s",
                    _sanitize_log_value(self.config.local_model)
                )
        except Exception as e:
            logger.warning("Failed to initialize ONNX ranker: %s", _sanitize_log_value(str(e)))
            self._onnx_ranker = None

    def _init_local_rankers(self):
        """Load the local ONNX ranker(s).

        Extracted from _ensure_initialized, which was one method carrying the
        provider branch, both loading strategies, and their error handling.
        Each strategy keeps the log level and message it had before.
        """
        if self.config.fallback_enabled:
            self._load_fallback_rankers()
        else:
            self._load_single_ranker()

    def _ensure_initialized(self):
        """Lazy initialization of heavy components."""
        if self._initialized:
            return

        # Nothing to load when the quality system is off. Both public methods
        # return a neutral score in that case without consulting a model, so
        # loading one here is pure cost — and not a small one: with onnxscript
        # present the local ranker performs a real torch.onnx.export of DeBERTa,
        # which is what made tests/test_quality_system.py's disabled-path test
        # exceed pytest's 120s timeout in CI. Deliberately not setting
        # _initialized, so enabling the config later still initializes.
        if not self.config.enabled:
            return

        # Initialize local ONNX ranker(s) if using local provider
        if self.config.ai_provider in ['local', 'auto']:
            self._init_local_rankers()

        # Initialize Groq bridge if using Groq provider
        if self.config.can_use_groq:
            try:
                # Import Groq bridge dynamically to avoid hard dependency
                import sys
                from pathlib import Path
                # Add scripts directory to path for import
                scripts_path = Path(__file__).parent.parent.parent.parent / 'scripts' / 'utils'
                if scripts_path.exists():
                    sys.path.insert(0, str(scripts_path))
                    from groq_agent_bridge import GroqAgentBridge
                    self._groq_bridge = GroqAgentBridge(api_key=self.config.groq_api_key)
                    logger.info("Groq bridge initialized successfully")
            except Exception as e:
                logger.warning("Failed to initialize Groq bridge: %s", _sanitize_log_value(str(e)))
                self._groq_bridge = None

        self._initialized = True

    async def _ensure_initialized_async(self):
        """Run _ensure_initialized off the event loop.

        On first use with a local provider, _ensure_initialized performs a real
        torch.onnx.export of DeBERTa — synchronous and minutes long. Called
        directly from an async method it blocks the whole loop: nothing else on
        it runs, and AsyncQualityScorer.stop()'s own ``wait_for`` timeout cannot
        fire because a blocked loop cannot schedule it. Running the load in a
        worker thread keeps the loop free. The lock stops two concurrent callers
        from each starting an export; the flag is re-checked inside it so only
        the first pays the cost.
        """
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            await asyncio.to_thread(self._ensure_initialized)

    async def evaluate_quality(self, query: str, memory: Memory) -> float:
        """
        Evaluate memory quality using multi-tier approach.

        Args:
            query: Search query for context
            memory: Memory object to evaluate

        Returns:
            Quality score between 0.0 and 1.0
        """
        if not self.config.enabled:
            # Quality system disabled, return neutral score. Checked before
            # initialization, not after — see _ensure_initialized.
            return 0.5

        await self._ensure_initialized_async()

        # Try tiers in order based on configuration
        provider_used = None
        score = None

        # Tier 1: Local ONNX (if available)
        if self.config.ai_provider in ['local', 'auto']:
            # Check if fallback mode enabled with multiple models
            if self.config.fallback_enabled and len(self._onnx_models) >= 2:
                try:
                    score, components = self._score_with_fallback(query, memory.content)
                    provider_used = 'fallback_deberta-msmarco'

                    # Store components in metadata for debugging
                    memory.metadata['quality_components'] = components

                    decision = components.get('decision', 'unknown')
                    deberta_s = components.get('deberta_score', 'N/A')
                    msmarco_s = components.get('ms_marco_score', 'N/A')

                    logger.info(
                        "Fallback score: %.3f (%s) - DeBERTa: %s, MS-MARCO: %s",
                        score, decision, deberta_s, msmarco_s
                    )
                except Exception as e:
                    logger.error("Fallback scoring failed: %s, falling back to single model", _sanitize_log_value(str(e)))
                    score = None
            elif self._onnx_ranker and _ranker_lacks_its_query(self._onnx_ranker, query):
                logger.debug(
                    "Local model %s needs a query and none was given; skipping it",
                    _sanitize_log_value(self.config.local_model)
                )
                score = None
            # Single model mode (existing code)
            elif self._onnx_ranker:
                try:
                    score = self._onnx_ranker.score_quality(query, memory.content)
                    provider_used = 'onnx_local'
                    logger.debug("Local ONNX score: %.3f", score)
                except Exception as e:
                    logger.warning("ONNX scoring failed: %s", _sanitize_log_value(str(e)))
                    score = None
            else:
                score = None

        # Tier 2: OpenAI-compatible endpoint (if configured)
        if score is None and self.config.can_use_openai_compatible:
            try:
                score = await self._score_with_openai_compatible(query, memory)
                provider_used = 'openai_compatible'
                logger.debug("OpenAI-compatible score: %.3f", score)
            except Exception as e:
                logger.warning("OpenAI-compatible scoring failed: %s", _sanitize_log_value(str(e)))
                score = None

        # Tier 3: Groq API (if available and ONNX failed or in auto mode)
        if score is None and self.config.can_use_groq and self._groq_bridge:
            try:
                score = await self._score_with_groq(query, memory)
                provider_used = 'groq'
                logger.debug("Groq score: %.3f", score)
            except Exception as e:
                logger.warning("Groq scoring failed: %s", _sanitize_log_value(str(e)))
                score = None

        # Tier 4: Gemini API (if available and previous tiers failed)
        if score is None and self.config.can_use_gemini:
            try:
                score = await self._score_with_gemini(query, memory)
                provider_used = 'gemini'
                logger.debug("Gemini score: %.3f", score)
            except Exception as e:
                logger.warning("Gemini scoring failed: %s", _sanitize_log_value(str(e)))
                score = None

        # Tier 5: Implicit signals (always available as fallback)
        if score is None:
            score = self._implicit_evaluator.evaluate_quality(memory, query)
            provider_used = 'implicit_signals'
            logger.debug("Implicit signals score: %.3f", score)

        # Store provider information in memory metadata
        memory.metadata['quality_provider'] = provider_used

        return score

    async def evaluate_quality_batch(self, query: str, memories: List[Memory]) -> List[float]:
        """
        Evaluate quality for multiple memories in a single batch.

        Uses batched ONNX inference for local tiers. Non-ONNX tiers
        (Groq/Gemini/implicit) fall back to sequential evaluation.

        Args:
            query: Search query for context
            memories: List of Memory objects to evaluate

        Returns:
            List of quality scores between 0.0 and 1.0
        """
        if not memories:
            return []

        if not self.config.enabled:
            return [0.5] * len(memories)

        await self._ensure_initialized_async()

        # Tier 1: Local ONNX batched scoring
        if self.config.ai_provider in ['local', 'auto']:
            # Fallback mode with multiple models
            if self.config.fallback_enabled and len(self._onnx_models) >= 2:
                try:
                    return self._score_with_fallback_batch(query, memories)
                except Exception as e:
                    logger.error("Batch fallback scoring failed: %s", _sanitize_log_value(str(e)))
            # Single model mode. Without a query a cross-encoder cannot score;
            # the sequential path below skips it per memory.
            elif self._onnx_ranker and not _ranker_lacks_its_query(self._onnx_ranker, query):
                try:
                    pairs = [(query, m.content) for m in memories]
                    scores = self._onnx_ranker.score_quality_batch(pairs)
                    for memory, score in zip(memories, scores):
                        memory.metadata['quality_provider'] = 'onnx_local'
                    return scores
                except Exception as e:
                    logger.warning("Batch ONNX scoring failed: %s", _sanitize_log_value(str(e)))

        # Fall back to sequential for non-ONNX tiers or on error
        logger.debug("Falling back to sequential evaluation for batch")
        return await asyncio.gather(*(self.evaluate_quality(query, m) for m in memories))

    def _score_with_fallback_batch(
        self, query: str, memories: List[Memory]
    ) -> List[float]:
        """
        Batch version of _score_with_fallback.

        DeBERTa scores all items first. Items below threshold get
        a second-pass MS-MARCO score.
        """
        deberta = self._onnx_models.get('nvidia-quality-classifier-deberta')
        ms_marco = self._onnx_models.get('ms-marco-MiniLM-L-6-v2')

        if not deberta:
            return [0.5] * len(memories)

        # Step 1: Batch DeBERTa score for all items
        deberta_pairs = [("", m.content) for m in memories]
        deberta_scores = deberta.score_quality_batch(deberta_pairs)

        deberta_threshold = self.config.deberta_threshold
        final_scores = list(deberta_scores)

        # Step 2: Find items below threshold that need MS-MARCO rescue
        if ms_marco:
            low_indices = [
                i for i, s in enumerate(deberta_scores) if s < deberta_threshold
            ]
            if low_indices:
                msmarco_pairs = [("", memories[i].content) for i in low_indices]
                msmarco_scores = ms_marco.score_quality_batch(msmarco_pairs)

                ms_marco_threshold = self.config.ms_marco_threshold
                for idx, ms_score in zip(low_indices, msmarco_scores):
                    if ms_score >= ms_marco_threshold:
                        final_scores[idx] = ms_score
                        memories[idx].metadata['quality_components'] = {
                            'deberta_score': deberta_scores[idx],
                            'ms_marco_score': ms_score,
                            'decision': 'ms_marco_rescue',
                        }
                    else:
                        memories[idx].metadata['quality_components'] = {
                            'deberta_score': deberta_scores[idx],
                            'ms_marco_score': ms_score,
                            'decision': 'both_low',
                        }

        for memory in memories:
            memory.metadata['quality_provider'] = 'fallback_deberta-msmarco'

        return final_scores

    def _get_httpx_client(self) -> httpx.AsyncClient:
        """Lazy-init a shared httpx.AsyncClient with a connection pool.

        Reused across scoring calls so batches don't pay TCP/TLS handshake cost
        per request. Closed via `aclose()`.
        """
        if self._httpx_client is None:
            self._httpx_client = httpx.AsyncClient(timeout=30.0)
        return self._httpx_client

    async def aclose(self) -> None:
        """Close the shared httpx client. Safe to call multiple times."""
        if self._httpx_client is not None:
            await self._httpx_client.aclose()
            self._httpx_client = None

    async def _score_with_openai_compatible(self, query: str, memory: Memory) -> float:
        """
        Score quality using any OpenAI-compatible /v1/chat/completions endpoint.

        Works with LiteLLM proxy, Ollama, vLLM, MLX-LM server, or any server
        that implements the OpenAI chat completions API shape.

        Args:
            query: Search query
            memory: Memory to score

        Returns:
            Quality score between 0.0 and 1.0

        Raises:
            RuntimeError: On HTTP errors or unparseable responses (caller falls through to next tier)
        """
        base_url = (self.config.openai_compat_base_url or "").rstrip("/")
        model = self.config.openai_compat_model
        api_key = self.config.openai_compat_api_key or "none"

        prompt = self._create_scoring_prompt(
            query,
            memory.content,
            content_preview_chars=OPENAI_COMPAT_CONTENT_PREVIEW_CHARS,
        )

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        # stream is sent explicitly: Apple's `fm serve` answers with SSE when it
        # is absent, unlike OpenAI's default of false (#1666).
        payload = {
            "model": model,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a quality scorer. Respond only with a number between 0.0 and 1.0.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        # OpenAI's gpt-5.x family rejects `max_tokens` and custom `temperature`
        # (HTTP 400 "Unsupported parameter"). Reasoning variants also need extra
        # headroom for internal reasoning tokens before emitting the score (#797).
        if model.startswith("gpt-5"):
            payload["max_completion_tokens"] = 800
        else:
            payload["max_tokens"] = 50
            payload["temperature"] = 0

        client = self._get_httpx_client()
        try:
            response = await client.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"OpenAI-compatible endpoint returned HTTP {exc.response.status_code}: {exc.response.text[:200]}"
            ) from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"OpenAI-compatible endpoint request failed: {exc}") from exc

        # Extract text from standard OpenAI response shape
        try:
            response_text = data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected response shape from endpoint: {data}") from exc

        # Parse float and clamp to [0, 1]; shared recovery handles labels,
        # code fences, and trailing punctuation (#1102)
        return _parse_score_response(response_text)

    async def _score_with_groq(self, query: str, memory: Memory) -> float:
        """
        Score quality using Groq API with model fallback chain.

        Tries models in order, falling back on 429 rate limit errors
        or unparseable responses:
        1. moonshotai/kimi-k2-instruct (richer comprehension, 1T MoE)
        2. llama-3.1-8b-instant (faster, independent quota)

        Args:
            query: Search query
            memory: Memory to score

        Returns:
            Quality score between 0.0 and 1.0
        """
        if not self._groq_bridge:
            raise RuntimeError("Groq bridge not initialized")

        prompt = self._create_scoring_prompt(query, memory.content)
        models = ["moonshotai/kimi-k2-instruct", "llama-3.1-8b-instant"]

        last_error = None
        for model in models:
            # call_model is synchronous (the sync groq client): run it on a
            # worker thread so the event loop keeps serving other requests.
            async with self._groq_semaphore:
                result = await asyncio.to_thread(
                    self._groq_bridge.call_model,
                    prompt=prompt,
                    model=model,
                    max_tokens=50,
                    temperature=0,
                    system_message="You are a quality scorer. Respond only with a number between 0.0 and 1.0."
                )

            if result["status"] != "success":
                error_msg = result.get("error", "Unknown error")
                if "429" in str(error_msg):
                    logger.warning("Groq rate limit on %s, trying next model", _sanitize_log_value(str(model)))
                    last_error = error_msg
                    continue
                raise RuntimeError(f"Groq API error: {error_msg}")

            # Parse score from response with the same recovery the
            # openai-compatible tier uses (#1102)
            response_text = result["response"].strip()
            try:
                return _parse_score_response(response_text)
            except RuntimeError:
                logger.warning("Could not parse Groq score from %s: %s", _sanitize_log_value(str(model)), _sanitize_log_value(str(response_text)))
                last_error = f"Invalid score format from {model}: {response_text}"
                continue

        raise RuntimeError(f"All Groq models rate-limited: {last_error}")

    async def _score_with_gemini(self, query: str, memory: Memory) -> float:
        """
        Score quality using Gemini API.

        Args:
            query: Search query
            memory: Memory to score

        Returns:
            Quality score between 0.0 and 1.0
        """
        # Placeholder for Gemini integration
        # This would use Gemini CLI or API similar to Groq
        # TODO: use _create_scoring_prompt(query, memory.content) to handle empty queries
        logger.warning("Gemini scoring not yet implemented")
        raise NotImplementedError("Gemini scoring tier not yet implemented")

    def _score_with_fallback(
        self,
        query: str,
        memory_content: str
    ) -> tuple[float, dict]:
        """
        Score using fallback approach: DeBERTa primary, MS-MARCO rescue.

        Logic:
        1. Always score with DeBERTa first
        2. If DeBERTa >= threshold → use DeBERTa (confident)
        3. Else score with MS-MARCO:
           - If MS-MARCO >= threshold → use MS-MARCO (rescue technical content)
           - Else → use DeBERTa (both agree it's low)

        Args:
            query: Search query (may be empty for DeBERTa)
            memory_content: Memory content to score

        Returns:
            Tuple of (final_score, components_dict)
        """
        # Get model references
        deberta = self._onnx_models.get('nvidia-quality-classifier-deberta')
        ms_marco = self._onnx_models.get('ms-marco-MiniLM-L-6-v2')

        if not deberta:
            logger.error("DeBERTa model not loaded for fallback scoring")
            return 0.5, {'error': 'DeBERTa not available'}

        # Step 1: Always score with DeBERTa first
        try:
            deberta_score = deberta.score_quality("", memory_content)
            logger.debug("DeBERTa score: %.3f", deberta_score)
        except Exception as e:
            logger.error("DeBERTa scoring failed: %s", _sanitize_log_value(str(e)))
            return 0.5, {'error': str(e)}

        # Step 2: If DeBERTa confident (high score), use it
        deberta_threshold = self.config.deberta_threshold
        if deberta_score >= deberta_threshold:
            logger.debug(
                "DeBERTa confident (%.3f >= %s), using DeBERTa",
                deberta_score, deberta_threshold
            )
            return deberta_score, {
                'final_score': deberta_score,
                'deberta_score': deberta_score,
                'ms_marco_score': None,
                'decision': 'deberta_confident'
            }

        # Step 3: DeBERTa scored low - try MS-MARCO rescue
        if not ms_marco:
            logger.warning("MS-MARCO not loaded, cannot rescue low DeBERTa score")
            return deberta_score, {
                'final_score': deberta_score,
                'deberta_score': deberta_score,
                'ms_marco_score': None,
                'decision': 'deberta_only'
            }

        try:
            # Use empty query to force absolute quality evaluation (not query-document relevance)
            # This avoids self-matching bias where content matches itself perfectly
            ms_marco_score = ms_marco.score_quality("", memory_content)
            logger.debug("MS-MARCO score: %.3f", ms_marco_score)
        except Exception as e:
            logger.error("MS-MARCO scoring failed: %s", _sanitize_log_value(str(e)))
            return deberta_score, {
                'final_score': deberta_score,
                'deberta_score': deberta_score,
                'ms_marco_score': None,
                'decision': 'ms_marco_failed'
            }

        # Step 4: Check if MS-MARCO thinks it's good (technical content rescue)
        ms_marco_threshold = self.config.ms_marco_threshold
        if ms_marco_score >= ms_marco_threshold:
            logger.info(
                "Technical content rescue: MS-MARCO %.3f >= %s (DeBERTa was %.3f)",
                ms_marco_score, ms_marco_threshold, deberta_score
            )
            return ms_marco_score, {
                'final_score': ms_marco_score,
                'deberta_score': deberta_score,
                'ms_marco_score': ms_marco_score,
                'decision': 'ms_marco_rescue'
            }

        # Step 5: Both agree it's low quality, use DeBERTa
        logger.debug(
            "Both agree low quality: DeBERTa=%.3f, MS-MARCO=%.3f",
            deberta_score, ms_marco_score
        )
        return deberta_score, {
            'final_score': deberta_score,
            'deberta_score': deberta_score,
            'ms_marco_score': ms_marco_score,
            'decision': 'both_low'
        }

    def _create_scoring_prompt(
        self,
        query: str,
        memory_content: str,
        content_preview_chars: int = 500,
    ) -> str:
        """
        Create a prompt for AI-based quality scoring.

        When query is empty (e.g. during store_memory), uses an absolute
        quality prompt instead of a relevance-based one to avoid the model
        returning 0.0 for missing query context.

        Args:
            query: Search query (may be empty for store operations)
            memory_content: Memory content to score
            content_preview_chars: Maximum number of memory-content characters
                included in the prompt.

        Returns:
            Formatted prompt for AI model
        """
        content_preview = memory_content[:content_preview_chars]

        if not query or not query.strip():
            return f"""Rate the absolute quality of this memory content.
Respond only with a number between 0.0 (very low quality) and 1.0 (very high quality).
Consider: specificity, structure, actionability, completeness.

<memory>
{content_preview}
</memory>

Score:"""

        return f"""Rate the relevance and quality of this memory for the given query.
Respond only with a number between 0.0 (completely irrelevant/low quality) and 1.0 (highly relevant/high quality).

<query>{query}</query>

<memory>
{content_preview}
</memory>

Score:"""
