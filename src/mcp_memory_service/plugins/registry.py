"""Plugin registry — discovery via entry_points and hook firing."""

from __future__ import annotations

import logging
import traceback
from importlib.metadata import entry_points
from typing import Any

from ..compat import _sanitize_log_value
from .context import HookName, PluginContext

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "mcp_memory_service.plugins"


class PluginRegistry:
    """Discovers and manages plugins."""

    def __init__(self, ctx: PluginContext) -> None:
        self.ctx = ctx
        self._loaded: list[str] = []

    def discover_and_register(self) -> None:
        """Load all plugins from entry_points and call their register()."""
        eps = entry_points()
        # Python 3.12+ returns SelectableGroups, 3.9-3.11 returns dict
        if hasattr(eps, "select"):
            plugin_eps = eps.select(group=ENTRY_POINT_GROUP)
        else:
            plugin_eps = eps.get(ENTRY_POINT_GROUP, [])

        for ep in plugin_eps:
            try:
                register_fn = ep.load()
                register_fn(self.ctx)
                self._loaded.append(ep.name)
                logger.info("Plugin '%s' registered successfully", ep.name)
            except Exception:
                logger.error(
                    "Failed to load plugin '%s'\n%s",
                    ep.name,
                    _sanitize_log_value(traceback.format_exc()),
                )

    @property
    def loaded_plugins(self) -> list[str]:
        """Names of successfully loaded plugins."""
        return list(self._loaded)

    async def fire(self, hook: HookName, *args: Any, **kwargs: Any) -> Any:
        """Fire a hook, calling all registered handlers in order.

        For on_retrieve: handlers receive (query, results) and can return
        modified results. Chaining passes updated results to next handler.
        For other hooks: handlers are called for side effects only.
        """
        handlers = self.ctx._hooks.get(hook, [])
        if not handlers:
            # on_retrieve: return results (2nd arg), others: return 1st arg
            if hook == "on_retrieve":
                return args[1] if len(args) > 1 else args[0] if args else None
            return args[0] if args else None

        if hook == "on_retrieve":
            query = args[0] if args else None
            results = args[1] if len(args) > 1 else args[0] if args else None
            for fn in handlers:
                try:
                    modified = await fn(query, results, **kwargs)
                    if modified is not None:
                        results = modified
                except Exception:
                    logger.error(
                        "Error in plugin hook '%s' handler %s\n%s",
                        hook,
                        fn.__qualname__,
                        _sanitize_log_value(traceback.format_exc()),
                    )
            return results

        for fn in handlers:
            try:
                await fn(*args, **kwargs)
            except Exception:
                logger.error(
                    "Error in plugin hook '%s' handler %s\n%s",
                    hook,
                    fn.__qualname__,
                    _sanitize_log_value(traceback.format_exc()),
                )
        return args[0] if args else None
