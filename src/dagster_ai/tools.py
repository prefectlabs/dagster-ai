"""Tools a prompt can offer to its agent."""

from collections.abc import Callable
from typing import Any, TypeAlias

from pydantic_ai import RunContext
from pydantic_ai import Tool as FunctionTool
from pydantic_ai.capabilities import WebFetch, WebSearch
from pydantic_ai.models import Model
from pydantic_ai.native_tools import WebFetchTool

__all__ = ["WEB", "WEB_FETCH", "WEB_SEARCH", "Tool"]

Tool: TypeAlias = Callable[..., Any] | FunctionTool[Any] | WebSearch[Any] | WebFetch[Any]


def _native_fetch(ctx: RunContext[Any]) -> WebFetchTool | None:
    """Some providers open pages through search, others have a dedicated fetch tool."""
    if isinstance(ctx.model, Model) and WebFetchTool in ctx.model.profile.get(
        "supported_native_tools", ()
    ):
        return WebFetchTool()
    return None


WEB: list[Tool] = [WebSearch(), WebFetch(native=_native_fetch)]
"""Provider-native search and, where supported, URL fetching. Extend with WEB + [fn]."""

WEB_SEARCH: list[Tool] = [WebSearch()]
"""Offer only the provider's native search tool."""

WEB_FETCH: list[Tool] = [WebFetch()]
"""Offer only the provider's native URL fetch tool. Requires explicit fetch support."""
