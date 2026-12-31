"""
Stage 5: minimal tool execution loop.

A planner picks the next tool call, the executor runs it only if the tool is on
the allow-list, and the loop stops at `max_steps`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional

logger = logging.getLogger("rag.generation.tool_executor")


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    name: str
    success: bool
    output: Any = None
    error_code: Optional[str] = None


@dataclass(frozen=True)
class ExecutionReport:
    results: List[ToolResult]
    stop_reason: str  # "completed" | "tool_failed" | "max_steps" | "planner_failed"


Tool = Callable[..., Any]
# Returns the next call, or None when there is nothing left to do.
Planner = Callable[[str, List[ToolResult]], Optional[ToolCall]]


class ToolExecutor:
    def __init__(self, tools: Mapping[str, Tool], *, max_steps: int = 3) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self._tools = dict(tools)
        self.max_steps = max_steps

    def execute(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(call.name, False, error_code="UNKNOWN_TOOL")
        try:
            output = tool(**call.arguments)
        except Exception as exc:
            # Log the type only: exception text may hold user data or secrets.
            logger.warning("Tool %s failed: %s", call.name, type(exc).__name__)
            return ToolResult(call.name, False, error_code="TOOL_FAILED")
        return ToolResult(call.name, True, output=output)

    def run(self, query: str, planner: Planner) -> ExecutionReport:
        results: List[ToolResult] = []
        while True:
            try:
                call = planner(query, list(results))
            except Exception as exc:
                logger.warning("Planner failed: %s", type(exc).__name__)
                return ExecutionReport(results, "planner_failed")
            if call is None:
                return ExecutionReport(results, "completed")
            if len(results) >= self.max_steps:
                return ExecutionReport(results, "max_steps")
            result = self.execute(call)
            results.append(result)
            if not result.success:
                return ExecutionReport(results, "tool_failed")


def make_platform_kb_tool(orchestrator: Any, *, auth_context: Any = None) -> Tool:
    """
    Read-only platform knowledge base search using the existing RAG pipeline.

    `auth_context` is fixed here by the server, so a planner cannot supply it.
    """

    def search_platform_kb(query: str) -> Any:
        return orchestrator.run(
            query,
            auth_context=auth_context,
            requested_scope="platform_knowledge_base",
        )

    return search_platform_kb
