"""Tool registry: name, description, JSON-schema parameters, handler."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .errors import ToolAlreadyRegisteredError, ToolNotFoundError
from .schema_validator import validate_or_raise

ToolHandler = Callable[[dict[str, Any]], Any]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    handler: ToolHandler | None = None

    def describe(self) -> dict[str, Any]:
        """MCP-style tool description (no handler, JSON-serializable)."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.parameters,
        }


class ToolRegistry:
    """Holds tools and dispatches calls after schema validation."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any] | None,
        handler: ToolHandler,
    ) -> Tool:
        if not name:
            raise ValueError("tool name must be non-empty")
        if name in self._tools:
            raise ToolAlreadyRegisteredError(f"tool already registered: {name}")
        tool = Tool(name=name, description=description,
                    parameters=parameters or {}, handler=handler)
        self._tools[name] = tool
        return tool

    def register_tool(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ToolAlreadyRegisteredError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(f"unknown tool: {name}") from None

    def has(self, name: str) -> bool:
        return name in self._tools

    def list_tools(self) -> list[dict[str, Any]]:
        return [tool.describe() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Validate arguments against the tool schema, then run the handler.

        Raises ToolNotFoundError / SchemaValidationError before the handler
        runs; handler exceptions propagate to the caller (the agent loop
        converts them into observations).
        """
        tool = self.get(name)
        args = arguments or {}
        validate_or_raise(args, tool.parameters)
        if tool.handler is None:
            raise ToolNotFoundError(f"tool has no handler: {name}")
        return tool.handler(args)
