"""Error types for mcp-agent-runtime."""
from __future__ import annotations


class AgentRuntimeError(Exception):
    """Base class for all runtime errors."""


class ToolNotFoundError(AgentRuntimeError):
    """Raised when a tool name is not present in the registry."""


class ToolAlreadyRegisteredError(AgentRuntimeError):
    """Raised when registering a tool name that already exists."""


class SchemaValidationError(AgentRuntimeError):
    """Raised when arguments fail JSON-schema-subset validation.

    ``errors`` holds one human-readable, location-prefixed message per
    failure, e.g. ``$.age: expected integer, got string``.
    """

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


class GuardrailViolation(AgentRuntimeError):
    """Raised when a guardrail rule blocks a tool call."""


class BudgetExceededError(GuardrailViolation):
    """Raised when a call-count or estimated-token budget is exhausted."""
