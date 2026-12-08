"""mcp-agent-runtime: a zero-dependency, embeddable MCP agent runtime."""
from .agent import Action, Agent, AgentResult, ReplayResult, RulePlanner
from .errors import (
    AgentRuntimeError,
    BudgetExceededError,
    GuardrailViolation,
    SchemaValidationError,
    ToolAlreadyRegisteredError,
    ToolNotFoundError,
)
from .guardrails import Guardrails, estimate_tokens
from .memory import LongTermMemory, ShortTermMemory
from .registry import Tool, ToolRegistry
from .schema_validator import validate, validate_or_raise
from .trace import Trace, TraceStep

__version__ = "0.1.0"

__all__ = [
    "Action", "Agent", "AgentResult", "ReplayResult", "RulePlanner",
    "AgentRuntimeError", "BudgetExceededError", "GuardrailViolation",
    "SchemaValidationError", "ToolAlreadyRegisteredError", "ToolNotFoundError",
    "Guardrails", "estimate_tokens",
    "LongTermMemory", "ShortTermMemory",
    "Tool", "ToolRegistry",
    "validate", "validate_or_raise",
    "Trace", "TraceStep",
    "__version__",
]
