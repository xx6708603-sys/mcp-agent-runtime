"""Guardrails: tool allowlist, argument interception rules, budgets."""
from __future__ import annotations

from typing import Any, Callable

from .errors import BudgetExceededError, GuardrailViolation

# An interception rule receives (tool_name, arguments) and returns a
# violation message, or None when the call is acceptable.
InterceptRule = Callable[[str, dict[str, Any]], str | None]

_PATH_TRAVERSAL = ("../", "..\\", "..;/", "%2e%2e")


def _iter_values(value: Any):
    if isinstance(value, dict):
        for v in value.values():
            yield from _iter_values(v)
    elif isinstance(value, list):
        for v in value:
            yield from _iter_values(v)
    else:
        yield value


def estimate_tokens(text: Any) -> int:
    """Rough token estimate: ~4 characters per token, minimum 1."""
    return max(1, len(str(text)) // 4)


class Guardrails:
    """Checks applied before every tool call, plus usage budgets.

    - ``allowed_tools``: when set, only these tools may run.
    - Built-in argument rules reject path-traversal strings and numeric
      values whose absolute value exceeds ``max_abs_number``.
    - ``extra_rules``: additional interception callables.
    - Budgets: ``max_tool_calls`` and ``max_estimated_tokens``; exceeding
      either raises :class:`BudgetExceededError` and records the refusal.
    """

    def __init__(
        self,
        allowed_tools: set[str] | None = None,
        max_tool_calls: int | None = None,
        max_estimated_tokens: int | None = None,
        max_abs_number: float | None = 1_000_000_000,
        extra_rules: list[InterceptRule] | None = None,
    ) -> None:
        self.allowed_tools = set(allowed_tools) if allowed_tools is not None else None
        self.max_tool_calls = max_tool_calls
        self.max_estimated_tokens = max_estimated_tokens
        self.max_abs_number = max_abs_number
        self.extra_rules = list(extra_rules or [])
        self.tool_calls_used = 0
        self.estimated_tokens_used = 0
        self.violations: list[str] = []

    def _fail(self, message: str, budget: bool = False) -> None:
        self.violations.append(message)
        if budget:
            raise BudgetExceededError(message)
        raise GuardrailViolation(message)

    def check(self, tool_name: str, arguments: dict[str, Any] | None = None) -> None:
        """Validate a prospective call; raise on any violation."""
        args = arguments or {}
        if self.allowed_tools is not None and tool_name not in self.allowed_tools:
            self._fail(f"tool not in allowlist: {tool_name}")
        for value in _iter_values(args):
            if isinstance(value, str):
                lowered = value.lower()
                for bad in _PATH_TRAVERSAL:
                    if bad in lowered:
                        self._fail(f"path traversal pattern {bad!r} in argument: {value!r}")
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if self.max_abs_number is not None and abs(value) > self.max_abs_number:
                    self._fail(
                        f"numeric value {value} exceeds limit {self.max_abs_number}"
                    )
        for rule in self.extra_rules:
            message = rule(tool_name, args)
            if message:
                self._fail(message)
        if self.max_tool_calls is not None and self.tool_calls_used >= self.max_tool_calls:
            self._fail(
                f"tool-call budget exceeded: {self.tool_calls_used}/{self.max_tool_calls}",
                budget=True,
            )
        cost = estimate_tokens(args)
        if (
            self.max_estimated_tokens is not None
            and self.estimated_tokens_used + cost > self.max_estimated_tokens
        ):
            self._fail(
                f"estimated-token budget exceeded: "
                f"{self.estimated_tokens_used + cost}/{self.max_estimated_tokens}",
                budget=True,
            )

    def record_call(self, tool_name: str, arguments: dict[str, Any] | None = None,
                    result: Any = None) -> None:
        """Account for an executed call against the budgets."""
        self.tool_calls_used += 1
        self.estimated_tokens_used += estimate_tokens(arguments or {}) + estimate_tokens(result)

    def reset(self) -> None:
        self.tool_calls_used = 0
        self.estimated_tokens_used = 0
        self.violations.clear()

    def snapshot(self) -> dict[str, Any]:
        return {
            "tool_calls_used": self.tool_calls_used,
            "estimated_tokens_used": self.estimated_tokens_used,
            "violations": list(self.violations),
        }
