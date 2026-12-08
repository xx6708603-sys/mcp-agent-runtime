"""Execution traces: record every step, export JSON, replay deterministically."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


def _jsonable(value: Any) -> Any:
    """Best-effort conversion to a JSON-serializable value."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return repr(value)


@dataclass
class TraceStep:
    index: int
    action: str  # "tool_call" | "final"
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    observation: str = ""
    error: str | None = None
    duration_ms: float = 0.0
    ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "action": self.action,
            "tool_name": self.tool_name,
            "arguments": _jsonable(self.arguments),
            "result": _jsonable(self.result),
            "observation": self.observation,
            "error": self.error,
            "duration_ms": self.duration_ms,
            "ok": self.ok,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TraceStep":
        return cls(
            index=data["index"],
            action=data["action"],
            tool_name=data.get("tool_name"),
            arguments=data.get("arguments") or {},
            result=data.get("result"),
            observation=data.get("observation", ""),
            error=data.get("error"),
            duration_ms=data.get("duration_ms", 0.0),
            ok=data.get("ok", True),
        )


@dataclass
class Trace:
    task: str = ""
    steps: list[TraceStep] = field(default_factory=list)
    final_answer: str | None = None
    termination_reason: str = ""

    def add_step(self, step: TraceStep) -> TraceStep:
        step.index = len(self.steps)
        self.steps.append(step)
        return step

    def tool_results(self) -> dict[str, list[Any]]:
        """Recorded successful tool results, queued per tool in call order."""
        queues: dict[str, list[Any]] = {}
        for step in self.steps:
            if step.action == "tool_call" and step.ok and step.tool_name:
                queues.setdefault(step.tool_name, []).append(step.result)
        return queues

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "final_answer": self.final_answer,
            "termination_reason": self.termination_reason,
            "steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trace":
        return cls(
            task=data.get("task", ""),
            final_answer=data.get("final_answer"),
            termination_reason=data.get("termination_reason", ""),
            steps=[TraceStep.from_dict(s) for s in data.get("steps", [])],
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "Trace":
        return cls.from_dict(json.loads(text))
