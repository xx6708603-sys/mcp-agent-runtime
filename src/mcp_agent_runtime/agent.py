"""Agent execution loop: plan -> tool call -> observe -> re-plan.

The planner is an injectable callable receiving a context dict and
returning the next action: either a tool call or a final answer. A
rule-based planner (keyword routing) ships built in so the runtime works
out of the box with no LLM dependency.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .errors import AgentRuntimeError
from .guardrails import Guardrails
from .memory import LongTermMemory, ShortTermMemory
from .registry import ToolRegistry
from .trace import Trace, TraceStep


@dataclass
class Action:
    kind: str  # "tool_call" | "final"
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    answer: str | None = None

    @classmethod
    def tool(cls, name: str, arguments: dict[str, Any] | None = None) -> "Action":
        return cls(kind="tool_call", tool_name=name, arguments=arguments or {})

    @classmethod
    def final(cls, answer: str) -> "Action":
        return cls(kind="final", answer=answer)


Planner = Callable[[dict[str, Any]], Any]


def _normalize_action(raw: Any) -> Action:
    if isinstance(raw, Action):
        return raw
    if isinstance(raw, dict):
        kind = raw.get("type") or raw.get("kind")
        if kind in ("final", "answer"):
            return Action.final(str(raw.get("answer", "")))
        if kind in ("tool_call", "tool"):
            return Action.tool(str(raw.get("tool") or raw.get("tool_name")),
                               raw.get("arguments") or {})
    raise ValueError(f"planner returned an unrecognized action: {raw!r}")


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

_STAGE_KEYWORDS = [
    ("lookup", ("lookup", "look up", "search", "find", "fetch", "get", "data", "query")),
    ("calculate", ("calculate", "compute", "sum", "total", "add")),
    ("write", ("write", "summarize", "summarise", "report", "conclusion", "draft")),
]
_TOOL_HINTS = {
    "lookup": ("lookup", "search", "find", "fetch", "get", "query", "data"),
    "calculate": ("calc", "compute", "sum", "add", "total"),
    "write": ("write", "summar", "report", "conclusion", "draft", "compose"),
}


class RulePlanner:
    """Deterministic keyword-routing planner (no LLM required).

    Routes a task through lookup -> calculate -> write stages when the
    task text and the registered tool names match those keywords, filling
    arguments from the task text and earlier observations. Falls back to
    a final answer summarizing the observations.
    """

    def __call__(self, context: dict[str, Any]) -> Action:
        task: str = context["task"]
        tools: list[dict[str, Any]] = context["tools"]
        called: list[str] = context["called_tools"]
        observations: list[str] = context["observations"]
        lowered = task.lower()

        def find_tool(stage: str) -> dict[str, Any] | None:
            for tool in tools:
                if tool["name"] in called:
                    continue
                haystack = f"{tool['name']} {tool['description']}".lower()
                if any(hint in haystack for hint in _TOOL_HINTS[stage]):
                    return tool
            return None

        for stage, keywords in _STAGE_KEYWORDS:
            if not any(kw in lowered for kw in keywords):
                continue
            tool = find_tool(stage)
            if tool is not None:
                return Action.tool(tool["name"],
                                   self._build_arguments(tool, task, observations))

        if observations:
            return Action.final(f"Conclusion: {observations[-1]}")
        return Action.final(f"No matching tool for task: {task}")

    @staticmethod
    def _build_arguments(tool: dict[str, Any], task: str,
                         observations: list[str]) -> dict[str, Any]:
        schema = tool.get("inputSchema") or {}
        properties: dict[str, Any] = schema.get("properties", {})
        required = schema.get("required", list(properties))
        last_obs = observations[-1] if observations else ""
        numbers = [float(n) if "." in n else int(n)
                   for n in _NUMBER_RE.findall(last_obs or task)]
        args: dict[str, Any] = {}
        for name in required:
            spec = properties.get(name, {})
            if name in ("numbers", "values", "items") or spec.get("type") == "array":
                args[name] = numbers
            elif name in ("a", "x", "first"):
                args[name] = numbers[0] if numbers else 0
            elif name in ("b", "y", "second"):
                args[name] = numbers[1] if len(numbers) > 1 else 0
            elif spec.get("type") in ("number", "integer"):
                args[name] = numbers[0] if numbers else 0
            elif name in ("region", "area", "zone"):
                match = re.search(r"\b(north|south|east|west|central)\b", task.lower())
                args[name] = match.group(1) if match else "all"
            elif name in ("text", "content", "summary", "input", "data"):
                args[name] = last_obs or task
            else:  # query / topic / name / anything else string-like
                args[name] = task
        return args


@dataclass
class AgentResult:
    final_answer: str | None
    trace: Trace
    termination_reason: str
    steps_used: int
    success: bool


@dataclass
class ReplayResult:
    final_answer: str | None
    expected_answer: str | None
    matches: bool
    trace: Trace


class Agent:
    """Runs the plan/act/observe loop under step, failure and time limits."""

    def __init__(
        self,
        registry: ToolRegistry,
        planner: Planner | None = None,
        guardrails: Guardrails | None = None,
        short_term: ShortTermMemory | None = None,
        long_term: LongTermMemory | None = None,
        max_steps: int = 10,
        max_consecutive_failures: int = 3,
        timeout_s: float | None = None,
    ) -> None:
        self.registry = registry
        self.planner: Planner = planner or RulePlanner()
        self.guardrails = guardrails or Guardrails()
        self.short_term = short_term or ShortTermMemory()
        self.long_term = long_term
        self.max_steps = max_steps
        self.max_consecutive_failures = max_consecutive_failures
        self.timeout_s = timeout_s

    def _context(self, task: str, trace: Trace) -> dict[str, Any]:
        observations = [s.observation for s in trace.steps if s.action == "tool_call"]
        return {
            "task": task,
            "tools": self.registry.list_tools(),
            "called_tools": [s.tool_name for s in trace.steps
                             if s.action == "tool_call" and s.tool_name],
            "observations": observations,
            "step": len(trace.steps),
            "messages": self.short_term.messages,
            "memory_hits": (self.long_term.retrieve(task) if self.long_term else []),
        }

    def run(self, task: str) -> AgentResult:
        trace = Trace(task=task)
        self.short_term.add("user", task)
        started = time.monotonic()
        consecutive_failures = 0
        termination = "max_steps"
        final_answer: str | None = None

        for _ in range(self.max_steps):
            if self.timeout_s is not None and time.monotonic() - started > self.timeout_s:
                termination = "timeout"
                break
            step_started = time.monotonic()
            try:
                action = _normalize_action(self.planner(self._context(task, trace)))
            except Exception as exc:  # planner failure counts as a failed step
                consecutive_failures += 1
                trace.add_step(TraceStep(
                    index=0, action="tool_call", ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                    observation=f"Error: planner failed: {exc}",
                    duration_ms=(time.monotonic() - step_started) * 1000,
                ))
                if consecutive_failures >= self.max_consecutive_failures:
                    termination = "consecutive_failures"
                    break
                continue

            if action.kind == "final":
                final_answer = action.answer or ""
                trace.add_step(TraceStep(
                    index=0, action="final", result=final_answer,
                    observation=final_answer,
                    duration_ms=(time.monotonic() - step_started) * 1000,
                ))
                termination = "completed"
                break

            tool_name = action.tool_name or ""
            step = TraceStep(index=0, action="tool_call", tool_name=tool_name,
                             arguments=dict(action.arguments))
            try:
                self.guardrails.check(tool_name, action.arguments)
                result = self.registry.call(tool_name, action.arguments)
            except AgentRuntimeError as exc:
                step.ok = False
                step.error = f"{type(exc).__name__}: {exc}"
                step.observation = f"Error: {exc}"
                consecutive_failures += 1
            except Exception as exc:  # tool handler exception -> observation, not a crash
                step.ok = False
                step.error = f"{type(exc).__name__}: {exc}"
                step.observation = f"Error: tool {tool_name} raised {type(exc).__name__}: {exc}"
                consecutive_failures += 1
            else:
                step.result = result
                step.observation = result if isinstance(result, str) else _stringify(result)
                consecutive_failures = 0
                self.guardrails.record_call(tool_name, action.arguments, result)
            step.duration_ms = (time.monotonic() - step_started) * 1000
            trace.add_step(step)
            self.short_term.add("tool", step.observation)
            if consecutive_failures >= self.max_consecutive_failures:
                termination = "consecutive_failures"
                break
        else:
            termination = "max_steps"

        trace.final_answer = final_answer
        trace.termination_reason = termination
        if final_answer is not None:
            self.short_term.add("assistant", final_answer)
        return AgentResult(
            final_answer=final_answer,
            trace=trace,
            termination_reason=termination,
            steps_used=len(trace.steps),
            success=termination == "completed",
        )

    def replay(self, trace: Trace) -> ReplayResult:
        """Deterministically replay ``trace`` with recorded tool results.

        A shadow registry returns the recorded results in call order (the
        real handlers never run), the same planner re-plans from the same
        observations, and the replayed final answer is compared with the
        recorded one.
        """
        queues = {name: list(results) for name, results in trace.tool_results().items()}
        shadow = ToolRegistry()
        for tool_desc in self.registry.list_tools():
            name = tool_desc["name"]

            def make_handler(tool_name: str):
                def handler(_args: dict[str, Any]) -> Any:
                    queue = queues.get(tool_name, [])
                    if not queue:
                        raise RuntimeError(f"no recorded result left for {tool_name}")
                    return queue.pop(0)
                return handler

            shadow.register(name, tool_desc["description"],
                            tool_desc["inputSchema"], make_handler(name))
        replay_agent = Agent(
            registry=shadow,
            planner=self.planner,
            guardrails=Guardrails(),  # budgets/allowlist already proven in the original run
            max_steps=max(self.max_steps, len(trace.steps) + 1),
            max_consecutive_failures=self.max_consecutive_failures,
        )
        result = replay_agent.run(trace.task)
        return ReplayResult(
            final_answer=result.final_answer,
            expected_answer=trace.final_answer,
            matches=result.final_answer == trace.final_answer,
            trace=result.trace,
        )


def _stringify(result: Any) -> str:
    if isinstance(result, (dict, list)):
        import json
        return json.dumps(result, ensure_ascii=False, sort_keys=True)
    return str(result)
