"""Multi-tool demo: look up data -> calculate -> write a conclusion.

Run from the repository root:

    PYTHONPATH=src python3 examples/demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mcp_agent_runtime import Agent, Guardrails, LongTermMemory, ToolRegistry  # noqa: E402

SALES = {"north": [120, 95, 210], "south": [80, 64], "all": [120, 95, 210, 80, 64]}


def lookup_sales(args: dict) -> str:
    region = args["region"]
    values = SALES[region]
    return f"sales[{region}] = {values}"


def calculate_total(args: dict) -> str:
    numbers = args["numbers"]
    return f"total = {sum(numbers)} across {len(numbers)} entries"


def write_conclusion(args: dict) -> str:
    return f"Report: {args['text']}. Recommendation: keep the current plan."


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        "lookup_sales", "Look up sales data for a region",
        {"type": "object",
         "properties": {"region": {"type": "string",
                                   "enum": ["north", "south", "all"]}},
         "required": ["region"]},
        lookup_sales,
    )
    registry.register(
        "calculate_total", "Calculate the total of a list of numbers",
        {"type": "object",
         "properties": {"numbers": {"type": "array", "items": {"type": "number"}}},
         "required": ["numbers"]},
        calculate_total,
    )
    registry.register(
        "write_conclusion", "Write a conclusion report from a result text",
        {"type": "object",
         "properties": {"text": {"type": "string", "minLength": 1}},
         "required": ["text"]},
        write_conclusion,
    )
    return registry


def main() -> None:
    long_term = LongTermMemory()
    long_term.store("sales-policy", "Quarterly sales reviews use regional totals.")
    long_term.store("travel-policy", "Business travel requires manager approval.")

    agent = Agent(
        registry=build_registry(),
        guardrails=Guardrails(max_tool_calls=10, max_estimated_tokens=5000),
        long_term=long_term,
        max_steps=8,
    )
    task = "Look up sales data for north, calculate the total, and write a conclusion"
    result = agent.run(task)

    print(f"Task: {task}")
    print(f"Termination: {result.termination_reason} (steps: {result.steps_used})")
    print("Trace:")
    for step in result.trace.steps:
        if step.action == "tool_call":
            print(f"  [{step.index}] tool_call {step.tool_name}({step.arguments}) -> {step.observation}")
        else:
            print(f"  [{step.index}] final -> {step.observation}")
    print(f"Final answer: {result.final_answer}")

    replay = agent.replay(result.trace)
    print(f"Replay matches original: {replay.matches}")

    hits = long_term.retrieve("regional sales totals")
    print(f"Long-term memory top hit: {hits[0]['key']} (score {hits[0]['score']:.3f})")


if __name__ == "__main__":
    main()
