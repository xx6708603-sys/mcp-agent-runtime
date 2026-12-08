# mcp-agent-runtime

A zero-dependency, embeddable MCP-style agent runtime for Python 3.11+.
Register tools with JSON-schema parameters, run a guarded
plan -> tool-call -> observe loop, keep short- and long-term memory, and
replay any run deterministically from its trace. No LLM, no network, and
no third-party packages are required: the planner is an injectable
callable, and a keyword-routing planner ships built in so the runtime
works out of the box.

## Architecture

```
                    +------------------+
   task ----------> |     Planner      |  injectable callable;
                    |  (RulePlanner    |  returns tool_call or final
                    |   by default)    |
                    +--------+---------+
                             | next action
                             v
                    +------------------+
                    |    Guardrails    |  allowlist, argument rules,
                    |                  |  call / token budgets
                    +--------+---------+
                             | approved call
                             v
                    +------------------+
                    |     Registry     |  JSON-schema-subset
                    |                  |  validation, dispatch
                    +--------+---------+
                             |
                             v
                    +------------------+
                    |      Tools       |  your handlers
                    +------------------+

   side channels (read/write every step):
     Memory  -- ShortTermMemory (session, auto-compressing)
             -- LongTermMemory  (key-value, cosine-similarity search)
     Trace   -- records action / arguments / result / duration per step;
                exports JSON and drives deterministic replay
```

Each loop iteration is: **plan -> guardrail check -> schema validation ->
tool call -> observation -> re-plan**. Tool exceptions, schema errors,
unknown tools, and guardrail refusals all become observations the planner
can react to; they never crash the loop. The loop ends on a final answer,
the step limit, the consecutive-failure limit, or the time budget.

## Feature matrix

| Capability | What you get |
| --- | --- |
| Tool registry | Name, description, JSON-schema parameters, handler; MCP-shaped `list_tools()` output |
| Schema validation | Subset validator (`type`, `required`, `properties`, `enum`, `minimum`, `maximum`, `minLength`, `maxLength`, `items`, `additionalProperties`) with location-prefixed errors like `$.numbers[1]: expected number, got string` |
| Agent loop | Injectable planner (callable returning `Action` or a dict); built-in `RulePlanner` (keyword routing: lookup -> calculate -> write); `max_steps`, `max_consecutive_failures`, `timeout_s` |
| Short-term memory | Session message list; auto-compresses past a threshold into a summary entry (injectable summarizer, truncation by default) keeping the most recent messages |
| Long-term memory | Key-value store with term-frequency cosine-similarity retrieval (pure stdlib), `to_dict`/`from_dict`, JSON save/load |
| Guardrails | Tool allowlist, path-traversal and over-limit-numeric interception, custom rules, tool-call and estimated-token budgets (refusals recorded) |
| Trace & replay | Per-step action/arguments/result/error/duration; JSON export/import; deterministic replay from recorded tool results that verifies the final answer without re-running real handlers |
| Dependencies | None. Python 3.11+ standard library only |

## How it compares to LangChain Agents

Honest positioning: this is a small embeddable runtime, not a framework.
It deliberately trades breadth for zero dependencies, determinism, and
auditability.

| Aspect | mcp-agent-runtime | LangChain Agents |
| --- | --- | --- |
| Dependencies | None (stdlib only) | Large dependency tree |
| Planner | Any callable; rule-based planner included, LLM optional | LLM-centric, many model integrations |
| Tool interface | MCP-shaped descriptions + JSON-schema-subset validation built in | Broad tool ecosystem, schema handling via integrations |
| Memory | Short-term compression + TF-cosine long-term search, stdlib only | Many vector stores and memory backends |
| Guardrails | Built in: allowlist, argument rules, budgets | Mostly left to the application / callbacks |
| Replay | Deterministic replay from recorded results, verified against the original answer | Tracing/observability via LangSmith; no built-in deterministic replay |
| Ecosystem | Minimal: you bring your own tools and planner | Very large: retrievers, chains, agents, integrations |
| Best fit | Embedding an auditable agent loop in a CLI, service, or test harness | Building LLM applications that need many integrations quickly |

Choose LangChain when you need its integration breadth; choose this
runtime when you need a dependency-free loop you can read end to end,
guard, and replay in tests.

## Quick start

```python
from mcp_agent_runtime import Agent, ToolRegistry

registry = ToolRegistry()
registry.register(
    "lookup_sales", "Look up sales data for a region",
    {"type": "object",
     "properties": {"region": {"type": "string", "enum": ["north", "south", "all"]}},
     "required": ["region"]},
    lambda args: f"sales[{args['region']}] = [120, 95, 210]",
)
# ... register calculate_total and write_conclusion the same way ...

agent = Agent(registry=registry)  # built-in RulePlanner by default
result = agent.run("Look up sales data for north, calculate the total, and write a conclusion")
print(result.final_answer)
print(agent.replay(result.trace).matches)  # True
```

Run the full multi-tool demo (lookup -> calculate -> write, with
guardrails, long-term memory, and replay):

```bash
PYTHONPATH=src python3 examples/demo.py
```

Actual output:

```
Task: Look up sales data for north, calculate the total, and write a conclusion
Termination: completed (steps: 4)
Trace:
  [0] tool_call lookup_sales({'region': 'north'}) -> sales[north] = [120, 95, 210]
  [1] tool_call calculate_total({'numbers': [120, 95, 210]}) -> total = 425 across 3 entries
  [2] tool_call write_conclusion({'text': 'total = 425 across 3 entries'}) -> Report: total = 425 across 3 entries. Recommendation: keep the current plan.
  [3] final -> Conclusion: Report: total = 425 across 3 entries. Recommendation: keep the current plan.
Final answer: Conclusion: Report: total = 425 across 3 entries. Recommendation: keep the current plan.
Replay matches original: True
Long-term memory top hit: sales-policy (score 0.730)
```

## Bring your own planner

A planner receives a context dict (`task`, `tools`, `called_tools`,
`observations`, `step`, `messages`, `memory_hits`) and returns an
`Action.tool(name, arguments)`, an `Action.final(answer)`, or an
equivalent dict. Wire in an LLM, a state machine, or a test script:

```python
from mcp_agent_runtime import Action, Agent

def planner(context):
    if not context["observations"]:
        return Action.tool("lookup_sales", {"region": "north"})
    return Action.final(f"Done: {context['observations'][-1]}")

result = Agent(registry, planner=planner, max_steps=6).run("sales please")
```

## Guardrails and budgets

```python
from mcp_agent_runtime import Guardrails

guardrails = Guardrails(
    allowed_tools={"lookup_sales", "calculate_total"},
    max_tool_calls=10,
    max_estimated_tokens=5000,
    max_abs_number=1_000_000,
)
```

Path-traversal strings (`../`, `..\`, and URL-encoded forms) and
over-limit numbers are rejected before any handler runs; every refusal is
recorded in `guardrails.violations` and surfaced to the planner as an
observation.

## Traces and replay

```python
trace_json = result.trace.to_json()          # persist anywhere
from mcp_agent_runtime import Trace
restored = Trace.from_json(trace_json)
replay = agent.replay(restored)              # real handlers never run
assert replay.matches                        # final answer reproduced
```

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

50 tests across six files cover loop termination (completion, step limit,
consecutive failures, timeout), guardrail interception (allowlist, path
traversal, numeric limits, budgets), schema validation with located
errors, memory compression and similarity ranking, tool exceptions as
observations, trace JSON round-trips, and replay consistency.

## License

MIT. See [LICENSE](LICENSE).
