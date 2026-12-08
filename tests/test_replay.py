import json
import unittest

from mcp_agent_runtime import Action, Agent, ToolRegistry, Trace


def make_agent(handler_calls: list | None = None) -> Agent:
    registry = ToolRegistry()

    def lookup(args):
        if handler_calls is not None:
            handler_calls.append("lookup")
        return "values 5 7 9"

    def total(args):
        if handler_calls is not None:
            handler_calls.append("total")
        return f"total = {sum(args['numbers'])}"

    registry.register("lookup_data", "Look up data",
                      {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}, lookup)
    registry.register("calculate_total", "Calculate the total",
                      {"type": "object",
                       "properties": {"numbers": {"type": "array",
                                                  "items": {"type": "number"}}},
                       "required": ["numbers"]}, total)

    def planner(context):
        called = context["called_tools"]
        if "lookup_data" not in called:
            return Action.tool("lookup_data", {"query": "sales"})
        if "calculate_total" not in called:
            return Action.tool("calculate_total", {"numbers": [5, 7, 9]})
        return Action.final(f"Answer: {context['observations'][-1]}")

    return Agent(registry, planner=planner)


class ReplayTest(unittest.TestCase):
    def test_replay_matches_original(self):
        agent = make_agent()
        result = agent.run("look up and total")
        replay = agent.replay(result.trace)
        self.assertTrue(replay.matches)
        self.assertEqual(replay.final_answer, result.final_answer)

    def test_replay_does_not_run_real_handlers(self):
        calls: list = []
        agent = make_agent(calls)
        result = agent.run("look up and total")
        calls.clear()
        agent.replay(result.trace)
        self.assertEqual(calls, [])

    def test_trace_json_round_trip(self):
        result = make_agent().run("look up and total")
        restored = Trace.from_json(result.trace.to_json())
        self.assertEqual(restored.to_dict(), result.trace.to_dict())
        self.assertEqual(restored.final_answer, result.final_answer)
        self.assertEqual(len(restored.steps), len(result.trace.steps))

    def test_trace_json_is_valid_json_with_steps(self):
        result = make_agent().run("look up and total")
        payload = json.loads(result.trace.to_json())
        self.assertEqual(payload["task"], "look up and total")
        self.assertEqual(payload["steps"][0]["tool_name"], "lookup_data")
        self.assertEqual(payload["steps"][0]["index"], 0)
        self.assertIn("duration_ms", payload["steps"][0])

    def test_replay_from_restored_trace(self):
        agent = make_agent()
        result = agent.run("look up and total")
        restored = Trace.from_json(result.trace.to_json())
        self.assertTrue(agent.replay(restored).matches)


if __name__ == "__main__":
    unittest.main()
