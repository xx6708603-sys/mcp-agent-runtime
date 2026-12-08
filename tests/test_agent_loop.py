import unittest

from mcp_agent_runtime import Action, Agent, ToolRegistry


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register("echo", "Echo text back",
                      {"type": "object",
                       "properties": {"text": {"type": "string"}},
                       "required": ["text"]},
                      lambda args: f"echo:{args['text']}")
    registry.register("boom", "Always raises", {"type": "object", "properties": {}},
                      lambda args: (_ for _ in ()).throw(RuntimeError("kaput")))
    return registry


def echo_then_final(context):
    if not context["observations"]:
        return Action.tool("echo", {"text": "hi"})
    return Action.final(f"done: {context['observations'][-1]}")


class AgentLoopTest(unittest.TestCase):
    def test_normal_completion(self):
        result = Agent(make_registry(), planner=echo_then_final).run("say hi")
        self.assertTrue(result.success)
        self.assertEqual(result.termination_reason, "completed")
        self.assertEqual(result.final_answer, "done: echo:hi")
        self.assertEqual(result.steps_used, 2)

    def test_max_steps_termination(self):
        def always_echo(context):
            return Action.tool("echo", {"text": "again"})

        result = Agent(make_registry(), planner=always_echo, max_steps=3).run("loop")
        self.assertFalse(result.success)
        self.assertEqual(result.termination_reason, "max_steps")
        self.assertEqual(result.steps_used, 3)

    def test_consecutive_failure_limit(self):
        def always_boom(context):
            return Action.tool("boom", {})

        agent = Agent(make_registry(), planner=always_boom,
                      max_steps=20, max_consecutive_failures=2)
        result = agent.run("explode")
        self.assertEqual(result.termination_reason, "consecutive_failures")
        self.assertEqual(result.steps_used, 2)

    def test_tool_exception_becomes_observation_not_crash(self):
        def boom_then_final(context):
            if not context["observations"]:
                return Action.tool("boom", {})
            return Action.final(f"recovered: {context['observations'][-1]}")

        result = Agent(make_registry(), planner=boom_then_final).run("explode")
        self.assertTrue(result.success)
        self.assertIn("kaput", result.final_answer)
        self.assertFalse(result.trace.steps[0].ok)

    def test_unknown_tool_becomes_observation(self):
        def bad_tool_then_final(context):
            if not context["observations"]:
                return Action.tool("nope", {})
            return Action.final(context["observations"][-1])

        result = Agent(make_registry(), planner=bad_tool_then_final).run("x")
        self.assertTrue(result.success)
        self.assertIn("unknown tool", result.final_answer)

    def test_schema_error_becomes_observation(self):
        def bad_args_then_final(context):
            if not context["observations"]:
                return Action.tool("echo", {"text": 42})
            return Action.final(context["observations"][-1])

        result = Agent(make_registry(), planner=bad_args_then_final).run("x")
        self.assertIn("$.text: expected string, got integer", result.final_answer)

    def test_dict_planner_actions_accepted(self):
        def dict_planner(context):
            if not context["observations"]:
                return {"type": "tool_call", "tool": "echo", "arguments": {"text": "yo"}}
            return {"type": "final", "answer": context["observations"][-1]}

        result = Agent(make_registry(), planner=dict_planner).run("x")
        self.assertEqual(result.final_answer, "echo:yo")

    def test_timeout_termination(self):
        def slow_planner(context):
            import time
            time.sleep(0.05)
            return Action.tool("echo", {"text": "slow"})

        agent = Agent(make_registry(), planner=slow_planner,
                      max_steps=100, timeout_s=0.01)
        result = agent.run("slow")
        self.assertEqual(result.termination_reason, "timeout")

    def test_rule_planner_runs_out_of_the_box(self):
        registry = ToolRegistry()
        registry.register("lookup_data", "Look up data",
                          {"type": "object", "properties": {"query": {"type": "string"}},
                           "required": ["query"]},
                          lambda args: "values 10 20 30")
        registry.register("calculate_total", "Calculate the total",
                          {"type": "object",
                           "properties": {"numbers": {"type": "array",
                                                      "items": {"type": "number"}}},
                           "required": ["numbers"]},
                          lambda args: f"total = {sum(args['numbers'])}")
        result = Agent(registry).run("Look up data and calculate the total")
        self.assertTrue(result.success)
        self.assertIn("total = 60", result.final_answer)


if __name__ == "__main__":
    unittest.main()
