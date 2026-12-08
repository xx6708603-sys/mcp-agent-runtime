import unittest

from mcp_agent_runtime import Action, Agent, Guardrails, ToolRegistry
from mcp_agent_runtime.errors import BudgetExceededError, GuardrailViolation


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register("read_file", "Read a file",
                      {"type": "object", "properties": {"path": {"type": "string"}},
                       "required": ["path"]},
                      lambda args: f"contents of {args['path']}")
    registry.register("scale", "Scale a number",
                      {"type": "object", "properties": {"value": {"type": "number"}},
                       "required": ["value"]},
                      lambda args: args["value"] * 2)
    return registry


class GuardrailsTest(unittest.TestCase):
    def test_allowlist_blocks_unlisted_tool(self):
        guard = Guardrails(allowed_tools={"read_file"})
        with self.assertRaises(GuardrailViolation):
            guard.check("scale", {"value": 1})
        self.assertIn("allowlist", guard.violations[0])

    def test_allowlist_permits_listed_tool(self):
        Guardrails(allowed_tools={"read_file"}).check("read_file", {"path": "a.txt"})

    def test_path_traversal_blocked(self):
        with self.assertRaises(GuardrailViolation):
            Guardrails().check("read_file", {"path": "../../etc/passwd"})

    def test_path_traversal_blocked_in_nested_args(self):
        with self.assertRaises(GuardrailViolation):
            Guardrails().check("read_file", {"path": "ok", "opts": {"p": "..\\secret"}})

    def test_over_limit_number_blocked(self):
        with self.assertRaises(GuardrailViolation):
            Guardrails(max_abs_number=100).check("scale", {"value": 101})

    def test_tool_call_budget_exceeded(self):
        guard = Guardrails(max_tool_calls=1)
        guard.check("scale", {"value": 1})
        guard.record_call("scale", {"value": 1}, 2)
        with self.assertRaises(BudgetExceededError):
            guard.check("scale", {"value": 1})

    def test_token_budget_exceeded(self):
        guard = Guardrails(max_estimated_tokens=2)
        with self.assertRaises(BudgetExceededError):
            guard.check("read_file", {"path": "x" * 100})

    def test_budget_refusal_is_recorded(self):
        guard = Guardrails(max_tool_calls=0)
        with self.assertRaises(BudgetExceededError):
            guard.check("scale", {"value": 1})
        self.assertEqual(len(guard.snapshot()["violations"]), 1)

    def test_custom_rule(self):
        def no_admin(tool_name, args):
            return "admin path forbidden" if str(args.get("path", "")).startswith("/admin") else None

        with self.assertRaises(GuardrailViolation):
            Guardrails(extra_rules=[no_admin]).check("read_file", {"path": "/admin/x"})

    def test_agent_surfaces_guardrail_as_observation(self):
        def planner(context):
            if not context["observations"]:
                return Action.tool("read_file", {"path": "../secret"})
            return Action.final(context["observations"][-1])

        agent = Agent(make_registry(), planner=planner)
        result = agent.run("read the secret")
        self.assertTrue(result.success)
        self.assertIn("path traversal", result.final_answer)
        self.assertFalse(result.trace.steps[0].ok)

    def test_agent_stops_when_budget_runs_out(self):
        def planner(context):
            return Action.tool("scale", {"value": 1})

        agent = Agent(make_registry(), planner=planner,
                      guardrails=Guardrails(max_tool_calls=1),
                      max_steps=10, max_consecutive_failures=2)
        result = agent.run("keep scaling")
        self.assertEqual(result.termination_reason, "consecutive_failures")
        self.assertIn("budget", result.trace.steps[-1].observation)


if __name__ == "__main__":
    unittest.main()
