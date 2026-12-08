import unittest

from mcp_agent_runtime import ToolRegistry
from mcp_agent_runtime.errors import (
    SchemaValidationError,
    ToolAlreadyRegisteredError,
    ToolNotFoundError,
)

ADD_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    "required": ["a", "b"],
}


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register("add", "Add two integers", ADD_SCHEMA,
                      lambda args: args["a"] + args["b"])
    return registry


class RegistryTest(unittest.TestCase):
    def test_register_and_call(self):
        self.assertEqual(make_registry().call("add", {"a": 2, "b": 3}), 5)

    def test_duplicate_registration_rejected(self):
        registry = make_registry()
        with self.assertRaises(ToolAlreadyRegisteredError):
            registry.register("add", "again", ADD_SCHEMA, lambda args: 0)

    def test_unknown_tool_raises(self):
        with self.assertRaises(ToolNotFoundError):
            make_registry().call("missing", {})

    def test_schema_validated_before_handler(self):
        called = []
        registry = ToolRegistry()
        registry.register("add", "Add", ADD_SCHEMA,
                          lambda args: called.append(args))
        with self.assertRaises(SchemaValidationError):
            registry.call("add", {"a": "x", "b": 1})
        self.assertEqual(called, [])

    def test_list_tools_is_mcp_shaped(self):
        tools = make_registry().list_tools()
        self.assertEqual(tools[0]["name"], "add")
        self.assertEqual(tools[0]["inputSchema"], ADD_SCHEMA)

    def test_has_and_names(self):
        registry = make_registry()
        self.assertTrue(registry.has("add"))
        self.assertFalse(registry.has("nope"))
        self.assertEqual(registry.names(), ["add"])


if __name__ == "__main__":
    unittest.main()
