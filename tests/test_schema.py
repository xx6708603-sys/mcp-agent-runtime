import unittest

from mcp_agent_runtime import validate, validate_or_raise
from mcp_agent_runtime.errors import SchemaValidationError


class SchemaTest(unittest.TestCase):
    def test_valid_object_passes(self):
        schema = {"type": "object",
                  "properties": {"name": {"type": "string", "minLength": 1},
                                 "age": {"type": "integer", "minimum": 0, "maximum": 150}},
                  "required": ["name"]}
        self.assertEqual(validate({"name": "Ada", "age": 36}, schema), [])

    def test_type_error_is_located(self):
        errors = validate({"age": "old"},
                          {"type": "object", "properties": {"age": {"type": "integer"}}})
        self.assertEqual(errors, ["$.age: expected integer, got string"])

    def test_missing_required_is_located(self):
        errors = validate({}, {"type": "object", "required": ["name"]})
        self.assertEqual(errors, ["$.name: required property is missing"])

    def test_enum(self):
        errors = validate("mars", {"type": "string", "enum": ["north", "south"]})
        self.assertEqual(len(errors), 1)
        self.assertIn("enum", errors[0])

    def test_minimum_and_maximum(self):
        self.assertIn("minimum", validate(-1, {"type": "integer", "minimum": 0})[0])
        self.assertIn("maximum", validate(200, {"type": "integer", "maximum": 150})[0])

    def test_min_length(self):
        errors = validate("", {"type": "string", "minLength": 1})
        self.assertTrue(errors[0].startswith("$:"))
        self.assertIn("minLength", errors[0])

    def test_items_errors_are_indexed(self):
        errors = validate({"numbers": [1, "two", 3]},
                          {"type": "object",
                           "properties": {"numbers": {"type": "array",
                                                      "items": {"type": "number"}}}})
        self.assertEqual(errors, ["$.numbers[1]: expected number, got string"])

    def test_boolean_is_not_integer(self):
        self.assertEqual(len(validate(True, {"type": "integer"})), 1)
        self.assertEqual(validate(True, {"type": "boolean"}), [])

    def test_additional_properties_rejected(self):
        errors = validate({"a": 1, "b": 2},
                          {"type": "object", "properties": {"a": {"type": "integer"}},
                           "additionalProperties": False})
        self.assertEqual(errors, ["$.b: additional property is not allowed"])

    def test_validate_or_raise_carries_errors(self):
        with self.assertRaises(SchemaValidationError) as ctx:
            validate_or_raise({"age": "old"},
                              {"type": "object", "properties": {"age": {"type": "integer"}}})
        self.assertEqual(ctx.exception.errors, ["$.age: expected integer, got string"])


if __name__ == "__main__":
    unittest.main()
