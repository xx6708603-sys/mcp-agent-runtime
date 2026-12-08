# Changelog

## 0.1.0

- Initial release.
- Tool registry with MCP-style tool descriptions and JSON-schema-subset
  argument validation with location-prefixed errors.
- Agent execution loop (plan -> tool call -> observe -> re-plan) with an
  injectable planner, a built-in keyword-routing `RulePlanner`, step /
  consecutive-failure / timeout limits, and tool exceptions surfaced as
  observations instead of crashes.
- Short-term session memory with automatic compression (injectable
  summarizer, truncation by default) and long-term key-value memory with
  term-frequency cosine-similarity retrieval and JSON persistence.
- Guardrails: tool allowlist, path-traversal and over-limit numeric
  interception, custom rules, tool-call and estimated-token budgets.
- Execution traces with JSON export/import and deterministic replay from
  recorded tool results.
