"""Canonical tool calls used by SQL workloads."""

from typing import List

from tvclient.embedding import get_embedder
from tvclient.tool_call import ToolCall


class LiveSQLToolCall(ToolCall):
    """A LiveSQL tool invocation.

    SQL calls are kept in the stateful cache chain, including read-only queries:
    the terminal benchmark test depends on the entire submitted SQL transcript.
    """

    def __init__(self, operation: str, argument: str = ""):
        if operation not in {"execute_sql", "get_schema", "get_knowledge"}:
            raise ValueError(f"Unknown LiveSQL operation: {operation}")
        if operation == "execute_sql" and not argument.strip():
            raise ValueError("SQL query must not be empty")
        self.operation = operation
        self.argument = argument

    def to_dict(self) -> dict:
        return {
            "tool": "livesql",
            "operation": self.operation,
            "argument": self.argument,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LiveSQLToolCall":
        if data.get("tool") != "livesql":
            raise ValueError("Expected a LiveSQL tool call")
        operation = data.get("operation")
        argument = data.get("argument", "")
        if not isinstance(operation, str) or not isinstance(argument, str):
            raise ValueError("LiveSQL operation and argument must be strings")
        return cls(operation, argument)

    def will_mutate_state(self) -> bool:
        return self.operation == "execute_sql"

    def embed(self) -> List[float]:
        if self.operation != "execute_sql":
            raise ValueError("Only SQL execution calls can be embedded")
        return get_embedder().encode(self.argument)
