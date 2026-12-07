"""
Central registry for all task tools.

This module is the single source of truth for:
- Which tools exist.
- Which specialist owns each tool.
- Which permission category each tool belongs to.
- Which tools may be supplied to each specialist.

The registry does not execute database operations itself.
"""

from dataclasses import dataclass   #@dataclass helps create structured objects without manually writing a class constructor
from typing import Callable

from app.tools.task_tools import (
    add_task,
    get_tasks,
    update_task,
    delete_task,
    get_task_summary,
)


@dataclass(frozen=True)
class ToolRegistration:
    name: str
    owner: str
    permission: str
    description: str
    tool: Callable


TOOL_REGISTRY: dict[str, ToolRegistration] = {
    "get_tasks": ToolRegistration(
        name="get_tasks",
        owner="query_agent",
        permission="read",
        description="Retrieve and filter task records.",
        tool=get_tasks,
    ),
    "get_task_summary": ToolRegistration(
        name="get_task_summary",
        owner="query_agent",
        permission="read",
        description="Retrieve aggregate task statistics.",
        tool=get_task_summary,
    ),
    "add_task": ToolRegistration(
        name="add_task",
        owner="management_agent",
        permission="create",
        description="Create a task.",
        tool=add_task,
    ),
    "update_task": ToolRegistration(
        name="update_task",
        owner="management_agent",
        permission="update",
        description="Update an existing task.",
        tool=update_task,
    ),
    "delete_task": ToolRegistration(
        name="delete_task",
        owner="management_agent",
        permission="delete_request",
        description="Request deletion confirmation; does not delete directly.",
        tool=delete_task,
    ),
}


AGENT_TOOL_NAMES: dict[str, tuple[str, ...]] = {
    "query_agent": (
        "get_tasks",
        "get_task_summary",
    ),
    "management_agent": (
        "add_task",
        "update_task",
        "delete_task",
    ),
}


def get_tools_for_agent(agent_name: str) -> list:
    """Return only the tools registered to the requested agent."""
    if agent_name not in AGENT_TOOL_NAMES:
        raise KeyError(f"Unknown agent in tool registry: {agent_name}")

    return [
        TOOL_REGISTRY[tool_name].tool
        for tool_name in AGENT_TOOL_NAMES[agent_name]
    ]


def get_tool_registration(tool_name: str) -> ToolRegistration:
    """Return metadata for one registered tool."""
    try:
        return TOOL_REGISTRY[tool_name]
    except KeyError as exc:
        raise KeyError(f"Tool is not registered: {tool_name}") from exc


def validate_agent_tool_access(agent_name: str) -> None:
    """Fail fast if an agent references an unregistered or foreign tool."""
    if agent_name not in AGENT_TOOL_NAMES:
        raise ValueError(f"Unknown agent: {agent_name}")

    for tool_name in AGENT_TOOL_NAMES[agent_name]:
        registration = get_tool_registration(tool_name)
        if registration.owner != agent_name:
            raise ValueError(
                f"Tool access violation: {tool_name} belongs to "
                f"{registration.owner}, not {agent_name}."
            )


def registry_summary() -> list[dict]:
    """Return a safe, serializable view of registered tool metadata."""
    return [
        {
            "name": item.name,
            "owner": item.owner,
            "permission": item.permission,
            "description": item.description,
        }
        for item in TOOL_REGISTRY.values()
    ]


# Validate the complete registry when this module is imported.
for _agent_name in AGENT_TOOL_NAMES:
    validate_agent_tool_access(_agent_name)
