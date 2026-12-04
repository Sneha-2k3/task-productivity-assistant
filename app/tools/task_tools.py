
import json
from langchain.tools import tool

from app.database.operations import (
    add_task as db_add_task,
    get_tasks as db_get_tasks,
    update_task as db_update_task,
    get_task_summary as db_get_task_summary,
)


def format_result(result):
    """Convert database results into JSON text for the LLM."""
    return json.dumps(result, default=str, indent=2)


# ============================================================
# TASK CREATION
# ============================================================

@tool
def add_task(
    title: str,
    description: str = "",
    priority: str = "Medium",
    due_date: str = "",
) -> str:
    """
    Create a new task.

    Use this when the user asks to add, create, or remember a task.
    Priority must be Low, Medium, or High.
    Due date must use YYYY-MM-DD format, or be empty if not provided.
    """

    if not title.strip():
        return "Error: Task title cannot be empty."

    if priority not in ["Low", "Medium", "High"]:
        return "Error: Priority must be Low, Medium, or High."

    result = db_add_task(
        title=title.strip(),
        description=description or None,
        priority=priority,
        due_date=due_date or None,
    )

    return format_result(result)


# ============================================================
# TASK RETRIEVAL
# ============================================================

@tool
def get_tasks(
    status: str = "",
    priority: str = "",
) -> str:
    """
    Retrieve tasks from the database.

    Use this when the user asks to view, list, or find tasks.

    Optional status: Pending, In Progress, Completed.
    Optional priority: Low, Medium, High.

    Leave a filter empty to retrieve all values for that field.
    """

    valid_statuses = ["Pending", "In Progress", "Completed"]
    valid_priorities = ["Low", "Medium", "High"]

    if status and status not in valid_statuses:
        return "Error: Invalid task status."

    if priority and priority not in valid_priorities:
        return "Error: Invalid task priority."

    result = db_get_tasks(
        status=status or None,
        priority=priority or None,
    )

    return format_result(result)


# ============================================================
# TASK UPDATING
# ============================================================

@tool
def update_task(
    task_id: int,
    title: str = "",
    description: str = "",
    priority: str = "",
    due_date: str = "",
    status: str = "",
) -> str:
    """
    Update an existing task.

    Use this when the user asks to change a task's title,
    description, priority, due date, or status.

    Only provide fields the user wants to change.
    """

    valid_statuses = ["Pending", "In Progress", "Completed"]
    valid_priorities = ["Low", "Medium", "High"]

    if priority and priority not in valid_priorities:
        return "Error: Priority must be Low, Medium, or High."

    if status and status not in valid_statuses:
        return (
            "Error: Status must be Pending, "
            "In Progress, or Completed."
        )

    result = db_update_task(
        task_id=task_id,
        title=title or None,
        description=description or None,
        priority=priority or None,
        due_date=due_date or None,
        status=status or None,
    )

    return format_result(result)


# ============================================================
# TASK DELETION REQUEST
# ============================================================

@tool
def delete_task(task_id: int) -> str:
    """
    Request deletion of a task.

    IMPORTANT:
    This tool does NOT delete anything.
    It only requests confirmation from the user.

    The application must obtain explicit user confirmation
    before calling the database deletion operation.
    """

    return format_result({
        "confirmation_required": True,
        "task_id": task_id,
        "message": (
            f"Please ask the user to confirm deletion of task {task_id}. "
            "Do not claim that the task has been deleted."
        ),
    })


# ============================================================
# TASK SUMMARY
# ============================================================

@tool
def get_task_summary() -> str:
    """
    Get a summary of all tasks.

    Use this when the user asks how many tasks exist,
    how many are pending, completed, in progress, or overdue.
    """

    result = db_get_task_summary()

    return format_result(result)


# ============================================================
# SPECIALIST AGENT TOOL GROUPS
# ============================================================

# Agent 1: Task Query Agent
query_tools = [
    get_tasks,
    get_task_summary,
]


# Agent 2: Task Management Agent
management_tools = [
    add_task,
    update_task,
    delete_task,
]


# Combined list retained temporarily for compatibility.
task_tools = query_tools + management_tools
