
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

    Priority accepts Low, Medium, or High (case-insensitive).
    Due date must use YYYY-MM-DD format or be empty.
    """

    if not title or not title.strip():
        return "Error: Task title cannot be empty."

    priority = priority.strip().title() if priority else "Medium"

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
    task_id: int = 0,
    title: str = "",
    status: str = "",
    priority: str = "",
) -> str:
    """
    Retrieve tasks from the database.

    Filters:
    - task_id: retrieve one specific task.
    - title: search task titles using partial matching.
    - status: Pending, In Progress, or Completed.
    - priority: Low, Medium, or High.

    Leave unused filters empty. Use task_id=0 when not filtering
    by task ID.
    """

    valid_statuses = ["Pending", "In Progress", "Completed"]
    valid_priorities = ["Low", "Medium", "High"]

    if task_id < 0:
        return "Error: Task ID cannot be negative."

    status = status.strip().title() if status else ""
    priority = priority.strip().title() if priority else ""

    if status and status not in valid_statuses:
        return (
            "Error: Status must be Pending, "
            "In Progress, or Completed."
        )

    if priority and priority not in valid_priorities:
        return "Error: Priority must be Low, Medium, or High."

    result = db_get_tasks(
        task_id=task_id if task_id > 0 else None,
        title=title.strip() or None,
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

    Priority accepts Low, Medium, or High (case-insensitive).
    Status accepts Pending, In Progress, or Completed
    (case-insensitive).

    Only provide fields that must be changed.
    """

    if task_id <= 0:
        return "Error: A valid task ID is required."

    priority = priority.strip().title() if priority else ""
    status = status.strip().title() if status else ""

    valid_priorities = ["Low", "Medium", "High"]
    valid_statuses = ["Pending", "In Progress", "Completed"]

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
    Request deletion confirmation.

    This tool does NOT delete the database record.
    The application handles actual deletion after explicit
    user confirmation.
    """

    if task_id <= 0:
        return "Error: A valid task ID is required."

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
    """Retrieve aggregate task statistics from the database."""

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


# Combined list retained for compatibility with existing imports.
task_tools = query_tools + management_tools
