
import json
from typing import Literal, Any

from pydantic import BaseModel, Field, ValidationError

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)

from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL

from app.agent.state import SupervisorState
from app.agent.prompts import SUPERVISOR_PROMPT

from app.agent.agents.query_agent import query_agent
from app.agent.agents.management_agent import management_agent


# ============================================================
# 1. EXECUTION PLAN SCHEMAS
# ============================================================
#
# WHAT:
# Define the structure of the Supervisor's execution plan.
#
# WHY:
# Every execution step must contain both the specialist
# name and its instruction.
#
# This avoids mismatched agent and instruction lists.
#
# Example:
#
# {
#     "steps": [
#         {
#             "agent": "query_agent",
#             "instruction": "Find the task titled learn docker."
#         },
#         {
#             "agent": "management_agent",
#             "instruction": "Change the identified task priority to Low."
#         }
#     ]
# }
#
# Pydantic validates the plan before any specialist executes.
# ============================================================


class ExecutionStep(BaseModel):

    agent: Literal[
        "query_agent",
        "management_agent",
    ] = Field(
        description="The specialist responsible for this step."
    )

    instruction: str = Field(
        min_length=1,
        description="The specific task assigned to the specialist."
    )


class ExecutionPlan(BaseModel):

    steps: list[ExecutionStep] = Field(
        default_factory=list,
        max_length=8,
        description=(
            "Ordered list of specialist operations. "
            "Each step must contain an agent and instruction."
        ),
    )

    direct_response: str = Field(
        default="",
        description=(
            "Direct response for requests that do not "
            "require specialist execution."
        ),
    )


# ============================================================
# 2. PLANNING TOOL
# ============================================================
#
# WHAT:
# Provides the execution-plan schema to the Supervisor LLM.
#
# WHY:
# The LLM must return a structured plan rather than
# informal routing instructions.
#
# This tool only defines the plan.
# It does not execute any database operation.
# ============================================================


@tool(args_schema=ExecutionPlan)
def create_execution_plan(
    steps: list[ExecutionStep],
    direct_response: str = "",
) -> str:
    """Create an ordered plan for specialist execution."""

    return "Execution plan received."


# ============================================================
# 3. LLM INITIALIZATION
# ============================================================
#
# WHAT:
# Initialize the local Ollama model used by the Supervisor.
#
# WHY:
# The Supervisor uses the configured local model to
# classify requests and create execution plans.
#
# We intentionally do not pass parallel_tool_calls because
# the installed Ollama integration does not support it.
# ============================================================


supervisor_llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)

planner_llm = supervisor_llm.bind_tools(
    [create_execution_plan]
)


# ============================================================
# 4. SPECIALIST REGISTRY
# ============================================================
#
# WHAT:
# Maintain one mapping between specialist names and graphs.
#
# WHY:
# The execution controller can dispatch any planned
# specialist without separate workflow-specific functions.
# ============================================================


SPECIALISTS = {
    "query_agent": query_agent,
    "management_agent": management_agent,
}


# ============================================================
# 5. RESULT HANDLING UTILITIES
# ============================================================
#
# WHAT:
# Normalize messages and tool results.
#
# WHY:
# Specialist agents return a mixture of:
#   - AIMessage
#   - ToolMessage
#   - JSON strings
#
# The Supervisor needs consistent Python structures
# for validation, handoff, and final response handling.
# ============================================================


def clean_response(content: Any) -> str:
    """Remove Qwen thinking content from a response."""

    if not isinstance(content, str):
        return str(content)

    if "</think>" in content:
        content = content.rsplit("</think>", 1)[-1]

    return content.replace("<think>", "").strip()


def parse_tool_content(content: Any) -> Any:
    """Convert JSON tool output into Python data."""

    if isinstance(content, list):
        parsed_parts = []

        for part in content:
            if isinstance(part, dict) and "text" in part:
                parsed_parts.append(part["text"])
            else:
                parsed_parts.append(part)

        content = "\n".join(
            str(part) for part in parsed_parts
        )

    if not isinstance(content, str):
        return content

    try:
        return json.loads(content)

    except (json.JSONDecodeError, TypeError):
        return {
            "raw_result": content
        }


def extract_tool_results(messages: list) -> list:
    """Extract actual results returned by specialist tools."""

    results = []

    for message in messages:

        if isinstance(message, ToolMessage):
            results.append(
                parse_tool_content(message.content)
            )

    return results


def extract_agent_response(messages: list) -> str:
    """Extract the latest final assistant response."""

    for message in reversed(messages):

        if (
            isinstance(message, AIMessage)
            and not message.tool_calls
            and message.content
        ):
            return clean_response(message.content)

    return ""


def extract_task_records(value: Any) -> list[dict]:
    """
    Recursively extract task records from structured results.

    A task record is identified by the presence of both
    task_id and title.

    These records can be passed to a subsequent specialist.
    """

    records = []

    if isinstance(value, list):

        for item in value:
            records.extend(
                extract_task_records(item)
            )

    elif isinstance(value, dict):

        if "task_id" in value and "title" in value:
            records.append(value)

        else:

            for nested_value in value.values():
                records.extend(
                    extract_task_records(nested_value)
                )

    return records


def has_failed_result(value: Any) -> bool:
    """
    Detect explicit failures in tool results.

    Handles:
      - success = False
      - error fields
      - error messages
      - nested lists and dictionaries

    A deletion confirmation request is not a failure.
    """

    if isinstance(value, dict):

        if value.get("confirmation_required"):
            return False

        if value.get("success") is False:
            return True

        if value.get("error"):
            return True

        if value.get("status") == "error":
            return True

        return any(
            has_failed_result(item)
            for item in value.values()
        )

    if isinstance(value, list):

        return any(
            has_failed_result(item)
            for item in value
        )

    if isinstance(value, str):

        return value.strip().lower().startswith(
            ("error:", "failed:")
        )

    return False


def specialist_used_tools(messages: list) -> bool:
    """Check whether the specialist actually invoked a tool."""

    return any(
        isinstance(message, ToolMessage)
        for message in messages
    )


def format_task_records(records: list[dict]) -> str:
    """Format verified task records without another LLM call."""

    lines = []

    for record in records:

        lines.append(
            f"Task ID {record['task_id']}: "
            f"{record['title']} "
            f"(Status: {record.get('status', 'Unknown')}, "
            f"Priority: {record.get('priority', 'Unknown')}, "
            f"Due date: {record.get('due_date') or 'None'})"
        )

    return "\n".join(lines)


# ============================================================
# 6. PLANNING NODE
# ============================================================
#
# WHAT:
# Read the latest user request and generate an execution plan.
#
# WHY:
# Planning is separated from execution.
#
# The Supervisor decides WHAT needs to happen.
# LangGraph controls HOW the planned steps are executed.
#
# No database operations happen in this node.
# ============================================================


def plan_execution(state: SupervisorState):

    # --------------------------------------------------------
    # 6.1 Identify the latest user request
    # --------------------------------------------------------

    original_request = next(
        (
            message.content
            for message in reversed(state["messages"])
            if isinstance(message, HumanMessage)
        ),
        "",
    )

    if not original_request:
        raise ValueError(
            "Cannot create a plan because no user request was found."
        )

    # --------------------------------------------------------
    # 6.2 Generate the execution plan
    # --------------------------------------------------------

    response = planner_llm.invoke(
        [
            SystemMessage(content=SUPERVISOR_PROMPT),
            *state["messages"],
        ]
    )

    # Exactly one planning call is required.
    if len(response.tool_calls) != 1:
        raise ValueError(
            "Supervisor did not return exactly one execution plan."
        )

    # --------------------------------------------------------
    # 6.3 Validate the plan
    # --------------------------------------------------------

    plan = ExecutionPlan.model_validate(
        response.tool_calls[0]["args"]
    )

    execution_plan = [
        step.model_dump()
        for step in plan.steps
    ]

    if not execution_plan and not plan.direct_response.strip():
        raise ValueError(
            "Empty execution plan requires a direct response."
        )

    # --------------------------------------------------------
    # 6.4 Initialize workflow state
    # --------------------------------------------------------

    return {
        "original_request": original_request,
        "execution_plan": execution_plan,
        "step_index": 0,
        "execution_results": [],
        "specialist_result": {
            "tool_results": [],
            "response": "",
        },
        "direct_response": plan.direct_response,
        "final_response": "",
    }


# ============================================================
# 7. EXECUTION NODE
# ============================================================
#
# WHAT:
# Execute exactly one specialist from the execution plan.
#
# WHY:
# This is the common execution controller.
#
# It supports any ordered combination of:
#   - Query Agent
#   - Management Agent
#
# It does not contain separate logic for particular
# task operations.
#
# The next specialist receives:
#   1. Original user request.
#   2. Its assigned instruction.
#   3. Actual results from previous specialists.
#   4. Identified task records from previous results.
# ============================================================


def execute_step(state: SupervisorState):

    index = state["step_index"]
    step = state["execution_plan"][index]

    agent_name = step["agent"]
    instruction = step["instruction"]

    # --------------------------------------------------------
    # 7.1 Resolve specialist from registry
    # --------------------------------------------------------

    specialist = SPECIALISTS.get(agent_name)

    if specialist is None:
        raise ValueError(
            f"Unknown specialist: {agent_name}"
        )

    previous_results = state.get(
        "execution_results", []
    )

    # --------------------------------------------------------
    # 7.2 Extract structured records from previous steps
    # --------------------------------------------------------

    previous_task_records = extract_task_records(
        previous_results
    )

    # --------------------------------------------------------
    # 7.3 Construct the specialist's delegated context
    # --------------------------------------------------------

    delegated_context = {
        "original_request": state["original_request"],
        "assigned_instruction": instruction,
        "previous_execution_results": previous_results,
        "identified_task_records": previous_task_records,
    }

    delegated_message = (
        "You are executing one assigned step in a larger "
        "multi-agent workflow.\n\n"

        "Use the following structured context:\n\n"

        f"{json.dumps(delegated_context, default=str, indent=2)}\n\n"

        "IMPORTANT RULES:\n"
        "1. Perform only your assigned instruction.\n"
        "2. Use your registered tools for database operations.\n"
        "3. Use verified task IDs from previous results when relevant.\n"
        "4. Do not invent task IDs or database records.\n"
        "5. Do not repeat an operation already completed.\n"
        "6. Clearly report tool failures.\n"
    )

    # --------------------------------------------------------
    # 7.4 Invoke the specialist
    # --------------------------------------------------------

    result = specialist.invoke(
        {
            "messages": [
                HumanMessage(content=delegated_message)
            ]
        }
    )

    specialist_messages = result.get("messages", [])

    # --------------------------------------------------------
    # 7.5 Extract actual tool results
    # --------------------------------------------------------

    tool_results = extract_tool_results(
        specialist_messages
    )

    specialist_response = extract_agent_response(
        specialist_messages
    )

    # --------------------------------------------------------
    # 7.6 Validate specialist execution
    # --------------------------------------------------------

    used_tools = specialist_used_tools(
        specialist_messages
    )

    failed = has_failed_result(
        tool_results
    )

    # A planned specialist operation must execute a tool.
    # Otherwise, it cannot be treated as a completed DB operation.
    if not used_tools:

        failed = True

        specialist_response = (
            specialist_response
            or "The specialist did not execute a registered tool."
        )

    # --------------------------------------------------------
    # 7.7 Create a structured execution result
    # --------------------------------------------------------

    step_result = {
        "agent": agent_name,
        "instruction": instruction,
        "tool_executed": used_tools,
        "success": not failed,
        "tool_results": tool_results,
        "response": specialist_response,
    }

    updated_results = previous_results + [
        step_result
    ]

    # --------------------------------------------------------
    # 7.8 Preserve results for main.py integration
    # --------------------------------------------------------

    all_tool_results = [
        tool_result
        for item in updated_results
        for tool_result in item["tool_results"]
    ]

    return {
        "execution_results": updated_results,

        "specialist_result": {
            "tool_results": all_tool_results,
            "response": specialist_response,
            "success": not failed,
        },

        "step_index": index + 1,
    }


# ============================================================
# 8. EXECUTION ROUTER
# ============================================================
#
# WHAT:
# Decide whether to execute the next planned step or finish.
#
# WHY:
# Execution order is controlled by the validated plan.
# The LLM is not asked to choose the next agent repeatedly.
#
# If a specialist reports failure, dependent steps are stopped.
# ============================================================


def route_execution(state: SupervisorState):

    results = state.get(
        "execution_results", []
    )

    if not results:
        return "finalize"

    latest_result = results[-1]

    # Stop dependent operations when the previous
    # specialist did not successfully execute.
    if not latest_result.get("success", False):
        return "finalize"

    # Continue while planned steps remain.
    if state["step_index"] < len(
        state["execution_plan"]
    ):
        return "execute_step"

    return "finalize"


# ============================================================
# 9. FINAL RESPONSE NODE
# ============================================================
#
# WHAT:
# Assemble the final response from specialist results.
#
# WHY:
# A second LLM call could contradict actual database results.
#
# Therefore, the Supervisor does not ask another LLM to
# reinterpret the database output.
#
# Specialist responses are retained, while actual tool
# results remain available as the source of truth.
# ============================================================


def finalize_response(state: SupervisorState):

    execution_plan = state.get(
        "execution_plan", []
    )

    execution_results = state.get(
        "execution_results", []
    )

    # --------------------------------------------------------
    # 9.1 Handle general conversation
    # --------------------------------------------------------

    if not execution_plan:

        final_text = state.get(
            "direct_response", ""
        )

    else:

        response_parts = []

        # ----------------------------------------------------
        # 9.2 Process every executed specialist step
        # ----------------------------------------------------

        for result in execution_results:

            agent_name = result["agent"]
            tool_results = result.get("tool_results", [])
            specialist_response = result.get("response", "")

            # Explicit failure takes precedence over
            # a specialist's potentially misleading wording.
            if not result.get("success", False):

                response_parts.append(
                    f"The {agent_name} could not complete its "
                    "assigned operation. "
                    f"Result: {json.dumps(tool_results, default=str)}"
                )

                break

            # Preserve deletion confirmation information.
            confirmation_required = any(
                isinstance(item, dict)
                and item.get("confirmation_required")
                for item in tool_results
            )

            if confirmation_required:

                response_parts.append(
                    specialist_response
                    or "Please confirm whether you want to delete the task."
                )

                continue

            # Prefer the specialist response for ordinary
            # successful operations.
            if specialist_response:
                response_parts.append(
                    specialist_response
                )

            else:

                # If no response exists, show actual tool output.
                response_parts.append(
                    json.dumps(
                        tool_results,
                        default=str,
                        indent=2,
                    )
                )

        final_text = "\n\n".join(
            part for part in response_parts if part
        )

    # --------------------------------------------------------
    # 9.3 Ensure a valid final response
    # --------------------------------------------------------

    if not final_text:
        final_text = (
            "The requested operation could not be completed."
        )

    final_text = clean_response(final_text)

    # --------------------------------------------------------
    # 9.4 Return final result
    # --------------------------------------------------------

    return {
        "final_response": final_text,
        "messages": [
            AIMessage(content=final_text)
        ],
    }


# ============================================================
# 10. BUILD SUPERVISOR GRAPH
# ============================================================
#
# WHAT:
# Connect planning, execution, routing, and finalization.
#
# WHY:
# LangGraph controls the order and lifecycle of execution.
#
# GRAPH:
#
# START
#   |
# PLAN
#   |
# EXECUTE STEP
#   |
# ROUTE
#   |--------------------|
#   |                    |
# Next step            FINISH
#   |                    |
# EXECUTE STEP         FINALIZE
#                        |
#                       END
# ============================================================


workflow = StateGraph(SupervisorState)


# Register nodes.
workflow.add_node(
    "plan",
    plan_execution,
)

workflow.add_node(
    "execute_step",
    execute_step,
)

workflow.add_node(
    "finalize",
    finalize_response,
)


# ------------------------------------------------------------
# 10.1 Entry point
# ------------------------------------------------------------

workflow.add_edge(
    START,
    "plan",
)


# ------------------------------------------------------------
# 10.2 Planning router
# ------------------------------------------------------------

workflow.add_conditional_edges(
    "plan",

    lambda state: (
        "execute_step"
        if state["execution_plan"]
        else "finalize"
    ),

    {
        "execute_step": "execute_step",
        "finalize": "finalize",
    },
)


# ------------------------------------------------------------
# 10.3 Sequential execution router
# ------------------------------------------------------------

workflow.add_conditional_edges(
    "execute_step",
    route_execution,

    {
        "execute_step": "execute_step",
        "finalize": "finalize",
    },
)


# ------------------------------------------------------------
# 10.4 Final destination
# ------------------------------------------------------------

workflow.add_edge(
    "finalize",
    END,
)


# ============================================================
# 11. COMPILE WITH MEMORY CHECKPOINTING
# ============================================================
#
# WHAT:
# Compile the Supervisor graph with MemorySaver.
#
# WHY:
# Preserve conversation history across turns using the same
# thread_id supplied by main.py.
#
# Supports:
#   - get_state()
#   - update_state()
#   - Conversation history
#   - Application-level deletion confirmation
# ============================================================


memory = MemorySaver()

supervisor_graph = workflow.compile(
    checkpointer=memory,
)
