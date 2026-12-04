
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from app.agent.state import AgentState
from app.agent.nodes import call_model
from app.tools.task_tools import task_tools


# ============================================================
# BUILD GRAPH
# ============================================================

workflow = StateGraph(AgentState)

# Register nodes.
workflow.add_node("llm", call_model)
workflow.add_node("tools", ToolNode(task_tools))

# Start with the LLM.
workflow.add_edge(START, "llm")

# If the LLM requests a tool, execute it.
# Otherwise, finish the response.
workflow.add_conditional_edges(
    "llm",
    tools_condition,
)

# After tool execution, return to the LLM.
workflow.add_edge("tools", "llm")


# ============================================================
# CONVERSATION MEMORY
# ============================================================

memory = MemorySaver()

agent_graph = workflow.compile(
    checkpointer=memory
)
