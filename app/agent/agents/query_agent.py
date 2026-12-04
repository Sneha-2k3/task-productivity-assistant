
# app/agent/agents/query_agent.py

from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from app.agent.state import AgentState
from app.agent.prompts import QUERY_AGENT_PROMPT
from app.tools.task_tools import query_tools


# ============================================================
# 1. INITIALIZE LOCAL LLM
# ============================================================

query_llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)


# ============================================================
# 2. BIND QUERY TOOLS
# ============================================================

query_llm_with_tools = query_llm.bind_tools(
    query_tools
)


# ============================================================
# 3. QUERY AGENT NODE
# ============================================================

def query_agent_node(state):
    """
    Process a request using the Query Agent's
    dedicated prompt and registered tools.
    """

    messages = [
        SystemMessage(content=QUERY_AGENT_PROMPT)
    ] + state["messages"]

    response = query_llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }


# ============================================================
# 4. BUILD QUERY AGENT GRAPH
# ============================================================

query_workflow = StateGraph(AgentState)

query_workflow.add_node(
    "query_llm",
    query_agent_node,
)

query_workflow.add_node(
    "query_tools",
    ToolNode(query_tools),
)

# Entry point.
query_workflow.add_edge(
    START,
    "query_llm",
)

# Decide whether a tool must be executed.
query_workflow.add_conditional_edges(
    "query_llm",
    tools_condition,
    {
        "tools": "query_tools",
        "__end__": "__end__",
    },
)

# Return tool results to the Query Agent.
query_workflow.add_edge(
    "query_tools",
    "query_llm",
)


# Compile the specialist agent.
query_agent = query_workflow.compile()
