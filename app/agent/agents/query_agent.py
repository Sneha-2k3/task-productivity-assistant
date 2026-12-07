
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
)

from langchain_ollama import ChatOllama

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from app.agent.state import AgentState
from app.agent.prompts import QUERY_AGENT_PROMPT
from app.tools.registry import (
    get_tools_for_agent,
    validate_agent_tool_access,
)


# ============================================================
# 1. INITIALIZE LOCAL LLM
# ============================================================

query_llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)

#It allows you to communicate with Ollama using LangChain's standard model interface.

# ============================================================
# 2. BIND REGISTERED QUERY TOOLS
# ============================================================

validate_agent_tool_access("query_agent")

query_tools = get_tools_for_agent("query_agent")

# Normal binding: used after a tool has returned.
query_llm_with_tools = query_llm.bind_tools(query_tools)

# Required tool binding: used at the beginning of every
# new database retrieval step.
query_llm_with_required_tools = query_llm.bind_tools(
    query_tools,
    tool_choice="required",
)
#Why 2? Because you want every new database retrieval request to perform an actual database read.

# ============================================================
# 3. QUERY AGENT NODE
# ============================================================

def query_agent_node(state):
    """
    Execute a mandatory database read at the start of a
    retrieval step. After receiving tool results, allow the
    model to decide whether another tool is required.
    """

    conversation_messages = state["messages"]

    messages = [
        SystemMessage(content=QUERY_AGENT_PROMPT)
    ] + conversation_messages

    last_message = conversation_messages[-1]

    # A fresh HumanMessage means a new retrieval task.
    # Require an actual database tool call.
    if isinstance(last_message, HumanMessage):
        response = query_llm_with_required_tools.invoke(messages)

    # After a ToolMessage, the model can either call another
    # registered tool or prepare its factual response.
    elif isinstance(last_message, ToolMessage):
        response = query_llm_with_tools.invoke(messages)

    else:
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

query_workflow.add_edge(
    START,
    "query_llm",
)

query_workflow.add_conditional_edges(
    "query_llm",
    tools_condition,
    {
        "tools": "query_tools",
        "__end__": END,
    },
)

query_workflow.add_edge(
    "query_tools",
    "query_llm",
)


# ============================================================
# 5. COMPILE QUERY AGENT
# ============================================================

query_agent = query_workflow.compile()
