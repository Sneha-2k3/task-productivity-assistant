
from langgraph.graph import StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from app.agent.state import AgentState
from app.agent.prompts import MANAGEMENT_AGENT_PROMPT
from app.tools.registry import get_tools_for_agent, validate_agent_tool_access


# 1. INITIALIZE LOCAL LLM
management_llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)


# 2. BIND MANAGEMENT TOOLS
validate_agent_tool_access('management_agent')
management_tools = get_tools_for_agent('management_agent')

management_llm_with_tools = management_llm.bind_tools(management_tools)


# 3. MANAGEMENT AGENT NODE
def management_agent_node(state):

    messages = [
        SystemMessage(content=MANAGEMENT_AGENT_PROMPT)
    ] + state["messages"]

    response = management_llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }


# 4. BUILD MANAGEMENT AGENT GRAPH
management_workflow = StateGraph(AgentState)

management_workflow.add_node(
    "management_llm",
    management_agent_node
)

management_workflow.add_node(
    "management_tools",
    ToolNode(management_tools)
)

management_workflow.add_edge(
    START,
    "management_llm"
)

management_workflow.add_conditional_edges(
    "management_llm",
    tools_condition,
    {
        "tools": "management_tools",
        "__end__": "__end__",
    },
)

management_workflow.add_edge(
    "management_tools",
    "management_llm"
)


# 5. COMPILE MANAGEMENT AGENT
management_agent = management_workflow.compile()
