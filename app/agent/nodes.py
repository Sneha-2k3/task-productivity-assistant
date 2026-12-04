
from langchain_ollama import ChatOllama

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from app.tools.task_tools import task_tools
from app.agent.prompts import SYSTEM_PROMPT

from langchain_core.messages import SystemMessage


# Initialize the local Ollama model.
llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)

# Register the available tools.
llm_with_tools = llm.bind_tools(task_tools)


def call_model(state):
    """
    Invoke the LLM and allow at most one tool call
    in each assistant response.

    If the model generates multiple tool calls,
    retain the first one. The graph will execute it,
    return its result, and invoke the model again.
    """

    messages = [
        SystemMessage(content=SYSTEM_PROMPT)
    ] + state["messages"]

    response = llm_with_tools.invoke(messages)

    if len(response.tool_calls) > 1:

        print(
            f"\nModel generated {len(response.tool_calls)} "
            "tool calls. Processing the first one."
        )

        response = response.model_copy(
            update={
                "tool_calls": response.tool_calls[:1]
            }
        )

    return {
        "messages": [response]
    }
