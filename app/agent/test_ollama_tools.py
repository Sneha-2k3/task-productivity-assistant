
from langchain_ollama import ChatOllama

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from app.tools.task_tools import task_tools


# Initialize the local Ollama model.
llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)

# Make the available tools known to the LLM.
llm_with_tools = llm.bind_tools(task_tools)


def test_tool_selection():

    user_message = "Show me all pending tasks."

    response = llm_with_tools.invoke(user_message)

    print("\nLLM response:")
    print(response)

    print("\nSelected tool calls:")

    for tool_call in response.tool_calls:
        print("Tool name:", tool_call["name"])
        print("Arguments:", tool_call["args"])


if __name__ == "__main__":
    test_tool_selection()
