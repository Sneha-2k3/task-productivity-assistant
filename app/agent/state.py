
from langgraph.graph import MessagesState  #It is a prebuilt LangGraph state structure that contains a message list.


class AgentState(MessagesState):
    """Shared message state for specialist agents."""
    pass

#This extends the basic message state with information required by the Supervisor.
class SupervisorState(AgentState, total=False):
    """Shared state for planning and executing specialist workflows."""

    original_request: str

    # Each step contains both the specialist and its instruction.
    execution_plan: list[dict]

    # Current position in the execution plan.
    step_index: int

    # Results from completed specialist executions.
    execution_results: list[dict]

    # Latest specialist result for application integration.
    specialist_result: dict

    # Response for requests that do not require specialists.
    direct_response: str

    # Final response.
    final_response: str
