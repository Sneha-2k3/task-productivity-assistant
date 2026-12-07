
import uuid

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
)

from app.agent.supervisor import supervisor_graph
from app.database.operations import delete_task as db_delete_task


# ============================================================
# 1. DELETION CONFIRMATION EXTRACTION
# ============================================================

def extract_pending_deletion(specialist_result):
    """Extract deletion confirmation from specialist tool results."""

    if not isinstance(specialist_result, dict):
        return None

    for result in reversed(
        specialist_result.get("tool_results", [])
    ):

        if (
            isinstance(result, dict)
            and result.get("confirmation_required")
        ):
            return result.get("task_id")

    return None


# ============================================================
# 2. FINAL RESPONSE EXTRACTION
# ============================================================

def get_final_response(messages):
    """Return the final assistant response without thinking content."""

    for message in reversed(messages):

        if (
            isinstance(message, AIMessage)
            and not message.tool_calls
            and message.content
        ):

            content = message.content.strip()

            # Remove Qwen3 thinking content.
            if "</think>" in content:
                content = content.rsplit("</think>", 1)[-1].strip()

            # Remove any remaining thinking tags.
            content = content.replace("<think>", "").strip()

            return content if content else None

    return None


# ============================================================
# 3. MAIN APPLICATION
# ============================================================

def run_application():

    print("\n======================================")
    print("      TASK PRODUCTIVITY ASSISTANT")
    print("======================================")
    print("Type 'exit' to quit.\n")

    # Maintain pending deletion confirmation.
    pending_delete_task_id = None

    # Create a unique conversation thread.
    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4())
        },
        "recursion_limit": 25,
    }

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() == "exit":

            print("\nAssistant: Goodbye!")
            break

        if not user_input:
            continue

        # ==================================================
        # 3.1 HANDLE DELETION CONFIRMATION
        # ==================================================

        if pending_delete_task_id is not None:

            confirmation = user_input.lower()

            if confirmation in ["yes", "y", "confirm"]:

                task_id = pending_delete_task_id

                try:

                    result = db_delete_task(task_id)

                    if result.get("success"):

                        response = (
                            f"Task {task_id} has been "
                            "deleted successfully."
                        )

                    else:

                        response = (
                            f"Could not delete task {task_id}. "
                            f"{result.get('message', '')}"
                        )

                except Exception:

                    response = (
                        f"Deletion of task {task_id} failed. "
                        "Please try again."
                    )

                print("\nAssistant:", response)

                # Update Supervisor conversation history.
                supervisor_graph.update_state(
                    config,
                    {
                        "messages": [
                            HumanMessage(content=user_input),
                            AIMessage(content=response),
                        ]
                    },
                )

                pending_delete_task_id = None

            elif confirmation in ["no", "n", "cancel"]:

                response = "Deletion cancelled."

                print("\nAssistant:", response)

                supervisor_graph.update_state(
                    config,
                    {
                        "messages": [
                            HumanMessage(content=user_input),
                            AIMessage(content=response),
                        ]
                    },
                )

                pending_delete_task_id = None

            else:

                print(
                    f"\nAssistant: Please answer yes or no. "
                    f"Do you want to delete task "
                    f"{pending_delete_task_id}?"
                )

            continue

        # ==================================================
        # 3.2 GET EXISTING CONVERSATION STATE
        # ==================================================

        previous_state = supervisor_graph.get_state(config)

        previous_messages = (
            previous_state.values.get("messages", [])
            if previous_state.values
            else []
        )

        previous_message_count = len(previous_messages)

        # ==================================================
        # 3.3 INVOKE SUPERVISOR GRAPH
        # ==================================================

        try:

            result = supervisor_graph.invoke(
                {
                    "messages": [
                        HumanMessage(content=user_input)
                    ]
                },
                config=config,
            )

            # Get messages generated during this request.
            new_messages = result["messages"][
                previous_message_count:
            ]

            # ==================================================
            # 3.4 CHECK FOR DELETION REQUEST
            # ==================================================

            pending_id = extract_pending_deletion(
                result.get("specialist_result", {})
            )

            if pending_id is not None:
                pending_delete_task_id = int(pending_id)

            # ==================================================
            # 3.5 DISPLAY FINAL ASSISTANT RESPONSE
            # ==================================================

            final_response = get_final_response(new_messages)

            if final_response:

                print("\nAssistant:", final_response)

            else:

                print(
                    "\nAssistant: I couldn't generate a final "
                    "response. Please try again."
                )

            if pending_delete_task_id is not None:

                print(
                    f"\nDo you confirm deletion of task "
                    f"{pending_delete_task_id}? "
                    "Please answer yes or no."
                )

            print()

        except Exception:

            print(
                "\nAssistant: Something went wrong while "
                "processing your request. Please try again.\n"
            )

    print("Application closed.")


# ============================================================
# 4. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_application()
