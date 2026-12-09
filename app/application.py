
from langchain_core.messages import HumanMessage, AIMessage

from app.agent.supervisor import supervisor_graph
from app.agent.memory_manager import process_user_message

from app.database.operations import delete_task as db_delete_task

from app.database.conversation_operations import (
    get_conversation,
    update_conversation_title,
    touch_conversation,
    set_pending_delete_task,
    get_pending_delete_task,
    clear_pending_delete_task,
)

from app.database.memory_operations import (
    create_memory,
    get_memories,
    delete_memory,
)


def build_graph_config(conversation_id):
    """Use the conversation ID as the persistent LangGraph thread ID."""
    return {
        "configurable": {
            "thread_id": conversation_id
        },
        "recursion_limit": 25,
    }


def update_title_from_first_message(conversation_id, messages):
    """Set the title from the first user message, only once."""

    conversation = get_conversation(conversation_id)

    if conversation is None:
        return

    if conversation["title"] != "New conversation":
        return

    first_user_message = next(
        (
            message.content
            for message in messages
            if isinstance(message, HumanMessage)
            and isinstance(message.content, str)
            and message.content.strip()
        ),
        None,
    )

    if not first_user_message:
        return

    title = first_user_message.strip()

    if len(title) > 50:
        title = title[:47].rstrip() + "..."

    update_conversation_title(conversation_id, title)


def record_local_exchange(
    config,
    conversation_id,
    user_input,
    assistant_response,
):
    """
    Record application-handled messages in the same graph history.

    Used for memory commands and deletion confirmations.
    """

    supervisor_graph.update_state(
        config,
        {
            "messages": [
                HumanMessage(content=user_input),
                AIMessage(content=assistant_response),
            ]
        },
    )

    state = supervisor_graph.get_state(config)

    messages = (
        state.values.get("messages", [])
        if state.values
        else []
    )

    update_title_from_first_message(
        conversation_id,
        messages,
    )

    touch_conversation(conversation_id)


def extract_pending_deletion(specialist_result):
    """Extract the task ID returned by the delete confirmation tool."""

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


def get_final_response(messages):
    """Return the final assistant message without Qwen thinking content."""

    for message in reversed(messages):
        if (
            isinstance(message, AIMessage)
            and not message.tool_calls
            and message.content
        ):
            content = message.content.strip()

            if "</think>" in content:
                content = content.rsplit("</think>", 1)[-1].strip()

            content = content.replace("<think>", "").strip()

            if content:
                return content

    return None


def handle_memory_command(
    user_input,
    config,
    conversation_id,
):
    """
    Handle the existing explicit memory commands.

    Returns None when the input is not a memory command.
    Otherwise returns a result dictionary.
    """

    normalized_input = user_input.strip().casefold()

    # --------------------------------------------------------
    # SAVE MEMORY
    # --------------------------------------------------------

    remember_prefix = "remember that "

    if normalized_input.startswith(remember_prefix):
        memory_text = user_input.strip()[
            len(remember_prefix):
        ].strip()

        if not memory_text:
            response = (
                "Please provide what you want me to remember. "
                "Example: Remember that I prefer simple project architecture."
            )
            result = None
        else:
            try:
                result = create_memory(
                    memory_text=memory_text,
                    memory_type="explicit",
                    source_conversation_id=conversation_id,
                )

                if result.get("success"):
                    response = (
                        f"I've saved that as memory ID "
                        f"{result.get('memory_id')}."
                    )
                else:
                    response = (
                        "I couldn't save that memory. "
                        f"{result.get('message', '')}"
                    )

            except Exception:
                response = (
                    "I couldn't save that memory. Please try again."
                )
                result = None

        record_local_exchange(
            config,
            conversation_id,
            user_input,
            response,
        )

        return {
            "handled": True,
            "kind": "memory",
            "response": response,
            "memories": [],
            "memory_saved": bool(
                isinstance(result, dict)
                and result.get("success")
            ),
        }

    # --------------------------------------------------------
    # LIST MEMORIES
    # --------------------------------------------------------

    memory_list_commands = {
        "what do you remember about me?",
        "what do you remember about me",
        "show my memories",
        "list my memories",
        "show memories",
        "list memories",
    }

    if normalized_input in memory_list_commands:
        try:
            memories = get_memories()

            if memories:
                response = (
                    f"I found {len(memories)} saved memories. "
                    "Here they are."
                )
            else:
                response = "I don't have any saved memories yet."

        except Exception:
            memories = []
            response = (
                "I couldn't retrieve your saved memories. Please try again."
            )

        record_local_exchange(
            config,
            conversation_id,
            user_input,
            response,
        )

        return {
            "handled": True,
            "kind": "memory_list",
            "response": response,
            "memories": memories,
            "memory_saved": False,
        }

    # --------------------------------------------------------
    # DELETE MEMORY
    # --------------------------------------------------------

    forget_prefix = "forget memory "

    if normalized_input.startswith(forget_prefix):
        memory_id_text = user_input.strip()[
            len(forget_prefix):
        ].strip()

        if not memory_id_text.isdigit():
            response = (
                "Please provide a valid memory ID. "
                "Example: Forget memory 4."
            )
        else:
            memory_id = int(memory_id_text)

            try:
                deleted = delete_memory(memory_id)

                if deleted:
                    response = (
                        f"Memory {memory_id} was deleted successfully."
                    )
                else:
                    response = (
                        f"I couldn't find memory {memory_id}."
                    )

            except Exception:
                response = (
                    "I couldn't delete that memory. Please try again."
                )

        record_local_exchange(
            config,
            conversation_id,
            user_input,
            response,
        )

        return {
            "handled": True,
            "kind": "memory",
            "response": response,
            "memories": [],
            "memory_saved": False,
        }

    return None


def handle_pending_deletion(
    user_input,
    config,
    conversation_id,
    task_id,
):
    """Process a persisted task-deletion confirmation."""

    confirmation = user_input.strip().casefold()

    # --------------------------------------------------------
    # CONFIRM
    # --------------------------------------------------------

    if confirmation in {"yes", "y", "confirm"}:
        try:
            result = db_delete_task(task_id)

            if result.get("success"):
                response = (
                    f"Task {task_id} has been deleted successfully."
                )
            else:
                response = (
                    f"Could not delete task {task_id}. "
                    f"{result.get('message', '')}"
                )

        except Exception:
            response = (
                f"Deletion of task {task_id} failed. Please try again."
            )

        try:
            clear_pending_delete_task(conversation_id)
        except Exception:
            response += (
                "\nWarning: The pending confirmation could not "
                "be cleared from the database."
            )

        record_local_exchange(
            config,
            conversation_id,
            user_input,
            response,
        )

        return {
            "handled": True,
            "kind": "deletion",
            "response": response,
            "memories": [],
            "memory_saved": False,
        }

    # --------------------------------------------------------
    # CANCEL
    # --------------------------------------------------------

    if confirmation in {"no", "n", "cancel"}:
        response = "Deletion cancelled."

        try:
            clear_pending_delete_task(conversation_id)
        except Exception:
            response += (
                "\nWarning: The pending confirmation could not "
                "be cleared from the database."
            )

        record_local_exchange(
            config,
            conversation_id,
            user_input,
            response,
        )

        return {
            "handled": True,
            "kind": "deletion",
            "response": response,
            "memories": [],
            "memory_saved": False,
        }

    # --------------------------------------------------------
    # INVALID CONFIRMATION
    # --------------------------------------------------------

    response = (
        f"Please answer yes or no. "
        f"Do you want to delete task {task_id}?"
    )

    record_local_exchange(
        config,
        conversation_id,
        user_input,
        response,
    )

    return {
        "handled": True,
        "kind": "deletion",
        "response": response,
        "memories": [],
        "memory_saved": False,
    }


def get_conversation_messages(conversation_id):
    """Load the persisted chat messages from the graph checkpoint."""

    config = build_graph_config(conversation_id)
    state = supervisor_graph.get_state(config)

    if not state.values:
        return []

    return state.values.get("messages", [])


def process_message(conversation_id, user_input):
    """
    Shared application workflow for CLI and Streamlit.

    Processing order:
    1. Check pending task deletion.
    2. Handle explicit memory commands.
    3. Invoke the existing Supervisor graph.
    4. Persist any new deletion confirmation.
    5. Extract long-term memories.
    """

    user_input = user_input.strip()

    if not user_input:
        return {
            "success": False,
            "response": "Please enter a message.",
            "kind": "error",
            "memories": [],
            "memory_saved": False,
            "pending_delete_task_id": None,
        }

    config = build_graph_config(conversation_id)

    # --------------------------------------------------------
    # 1. PENDING DELETION HAS PRIORITY
    # --------------------------------------------------------

    pending_task_id = get_pending_delete_task(conversation_id)

    if pending_task_id is not None:
        result = handle_pending_deletion(
            user_input,
            config,
            conversation_id,
            pending_task_id,
        )

        result.update({
            "success": True,
            "pending_delete_task_id": get_pending_delete_task(
                conversation_id
            ),
        })

        return result

    # --------------------------------------------------------
    # 2. EXPLICIT MEMORY COMMANDS
    # --------------------------------------------------------

    memory_result = handle_memory_command(
        user_input,
        config,
        conversation_id,
    )

    if memory_result is not None:
        memory_result.update({
            "success": True,
            "pending_delete_task_id": None,
        })

        return memory_result

    # --------------------------------------------------------
    # 3. INVOKE THE EXISTING SUPERVISOR
    # --------------------------------------------------------

    previous_state = supervisor_graph.get_state(config)

    previous_messages = (
        previous_state.values.get("messages", [])
        if previous_state.values
        else []
    )

    previous_message_count = len(previous_messages)

    result = supervisor_graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config,
    )

    messages = result.get("messages", [])

    update_title_from_first_message(
        conversation_id,
        messages,
    )

    touch_conversation(conversation_id)

    new_messages = messages[previous_message_count:]

    response = get_final_response(new_messages)

    if not response:
        response = (
            "I couldn't generate a final response. Please try again."
        )

    # --------------------------------------------------------
    # 4. SAVE PENDING DELETION REQUEST
    # --------------------------------------------------------

    pending_id = extract_pending_deletion(
        result.get("specialist_result", {})
    )

    if pending_id is not None:
        try:
            pending_id = int(pending_id)

            saved = set_pending_delete_task(
                conversation_id,
                pending_id,
            )

            if not saved:
                response += (
                    "\nWarning: The deletion request could not "
                    "be saved because the conversation was not found."
                )

        except (TypeError, ValueError):
            response += (
                "\nWarning: The deletion request contained "
                "an invalid task ID."
            )

    # Read pending state from MySQL.
    pending_task_id = get_pending_delete_task(conversation_id)

    # --------------------------------------------------------
    # 5. AUTOMATIC LONG-TERM MEMORY EXTRACTION
    # --------------------------------------------------------

    memory_saved = False

    try:
        memory_result = process_user_message(
            user_message=user_input,
            conversation_id=conversation_id,
        )

        memory_saved = bool(
            memory_result.get("saved", [])
        )

    except Exception:
        # Memory failure must not interrupt task operations.
        memory_saved = False

    return {
        "success": True,
        "kind": "chat",
        "response": response,
        "memories": [],
        "memory_saved": memory_saved,
        "pending_delete_task_id": pending_task_id,
    }
