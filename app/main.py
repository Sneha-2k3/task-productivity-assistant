
from app.application import process_message
from app.database.conversation_operations import (
    create_conversation,
    get_conversations,
    get_conversation,
)


def select_conversation():
    """Select an existing conversation or create a new one."""

    conversations = get_conversations()

    print("\n======================================")
    print("      TASK PRODUCTIVITY ASSISTANT")
    print("======================================")

    if conversations:
        print("\nYour conversations:")

        for index, conversation in enumerate(conversations, start=1):
            print(
                f"{index}. {conversation['title']} "
                f"(Last active: {conversation['updated_at']})"
            )

        print("N. Start a new conversation")

        while True:
            choice = input(
                "\nSelect a conversation or enter N: "
            ).strip()

            if choice.casefold() == "n":
                created = create_conversation()
                print("\nStarted a new conversation.")
                return created["conversation_id"]

            if choice.isdigit():
                selected_index = int(choice) - 1

                if 0 <= selected_index < len(conversations):
                    conversation_id = conversations[
                        selected_index
                    ]["conversation_id"]

                    selected = get_conversation(conversation_id)

                    if selected is not None:
                        print(f"\nResuming: {selected['title']}")
                        return conversation_id

            print("Invalid selection. Please choose a listed number or N.")

    created = create_conversation()

    print("\nNo previous conversations found.")
    print("Started your first conversation.")

    return created["conversation_id"]


def run_application():
    conversation_id = select_conversation()

    print("\nType 'exit' to quit.")
    print("Memory commands:")
    print("  Remember that ...")
    print("  What do you remember about me?")
    print("  Forget memory <ID>\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.casefold() == "exit":
            print("\nAssistant: Goodbye!")
            break

        if not user_input:
            continue

        try:
            result = process_message(
                conversation_id=conversation_id,
                user_input=user_input,
            )

            print("\nAssistant:", result["response"])

            if result.get("kind") == "memory_list":
                memories = result.get("memories", [])

                for memory in memories:
                    print("\n" + "-" * 40)
                    print(f"Memory ID: {memory['memory_id']}")
                    print(f"Type: {memory['memory_type']}")
                    print(f"Memory: {memory['memory_text']}")

            if result.get("memory_saved"):
                print(
                    "\nMemory: Saved a useful detail "
                    "for future conversations."
                )

            pending_id = result.get("pending_delete_task_id")

            if pending_id is not None:
                print(
                    f"\nDo you confirm deletion of task {pending_id}? "
                    "Please answer yes or no."
                )

            print()

        except Exception as error:
            print(
                "\nAssistant: Something went wrong while "
                "processing your request. Please try again."
            )
            print(f"Details: {error}\n")

    print("Application closed.")


if __name__ == "__main__":
    run_application()
