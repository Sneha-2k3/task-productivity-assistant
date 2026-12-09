
import streamlit as st

from langchain_core.messages import HumanMessage, AIMessage

from app.application import (
    process_message,
    get_conversation_messages,
)

from app.database.conversation_operations import (
    create_conversation,
    get_conversations,
    delete_conversation,
)

from app.database.memory_operations import get_memories

from app.config import APP_NAME


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="✓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>

        .stApp {
            background-color: #f7f8fc;
        }

        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e7eaf0;
        }

        .brand-title {
            font-size: 1.5rem;
            font-weight: 750;
            color: #172033;
            margin-bottom: 0.15rem;
        }

        .brand-caption {
            color: #7b8495;
            font-size: 0.85rem;
        }

        .workspace-title {
            font-size: 1.8rem;
            font-weight: 750;
            color: #172033;
            margin-bottom: 0.2rem;
        }

        .workspace-caption {
            color: #7b8495;
            font-size: 0.9rem;
            margin-bottom: 1.5rem;
        }

        .section-label {
            color: #8490a2;
            font-size: 0.72rem;
            font-weight: 750;
            letter-spacing: 0.09em;
            margin-top: 1.2rem;
            margin-bottom: 0.5rem;
        }

        .stChatMessage {
            border: 1px solid #e9ecf2;
            border-radius: 14px;
            background-color: #ffffff;
            padding: 0.5rem 0.75rem;
        }

        .stChatInput textarea {
            border-radius: 12px;
        }

        div[data-testid="stMetric"] {
            background: white;
            border: 1px solid #e9ecf2;
            border-radius: 12px;
            padding: 14px;
        }

        #MainMenu {
            visibility: hidden;
        }

        footer {
            visibility: hidden;
        }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. SESSION STATE
# ============================================================

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

if "active_page" not in st.session_state:
    st.session_state.active_page = "Chat"

if "delete_confirmation_id" not in st.session_state:
    st.session_state.delete_confirmation_id = None

if "transient_error" not in st.session_state:
    st.session_state.transient_error = None


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def navigate(page):
    """Switch the main workspace page."""

    st.session_state.active_page = page
    st.rerun()


def start_new_conversation():
    """Create and select a new conversation."""

    result = create_conversation()

    st.session_state.conversation_id = result["conversation_id"]
    st.session_state.active_page = "Chat"
    st.session_state.delete_confirmation_id = None
    st.session_state.transient_error = None

    st.rerun()


def open_conversation(conversation_id):
    """Open an existing conversation."""

    st.session_state.conversation_id = conversation_id
    st.session_state.active_page = "Chat"
    st.session_state.delete_confirmation_id = None
    st.session_state.transient_error = None

    st.rerun()


def message_to_text(content):
    """Convert LangChain message content into displayable text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for item in content:

            if isinstance(item, dict):

                text = item.get("text")

                if text:
                    parts.append(text)

            else:
                parts.append(str(item))

        return "\n".join(parts)

    return str(content)


def load_display_messages(conversation_id):
    """
    Load persisted messages from LangGraph checkpoints.

    Internal tool calls and tool outputs are not displayed.
    """

    messages = get_conversation_messages(conversation_id)

    display_messages = []

    for message in messages:

        if isinstance(message, HumanMessage):

            display_messages.append({
                "role": "user",
                "content": message_to_text(message.content),
            })

        elif isinstance(message, AIMessage):

            if message.tool_calls:
                continue

            content = message_to_text(message.content).strip()

            if content:

                display_messages.append({
                    "role": "assistant",
                    "content": content,
                })

    return display_messages


def render_memories(memories):
    """Display saved long-term memories."""

    if not memories:
        st.info("No saved memories yet.")
        return

    for memory in memories:

        with st.container(border=True):

            st.markdown(
                f"**Memory {memory['memory_id']}**"
            )

            st.caption(
                f"Type: {memory['memory_type']}"
            )

            st.write(memory["memory_text"])


def remove_conversation(conversation_id):
    """Delete a conversation after confirmation."""

    try:

        deleted = delete_conversation(conversation_id)

        if not deleted:

            st.error("This conversation could not be found.")
            return False

        # Clear the active conversation if it was deleted.
        if st.session_state.conversation_id == conversation_id:

            st.session_state.conversation_id = None

        st.session_state.delete_confirmation_id = None
        st.session_state.transient_error = None

        return True

    except Exception as error:

        st.error(
            f"Could not delete conversation: {error}"
        )

        return False


# ============================================================
# 5. LEFT NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="brand-title">✓ Task Assistant</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="brand-caption">'
        'Your personal productivity workspace'
        '</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    # --------------------------------------------------------
    # NEW CONVERSATION
    # --------------------------------------------------------

    if st.button(
        "＋  New conversation",
        use_container_width=True,
        type="primary",
    ):

        try:
            start_new_conversation()

        except Exception as error:

            st.error(
                f"Could not create conversation: {error}"
            )

    # --------------------------------------------------------
    # MAIN NAVIGATION
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">WORKSPACE</div>',
        unsafe_allow_html=True,
    )

    if st.button(
        "💬  Chat",
        use_container_width=True,
        type=(
            "secondary"
            if st.session_state.active_page == "Chat"
            else "tertiary"
        ),
    ):
        navigate("Chat")

    if st.button(
        "🗂️  Conversations",
        use_container_width=True,
        type=(
            "secondary"
            if st.session_state.active_page == "Conversations"
            else "tertiary"
        ),
    ):
        navigate("Conversations")

    if st.button(
        "🧠  Memory",
        use_container_width=True,
        type=(
            "secondary"
            if st.session_state.active_page == "Memory"
            else "tertiary"
        ),
    ):
        navigate("Memory")

    st.divider()

    # --------------------------------------------------------
    # RECENT CONVERSATIONS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">RECENT CONVERSATIONS</div>',
        unsafe_allow_html=True,
    )

    try:

        conversations = get_conversations()

        if not conversations:
            st.caption("No conversations yet.")

        for conversation in conversations[:5]:

            conversation_id = conversation["conversation_id"]
            title = conversation["title"]

            selected = (
                conversation_id
                == st.session_state.conversation_id
            )

            label = (
                f"●  {title}"
                if selected
                else f"   {title}"
            )

            if st.button(
                label,
                key=f"recent_{conversation_id}",
                use_container_width=True,
                type="secondary" if selected else "tertiary",
            ):

                open_conversation(conversation_id)

    except Exception as error:

        st.caption(
            f"Unable to load conversations: {error}"
        )

    st.divider()

    st.caption(
        "LangGraph  ·  Ollama  ·  MySQL"
    )


# ============================================================
# 6. MAIN WORKSPACE HEADER
# ============================================================

st.markdown(
    f'<div class="workspace-title">{APP_NAME}</div>',
    unsafe_allow_html=True,
)

page = st.session_state.active_page


# ============================================================
# 7. CHAT WORKSPACE
# ============================================================

if page == "Chat":

    try:

        conversations = get_conversations()

        current_conversation = next(
            (
                item
                for item in conversations
                if item["conversation_id"]
                == st.session_state.conversation_id
            ),
            None,
        )

    except Exception as error:

        st.error(
            f"Could not load conversations: {error}"
        )

        st.stop()

    # --------------------------------------------------------
    # WELCOME SCREEN
    # --------------------------------------------------------

    if current_conversation is None:

        st.markdown(
            '<div class="workspace-caption">'
            'Your personal productivity workspace'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown("## Welcome!")

        st.write(
            "I'm ready to help you organise and manage your tasks."
        )

        st.write(
            "Start a new conversation to begin working "
            "with your assistant."
        )

        with st.container(border=True):

            st.markdown("### Things you can ask me")

            st.markdown(
                """
                - Create a high-priority task due tomorrow.
                - Show all pending tasks.
                - Update a task's priority or status.
                - What is my current task summary?
                - Remember that I prefer simple project architecture.
                """
            )

        if st.button(
            "＋ Start a conversation",
            type="primary",
        ):
            start_new_conversation()

    # --------------------------------------------------------
    # ACTIVE CONVERSATION
    # --------------------------------------------------------

    else:

        st.markdown(
            f'<div class="workspace-caption">'
            f'{current_conversation["title"]}'
            f'</div>',
            unsafe_allow_html=True,
        )

        try:

            chat_messages = load_display_messages(
                st.session_state.conversation_id
            )

            if not chat_messages:

                st.markdown(
                    "### How can I help you today?"
                )

                st.caption(
                    "Create tasks, review your pending work, "
                    "or manage existing tasks."
                )

                with st.container(border=True):

                    st.markdown("**Try asking:**")

                    st.markdown(
                        """
                        - Create a task to learn LangGraph.
                        - Show all pending tasks.
                        - What is my current task summary?
                        """
                    )

            else:

                for message in chat_messages:

                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])

        except Exception as error:

            st.error(
                f"Could not restore conversation history: {error}"
            )

            st.stop()

        # ----------------------------------------------------
        # ERROR DISPLAY
        # ----------------------------------------------------

        if st.session_state.transient_error:

            st.error(
                st.session_state.transient_error
            )

            st.session_state.transient_error = None

        # ----------------------------------------------------
        # CHAT INPUT
        # ----------------------------------------------------

        user_input = st.chat_input(
            "Ask me to manage your tasks..."
        )

        if user_input:

            try:

                with st.spinner("Working on your request..."):

                    result = process_message(
                        conversation_id=st.session_state.conversation_id,
                        user_input=user_input,
                    )

                if result.get("success"):

                    st.rerun()

                else:

                    st.session_state.transient_error = result.get(
                        "response",
                        "Unable to process your message.",
                    )

                    st.rerun()

            except Exception as error:

                st.session_state.transient_error = (
                    f"Something went wrong: {error}"
                )

                st.rerun()


# ============================================================
# 8. CONVERSATION MANAGEMENT WORKSPACE
# ============================================================

elif page == "Conversations":

    st.markdown(
        '<div class="workspace-caption">'
        'Open or manage your saved conversations.'
        '</div>',
        unsafe_allow_html=True,
    )

    if st.button(
        "＋ New conversation",
        type="primary",
    ):
        start_new_conversation()

    st.markdown("### Your conversations")

    try:

        conversations = get_conversations()

        if not conversations:

            st.info(
                "You haven't started any conversations yet."
            )

        for conversation in conversations:

            conversation_id = conversation["conversation_id"]

            with st.container(border=True):

                col1, col2 = st.columns([5, 1.5])

                with col1:

                    st.markdown(
                        f"**{conversation['title']}**"
                    )

                    st.caption(
                        f"Last active: {conversation['updated_at']}"
                    )

                    if (
                        conversation_id
                        == st.session_state.conversation_id
                    ):
                        st.caption("Currently open")

                with col2:

                    if st.button(
                        "Open",
                        key=f"open_{conversation_id}",
                        use_container_width=True,
                    ):
                        open_conversation(conversation_id)

                    if st.button(
                        "Delete",
                        key=f"delete_{conversation_id}",
                        use_container_width=True,
                    ):

                        st.session_state.delete_confirmation_id = (
                            conversation_id
                        )

                        st.rerun()

                # ------------------------------------------------
                # DELETE CONFIRMATION
                # ------------------------------------------------

                if (
                    st.session_state.delete_confirmation_id
                    == conversation_id
                ):

                    st.warning(
                        f"Delete '{conversation['title']}'? "
                        "Its conversation history and graph checkpoints "
                        "will be permanently removed. Tasks and saved "
                        "memories will remain."
                    )

                    confirm_col, cancel_col = st.columns(2)

                    with confirm_col:

                        if st.button(
                            "Yes, delete",
                            key=f"confirm_{conversation_id}",
                            type="primary",
                            use_container_width=True,
                        ):

                            if remove_conversation(conversation_id):
                                st.rerun()

                    with cancel_col:

                        if st.button(
                            "Cancel",
                            key=f"cancel_{conversation_id}",
                            use_container_width=True,
                        ):

                            st.session_state.delete_confirmation_id = None

                            st.rerun()

    except Exception as error:

        st.error(
            f"Could not load conversations: {error}"
        )


# ============================================================
# 9. LONG-TERM MEMORY WORKSPACE
# ============================================================

elif page == "Memory":

    st.markdown(
        '<div class="workspace-caption">'
        'Your saved preferences, project details and useful information.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Long-term memory")

    try:

        memories = get_memories()

        automatic_count = sum(
            1
            for item in memories
            if item["memory_type"] == "automatic"
        )

        explicit_count = sum(
            1
            for item in memories
            if item["memory_type"] == "explicit"
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total memories",
                len(memories),
            )

        with col2:
            st.metric(
                "Automatic",
                automatic_count,
            )

        with col3:
            st.metric(
                "Explicit",
                explicit_count,
            )

        st.divider()

        render_memories(memories)

    except Exception as error:

        st.error(
            f"Could not retrieve memories: {error}"
        )
