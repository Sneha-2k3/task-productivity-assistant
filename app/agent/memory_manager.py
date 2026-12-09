
import re

from pydantic import BaseModel, Field

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
)

from langchain_ollama import ChatOllama

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL

from app.database.memory_operations import (
    create_memory,
    get_memories,
)


# ============================================================
# 1. MEMORY EXTRACTION SCHEMA
# ============================================================

class MemoryExtraction(BaseModel):
    memories: list[str] = Field(
        default_factory=list,
        description=(
            "Complete, meaningful, non-repetitive facts, "
            "preferences, goals, or ongoing activities "
            "explicitly stated by the user."
        ),
    )


# ============================================================
# 2. LLM INITIALIZATION
# ============================================================

memory_llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)

memory_extractor = memory_llm.with_structured_output(
    MemoryExtraction,
    method="json_schema",
)


# ============================================================
# 3. MEMORY EXTRACTION PROMPT
# ============================================================

MEMORY_EXTRACTION_PROMPT = """
You are the long-term memory extraction component
of a Task Productivity Assistant.

Your task is to identify useful information about the user
that could improve future conversations.

EXTRACT ONLY:

1. Long-term preferences.
2. Ongoing projects and activities.
3. Learning goals.
4. Technical skills and technologies the user is working with.
5. Stable work-related preferences.
6. Explicitly stated goals and plans.

DO NOT EXTRACT:

1. Ordinary questions asked by the user.
2. Temporary instructions or one-time requests.
3. Information useful only for the current conversation.
4. Facts invented or assumed by the assistant.
5. Passwords, credentials, account identifiers, or secrets.
6. Sensitive personal information such as health conditions,
   religion, political affiliation, sexual orientation,
   or other sensitive personal attributes.
7. Information that is uncertain or unsupported.

IMPORTANT EXTRACTION RULES:

1. Extract only facts explicitly stated by the user.

2. Combine related information into one meaningful memory.

3. Never save individual technology names as separate
   memories when they belong to the same activity.

4. For example, if the user says:

   "I am learning LangGraph and building AI agents
   using Ollama."

   Prefer:

   "Learning LangGraph and building AI agents using Ollama."

   Do not generate separate memories such as:
   - LangGraph
   - Ollama
   - Building AI agents
   - Learning LangGraph

5. Each memory must be a complete, independently
   understandable statement.

6. Do not create multiple memories expressing the
   same underlying fact.

7. Prefer a maximum of three memories per user message.
   Return fewer when appropriate.

8. Existing memories are provided for comparison.
   Do not extract information that is already represented
   by an existing memory.

9. If a new statement adds genuinely new information
   to an existing memory, extract only the additional
   information without repeating the existing fact.

10. Do not infer personal preferences from a single request.

11. If nothing useful or genuinely new is available,
    return an empty list.

Return only the structured memory extraction result.
"""


# ============================================================
# 4. MEMORY EXTRACTION
# ============================================================

def extract_memories(
    user_message,
    existing_memories=None,
):
    """
    Extract useful long-term memories.

    Existing memories are supplied to help the model
    avoid extracting information that is already stored.
    """

    if (
        not isinstance(user_message, str)
        or not user_message.strip()
    ):
        return []

    if existing_memories is None:
        existing_memories = get_memories()

    existing_memory_text = "\n".join(
        f"- {item['memory_text']}"
        for item in existing_memories
    )

    if not existing_memory_text:
        existing_memory_text = "No existing memories."

    response = memory_extractor.invoke(
        [
            SystemMessage(
                content=MEMORY_EXTRACTION_PROMPT
            ),
            HumanMessage(
                content=f"""
EXISTING USER MEMORIES:

{existing_memory_text}


NEW USER MESSAGE:

{user_message}


Extract only meaningful information that is not
already represented in the existing memories.
Combine related information into complete statements.
"""
            ),
        ]
    )

    if not isinstance(response, MemoryExtraction):
        response = MemoryExtraction.model_validate(response)

    return response.memories


# ============================================================
# 5. DUPLICATE CHECK
# ============================================================

def is_duplicate_memory(
    memory_text,
    existing_memories,
):
    """
    Perform an exact normalized duplicate check.

    Semantic duplicate avoidance is handled by the
    extraction prompt using the existing memory list.
    """

    normalized = " ".join(
        memory_text.strip().casefold().split()
    )

    return any(
        " ".join(
            item["memory_text"].strip().casefold().split()
        ) == normalized
        for item in existing_memories
    )


# ============================================================
# 6. RELEVANT MEMORY RETRIEVAL
# ============================================================

STOPWORDS = {
    "the", "a", "an", "is", "am", "are", "was", "were",
    "i", "me", "my", "mine", "you", "your", "we", "our",
    "what", "when", "where", "why", "how", "who",
    "do", "does", "did", "can", "could", "would", "should",
    "will", "shall", "have", "has", "had",
    "and", "or", "but", "if", "then", "than",
    "to", "of", "in", "on", "at", "for", "from", "with",
    "about", "into", "by", "as", "it", "this", "that",
    "please", "suggest", "recommend", "help",
}


def tokenize_text(text):
    """Convert text into meaningful lowercase keywords."""

    words = re.findall(
        r"[a-zA-Z0-9+#.]+",
        text.lower(),
    )

    return {
        word
        for word in words
        if len(word) > 1 and word not in STOPWORDS
    }


def get_relevant_memories(
    user_message,
    limit=3,
):
    """
    Retrieve memories relevant to the current user message.

    Uses lightweight keyword matching.
    No embeddings or vector database are required.
    """

    if (
        not isinstance(user_message, str)
        or not user_message.strip()
    ):
        return []

    query_keywords = tokenize_text(user_message)

    if not query_keywords:
        return []

    existing_memories = get_memories()

    scored_memories = []

    for memory in existing_memories:

        memory_text = memory.get("memory_text", "")

        if not memory_text:
            continue

        memory_keywords = tokenize_text(memory_text)

        matched_keywords = query_keywords.intersection(
            memory_keywords
        )

        score = len(matched_keywords)

        if score > 0:
            scored_memories.append({
                "memory_text": memory_text,
                "score": score,
            })

    # Highest keyword overlap first.
    scored_memories.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return [
        item["memory_text"]
        for item in scored_memories[:limit]
    ]


# ============================================================
# 7. SAVE EXTRACTED MEMORIES
# ============================================================

def save_extracted_memories(
    memories,
    conversation_id=None,
    existing_memories=None,
):
    """Save new memories while avoiding exact duplicates."""

    if existing_memories is None:
        existing_memories = get_memories()

    saved_memories = []
    skipped_memories = []

    for memory_text in memories:

        if not isinstance(memory_text, str):
            continue

        memory_text = memory_text.strip()

        if not memory_text:
            continue

        if is_duplicate_memory(
            memory_text,
            existing_memories,
        ):
            skipped_memories.append(memory_text)
            continue

        result = create_memory(
            memory_text=memory_text,
            memory_type="automatic",
            source_conversation_id=conversation_id,
        )

        if result.get("success"):

            saved_memories.append(result)

            # Include newly saved memories in subsequent
            # duplicate checks within this same operation.
            existing_memories.append({
                "memory_text": memory_text
            })

    return {
        "saved": saved_memories,
        "skipped": skipped_memories,
    }


# ============================================================
# 8. COMPLETE MEMORY EXTRACTION WORKFLOW
# ============================================================

def process_user_message(
    user_message,
    conversation_id=None,
):
    """
    Complete automatic memory workflow:

    1. Retrieve existing memories.
    2. Extract useful new information.
    3. Check for duplicates.
    4. Save new memories.
    """

    if (
        not isinstance(user_message, str)
        or not user_message.strip()
    ):
        return {
            "extracted": [],
            "saved": [],
            "skipped": [],
        }

    # Step 1: Retrieve existing memories.
    existing_memories = get_memories()

    # Step 2: Extract new information using existing memories.
    extracted_memories = extract_memories(
        user_message=user_message,
        existing_memories=existing_memories,
    )

    if not extracted_memories:
        return {
            "extracted": [],
            "saved": [],
            "skipped": [],
        }

    # Step 3 and 4: Check duplicates and save new memories.
    save_result = save_extracted_memories(
        memories=extracted_memories,
        conversation_id=conversation_id,
        existing_memories=existing_memories,
    )

    return {
        "extracted": extracted_memories,
        "saved": save_result["saved"],
        "skipped": save_result["skipped"],
    }
