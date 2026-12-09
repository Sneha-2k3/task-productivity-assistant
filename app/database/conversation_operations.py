
import uuid

from app.database.connection import get_db_connection


# ============================================================
# 1. CREATE CONVERSATION
# ============================================================

def create_conversation(title="New conversation"):
    """Create a conversation and return its ID."""

    conversation_id = str(uuid.uuid4())
    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        query = """
            INSERT INTO conversations (
                conversation_id,
                title
            )
            VALUES (%s, %s)
        """

        cursor.execute(query, (conversation_id, title))
        connection.commit()

        return {
            "success": True,
            "conversation_id": conversation_id,
            "title": title
        }

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()


# ============================================================
# 2. GET ALL CONVERSATIONS
# ============================================================

def get_conversations():
    """Return all conversations, newest activity first."""

    connection = get_db_connection()

    try:
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT
                conversation_id,
                title,
                created_at,
                updated_at
            FROM conversations
            ORDER BY updated_at DESC
        """

        cursor.execute(query)

        return cursor.fetchall()

    finally:
        cursor.close()
        connection.close()


# ============================================================
# 3. GET ONE CONVERSATION
# ============================================================

def get_conversation(conversation_id):
    """Retrieve one conversation using its ID."""

    connection = get_db_connection()

    try:
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT *
            FROM conversations
            WHERE conversation_id = %s
        """

        cursor.execute(query, (conversation_id,))

        return cursor.fetchone()

    finally:
        cursor.close()
        connection.close()


# ============================================================
# 4. UPDATE CONVERSATION TITLE
# ============================================================

def update_conversation_title(conversation_id, title):
    """Update the title of an existing conversation."""

    title = title.strip()[:50]

    if not title:
        return False

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        query = """
            UPDATE conversations
            SET title = %s
            WHERE conversation_id = %s
        """

        cursor.execute(query, (title, conversation_id))
        connection.commit()

        return cursor.rowcount > 0

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()


# ============================================================
# 5. UPDATE LAST USED TIME
# ============================================================

def touch_conversation(conversation_id):
    """Update the last-used timestamp."""

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        query = """
            UPDATE conversations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE conversation_id = %s
        """

        cursor.execute(query, (conversation_id,))
        connection.commit()

        return cursor.rowcount > 0

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()


# ============================================================
# 6. SAVE PENDING TASK DELETION
# ============================================================

def set_pending_delete_task(conversation_id, task_id):
    """Save the task ID awaiting deletion confirmation."""

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        query = """
            UPDATE conversations
            SET pending_delete_task_id = %s
            WHERE conversation_id = %s
        """

        cursor.execute(query, (task_id, conversation_id))

        if cursor.rowcount == 0:

            cursor.execute(
                """
                SELECT conversation_id
                FROM conversations
                WHERE conversation_id = %s
                """,
                (conversation_id,)
            )

            conversation_exists = cursor.fetchone() is not None

            if not conversation_exists:
                connection.rollback()
                return False

        connection.commit()

        return True

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()


# ============================================================
# 7. GET PENDING TASK DELETION
# ============================================================

def get_pending_delete_task(conversation_id):
    """Retrieve the task ID awaiting deletion confirmation."""

    connection = get_db_connection()

    try:
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT pending_delete_task_id
            FROM conversations
            WHERE conversation_id = %s
        """

        cursor.execute(query, (conversation_id,))
        result = cursor.fetchone()

        if result is None:
            return None

        return result["pending_delete_task_id"]

    finally:
        cursor.close()
        connection.close()


# ============================================================
# 8. CLEAR PENDING TASK DELETION
# ============================================================

def clear_pending_delete_task(conversation_id):
    """Clear the pending deletion task ID."""

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        query = """
            UPDATE conversations
            SET pending_delete_task_id = NULL
            WHERE conversation_id = %s
        """

        cursor.execute(query, (conversation_id,))

        if cursor.rowcount == 0:

            cursor.execute(
                """
                SELECT conversation_id
                FROM conversations
                WHERE conversation_id = %s
                """,
                (conversation_id,)
            )

            conversation_exists = cursor.fetchone() is not None

            if not conversation_exists:
                connection.rollback()
                return False

        connection.commit()

        return True

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()


# ============================================================
# 9. DELETE CONVERSATION AND ITS CHECKPOINTS
# ============================================================

def delete_conversation(conversation_id):
    """
    Delete a conversation and its LangGraph checkpoint data.

    Tasks and long-term memories are not deleted.
    """

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        # Delete checkpoint writes.
        cursor.execute(
            """
            DELETE FROM checkpoint_writes
            WHERE thread_id = %s
            """,
            (conversation_id,)
        )

        # Delete checkpoint blobs.
        cursor.execute(
            """
            DELETE FROM checkpoint_blobs
            WHERE thread_id = %s
            """,
            (conversation_id,)
        )

        # Delete checkpoint records.
        cursor.execute(
            """
            DELETE FROM checkpoints
            WHERE thread_id = %s
            """,
            (conversation_id,)
        )

        # Delete conversation metadata.
        cursor.execute(
            """
            DELETE FROM conversations
            WHERE conversation_id = %s
            """,
            (conversation_id,)
        )

        deleted = cursor.rowcount > 0

        connection.commit()

        return deleted

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()
