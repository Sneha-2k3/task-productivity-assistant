from app.database.connection import get_db_connection


def create_memory(
    memory_text,
    memory_type="automatic",
    source_conversation_id=None,
):
    """Save a new long-term memory."""

    memory_text = memory_text.strip()

    if not memory_text:
        raise ValueError("Memory text cannot be empty.")

    if memory_type not in ("automatic", "explicit"):
        raise ValueError(
            "Memory type must be automatic or explicit."
        )

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        query = """
            INSERT INTO memories (
                memory_text,
                memory_type,
                source_conversation_id
            )
            VALUES (%s, %s, %s)
        """

        cursor.execute(
            query,
            (
                memory_text,
                memory_type,
                source_conversation_id,
            ),
        )

        connection.commit()

        return {
            "success": True,
            "memory_id": cursor.lastrowid,
            "memory_text": memory_text,
            "memory_type": memory_type,
        }

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()


def get_memories():
    """Retrieve all saved memories."""

    connection = get_db_connection()

    try:
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT
                memory_id,
                memory_text,
                memory_type,
                source_conversation_id,
                created_at,
                updated_at
            FROM memories
            ORDER BY updated_at DESC
        """

        cursor.execute(query)

        return cursor.fetchall()

    finally:
        cursor.close()
        connection.close()


def get_memory(memory_id):
    """Retrieve one memory using its ID."""

    connection = get_db_connection()

    try:
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT *
            FROM memories
            WHERE memory_id = %s
        """

        cursor.execute(query, (memory_id,))

        return cursor.fetchone()

    finally:
        cursor.close()
        connection.close()


def update_memory(memory_id, memory_text):
    """Update the content of an existing memory."""

    memory_text = memory_text.strip()

    if not memory_text:
        raise ValueError("Memory text cannot be empty.")

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        query = """
            UPDATE memories
            SET memory_text = %s
            WHERE memory_id = %s
        """

        cursor.execute(
            query,
            (memory_text, memory_id),
        )

        connection.commit()

        return cursor.rowcount > 0

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()


def delete_memory(memory_id):
    """Delete a memory using its ID."""

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        query = """
            DELETE FROM memories
            WHERE memory_id = %s
        """

        cursor.execute(query, (memory_id,))
        connection.commit()

        return cursor.rowcount > 0

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()