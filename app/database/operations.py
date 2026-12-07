from app.database.connection import get_db_connection


def add_task(
    title: str,
    description: str = None,
    priority: str = "Medium",
    due_date: str = None
):
    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        query = """
            INSERT INTO tasks
            (title, description, priority, due_date)
            VALUES (%s, %s, %s, %s)
        """

        values = (
            title,
            description,
            priority,
            due_date
        )

        cursor.execute(query, values)
        connection.commit()

        return {
            "success": True,
            "task_id": cursor.lastrowid,
            "message": "Task created successfully."
        }

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()


#Retrieve tasks with optional filtering by status and priority

def get_tasks(
    status: str = None,
    priority: str = None,
    task_id: int = None,
    title: str = None,
):
    """
    Retrieve tasks with optional filters:
    task ID, title, status, and priority.
    """

    connection = get_db_connection()

    try:
        cursor = connection.cursor(dictionary=True)  #Without dictionary=True, database results are generally returned as tuples.

        query = "SELECT * FROM tasks WHERE 1=1"
        values = []

        if task_id is not None:
            query += " AND task_id = %s"
            values.append(task_id)

        if title:
            query += " AND LOWER(title) LIKE LOWER(%s)"
            values.append(f"%{title.strip()}%")

        if status:
            query += " AND status = %s"
            values.append(status)

        if priority:
            query += " AND priority = %s"
            values.append(priority)

        query += " ORDER BY created_at DESC"

        cursor.execute(query, tuple(values))

        return cursor.fetchall()

    finally:
        cursor.close()
        connection.close()

#Update
def update_task(
    task_id: int,
    title: str = None,
    description: str = None,
    priority: str = None,
    due_date: str = None,
    status: str = None
):
    fields = {
        "title": title,
        "description": description,
        "priority": priority,
        "due_date": due_date,
        "status": status
    }

    updates = []
    values = []

    for field, value in fields.items():
        if value is not None:
            updates.append(f"{field} = %s")
            values.append(value)

    if not updates:
        return {
            "success": False,
            "message": "No fields provided for update."
        }

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        query = f"""
            UPDATE tasks
            SET {', '.join(updates)}
            WHERE task_id = %s
        """

        values.append(task_id)

        cursor.execute(query, tuple(values))
        connection.commit()

        if cursor.rowcount == 0:
            return {
                "success": False,
                "message": "Task not found or no changes made."
            }

        return {
            "success": True,
            "message": "Task updated successfully."
        }

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()

#Delete

def delete_task(task_id: int):
    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        query = """
            DELETE FROM tasks
            WHERE task_id = %s
        """

        cursor.execute(query, (task_id,))
        connection.commit()

        if cursor.rowcount == 0:
            return {
                "success": False,
                "message": "Task not found."
            }

        return {
            "success": True,
            "message": "Task deleted successfully."
        }

    except Exception:
        connection.rollback()
        raise

    finally:
        cursor.close()
        connection.close()

#Task Summary

def get_task_summary():
    connection = get_db_connection()

    try:
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT
                COUNT(*) AS total_tasks,

                SUM(status = 'Pending')
                    AS pending_tasks,

                SUM(status = 'In Progress')
                    AS in_progress_tasks,

                SUM(status = 'Completed')
                    AS completed_tasks,

                SUM(
                    status != 'Completed'
                    AND due_date < CURDATE()
                    AND due_date IS NOT NULL
                ) AS overdue_tasks

            FROM tasks
        """

        cursor.execute(query)

        return cursor.fetchone()

    finally:
        cursor.close()
        connection.close()

def get_unfinished_tasks():
    """
    Retrieve all unfinished tasks (Pending and In Progress),
    sort them by priority, and identify overdue tasks.
    """
    connection = get_db_connection()

    try:
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT
                *,
                CASE
                    WHEN due_date IS NOT NULL
                         AND due_date < CURDATE()
                    THEN TRUE
                    ELSE FALSE
                END AS is_overdue

            FROM tasks

            WHERE status IN ('Pending', 'In Progress')

            ORDER BY
                CASE priority
                    WHEN 'High' THEN 1
                    WHEN 'Medium' THEN 2
                    WHEN 'Low' THEN 3
                    ELSE 4
                END,
                due_date IS NULL,
                due_date ASC,
                created_at DESC
        """

        cursor.execute(query)

        return cursor.fetchall()

    finally:
        cursor.close()
        connection.close()