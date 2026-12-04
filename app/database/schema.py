
from app.database.connection import get_db_connection


def create_tables():

    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        create_tasks_table = """
        CREATE TABLE IF NOT EXISTS tasks (
            task_id INT AUTO_INCREMENT PRIMARY KEY,
            title VARCHAR(200) NOT NULL,
            description TEXT,
            priority ENUM('Low', 'Medium', 'High')
                DEFAULT 'Medium',
            due_date DATE,
            status ENUM(
                'Pending',
                'In Progress',
                'Completed'
            ) DEFAULT 'Pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                ON UPDATE CURRENT_TIMESTAMP
        );
        """

        cursor.execute(create_tasks_table)
        connection.commit()

        print("Tasks table created successfully.")

    finally:
        cursor.close()
        connection.close()


if __name__ == "__main__":
    create_tables()
