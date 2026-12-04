
import json

from app.tools.task_tools import (
    add_task,
    get_tasks,
    update_task,
    delete_task,
    get_task_summary,
)


def run_tests():

    print("\n1. ADD TASK")

    result = add_task.invoke({
        "title": "Learn LangGraph",
        "description": "Understand nodes and edges",
        "priority": "High",
        "due_date": "2026-12-10",
    })

    print(result)

    # Extract the newly created task ID.
    task_data = json.loads(result)
    task_id = task_data.get("task_id")

    if not task_id:
        print("Task creation failed. Cannot continue the test.")
        return

    print("\nCreated task ID:", task_id)

    print("\n2. GET PENDING TASKS")

    result = get_tasks.invoke({
        "status": "Pending",
        "priority": "",
    })
    print(result)

    print("\n3. UPDATE TASK")

    result = update_task.invoke({
        "task_id": task_id,
        "status": "Completed",
    })
    print(result)

    print("\n4. DELETE REQUEST")

    result = delete_task.invoke({
        "task_id": task_id,
    })
    print(result)

    print("\n5. TASK SUMMARY")

    result = get_task_summary.invoke({})
    print(result)



if __name__ == "__main__":
    run_tests()
