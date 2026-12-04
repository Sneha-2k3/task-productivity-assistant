from app.database.operations import (
    add_task,
    get_tasks,
    update_task,
    delete_task,
    get_task_summary
)


def run_tests():

    print("\n1. ADD TASK")

    result = add_task(
        title="Learn LangChain",
        description="Understand tools and agents",
        priority="High",
        due_date="2026-12-10"
    )

    print(result)

    task_id = result["task_id"]

    print("\n2. GET TASKS")

    tasks = get_tasks(status="Pending")

    for task in tasks:
        print(task)

    print("\n3. UPDATE TASK")

    result = update_task(
        task_id=task_id,
        status="Completed"
    )

    print(result)

    print("\n4. TASK SUMMARY")

    print(get_task_summary())

    print("\n5. DELETE TASK")

    result = delete_task(task_id)

    print(result)


if __name__ == "__main__":
    run_tests()