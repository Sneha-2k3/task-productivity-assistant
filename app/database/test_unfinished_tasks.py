from pprint import pprint
from app.database.operations import get_unfinished_tasks

if __name__ == "__main__":
    tasks = get_unfinished_tasks()

    print("\nUNFINISHED TASKS")
    print("=" * 60)

    if not tasks:
        print("No unfinished tasks found.")

    for task in tasks:
        pprint(task)