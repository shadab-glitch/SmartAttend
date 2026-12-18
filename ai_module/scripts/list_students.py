"""List or delete registered students.

    python -m ai_module.scripts.list_students
    python -m ai_module.scripts.list_students --delete ST101
"""
import argparse

from ai_module import embedding_manager


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delete", type=str, default=None, help="Delete a student's data")
    args = parser.parse_args()

    if args.delete:
        if embedding_manager.delete_student(args.delete):
            print(f"Deleted {args.delete}")
        else:
            print(f"{args.delete} not found")
        return 0

    students = embedding_manager.list_students()
    print(f"{len(students)} registered student(s):")
    for sid in students:
        mean, samples = embedding_manager.load_student(sid)
        print(f"  {sid}: {len(samples)} samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())