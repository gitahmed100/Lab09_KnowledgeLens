"""Download the Markdown guides from Labs 02-08 of the CSAI302 course repository.

The guides are already included in data/guides/, so this step is only needed to refresh them
or to rebuild the folder from scratch:

    python fetch_guides.py            # download missing files
    python fetch_guides.py --force    # download everything again
"""

import argparse
import urllib.request
from pathlib import Path

REPO_RAW = "https://raw.githubusercontent.com/7ossam-amir/csai302-course/main/labs/"
GUIDE_FILES = [
    "lab02/README.md", "lab02/practice/README.md", "lab02/practice/STUDENT_TASK.md",
    "lab03/README.md",
    "lab04/README.md",
    "lab05/README.md", "lab05/practice/README.md", "lab05/practice/STUDENT_TASK.md",
    "lab06/README.md", "lab06/practice/README.md", "lab06/practice/STUDENT_TASK.md",
    "lab07/README.md", "lab07/practice/README.md", "lab07/practice/STUDENT_TASK.md",
    "lab08/README.md", "lab08/disaster_recovery_plan.md", "lab08/practice/README.md",
    "lab08/practice/STUDENT_TASK.md", "lab08/practice/WORKSHEET.md",
]
DEST = Path(__file__).resolve().parent / "data" / "guides"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="overwrite existing files")
    args = parser.parse_args()
    for rel in GUIDE_FILES:
        target = DEST / rel
        if target.exists() and not args.force:
            print(f"keep     {rel}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(REPO_RAW + rel, timeout=60) as response:
            target.write_bytes(response.read())
        print(f"download {rel}")
    print(f"{len(GUIDE_FILES)} guides in {DEST}")


if __name__ == "__main__":
    main()
