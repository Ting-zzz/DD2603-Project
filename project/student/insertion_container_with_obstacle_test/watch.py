"""Open a read-only 3D view of the running obstacle benchmark."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from student.insertion_container_test.watch import main


if __name__ == "__main__":
    main(HERE)
