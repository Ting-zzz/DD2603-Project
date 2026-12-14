"""Use the frozen obstacle starts with a dedicated local camera simulator."""
from functools import partial
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from student.fixed_container_test.benchmark import main
from student.insertion_container_test.benchmark import simulator
from student.insertion_container_with_obstacle_test.check import check


if __name__ == "__main__":
    os.environ["RBY1_CONFIG"] = str(HERE / "sim.toml")
    os.environ["RBY1_TARGET"] = "sim"
    main(HERE, partial(simulator, here=HERE, validate=check))
