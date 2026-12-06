"""Run the course entry points with the student RFMP observation-history step."""

import argparse
import os
import runpy
import sys
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

from rfmp_context import ObservationContext  # registers the student preprocessing step

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "student/riemannian_comparison/paper_centroid.yaml"


def reset_context(pipeline):
    for step in pipeline.steps:
        if isinstance(step, ObservationContext):
            step.reset()


def fresh_offline_rollout(rollout):
    @wraps(rollout)
    def run(saved, *args, **kwargs):
        reset_context(saved["pipeline"])
        return rollout(saved, *args, **kwargs)
    return run


def fresh_controller_rollout(rollout):
    @wraps(rollout)
    def run(controller, *args, **kwargs):
        reset_context(controller.pipeline)
        return rollout(controller, *args, **kwargs)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "run", "evaluate"])
    args = parser.parse_args(sys.argv[1:2])
    rest = sys.argv[2:]
    os.environ.setdefault("RBY1_PROJECT", str(CONFIG))
    from rbylearn.learning import evaluation
    from rbylearn.project import load_project

    scripts = {"run": "run_policy.py", "evaluate": "evaluate_sim.py"}
    with ExitStack() as stack:
        # The course reuses one pipeline for all demos. Give each rollout fresh history.
        if args.command == "train":
            cfg = load_project(rest[0] if rest else None)
            from rbylearn.learning.training import train_from_config
            for step in cfg["preprocessing"]["steps"]:
                if step["type"] == "rfmp_context":
                    step["stride"] = cfg["policy"]["execute_steps"]
            stack.enter_context(patch.object(evaluation, "rollout", fresh_offline_rollout(evaluation.rollout)))
            train_from_config(cfg)
            return
        from rbylearn.control_robot import ControlRobot
        stack.enter_context(patch.object(ControlRobot, "_rollout", fresh_controller_rollout(ControlRobot._rollout)))
        script = str(ROOT / "scripts" / scripts[args.command])
        sys.argv = [script, *rest]
        runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
