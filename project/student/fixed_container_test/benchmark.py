"""Use the frozen simulator starts without overwriting the course evaluation files."""

import argparse
from datetime import datetime
import filecmp
import json
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
MANIFEST = HERE / "starts.json"
POLICIES = ("EFMP", "RFMP")
WRIST = "left.ee.pose"
CONFIG = HERE.parent / "project.yaml"

sys.path.insert(0, str(ROOT))
from student.fixed_container_test.graph_data import export_graphs


def prepare(test, data=DATA):
    """Write just the records read by PolicyController.set_demo and the scorer."""
    data.mkdir(exist_ok=True)
    if [case["id"] for case in test["starts"]] != list(range(20)):
        raise ValueError("Expected the 20 ordered test starts, IDs 0–19.")
    for folder in data.iterdir():
        if folder.is_dir() and folder.name not in {f"demo_{i}" for i in range(20)}:
            raise ValueError(f"Unexpected test folder {folder}. Check the local data directory.")
    source = ROOT / "datasets" / test["task"] / "dataset_config.json"
    config = json.loads(source.read_text())
    for case in test["starts"]:
        folder = data / f"demo_{case['id']}"
        folder.mkdir(exist_ok=True)
        # Fixed placement shares these across the session. Varying placement stores them per start.
        pose = {name: case[name] if name in case else test[name]
                for name in ("torso_q", "right_arm_q", "container_pose", "reference_pose")}
        meta = {**case, "synthetic_test": True, "reference_demo": test["reference_demo"],
                **pose}
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        # The last wrist row is a scoring reference only. The runner resets
        # from the three joint records and reads fresh observations in simulation.
        records = {"torso.joints.position": [pose["torso_q"]],
                   "right.arm.joints.position": [pose["right_arm_q"]],
                   "left.arm.joints.position": [case["left_arm_q"]],
                   WRIST: [case["left_ee_pose"], pose["reference_pose"]]}
        if "container_pose" in case:
            records["container.pose"] = [pose["container_pose"]] * 2
        if "obstacle_start" in case:
            records["obstacle.pose"] = [case["obstacle_start"]] * 2
        for name, rows in records.items():
            (folder / name).mkdir(exist_ok=True)
            with h5py.File(folder / name / "data.h5", "w") as f:
                f["data"] = np.asarray(rows, dtype=float)
                f["timestamps"] = np.arange(len(rows), dtype=np.int64)  # index only
    settings = {"scene": test["scene"], "synthetic_test": True,
                "features": {name: config["features"][name] for name in records}}
    (data / "dataset_config.json").write_text(json.dumps(settings, indent=2))
    print(f"Prepared {len(test['starts'])} test starts in {data.relative_to(ROOT)}", flush=True)


def launch(command, checkpoint, *args, data=DATA):
    subprocess.run(
        [sys.executable, "student/pose_flow_policy.py", command,
         "--dataset", str(data.relative_to(ROOT)), "--checkpoint", str(checkpoint), *args],
        cwd=ROOT, check=True,
    )


def session(checkpoints, passes, resume, here=HERE, name=None):
    """Keep the same starts, settings and two frozen networks across passes."""
    files = {"starts.json": here / "starts.json", "project.yaml": CONFIG,
             **{f"{method}.pt": path for method, path in checkpoints.items()}}
    plan = {"passes": passes, "policies": list(checkpoints)}
    if resume:
        out = here / "results" / resume
        if Path(resume).name != resume or not (out / "session.json").is_file():
            raise ValueError("Use the session folder name in results/ for --resume.")
        if json.loads((out / "session.json").read_text()) != plan:
            raise ValueError("Resume with the same policies and total --passes as the original command.")
        for name, path in files.items():
            if not filecmp.cmp(out / name, path, shallow=False):
                raise ValueError(f"{name} changed. Start a new session to keep the comparison consistent.")
    else:
        out = here / "results" / (name or datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        out.mkdir(parents=True)
        for name, path in files.items():
            shutil.copyfile(path, out / name)
        (out / "session.json").write_text(json.dumps(plan, indent=2))
    print(f"Test results in {out.relative_to(ROOT)}", flush=True)
    return out


def save_pass(out, destination, test, method, number):
    """Snapshot the plotting signals before the original log IDs can be reused."""
    source = out / f"{method}_sim_evaluation.json"
    payload = json.loads(source.read_text())
    if set(payload["runs"]) != {f"demo {case['id']}" for case in test["starts"]}:
        raise ValueError(f"Incomplete evaluation in {source}")
    traces = destination.parent / method
    if traces.exists():
        # A previous interruption while copying could leave a stale trajectory for a new step-zero stop.
        traces.rename(out / f"incomplete_{number:03d}_{method}_{datetime.now():%H%M%S_%f}")
    for case in test["starts"]:
        run = payload["runs"][f"demo {case['id']}"]
        log = ROOT / run["run"]
        saved = traces / f"start_{case['id']:02d}"
        saved.mkdir(parents=True)
        meta = json.loads((log / "meta.json").read_text())
        stopped_before_motion = run["safety_stop"] and meta["steps"] == 0
        if meta.get("demo", case["id"]) != case["id"] or meta["target"] != "sim":
            raise ValueError(f"Unexpected simulator log for start {case['id']} in {log}")
        shutil.copyfile(log / "meta.json", saved / "meta.json")
        for feature in (WRIST, "right.ee.pose", "left.gripper.closing", "left.commands.gripper"):
            path = log / feature / "data.h5"
            if path.exists():
                (saved / feature).mkdir(exist_ok=True)
                shutil.copyfile(path, saved / feature / "data.h5")
            elif feature == WRIST and not stopped_before_motion:
                raise FileNotFoundError(path)
        run.update(source_run=run["run"], run=str(saved.relative_to(ROOT)), steps=meta["steps"], pass_number=number,
                   start_id=case["id"], theta_deg=case["theta_deg"], anchor_demo=case["anchor_demo"])
    # A pass counts as complete only once its scores and all available traces are saved.
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(destination)
    return payload


def evaluate(test, checkpoints, passes=1, resume=None, here=HERE, name=None):
    out = session(checkpoints, passes, resume, here, name)
    selection = next(iter(checkpoints)) + " " if len(checkpoints) == 1 else ""
    resume_cmd = f"python {here.relative_to(ROOT)}/benchmark.py evaluate {selection}--passes {passes} --resume {out.name}"
    print(f"To resume this session: {resume_cmd}", flush=True)
    summary, results = {}, {method: [] for method in checkpoints}
    for number in range(1, passes + 1):
        folder = out / f"pass_{number:03d}"
        folder.mkdir(exist_ok=True)
        for method in checkpoints:
            destination = folder / f"{method}_sim_evaluation.json"
            print(f"\n{method} pass {number}/{passes}", flush=True)
            if destination.exists():
                print("Using completed pass.", flush=True)
                payload = json.loads(destination.read_text())
            else:
                if not filecmp.cmp(out / "project.yaml", CONFIG, shallow=False):
                    raise ValueError("project.yaml changed during the experiment. Restore it before resuming.")
                launch("evaluate", (out / f"{method}.pt").relative_to(ROOT), "--demos", "all", data=here / "data")
                payload = save_pass(out, destination, test, method, number)
            results[method].append(payload)
            counts = summary.setdefault(method, {})
            for run in payload["runs"].values():
                group = counts.setdefault(run["theta_deg"], {"completions": 0, "trials": 0, "safety_stops": 0})
                group["safety_stops"] += int(run["safety_stop"])
                group["completions"] += int(run["rod_inside_and_free"] and not run["safety_stop"])
                group["trials"] += 1
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
            for angle, group in counts.items():
                print(f"{method} {angle:3}°  {group['completions']}/{group['trials']} inside and released, "
                      f"{group['safety_stops']} safety stops")
    bundle = export_graphs(out, ROOT, test, results)
    print(f"Share {bundle.relative_to(ROOT)}")


def main(here=HERE, simulator=None):
    test = json.loads((here / "starts.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Build the local test dataset only")
    run = commands.add_parser("run", help="Open one interactive simulator trial")
    run.add_argument("method", choices=POLICIES)
    run.add_argument("--demo", type=int, default=0, choices=range(len(test["starts"])))
    score = commands.add_parser("evaluate", help="Score both policies or one named policy")
    score.add_argument("method", choices=POLICIES, nargs="?")
    score.add_argument("--passes", type=int, default=1, help="Trials per policy per start (default 1)")
    score.add_argument("--resume", metavar="SESSION", help="Reuse complete policy passes in results/SESSION")
    score.add_argument("--name", help="Name a new results folder instead of using a timestamp")
    args = parser.parse_args()
    if args.command == "evaluate" and args.passes < 1:
        parser.error("--passes must be a positive integer")
    if args.command == "evaluate" and args.name is not None:
        if args.resume or not args.name or Path(args.name).name != args.name or (here / "results" / args.name).exists():
            parser.error("Choose a new folder name for --name, or use --resume for an existing session.")
    prepare(test, here / "data")
    if args.command == "prepare":
        return
    methods = [args.method] if args.method else POLICIES
    checkpoints = {m: Path("policies") / f"{m}_{test['task']}" / "checkpoints/best.pt" for m in methods}
    for path in checkpoints.values():
        if not (ROOT / path).is_file():
            parser.error(f"Missing checkpoint {path}")
    from contextlib import nullcontext
    with simulator(test) if simulator else nullcontext():
        if args.command == "run":
            launch("run", checkpoints[args.method], "--demo", str(args.demo), data=here / "data")
        else:
            evaluate(test, {m: ROOT / p for m, p in checkpoints.items()}, args.passes, args.resume, here, args.name)


if __name__ == "__main__":
    main()
