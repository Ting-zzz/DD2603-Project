"""Export an insertion comparison without needing the original log folders."""

import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import h5py


def gripper_samples(folder, feature):
    """Some observations are logged twice. Take the last value at each wrist timestamp."""
    path = folder / feature / "data.h5"
    if not path.exists():
        return {}
    with h5py.File(path) as f:
        return dict(zip(f["timestamps"][:], f["data"][:, 0]))


def export_graphs(out, root, test, results):
    # Reuse the same quaternion error and repeat format as the original comparison.
    from student.visualize_evaluation import aggregate_passes
    from student.compute_theta import geodesic_deg

    references = {case["id"]: case.get("reference_pose", test.get("reference_pose"))[3:]
                  for case in test["starts"]}
    has_obstacle = "obstacle_start" in test["starts"][0]
    extra_columns = ["obstacle_displacement_m"] if has_obstacle else []
    keys = ["policy", "pass_number", "start_id", "theta_deg", "anchor_demo"]
    with (out / "trials.csv").open("w", newline="") as trials, (out / "trajectories.csv").open("w", newline="") as tracks:
        scores, poses = csv.writer(trials), csv.writer(tracks)
        scores.writerow([*keys, "success", "rod_inside", "rod_free_at_end", "safety_stop", "stop_reason",
                         "position_error_m", "theta_e_deg", "insertion_depth_m", "wrist_samples",
                         "max_ee_step_m", "max_ee_rotation_step_deg", "source_run", *extra_columns])
        poses.writerow([*keys, "time_s", "x_m", "y_m", "z_m", "qw", "qx", "qy", "qz",
                        "gripper_closing", "gripper_command"])
        for method, passes in results.items():
            for payload in passes:
                for run in payload["runs"].values():
                    key = [method, run["pass_number"], run["start_id"], run["theta_deg"], run["anchor_demo"]]
                    folder = root / run["run"]
                    wrist = folder / "left.ee.pose" / "data.h5"
                    # A stop before the first command has a score but no measured trajectory.
                    n, angle_error = 0, None
                    if run["steps"]:
                        with h5py.File(wrist) as f:
                            times, data = f["timestamps"][:], f["data"][:]
                        n = len(data)
                        if n != run["steps"]:
                            raise ValueError(f"Expected {run['steps']} wrist samples in {wrist}, found {n}")
                        angle_error = geodesic_deg(references[run["start_id"]], data[-1, 3:7])
                        closing = gripper_samples(folder, "left.gripper.closing")
                        command = gripper_samples(folder, "left.commands.gripper")
                        for t, pose in zip(times, data, strict=True):
                            poses.writerow([*key, t / 1e6, *pose, closing.get(t), command.get(t)])
                    limits = run["step_limits"]
                    # Outside, the course depth is an axial projection that can include a long fall.
                    depth = run["insertion_depth_m"] if run["rod_inside"] else None
                    # The simulator reports net object displacement, not a contact count.
                    extra_values = [run["pushed_m"]["obstacle"]] if has_obstacle else []
                    scores.writerow([*key, int(run["rod_inside_and_free"] and not run["safety_stop"]),
                                     int(run["rod_inside"]), int(run["rod_free_at_end"]),
                                     int(run["safety_stop"]), run["stop_reason"], run["distance_to_demo_end_m"],
                                     angle_error, depth, n, limits["max_ee_step"], limits["max_ee_rotation_step_deg"],
                                     run["source_run"], *extra_values])
            repeats = aggregate_passes(passes)
            (out / f"{method}_sim_evaluation_repeats.json").write_text(json.dumps(repeats, indent=2))

    experiment = out.parent.parent
    bundle = out / f"{experiment.name}.zip"
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
        for name in ("trials.csv", "trajectories.csv", "starts.json", "summary.json", "session.json"):
            archive.write(out / name, name)
        archive.write(experiment / "GRAPHS.md", "README.md")
    return bundle
