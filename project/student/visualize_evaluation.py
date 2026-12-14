"""Plot simulator evaluation and (optionally) repeat rollouts.

From the project/ directory, with the course env:

  # Figures from the JSON you already have (no simulator):
  python student/visualize_evaluation.py plot \\
      --json policies/RFMP_insertion_fixed_container_pose/sim_evaluation.json

  # Compare EFMP vs RFMP:
  python student/visualize_evaluation.py plot \\
      --json policies/RFMP_insertion_fixed_container_pose/sim_evaluation.json \\
      --json-b policies/EFMP_insertion_fixed_container_pose/sim_evaluation.json --label-b EFMP

  # Repeat closed-loop eval and average (needs rby1-sim in another terminal).
  # 7 passes × 15 demos ≈ 105 runs:
  python student/visualize_evaluation.py repeat --passes 7 \\
      --checkpoint policies/RFMP_insertion_fixed_container_pose/checkpoints/best.pt --duration 40

  python student/visualize_evaluation.py plot \\
      --json policies/RFMP_insertion_fixed_container_pose/sim_evaluation_repeats.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def load_h5_pose(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (xyz, quat_wxyz) and time in seconds from a feature folder."""
    with h5py.File(folder / "data.h5", "r") as f:
        data = np.asarray(f["data"], dtype=float)
        if "timestamps" in f:
            t = np.asarray(f["timestamps"], dtype=float)
            t = (t - t[0]) / (1e6 if t[-1] - t[0] > 1000 else 1.0)
        else:
            t = np.arange(len(data), dtype=float) * 0.05
    xyz = data[:, :3]
    quat = data[:, 3:7]
    return t, xyz, quat


def quat_wxyz_to_rpy(quat: np.ndarray) -> np.ndarray:
    """[w, x, y, z] -> unwrapped roll, pitch, yaw in degrees (xyz / Rx Ry Rz)."""
    xyzw = np.concatenate([quat[:, 1:4], quat[:, :1]], axis=1)
    rpy = Rotation.from_quat(xyzw).as_euler("xyz", degrees=True)
    return np.rad2deg(np.unwrap(np.deg2rad(rpy), axis=0))


def resample(t: np.ndarray, y: np.ndarray, n: int = 200) -> np.ndarray:
    grid = np.linspace(0.0, 1.0, n)
    tau = (t - t[0]) / max(t[-1] - t[0], 1e-9)
    out = np.empty((n, y.shape[1]))
    for k in range(y.shape[1]):
        out[:, k] = np.interp(grid, tau, y[:, k])
    return out


def demo_pose_dir(dataset: Path, demo: int) -> Path:
    return dataset / f"demo_{demo}" / "left.ee.pose"


def parse_runs(payload: dict, project: Path) -> list[dict]:
    rows = []
    for key, rec in payload["runs"].items():
        demo = int(str(key).split()[-1])
        run_path = project / rec["run"]
        rows.append({**rec, "demo": demo, "run": run_path})
    rows.sort(key=lambda r: r["demo"])
    return rows


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def json_ready(value):
    """Turn NumPy scalars/arrays into plain Python so json.dumps succeeds."""
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def success_flags(row: dict) -> tuple[bool, bool]:
    inside = bool(row.get("rod_inside"))
    free = bool(row.get("rod_free_at_end", True))
    released = bool(row.get("rod_inside_and_free", inside and free))
    return inside, released


def plot_success(rows: list[dict], out: Path, title: str, rows_b=None, label="RFMP", label_b="EFMP"):
    demos = [r["demo"] for r in rows]
    inside = [float(r.get("rod_inside_rate", 1.0 if success_flags(r)[0] else 0.0)) for r in rows]
    released = [float(r.get("rod_inside_and_free_rate", 1.0 if success_flags(r)[1] else 0.0)) for r in rows]
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True)
    axes[0].bar(np.array(demos) - (0.18 if rows_b else 0), released, width=0.36, color="#d62728", label=label)
    if rows_b:
        released_b = [1.0 if success_flags(r)[1] else 0.0 for r in rows_b]
        axes[0].bar(np.array([r["demo"] for r in rows_b]) + 0.18, released_b, width=0.36, color="#1f77b4", label=label_b)
    axes[0].set_ylabel("Inside and released")
    axes[0].set_ylim(0, 1.25)
    axes[0].legend(frameon=False, loc="upper right")
    n = len(rows)
    rate = sum(released) / n
    extra = ""
    if rows_b:
        extra = f"  |  {label_b} {sum(1 for r in rows_b if success_flags(r)[1])/len(rows_b):.0%}"
    axes[0].set_title(f"{title}\n{label} {rate:.0%} ({int(sum(released))}/{n}){extra}")

    depth = [r.get("insertion_depth_m", np.nan) for r in rows]
    dist = [r.get("distance_to_demo_end_m", np.nan) for r in rows]
    axes[1].plot(demos, np.clip(depth, 0, 0.25), "o-", color="#2ca02c", label="insertion depth (m, clipped at 0.25)")
    axes[1].plot(demos, dist, "s--", color="#7f7f7f", label="distance to demo end (m)")
    axes[1].set_xlabel("Demonstration index")
    axes[1].set_ylabel("Metres")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def collect_tracks(rows: list[dict], dataset: Path, n: int = 200):
    policy_xyz, policy_rpy, demo_xyz, demo_rpy = [], [], [], []
    used = []
    for row in rows:
        pose_dir = row["run"] / "left.ee.pose"
        demo_dir = demo_pose_dir(dataset, row["demo"])
        if not pose_dir.exists() or not demo_dir.exists():
            continue
        _, xyz, quat = load_h5_pose(pose_dir)
        _, dxyz, dquat = load_h5_pose(demo_dir)
        t_p = np.linspace(0, 1, len(xyz))
        t_d = np.linspace(0, 1, len(dxyz))
        policy_xyz.append(resample(t_p, xyz, n))
        policy_rpy.append(resample(t_p, quat_wxyz_to_rpy(quat), n))
        demo_xyz.append(resample(t_d, dxyz, n))
        demo_rpy.append(resample(t_d, quat_wxyz_to_rpy(dquat), n))
        used.append(row["demo"])
    if not policy_xyz:
        return used, None
    stacked = tuple(np.stack(arr) for arr in (policy_xyz, policy_rpy, demo_xyz, demo_rpy))
    return used, stacked


def plot_tracking(rows: list[dict], dataset: Path, out_dir: Path, name: str):
    used, stacked = collect_tracks(rows, dataset)
    if not stacked:
        print("No pose logs found next to the JSON run paths; skip tracking plots.")
        return
    p_xyz, p_rpy, d_xyz, d_rpy = stacked
    grid = np.linspace(0, 1, p_xyz.shape[1])
    labels_xyz = ["X (m)", "Y (m)", "Z (m)"]
    labels_rpy = ["Rx roll (deg)", "Ry pitch (deg)", "Rz yaw (deg)"]

    def mean_std_plot(policy, demo, ylab, filename, title):
        fig, axes = plt.subplots(3, 1, figsize=(8.4, 7.2), sharex=True)
        for k, ax in enumerate(axes):
            mu = policy[:, :, k].mean(axis=0)
            sd = policy[:, :, k].std(axis=0)
            dmu = demo[:, :, k].mean(axis=0)
            dsd = demo[:, :, k].std(axis=0)
            ax.fill_between(grid, dmu - dsd, dmu + dsd, color="0.75", alpha=0.5, label="demo mean ±1σ")
            ax.plot(grid, dmu, color="0.35", lw=1.6, label="demo mean")
            ax.fill_between(grid, mu - sd, mu + sd, color="#d62728", alpha=0.25, label="policy mean ±1σ")
            ax.plot(grid, mu, color="#d62728", lw=1.8, label="policy mean")
            ax.set_ylabel(ylab[k])
        axes[0].set_title(title)
        axes[-1].set_xlabel("Normalised time")
        axes[0].legend(frameon=False, ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=160)
        plt.close(fig)

    mean_std_plot(
        p_xyz, d_xyz, labels_xyz, f"{name}_xyz_tracking.png",
        f"XYZ tracking vs demonstrations ({len(used)} rollouts)",
    )
    mean_std_plot(
        p_rpy, d_rpy, labels_rpy, f"{name}_rpy_tracking.png",
        f"Rx Ry Rz tracking vs demonstrations ({len(used)} rollouts)",
    )

    # One overlay figure per demo (first 6) so failures are visible.
    n_show = min(6, len(used))
    fig, axes = plt.subplots(n_show, 3, figsize=(10.5, 2.2 * n_show), sharex=True)
    if n_show == 1:
        axes = np.array([axes])
    for i in range(n_show):
        for k in range(3):
            ax = axes[i, k]
            ax.plot(grid, d_xyz[i, :, k], color="0.4", label="demo")
            ax.plot(grid, p_xyz[i, :, k], color="#d62728", label="policy")
            if i == 0:
                ax.set_title(labels_xyz[k])
            if k == 0:
                ax.set_ylabel(f"demo {used[i]}")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[-1, 1].set_xlabel("Normalised time")
    fig.suptitle("Per-demo XYZ (subset)", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_xyz_per_demo.png", dpi=160)
    plt.close(fig)

    fig = plt.figure(figsize=(6.2, 5.4))
    ax = fig.add_subplot(111, projection="3d")
    for i in range(len(used)):
        ax.plot(d_xyz[i, :, 0], d_xyz[i, :, 1], d_xyz[i, :, 2], color="0.65", lw=0.8, alpha=0.7)
        ax.plot(p_xyz[i, :, 0], p_xyz[i, :, 1], p_xyz[i, :, 2], color="#d62728", lw=0.9, alpha=0.8)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("3D wrist paths (grey demo, red policy)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_xyz_3d.png", dpi=160)
    plt.close(fig)


def cmd_plot(args):
    project = ROOT
    path = Path(args.json)
    if not path.is_absolute():
        path = project / path
    payload = load_json(path)
    rows = parse_runs(payload, project)
    out_dir = Path(args.out) if args.out else path.parent / "plots"
    if not out_dir.is_absolute():
        out_dir = project / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or path.parent.name
    rows_b = None
    if args.json_b:
        path_b = Path(args.json_b)
        if not path_b.is_absolute():
            path_b = project / path_b
        rows_b = parse_runs(load_json(path_b), project)
    dataset = project / payload.get("dataset", "datasets/insertion_fixed_container_pose")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    plot_success(rows, out_dir / f"{name}_success.png", name, rows_b, args.label, args.label_b)
    plot_tracking(rows, dataset, out_dir, name)
    print(f"Wrote figures in {out_dir}")


def aggregate_passes(pass_payloads: list[dict]) -> dict:
    by_demo: dict[int, list[dict]] = {}
    for payload in pass_payloads:
        for key, rec in payload["runs"].items():
            demo = int(str(key).split()[-1])
            by_demo.setdefault(demo, []).append(rec)
    summary_runs = {}
    for demo, recs in sorted(by_demo.items()):
        inside = np.mean([bool(r["rod_inside"]) for r in recs])
        released = np.mean([bool(r.get("rod_inside_and_free", r["rod_inside"])) for r in recs])
        depth = np.mean([r["insertion_depth_m"] for r in recs])
        dist = np.mean([r["distance_to_demo_end_m"] for r in recs])
        summary_runs[f"demo {demo}"] = {
            "n": int(len(recs)),
            "rod_inside": bool(inside >= 0.5),
            "rod_inside_rate": float(inside),
            "rod_inside_and_free": bool(released >= 0.5),
            "rod_inside_and_free_rate": float(released),
            "insertion_depth_m": float(depth),
            "distance_to_demo_end_m": float(dist),
            "run": recs[-1]["run"],
            "repeats": recs,
        }
    overall = float(np.mean([v["rod_inside_and_free_rate"] for v in summary_runs.values()]))
    inside_overall = float(np.mean([v["rod_inside_rate"] for v in summary_runs.values()]))
    return json_ready({
        "success_rate": inside_overall,
        "released_success_rate": overall,
        "n_passes": len(pass_payloads),
        "n_rollouts": sum(len(v) for v in by_demo.values()),
        "dataset": pass_payloads[0].get("dataset"),
        "runs": summary_runs,
    })


def cmd_repeat(args):
    project = ROOT
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = project / checkpoint
    python = sys.executable
    script = project / "student" / "pose_flow_policy.py"
    out_json = checkpoint.parent.parent / "sim_evaluation_repeats.json"
    pass_dir = checkpoint.parent.parent / "eval_passes"
    pass_dir.mkdir(parents=True, exist_ok=True)
    payloads = []
    for i in range(args.passes):
        dst = pass_dir / f"pass_{i:03d}.json"
        if dst.exists() and not args.force:
            print(f"\n======== pass {i + 1}/{args.passes} (reuse {dst.name}) ========")
            payloads.append(load_json(dst))
            continue
        print(f"\n======== pass {i + 1}/{args.passes} ========")
        cmd = [
            python, str(script), "evaluate",
            "--checkpoint", str(checkpoint),
            "--demos", "all",
            "--duration", str(args.duration),
        ]
        if args.dataset:
            cmd.extend(["--dataset", args.dataset])
        subprocess.check_call(cmd, cwd=project)
        src = checkpoint.parent.parent / "sim_evaluation.json"
        shutil.copy(src, dst)
        payloads.append(load_json(dst))
    summary = aggregate_passes(payloads)
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n{summary['n_rollouts']} rollouts, inside {summary['success_rate']:.0%}, "
          f"inside+released {summary['released_success_rate']:.0%}")
    print(f"Wrote {out_json}")
    plot_args = argparse.Namespace(
        json=str(out_json), json_b=None, out=str(out_json.parent / "plots"),
        name=out_json.parent.name + "_repeats", label="RFMP", label_b="EFMP",
    )
    cmd_plot(plot_args)


def cmd_long(args):
    """Run repeat on each checkpoint, then compute_theta.py if both JSON files exist."""
    for checkpoint in args.checkpoint:
        print(f"\n{'=' * 72}\nLONG EVAL {checkpoint}  passes={args.passes}\n{'=' * 72}", flush=True)
        one = argparse.Namespace(
            checkpoint=checkpoint,
            dataset=args.dataset,
            duration=args.duration,
            passes=args.passes,
            force=args.force,
        )
        cmd_repeat(one)
    if args.skip_theta:
        return
    jsons = []
    labels = []
    for checkpoint in args.checkpoint:
        path = Path(checkpoint)
        if not path.is_absolute():
            path = ROOT / path
        summary = path.parent.parent / "sim_evaluation_repeats.json"
        if summary.exists():
            jsons.append(summary)
            labels.append(path.parent.parent.name)
    if not jsons:
        return
    theta = ROOT / "student" / "compute_theta.py"
    cmd = [sys.executable, str(theta), "--json", str(jsons[0]), "--label", labels[0]]
    if len(jsons) > 1:
        cmd.extend(["--json-b", str(jsons[1]), "--label-b", labels[1]])
    print(f"\nComputing θ / θe: {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plot", help="Figures from an existing sim_evaluation.json")
    p.add_argument("--json", default="policies/RFMP_insertion_fixed_container_pose/sim_evaluation.json")
    p.add_argument("--json-b", default=None, help="optional second JSON (e.g. EFMP) for success bars")
    p.add_argument("--out", default=None)
    p.add_argument("--name", default=None)
    p.add_argument("--label", default="RFMP")
    p.add_argument("--label-b", default="EFMP")
    p.set_defaults(func=cmd_plot)

    r = sub.add_parser("repeat", help="Re-run evaluate --demos all several times and average")
    r.add_argument("--checkpoint", default="policies/RFMP_insertion_fixed_container_pose/checkpoints/best.pt")
    r.add_argument("--dataset", default=None)
    r.add_argument("--duration", type=float, default=40.0)
    r.add_argument("--passes", type=int, default=7, help="full sweeps over all demos (7×15≈105)")
    r.add_argument("--force", action="store_true", help="re-run passes even if eval_passes/pass_*.json exist")
    r.set_defaults(func=cmd_repeat)

    long = sub.add_parser(
        "long",
        help="Background-friendly: several checkpoints, many passes, resume, then θ/θe",
    )
    long.add_argument(
        "--checkpoint",
        nargs="+",
        default=[
            "policies/EFMP_insertion_fixed_container_pose/checkpoints/best.pt",
            "policies/RFMP_insertion_fixed_container_pose/checkpoints/best.pt",
        ],
    )
    long.add_argument("--dataset", default=None)
    long.add_argument("--duration", type=float, default=40.0)
    long.add_argument("--passes", type=int, default=20, help="20×15=300 rollouts per policy; existing passes are skipped")
    long.add_argument("--force", action="store_true")
    long.add_argument("--skip-theta", action="store_true")
    long.set_defaults(func=cmd_long)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
