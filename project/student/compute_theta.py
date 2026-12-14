"""Geodesic θ of each demo, plus closed-loop orientation error θ_e.

θ  = ||log(R_start^T R_goal)|| from the demonstration's first and last left wrist.

θ_e = ||log(R_goal^T R_T)|| from the demo goal wrist to the policy's last logged wrist.
      Averaged over the repeated simulator runs listed in sim_evaluation_repeats.json.

Quaternions in the logs are [w, x, y, z]. q and −q are the same rotation.

From project/:

  python student/compute_theta.py \\
      --json policies/RFMP_insertion_fixed_container_pose/sim_evaluation_repeats.json

  python student/compute_theta.py \\
      --json policies/RFMP_insertion_fixed_container_pose/sim_evaluation_repeats.json \\
      --json-b policies/EFMP_insertion_fixed_container_pose/sim_evaluation_repeats.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
# Default bins match insertion_fixed_container_pose (almost all θ > 90°).
BINS = np.array([0.0, 90.0, 120.0, 150.0, 180.0])
BIN_NAMES = ["[0,90)", "[90,120)", "[120,150)", "[150,180]"]


def load_pose(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(folder / "data.h5", "r") as f:
        data = np.asarray(f["data"], dtype=float)
    return data[:, :3], data[:, 3:7]


def wxyz_to_rotation(q: np.ndarray) -> Rotation:
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


def geodesic_deg(q_a: np.ndarray, q_b: np.ndarray) -> float:
    relative = wxyz_to_rotation(q_a).inv() * wxyz_to_rotation(q_b)
    return float(np.degrees(relative.magnitude()))


# Container pose in the right-hand frame (same as scripts/evaluate_sim.py).
_CONTAINER_IN_RIGHT = Rotation.from_euler("x", 90, degrees=True)


def rotation_to_wxyz(rot: Rotation) -> np.ndarray:
    x, y, z, w = rot.as_quat()
    return np.array([w, x, y, z], dtype=float)


def left_in_ref_wxyz(q_left: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """Quaternion of the left wrist expressed in the reference frame."""
    rel = wxyz_to_rotation(q_ref).inv() * wxyz_to_rotation(q_left)
    return rotation_to_wxyz(rel)


def load_ref_quat(folder: Path) -> np.ndarray | None:
    """Reference orientation for a moving hole: container.pose, else right wrist."""
    for name in ("container.pose", "right.ee.pose"):
        path = folder / name
        if (path / "data.h5").exists():
            _, quat = load_pose(path)
            if name == "right.ee.pose":
                quat = np.stack(
                    [rotation_to_wxyz(wxyz_to_rotation(q) * _CONTAINER_IN_RIGHT) for q in quat]
                )
            return quat
    return None


def relative_left_series(left_quat: np.ndarray, ref_quat: np.ndarray) -> np.ndarray:
    n = min(len(left_quat), len(ref_quat))
    return np.stack([left_in_ref_wxyz(left_quat[i], ref_quat[i]) for i in range(n)])


def list_demos(dataset: Path) -> list[int]:
    ids = []
    for p in dataset.iterdir():
        if p.is_dir() and p.name.startswith("demo_"):
            ids.append(int(p.name.split("_")[1]))
    return sorted(ids)


def demo_geometry(dataset: Path, demo: int, frame: str = "world") -> dict:
    xyz, quat = load_pose(dataset / f"demo_{demo}" / "left.ee.pose")
    demo_dir = dataset / f"demo_{demo}"
    if frame == "container":
        ref = load_ref_quat(demo_dir)
        if ref is None:
            raise FileNotFoundError(f"no container.pose or right.ee.pose in {demo_dir}")
        rel = relative_left_series(quat, ref)
        theta = geodesic_deg(rel[0], rel[-1])
        goal_quat = rel[-1]
    else:
        theta = geodesic_deg(quat[0], quat[-1])
        goal_quat = quat[-1]
    return {
        "demo": demo,
        "theta_deg": theta,
        "goal_xyz": xyz[-1],
        "goal_quat": goal_quat,
        "n_frames": int(len(quat)),
        "frame": frame,
    }


def resolve_run(project: Path, run: str | Path) -> Path:
    path = Path(run)
    return path if path.is_absolute() else project / path


def resolve_eval_json(path: str | Path) -> Path:
    """Prefer sim_evaluation_repeats.json; fall back to a single evaluate pass."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if p.exists():
        return p
    alt = p.with_name("sim_evaluation.json")
    if alt.exists():
        print(f"No {p.name}; using {alt} (one evaluate pass, not 7 repeats).")
        return alt
    raise FileNotFoundError(
        f"{p} not found. Run evaluate --demos all (writes sim_evaluation.json) "
        "or visualize_evaluation.py repeat (writes sim_evaluation_repeats.json)."
    )


def theta_e_from_run(
    run: Path, goal_quat: np.ndarray, goal_xyz: np.ndarray, frame: str = "world"
) -> dict | None:
    pose_dir = run / "left.ee.pose"
    if not pose_dir.exists():
        return None
    xyz, quat = load_pose(pose_dir)
    if frame == "container":
        ref = load_ref_quat(run)
        if ref is None:
            return None
        n = min(len(quat), len(ref))
        q_final = left_in_ref_wxyz(quat[n - 1], ref[n - 1])
    else:
        q_final = quat[-1]
    return {
        "theta_e_deg": geodesic_deg(goal_quat, q_final),
        "pos_err_m": float(np.linalg.norm(xyz[-1] - goal_xyz)),
    }


def load_eval(path: Path, project: Path, dataset: Path, frame: str = "world") -> dict[int, dict]:
    payload = json.loads(path.read_text())
    out = {}
    for key, rec in payload["runs"].items():
        demo = int(str(key).split()[-1])
        rate = rec.get("rod_inside_and_free_rate")
        if rate is None:
            rate = float(bool(rec.get("rod_inside_and_free", rec.get("rod_inside"))))
        repeats = rec.get("repeats") or [{"run": rec.get("run"), **rec}]
        geom = demo_geometry(dataset, demo, frame=frame)
        errors, pos, used = [], [], []
        for item in repeats:
            run = item.get("run")
            if not run:
                continue
            measured = theta_e_from_run(
                resolve_run(project, run), geom["goal_quat"], geom["goal_xyz"], frame=frame
            )
            if measured is None:
                continue
            errors.append(measured["theta_e_deg"])
            pos.append(measured["pos_err_m"])
            used.append(str(run))
        out[demo] = {
            "inside_and_free": float(rate),
            "inside": float(rec.get("rod_inside_rate", rec.get("rod_inside", rate))),
            "n": int(rec.get("n", len(repeats))),
            "n_theta_e": len(errors),
            "theta_e_deg": float(np.mean(errors)) if errors else None,
            "theta_e_std_deg": float(np.std(errors)) if errors else None,
            "pos_err_m": float(np.mean(pos)) if pos else None,
            "runs": used,
        }
    return out


def bin_index(theta: float) -> int:
    # Quaternion conversion can return 119.99999999999999° for an exact 120° start.
    i = int(np.searchsorted(BINS, round(theta, 9), side="right") - 1)
    return min(max(i, 0), len(BIN_NAMES) - 1)


def print_table(rows: list[dict], extra_keys: list[tuple[str, str]]):
    headers = ["demo", "theta_deg", "bin", *[h for h, _ in extra_keys]]
    print("  ".join(f"{h:>16}" for h in headers))
    for row in rows:
        cells = [f"{row['demo']:16d}", f"{row['theta_deg']:16.2f}", f"{row['bin']:>16}"]
        for _, k in extra_keys:
            val = row.get(k)
            if val is None:
                cells.append(f"{'—':>16}")
            elif isinstance(val, float):
                cells.append(f"{val:16.2f}")
            else:
                cells.append(f"{str(val):>16}")
        print("  ".join(cells))


def _scatter(ax, rows, key, label):
    xs = [r["theta_deg"] for r in rows if r.get(key) is not None]
    ys = [r[key] for r in rows if r.get(key) is not None]
    ax.scatter(xs, ys, label=label)


def plot_all(rows: list[dict], out: Path, rate_keys: list[tuple[str, str]], err_keys: list[tuple[str, str]]):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.scatter([r["theta_deg"] for r in rows], np.zeros(len(rows)), c="#d62728", zorder=3)
    ax.set_xlabel(r"Start-to-goal geodesic $\theta$ (deg)")
    ax.set_yticks([])
    ax.set_title("θ of each demonstration (left wrist)")
    for edge in BINS[1:-1]:
        ax.axvline(edge, color="0.7", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig(out / "theta_per_demo.png", dpi=160)
    plt.close(fig)

    def binned(key):
        means, ns = [], []
        for b in range(len(BIN_NAMES)):
            vals = [r[key] for r in rows if r["bin_id"] == b and r.get(key) is not None]
            means.append(float(np.mean(vals)) if vals else np.nan)
            ns.append(len(vals))
        return means, ns

    if rate_keys:
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        for label, k in rate_keys:
            _scatter(ax, rows, k, label)
        ax.set_xlabel(r"$\theta$ (deg)")
        ax.set_ylabel("Success rate (inside and released)")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(frameon=False)
        ax.set_title("Per-demo success vs θ")
        fig.tight_layout()
        fig.savefig(out / "success_vs_theta.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        x = np.arange(len(BIN_NAMES))
        width = 0.8 / max(len(rate_keys), 1)
        for i, (label, k) in enumerate(rate_keys):
            means, ns = binned(k)
            offset = (i - (len(rate_keys) - 1) / 2) * width
            ax.bar(x + offset, means, width, label=label)
            for xi, m, n in zip(x + offset, means, ns):
                if np.isfinite(m):
                    ax.text(xi, min(m + 0.03, 1.12), f"n={n}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(BIN_NAMES)
        ax.set_ylabel("Mean success rate")
        ax.set_ylim(0, 1.25)
        ax.legend(frameon=False)
        ax.set_title("Success vs θ bins")
        fig.tight_layout()
        fig.savefig(out / "success_vs_theta_bins.png", dpi=160)
        plt.close(fig)

    if err_keys:
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        for label, k in err_keys:
            _scatter(ax, rows, k, label)
        ax.set_xlabel(r"Required rotation $\theta$ (deg)")
        ax.set_ylabel(r"Final orientation error $\theta_e$ (deg)")
        ax.legend(frameon=False)
        ax.set_title(r"Per-demo mean $\theta_e$ vs $\theta$")
        fig.tight_layout()
        fig.savefig(out / "theta_e_vs_theta.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        x = np.arange(len(BIN_NAMES))
        width = 0.8 / max(len(err_keys), 1)
        for i, (label, k) in enumerate(err_keys):
            means, ns = binned(k)
            offset = (i - (len(err_keys) - 1) / 2) * width
            ax.bar(x + offset, means, width, label=label)
            for xi, m, n in zip(x + offset, means, ns):
                if np.isfinite(m):
                    ax.text(xi, m + 1.0, f"n={n}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(BIN_NAMES)
        ax.set_ylabel(r"Mean $\theta_e$ (deg)")
        ax.legend(frameon=False)
        ax.set_title(r"Orientation error vs $\theta$ bins")
        fig.tight_layout()
        fig.savefig(out / "theta_e_vs_theta_bins.png", dpi=160)
        plt.close(fig)


def attach_eval(rows: list[dict], ev: dict[int, dict], prefix: str, label: str):
    keys = []
    for row in rows:
        rec = ev.get(row["demo"], {})
        row[f"rate_{prefix}"] = rec.get("inside_and_free")
        row[f"theta_e_{prefix}"] = rec.get("theta_e_deg")
        row[f"theta_e_std_{prefix}"] = rec.get("theta_e_std_deg")
        row[f"pos_err_{prefix}"] = rec.get("pos_err_m")
        row[f"n_theta_e_{prefix}"] = rec.get("n_theta_e")
    keys.append((f"{label} success", f"rate_{prefix}"))
    keys.append((f"{label} θe (deg)", f"theta_e_{prefix}"))
    return keys


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="datasets/insertion_fixed_container_pose")
    parser.add_argument(
        "--frame",
        choices=("world", "container"),
        default="world",
        help="world: left wrist in the base frame (fixed-container paper). "
        "container: left wrist relative to the hole (use on insertion_container).",
    )
    parser.add_argument("--json", default=None, help="sim_evaluation[_repeats].json")
    parser.add_argument("--json-b", default=None, help="second policy JSON")
    parser.add_argument("--label", default="RFMP")
    parser.add_argument("--label-b", default="EFMP")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    dataset = Path(args.dataset)
    if not dataset.is_absolute():
        dataset = ROOT / dataset
    rows = [demo_geometry(dataset, i, frame=args.frame) for i in list_demos(dataset)]
    for row in rows:
        row["bin_id"] = bin_index(row["theta_deg"])
        row["bin"] = BIN_NAMES[row["bin_id"]]

    extra = []
    rate_keys, err_keys = [], []
    if args.json:
        path = resolve_eval_json(args.json)
        ev = load_eval(path, ROOT, dataset, frame=args.frame)
        extra.extend(attach_eval(rows, ev, "a", args.label))
        rate_keys.append((args.label, "rate_a"))
        err_keys.append((args.label, "theta_e_a"))
    if args.json_b:
        path = resolve_eval_json(args.json_b)
        ev = load_eval(path, ROOT, dataset, frame=args.frame)
        extra.extend(attach_eval(rows, ev, "b", args.label_b))
        rate_keys.append((args.label_b, "rate_b"))
        err_keys.append((args.label_b, "theta_e_b"))

    print_table(rows, extra)
    print()
    print("θ  = demo start → demo goal (required rotation).")
    print("θe = demo goal → last policy wrist (closed-loop orientation error).")
    print("Bins:", ", ".join(BIN_NAMES))
    for b, name in enumerate(BIN_NAMES):
        group = [r["theta_deg"] for r in rows if r["bin_id"] == b]
        print(f"  {name}: {len(group)} demos", end="")
        print(f"  ({min(group):.1f}–{max(group):.1f}°)" if group else "")

    if args.out:
        out = Path(args.out)
    elif args.json:
        out = resolve_eval_json(args.json).parent / "plots"
    else:
        out = ROOT / "policies" / "RFMP_insertion_fixed_container_pose" / "plots"
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    plot_all(rows, out, rate_keys, err_keys)
    dump = []
    skip = {"goal_xyz", "goal_quat", "n_frames"}
    for r in rows:
        item = {}
        for k, v in r.items():
            if k in skip:
                continue
            if isinstance(v, np.generic):
                v = v.item()
            item[k] = v
        dump.append(item)
    table_path = out / "theta_per_demo.json"
    table_path.write_text(json.dumps(dump, indent=2))
    print(f"\nWrote {table_path}")
    print(f"Wrote figures in {out}")


if __name__ == "__main__":
    main()
