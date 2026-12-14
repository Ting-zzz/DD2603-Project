"""Reproduce the fixed-container test starts on stdout. No policy is loaded."""

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from rbylearn.learning.data import load_dataset
from rbylearn.sim.launcher import make_simulation

ROOT = Path(__file__).resolve().parents[2]
TASK = "insertion_fixed_container_pose"
SEED = 2603
ANGLES = (30, 90, 120, 150)
WRIST = "left.ee.pose"
ARM = "left.arm.joints.position"


def rotation(pose):
    return Rotation.from_quat(np.roll(pose[3:], -1))


def solve_group(sim, robot, dynamics, fixed, demo, goal, rng):
    """Keep the wrist position and rotation axis matched across all four angles."""
    start = demo[WRIST][0].astype(float)
    seed_q = demo[ARM][0].astype(float)
    direction = rng.normal(size=3)
    xyz = start[:3] + rng.uniform(0.01, 0.02) * direction / np.linalg.norm(direction)
    axis = (goal.inv() * rotation(start)).as_rotvec()
    jitter = rng.normal(size=3)
    jitter *= rng.uniform(0, 3) / np.linalg.norm(jitter)
    axis = Rotation.from_rotvec(jitter, degrees=True).apply(axis / np.linalg.norm(axis))

    q = sim.q().copy()
    q[list(robot.torso_idx)] = fixed["torso_q"]
    q[list(robot.right_arm_idx)] = fixed["right_arm_q"]
    left = list(robot.left_arm_idx)
    state = dynamics.make_state(["base", "ee_left"], robot.robot_joint_names)
    margin = np.deg2rad(1.5)
    low = dynamics.get_limit_q_lower(state)[left] + margin
    high = dynamics.get_limit_q_upper(state)[left] - margin
    starts = []
    for angle in ANGLES:
        target = goal * Rotation.from_rotvec(axis * angle, degrees=True)

        def residual(arm):
            q[left] = arm
            state.set_q(q)
            dynamics.compute_forward_kinematics(state)
            wrist = dynamics.compute_transformation(state, 0, 1)
            error = target.inv() * Rotation.from_matrix(wrist[:3, :3])
            return np.r_[wrist[:3, 3] - xyz, error.as_rotvec()]

        # Seven joints for six pose constraints. Prefer the solution nearest the anchor.
        solution = minimize(
            lambda arm: np.sum((arm - seed_q) ** 2), np.clip(seed_q, low, high),
            jac=lambda arm: 2 * (arm - seed_q), method="SLSQP",
            constraints={"type": "eq", "fun": residual}, bounds=list(zip(low, high)),
            options={"ftol": 1e-11, "maxiter": 100},
        )
        arm = solution.x
        if not solution.success or np.linalg.norm(residual(arm)) > 1e-8:
            return None
        if abs(arm[5]) < np.deg2rad(4) or np.max(abs(arm - seed_q)) > np.deg2rad(75):
            return None
        if dynamics.detect_collisions_or_nearest_links(state, 1)[0].distance < 0.02:
            return None
        # Check the held rod and the fixed scene as well as the SDK robot links.
        sim.data.qpos[sim.qpos_adr] = q
        mujoco.mj_forward(sim.model, sim.data)
        if sim.data.ncon:
            return None
        container = sim.data.body("container")
        observed = np.r_[container.xpos, container.xquat]
        if not np.allclose(observed, fixed["container_pose"], atol=1e-6, rtol=0):
            raise ValueError("The fixed scene no longer matches the recorded container pose.")
        quat = target.as_quat(canonical=True)
        starts.append({
            "theta_deg": angle,
            "left_ee_pose": np.r_[xyz, np.roll(quat, 1)].tolist(),
            "left_arm_q": arm.tolist(),
        })
    return starts


def generate():
    episodes = load_dataset(ROOT / "datasets" / TASK, features=[WRIST, ARM])
    splits = [json.loads((ROOT / "policies" / f"{name}_{TASK}" / "split.json").read_text())
              for name in ("EFMP", "RFMP")]
    if splits[0] != splits[1]:
        raise ValueError("The EFMP and RFMP data splits differ.")
    train = splits[0]["training"]
    # One real endpoint for every test, chosen by the smallest mean angular
    # distance to the other training endpoints (rotation medoid).
    ends = {i: rotation(episodes[i][WRIST][-1]) for i in train}
    ref = min(train, key=lambda i: sum((ends[i].inv() * r).magnitude() for r in ends.values()))
    meta = episodes[ref]["meta"]
    fixed = {name: meta[name] for name in ("torso_q", "right_arm_q", "container_pose")}
    scene = f"scenes/{TASK}.xml"
    sim, robot, dynamics, _, _ = make_simulation(scene=ROOT / scene)
    rng = np.random.default_rng(SEED)
    positions = np.array([episodes[i][WRIST][0, :3] for i in train])
    starts = []
    used = set()
    for _ in range(10):
        for i in rng.permutation(train).tolist():
            if i in used:
                continue
            group = solve_group(sim, robot, dynamics, fixed, episodes[i], ends[ref], rng)
            if group is None:
                continue
            xyz = np.array(group[0]["left_ee_pose"][:3])
            if np.any(xyz < positions.min(0)) or np.any(xyz > positions.max(0)):
                continue
            for case in group:
                starts.append({"id": len(starts), "anchor_demo": i, **case})
            used.add(i)
            if len(used) == 5:
                return {
                    "task": TASK, "scene": scene, "seed": SEED,
                    "reference_demo": ref, "reference_pose": episodes[ref][WRIST][-1].tolist(),
                    **fixed, "starts": starts,
                }
    raise RuntimeError("Could not find five complete, feasible groups.")


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
