"""Generate the varying-placement test from the training split, without a policy."""
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from rbylearn.learning.data import load_dataset
from rbylearn.learning.features import pose_to_vector, vector_to_pose
from rbylearn.sim.launcher import make_simulation
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from student.fixed_container_test.generate import ARM, WRIST, SEED, solve_group

TASK = "insertion_container"
SCENE = f"scenes/{TASK}.xml"


def new_placement(sim, robot, meta, rng):
    """Vary the recorded right arm and read the container from the resulting scene."""
    q = sim.q().copy()
    q[list(robot.torso_idx)] = meta["torso_q"]
    arm = meta["right_arm_q"] + rng.normal(0, np.deg2rad(0.55), 7)
    q[list(robot.right_arm_idx)] = arm
    sim.data.qpos[sim.qpos_adr] = q
    mujoco.mj_forward(sim.model, sim.data)
    tube = sim.data.body("container")
    return dict(torso_q=meta["torso_q"], right_arm_q=arm.tolist(),
                container_pose=np.r_[tube.xpos, tube.xquat].tolist())


def generate():
    splits = [json.loads((ROOT / "policies" / f"{m}_{TASK}" / "split.json").read_text())
              for m in ("EFMP", "RFMP")]
    if splits[0] != splits[1]:
        raise ValueError("Both policies must have the same training split.")
    train = splits[0]["training"]
    episodes = load_dataset(ROOT / "datasets" / TASK, features=[WRIST, ARM, "container.pose"])
    # Find a representative demonstrated final wrist transform in the tube's frame.
    relative = {i: np.linalg.inv(vector_to_pose(episodes[i]["container.pose"][-1]))
                   @ vector_to_pose(episodes[i][WRIST][-1]) for i in train}
    ends = {i: Rotation.from_matrix(T[:3, :3]) for i, T in relative.items()}
    ref = min(train, key=lambda i: sum((ends[i].inv() * r).magnitude() for r in ends.values()))
    xyz = np.array([episodes[i][WRIST][0, :3] for i in train])
    centres = np.array([episodes[i]["meta"]["container_pose"][:3] for i in train])
    sim, robot, dynamics, _, _ = make_simulation(scene=ROOT / SCENE)
    rng = np.random.default_rng(SEED)
    starts, used = [], set()
    for _ in range(40):
        for i in rng.permutation(train).tolist():
            if i in used:
                continue
            demo = episodes[i]
            placement = new_placement(sim, robot, demo["meta"], rng)
            tube = vector_to_pose(placement["container_pose"])
            centre = tube[:3, 3]
            shift = np.linalg.norm(centre - demo["meta"]["container_pose"][:3])
            if not 0.005 <= shift <= 0.015 or np.any(centre < centres.min(0)) or np.any(centre > centres.max(0)):
                continue
            if any(np.linalg.norm(centre - s["container_pose"][:3]) < 0.035 for s in starts):
                continue
            goal = tube @ relative[ref]
            group = solve_group(sim, robot, dynamics, placement, demo, Rotation.from_matrix(goal[:3, :3]), rng)
            if group is None:
                continue
            start = vector_to_pose(group[0]["left_ee_pose"])  # 30°, same wrist XYZ for all four angles
            if np.any(start[:3, 3] < xyz.min(0)) or np.any(start[:3, 3] > xyz.max(0)):
                continue
            tip = start @ [0, -0.08, -0.08, 1]
            opening = tube @ [0, 0, 0.09, 1]
            gap = (tip - opening)[:3]
            if np.linalg.norm(gap) < 0.20 or gap @ tube[:3, 2] < 0.10:
                continue
            for case in group:
                starts.append(dict(id=len(starts), anchor_demo=i, **placement, **case,
                                   reference_pose=pose_to_vector(goal).tolist()))
            used.add(i)
            if len(used) == 5:
                return dict(task=TASK, scene=SCENE, seed=SEED, reference_demo=ref,
                            reference_in_container=pose_to_vector(relative[ref]).tolist(), starts=starts)
    raise RuntimeError("Could not find five complete, feasible groups.")


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
