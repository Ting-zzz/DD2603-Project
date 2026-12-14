"""Reproduce the tabletop test starts on stdout using only the training split."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import Delaunay, distance
from scipy.spatial.transform import Rotation

from rbylearn.learning.data import load_dataset
from rbylearn.learning.features import pose_to_vector, vector_to_pose
from rbylearn.sim.launcher import make_simulation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TASK = "insertion_container_with_obstacle"
SCENE = "scenes/insertion_tabletop_obstacle.xml"
ANGLES = (30, 90, 120, 150)
SEED = 2603
ARM, WRIST = "left.arm.joints.position", "left.ee.pose"


def training_examples():
    splits = [json.loads((ROOT / "policies" / f"{m}_{TASK}" / "split.json").read_text())
              for m in ("EFMP", "RFMP")]
    if splits[0] != splits[1]:
        raise ValueError("Both policies must have the same training split.")
    episodes = load_dataset(ROOT / "datasets" / TASK, features=[ARM, WRIST, "container.pose"])
    return {i: episodes[i] for i in splits[0]["training"]}


def reference(train):
    # Keep one demonstrated end pose relative to the container across all starts.
    ends = {i: np.linalg.inv(vector_to_pose(e["container.pose"][-1])) @ vector_to_pose(e[WRIST][-1])
            for i, e in train.items()}
    rotations = {i: Rotation.from_matrix(t[:3, :3]) for i, t in ends.items()}
    ref = min(train, key=lambda i: sum((rotations[i].inv() * r).magnitude() for r in rotations.values()))
    return ref, ends[ref]


def placements(train, rng):
    """Spread five new centres across the demonstrated tabletop region."""
    ids = list(train)
    xy = np.array([train[i]["meta"]["container_start"][:2] for i in ids])
    candidates = rng.uniform(xy.min(0), xy.max(0), (4096, 2))
    candidates = candidates[Delaunay(xy).find_simplex(candidates) >= 0]
    distances = distance.cdist(candidates, xy)
    nearest = distances.argmin(1)
    scores = distances.min(1)
    eligible = scores >= 0.0075
    for group in range(5):
        if not eligible.any():
            raise ValueError("Could not sample five distinct tabletop placements.")
        k = np.argmax(np.where(eligible, scores, -1))
        yield ids[nearest[k]], candidates[k]
        # After the first point, maximize separation from previous test centres.
        eligible &= nearest != nearest[k]
        separation = np.linalg.norm(candidates - candidates[k], axis=1)
        scores = separation if group == 0 else np.minimum(scores, separation)


class Arm:
    """Offline forward and inverse kinematics for the left arm with a fixed torso."""

    def __init__(self, sim, robot, dynamics, meta):
        self.dynamics = dynamics
        self.state = dynamics.make_state(["base", "ee_left", "ee_right"], robot.robot_joint_names)
        self.q = sim.q()
        self.q[list(robot.torso_idx)] = meta["torso_q"]
        self.q[list(robot.right_arm_idx)] = meta["right_arm_q"]
        self.left = list(robot.left_arm_idx)
        self.low = dynamics.get_limit_q_lower(self.state)
        self.high = dynamics.get_limit_q_upper(self.state)

    def wrist(self, joints):
        self.q[self.left] = joints
        self.state.set_q(self.q)
        self.dynamics.compute_forward_kinematics(self.state)
        return self.dynamics.compute_transformation(self.state, 0, 1)

    def solve(self, target, seed):
        def residual(joints):
            wrist = self.wrist(joints)
            error = Rotation.from_matrix(target[:3, :3].T @ wrist[:3, :3])
            return np.r_[wrist[:3, 3] - target[:3, 3], error.as_rotvec()]

        lo = self.low[self.left] + np.deg2rad(1)
        hi = self.high[self.left] - np.deg2rad(1)
        result = minimize(lambda x: np.sum((x - seed)**2), np.clip(seed, lo, hi),
                          jac=lambda x: 2 * (x - seed), method="SLSQP",
                          bounds=list(zip(lo, hi)), constraints={"type": "eq", "fun": residual},
                          options={"ftol": 1e-11, "maxiter": 100})
        if not result.success or np.linalg.norm(residual(result.x)) > 1e-7:
            raise ValueError("Unable to reach the requested wrist pose.")
        return result.x


def generate():
    train = training_examples()
    ref, relative = reference(train)
    sim, robot, dynamics, _, gripper = make_simulation(scene=ROOT / SCENE)
    # Rotate about the wrist-to-tip line. Both points stay matched across angles.
    _, centre, rotation, _ = gripper.in_hand["rod"]
    tip = centre + rotation[:, 2] * sim.model.geom("rod_in_hand").size[1]
    axis = tip / np.linalg.norm(tip)
    rng = np.random.default_rng(SEED)
    starts = []
    for anchor, xy in placements(train, rng):
        demo = train[anchor]
        meta = demo["meta"]
        arm = Arm(sim, robot, dynamics, meta)
        tube = [*xy, *meta["container_start"][2:]]
        goal = vector_to_pose(tube) @ relative
        direction = rng.normal(size=3)
        xyz = demo[WRIST][0, :3] + rng.uniform(0.01, 0.02) * direction / np.linalg.norm(direction)
        joints = demo[ARM][0].astype(float)
        for angle in ANGLES:
            target = np.eye(4)
            target[:3, 3] = xyz
            target[:3, :3] = goal[:3, :3] @ Rotation.from_rotvec(axis * angle, degrees=True).as_matrix()
            joints = arm.solve(target, joints)
            starts.append(dict(id=len(starts), anchor_demo=anchor, theta_deg=angle,
                               torso_q=meta["torso_q"], right_arm_q=meta["right_arm_q"],
                               left_arm_q=joints.tolist(), left_ee_pose=pose_to_vector(target).tolist(),
                               container_pose=tube, container_start=tube, obstacle_start=meta["obstacle_start"],
                               reference_pose=pose_to_vector(goal).tolist()))
    return dict(task=TASK, scene=SCENE, seed=SEED, reference_demo=ref,
                reference_in_container=pose_to_vector(relative).tolist(), starts=starts)


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
