"""Verify the frozen starts offline with SDK kinematics and the MuJoCo scene."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from rbylearn.learning.data import load_dataset
from rbylearn.learning.features import vector_to_pose
from rbylearn.sim.launcher import make_simulation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ANGLES = (30, 90, 120, 150)


def clearance(sim, wrist, tube):
    """Bound the whole rod's clearance above the opening during a 30° in-place turn."""
    axis = tube[:3, 2]
    opening = tube[:3, 3] + sim.model.geom("container").size[1] * axis
    rod = sim.data.body("rod_in_hand")
    direction = rod.xmat.reshape(3, 3)[:, 2]
    tip = rod.xpos + sim.model.geom("rod_in_hand").size[1] * direction
    gap = tip - opening

    # The collision capsule is the segment between two sphere centres plus their radius.
    # Each centre can move at most the chord for a 30° sweep about the wrist.
    radius, half_length = sim.model.geom("rod_collision_in_hand").size[:2]
    ends = rod.xpos + np.outer([-half_length, half_length], direction)
    sweep = 2 * np.sin(np.deg2rad(15)) * np.linalg.norm(ends - wrist[:3, 3], axis=1)
    lower_bound = np.min((ends - opening) @ axis - radius - sweep)
    return np.linalg.norm(gap), gap @ axis, lower_bound


def check_path(case, q, seed, robot, dynamics, state, sim, gripper, lower, upper):
    """Look for a geometric route only. No path is sent to the policy or controller."""
    idx = list(robot.left_arm_idx)
    start = q[idx].copy()
    low = dynamics.get_limit_q_lower(state)[idx] + np.deg2rad(1)
    high = dynamics.get_limit_q_upper(state)[idx] - np.deg2rad(1)

    def wrist(arm):
        q[idx] = arm
        state.set_q(q)
        dynamics.compute_forward_kinematics(state)
        return dynamics.compute_transformation(state, 0, 1)

    def solve(target, initial):
        def residual(arm):
            T = wrist(arm)
            rotation = Rotation.from_matrix(target[:3, :3].T @ T[:3, :3])
            return np.r_[T[:3, 3] - target[:3, 3], rotation.as_rotvec()]

        solution = minimize(lambda a: np.sum((a - initial)**2), np.clip(initial, low, high),
                            jac=lambda a: 2 * (a - initial), method="SLSQP",
                            constraints={"type": "eq", "fun": residual}, bounds=list(zip(low, high)),
                            options={"ftol": 1e-10, "maxiter": 120})
        if not solution.success or np.linalg.norm(residual(solution.x)) > 1e-6:
            raise ValueError(f"Could not verify an insertion route for start {case['id']}.")
        return solution.x

    tube = vector_to_pose(case["container_pose"])
    goal = vector_to_pose(case["reference_pose"])
    approach = goal.copy()
    approach[:3, 3] += 0.09 * tube[:3, 2]
    finish = solve(goal, seed)
    ready = solve(approach, finish)
    route = [start, ready, finish]
    if case["theta_deg"] == 30:
        # Test whether the wrist can approach continuously while making the turn.
        first = wrist(start)
        midway = approach.copy()
        midway[:3, 3] = (first[:3, 3] + approach[:3, 3]) / 2
        turn = Rotation.from_matrix(first[:3, :3].T @ approach[:3, :3])
        midway[:3, :3] = first[:3, :3] @ Rotation.from_rotvec(turn.as_rotvec() / 2).as_matrix()
        route.insert(1, solve(midway, (start + ready) / 2))

    previous_distance = np.inf
    for a, b in zip(route, route[1:]):
        samples = int(np.ceil(np.max(np.abs(b - a)) / np.deg2rad(0.5))) + 1
        for arm in np.linspace(a, b, samples):
            xyz = wrist(arm)[:3, 3]
            sim.data.qpos[sim.qpos_adr] = q
            gripper.grasp_in_hand()
            if (not np.all((lower <= xyz) & (xyz <= upper)) or sim.data.ncon
                    or dynamics.detect_collisions_or_nearest_links(state, 1)[0].distance <= 0):
                raise ValueError(f"Sampled path is blocked at start {case['id']}.")
            distance = np.linalg.norm(xyz - goal[:3, 3])
            if case["theta_deg"] == 30 and distance > previous_distance + 1e-7:
                raise ValueError(f"Sampled path retreats at start {case['id']}.")
            previous_distance = distance
    rod = sim.data.body("rod_in_hand")
    tip = rod.xpos + sim.model.geom("rod_in_hand").size[1] * rod.xmat.reshape(3, 3)[:, 2]
    tip_local = tube[:3, :3].T @ (tip - tube[:3, 3])
    radius, half_length = sim.model.geom("container").size[:2]
    if np.linalg.norm(tip_local[:2]) >= radius or abs(tip_local[2]) >= half_length:
        raise ValueError(f"Reference misses the opening at start {case['id']}.")


def check(paths=False):
    test = json.loads((HERE / "starts.json").read_text())
    starts = test["starts"]
    if test["task"] != "insertion_container" or test["scene"] != "scenes/insertion_container.xml":
        raise ValueError("Expected the varying-container scene and dataset.")
    if [case["id"] for case in starts] != list(range(20)):
        raise ValueError("Expected start IDs 0–19 in order.")

    dataset = ROOT / "datasets" / test["task"]
    train = json.loads((dataset / "split.json").read_text())["training"]
    episodes = load_dataset(dataset, features=["left.ee.pose", "container.pose", "left.arm.joints.position"])
    if test["reference_demo"] not in train:
        raise ValueError("Reference must come from the training set.")
    demo = episodes[test["reference_demo"]]
    relative = np.linalg.inv(vector_to_pose(demo["container.pose"][-1])) @ vector_to_pose(demo["left.ee.pose"][-1])
    np.testing.assert_allclose(vector_to_pose(test["reference_in_container"]), relative, atol=1e-7)

    sim, robot, dynamics, _, gripper = make_simulation(scene=ROOT / test["scene"])
    state = dynamics.make_state(["base", "ee_left", "ee_right"], robot.robot_joint_names)
    low, high = dynamics.get_limit_q_lower(state), dynamics.get_limit_q_upper(state)
    workspace = yaml.safe_load((ROOT / "configs/safety_configs.yaml").read_text())["workspace"]
    lower, upper = np.array([workspace[k] for k in "xyz"]).T
    groups, gaps = {}, []
    for case in starts:
        label = f"Start {case['id']}"
        q = sim.q()
        for chain in ("torso", "right_arm", "left_arm"):
            q[list(getattr(robot, chain + "_idx"))] = case[chain + "_q"]
        if not np.all((low <= q) & (q <= high)):
            raise ValueError(f"{label} violates joint limits.")
        state.set_q(q)
        dynamics.compute_forward_kinematics(state)
        left, right = (dynamics.compute_transformation(state, 0, i) for i in (1, 2))
        if not all(np.all((lower <= T[:3, 3]) & (T[:3, 3] <= upper)) for T in (left, right)):
            raise ValueError(f"{label} is outside the wrist workspace.")
        sim.data.qpos[sim.qpos_adr] = q
        gripper.grasp_in_hand()  # Also updates the scene's contacts.
        if gripper.holding()["left"] != "rod" or gripper.closing()["right"] <= 0:
            raise ValueError(f"{label} has an invalid initial grasp.")
        if sim.data.ncon or dynamics.detect_collisions_or_nearest_links(state, 1)[0].distance < 0.02:
            raise ValueError(f"{label} has contact or insufficient robot link clearance.")

        tube = vector_to_pose(case["container_pose"])
        goal = vector_to_pose(case["reference_pose"])
        for body, T in (("EE_BODY_L", left), ("EE_BODY_R", right), ("container", tube)):
            observed = sim.data.body(body)
            np.testing.assert_allclose(observed.xpos, T[:3, 3], atol=2e-6, err_msg=label)
            np.testing.assert_allclose(observed.xmat.reshape(3, 3), T[:3, :3], atol=2e-6, err_msg=label)
        np.testing.assert_allclose(left, vector_to_pose(case["left_ee_pose"]), atol=1e-7, err_msg=label)
        np.testing.assert_allclose(goal, tube @ relative, atol=1e-7, err_msg=label)
        turn = Rotation.from_matrix(goal[:3, :3].T @ left[:3, :3]).as_rotvec(degrees=True)
        angle, anchor = case["theta_deg"], case["anchor_demo"]
        if anchor not in train or angle not in ANGLES or abs(np.linalg.norm(turn) - angle) > 1e-5:
            raise ValueError(f"{label} has an invalid anchor or angle.")
        if angle == 30:
            gap = clearance(sim, left, tube)
            if gap[0] < 0.20 or gap[1] < 0.10 or gap[2] <= 0:
                raise ValueError(f"{label} has insufficient room to turn.")
            gaps.append(gap)
        matched = np.r_[left[:3, 3], turn / angle, tube.ravel(), case["torso_q"], case["right_arm_q"]]
        group = groups.setdefault(anchor, {})
        if group:
            np.testing.assert_allclose(matched, next(iter(group.values())), atol=1e-7, err_msg=label)
        group[angle] = matched
        if paths:
            seed = episodes[anchor]["left.arm.joints.position"][-1].astype(float)
            check_path(case, q.copy(), seed, robot, dynamics, state, sim, gripper, lower, upper)

    if len(groups) != 5 or any(sorted(g) != list(ANGLES) for g in groups.values()):
        raise ValueError("Expected five matched groups containing all four angles.")
    centres = [np.array(c["container_pose"][:3]) for c in starts if c["theta_deg"] == 30]
    if min(np.linalg.norm(a - b) for i, a in enumerate(centres) for b in centres[:i]) < 0.035:
        raise ValueError("Container centres must be separated by at least 3.5 cm.")
    print("Verified 20 starts across five placements, four angles each, with no initial contacts.")
    distance, axial, bound = np.min(gaps, axis=0) * 100
    print(f"30° minima: tip to opening {distance:.1f} cm, axial gap {axial:.1f} cm, "
          f"whole-rod clearance lower bound during an in-place turn ≈ {bound:.1f} cm.")
    if paths:
        print("All 20 sampled routes reach insertion without contact. All five 30° routes approach without retreat.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", action="store_true", help="Also test sampled insertion routes offline")
    check(parser.parse_args().paths)
