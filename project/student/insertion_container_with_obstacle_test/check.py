"""Verify the frozen obstacle starts offline, without loading or running either policy."""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial import Delaunay, distance
from scipy.spatial.transform import Rotation

from rbylearn.learning.features import vector_to_pose
from rbylearn.sim.gripper import place_object
from rbylearn.sim.launcher import make_simulation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from student.insertion_container_with_obstacle_test.generate import (
    ANGLES, ARM, SCENE, TASK, WRIST, Arm, reference, training_examples,
)


def tip_position(sim):
    rod = sim.data.body("rod_in_hand")
    return rod.xpos + sim.model.geom("rod_in_hand").size[1] * rod.xmat.reshape(3, 3)[:, 2]


def check_joints(sim, arm, joints, bounds, label, initial=False):
    wrist = arm.wrist(joints)
    if not np.all((arm.low <= arm.q) & (arm.q <= arm.high)):
        raise ValueError(f"{label} exceeds joint limits.")
    lower, upper = bounds
    for pose in (wrist, arm.dynamics.compute_transformation(arm.state, 0, 2)):
        if not np.all((lower <= pose[:3, 3]) & (pose[:3, 3] <= upper)):
            raise ValueError(f"{label} exceeds the wrist workspace.")
    clearance = arm.dynamics.detect_collisions_or_nearest_links(arm.state, 1)[0].distance
    if clearance < (0.02 if initial else 0.0):
        raise ValueError(f"{label} has insufficient robot link clearance.")
    sim.data.qpos[sim.qpos_adr] = arm.q
    mujoco.mj_forward(sim.model, sim.data)
    # Free-standing objects may touch the tabletop. Reject all other contacts.
    for contact in sim.data.contact:
        pair = {sim.model.geom(i).name for i in contact.geom}
        if pair not in ({"table_top", "container_bottom"}, {"table_top", "obstacle_box"}):
            raise ValueError(f"{label} has unexpected contact between {pair}.")
    return wrist


def check_route(sim, arm, bounds, case, demo):
    """Test a sampled route over the obstacle. No waypoint goes to the policy."""
    goal = vector_to_pose(case["reference_pose"])
    approach = goal.copy()
    approach[2, 3] += 0.09
    # Use the first half of the training reference's over-route, then adapt
    # its descent to the new container. Check every connecting segment too.
    recorded = demo[ARM].astype(float)
    finish = arm.solve(goal, recorded[-1])
    ready = arm.solve(approach, finish)
    via = recorded[np.linspace(0, len(recorded) // 2, 11, dtype=int)]
    route = [np.array(case["left_arm_q"]), *via, ready, finish]
    for a, b in zip(route, route[1:]):
        steps = int(np.ceil(np.max(np.abs(b - a)) / np.deg2rad(0.5))) + 1
        for joints in np.linspace(a, b, steps):
            check_joints(sim, arm, joints, bounds, f"Route from start {case['id']}")
    tube = vector_to_pose(case["container_start"])
    tip = tube[:3, :3].T @ (tip_position(sim) - tube[:3, 3])
    radius, half_height = sim.model.geom("container").size[:2]
    if np.linalg.norm(tip[:2]) >= radius or abs(tip[2]) >= half_height:
        raise ValueError(f"Route from start {case['id']} misses the container.")


def check(paths=False):
    test = json.loads((HERE / "starts.json").read_text())
    starts = test["starts"]
    if (test["task"], test["scene"]) != (TASK, SCENE) or [s["id"] for s in starts] != list(range(20)):
        raise ValueError("Expected 20 ordered tabletop obstacle starts.")
    train = training_examples()
    ref, relative = reference(train)
    if test["reference_demo"] != ref:
        raise ValueError("Unexpected reference demonstration.")
    np.testing.assert_allclose(vector_to_pose(test["reference_in_container"]), relative, atol=1e-7)
    xy = np.array([e["meta"]["container_start"][:2] for e in train.values()])
    centres = np.array([s["container_start"][:2] for s in starts[::4]])
    if (np.any(Delaunay(xy).find_simplex(centres) < 0) or distance.cdist(centres, xy).min() < 0.0075
            or distance.pdist(centres).min() < 0.02 or len({s["anchor_demo"] for s in starts}) != 5):
        raise ValueError("Expected five new, distinct placements inside the training region.")

    sim, robot, dynamics, _, gripper = make_simulation(scene=ROOT / SCENE)
    workspace = yaml.safe_load((ROOT / "configs/safety_configs.yaml").read_text())["workspace"]
    bounds = np.array([workspace[k] for k in "xyz"]).T
    radius, half_height = sim.model.geom("obstacle_box").size[:2]
    gaps = []
    for case in starts:
        i = case["id"]
        label = f"Start {i}"
        demo = train[case["anchor_demo"]]
        meta = demo["meta"]
        first = starts[i - i % 4]
        if case["anchor_demo"] != first["anchor_demo"] or case["theta_deg"] != ANGLES[i % 4]:
            raise ValueError(f"{label} has an unexpected anchor or angle.")
        for field in ("obstacle_start", "right_arm_q", "torso_q"):
            np.testing.assert_allclose(case[field], meta[field], atol=1e-8)
        np.testing.assert_allclose(case["container_start"][2:], meta["container_start"][2:], atol=1e-8)
        np.testing.assert_allclose(case["container_start"], case["container_pose"], atol=1e-8)
        for name in ("container", "obstacle"):
            place_object(sim, name, case[name + "_start"])
        arm = Arm(sim, robot, dynamics, case)
        arm.q[arm.left] = case["left_arm_q"]
        sim.data.qpos[sim.qpos_adr] = arm.q
        gripper.grasp_in_hand()
        if gripper.holding()["left"] != "rod" or gripper.closing()["right"] != 0:
            raise ValueError(f"{label} has an invalid grasp.")
        wrist = check_joints(sim, arm, case["left_arm_q"], bounds, label, initial=True)
        np.testing.assert_allclose(wrist, vector_to_pose(case["left_ee_pose"]), atol=1e-7)
        offset = np.linalg.norm(wrist[:3, 3] - demo[WRIST][0, :3])
        if not 0.01 <= offset <= 0.02:
            raise ValueError(f"{label} is outside the planned wrist perturbation.")
        tube = vector_to_pose(case["container_start"])
        goal = vector_to_pose(case["reference_pose"])
        np.testing.assert_allclose(goal, tube @ relative, atol=1e-7)
        turn = Rotation.from_matrix(goal[:3, :3].T @ wrist[:3, :3]).as_rotvec(degrees=True)
        np.testing.assert_allclose(np.linalg.norm(turn), case["theta_deg"], atol=1e-5)
        tip = tip_position(sim)
        matched = np.r_[wrist[:3, 3], tip, turn / case["theta_deg"], tube.ravel(), case["obstacle_start"]]
        if i % 4 == 0:
            group = matched
        np.testing.assert_allclose(matched, group, atol=1e-6)

        # A straight line from the actual tip to the reference tip must cross
        # the cylinder. Otherwise the obstacle would be irrelevant for this start.
        local_tip = wrist[:3, :3].T @ (tip - wrist[:3, 3])
        end = goal[:3, 3] + goal[:3, :3] @ local_tip
        delta = np.linspace(tip, end, 101) - sim.data.body("obstacle").xpos
        if not np.any((np.linalg.norm(delta[:, :2], axis=1) < radius) & (abs(delta[:, 2]) < half_height)):
            raise ValueError(f"{label} has an unobstructed direct tip path.")
        opening = tube[:3, 3] + sim.model.geom("container").size[1] * tube[:3, 2]
        gaps.append(np.linalg.norm(tip - opening))
        if gaps[-1] < 0.20:
            raise ValueError(f"{label} starts too close to the opening.")
        if paths:
            check_route(sim, arm, bounds, case, train[ref])
    print("Verified 20 starts at five placements. All direct rod-tip paths cross the obstacle.")
    print(f"Tip to opening {100*min(gaps):.1f}–{100*max(gaps):.1f} cm. "
          f"Minimum placement separation {100*distance.pdist(centres).min():.2f} cm.")
    if paths:
        print("All 20 sampled routes clear the obstacle and end with the tip inside.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", action="store_true")
    check(parser.parse_args().paths)
