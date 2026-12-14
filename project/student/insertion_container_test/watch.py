"""Watch the running varying-container benchmark in a separate MuJoCo window."""
from contextlib import closing
import json
from pathlib import Path
import time

import grpc
import mujoco.viewer

from rbylearn.gripper import Gripper
from rbylearn.sim.gripper import place_object as place_local_object
from rbylearn.sim.launcher import make_simulation
from rbylearn.sim.models import import_rby1_api
from rbylearn.utils.config import robot_config

HERE = Path(__file__).resolve().parent


def watch(here=HERE):
    config = robot_config(here / "sim.toml")
    addresses = (config.address, config.gripper_address)
    if config.target != "sim" or not all(a and a.startswith("localhost:") for a in addresses):
        raise ValueError("The viewer requires the benchmark's local simulator.")
    scene = here.parents[1] / json.loads((here / "starts.json").read_text())["scene"]
    import_rby1_api()
    from rb.api import robot_state_pb2, robot_state_service_pb2_grpc

    with (closing(Gripper(config.gripper_address, timeout=1)) as hands,
          grpc.insecure_channel(config.address) as channel):
        if Path(hands.scene() or "").resolve() != scene:
            raise RuntimeError("The simulator is running a different scene.")
        states = robot_state_service_pb2_grpc.RobotStateServiceStub(channel)
        request = robot_state_pb2.GetRobotStateRequest()
        local, _, _, _, fingers = make_simulation(config.sim_variant, scene)

        # The server reports the free rod's pose even while it follows the hand.
        # The local scene only displays measured poses and never steps physics.
        fingers.show_copy("rod", False)
        with mujoco.viewer.launch_passive(
            local.model, local.data, show_left_ui=False, show_right_ui=False
        ) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = ((0.48, 0.32, 0.88) if "obstacle" in fingers.objects
                                        else (0.35, 0.05, 1.05))
                viewer.cam.distance = 1.7
                viewer.cam.azimuth = 150
                viewer.cam.elevation = -15
            first_frame = True
            while viewer.is_running():
                start = time.monotonic()
                joints = states.GetRobotState(request, timeout=1).robot_state.position
                closing_values = hands.state()
                objects = hands.objects()
                with viewer.lock():
                    local.data.qpos[local.qpos_adr] = joints
                    fingers.moving.update(closing_values)
                    fingers.place_fingers()
                    for name, pose in objects.items():
                        place_local_object(local, name, pose)
                viewer.sync()
                if first_frame:
                    print("Watching the live benchmark. Close the window to stop watching.", flush=True)
                    first_frame = False
                time.sleep(max(0, 1 / 15 - (time.monotonic() - start)))


def main(here=HERE):
    try:
        watch(here)
    except KeyboardInterrupt:
        pass
    except (TimeoutError, grpc.RpcError) as error:
        raise SystemExit("Cannot reach the benchmark. Check that the local simulator is still running.") from error


if __name__ == "__main__":
    main()
