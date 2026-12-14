"""Run the insertion_container comparison with its own local camera simulator."""
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from student.fixed_container_test.benchmark import main


@contextmanager
def simulator(test, *, here=HERE, validate=None):
    """Use a separate scene and ports, leaving other simulator sessions alone."""
    from rbylearn.gripper import Gripper
    from rbylearn.utils.config import robot_config

    if validate is None:
        from student.insertion_container_test.check import check as validate
    config = robot_config(here / "sim.toml")
    for address in (config.address, config.gripper_address, config.camera_address):
        host, port = address.split(":")
        if config.target != "sim" or host != "localhost":
            raise ValueError("This benchmark requires the dedicated localhost simulator.")
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", int(port))) == 0:
                raise RuntimeError(f"Simulator port {port} is already in use.")
    validate()
    scene = ROOT / test["scene"]
    cmd = [sys.executable, "-m", "rbylearn.sim.launcher", "--scene", str(scene), "--headless"]
    server = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True)
    try:
        for _ in range(120):
            if server.poll() is not None:
                raise RuntimeError(f"Simulator exited with status {server.returncode}.")
            try:
                hands = Gripper(config.gripper_address, timeout=0.25)
            except TimeoutError:
                time.sleep(0.1)
                continue
            try:
                if Path(hands.scene()).resolve() != scene:
                    raise RuntimeError("Server reported the wrong insertion scene.")
            finally:
                hands.close()
            break
        else:
            raise TimeoutError(f"The simulator for {test['task']} did not start.")
        yield
    finally:
        if server.poll() is None:
            server.send_signal(signal.SIGINT)
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.terminate()
                server.wait()


if __name__ == "__main__":
    os.environ["RBY1_CONFIG"] = str(HERE / "sim.toml")
    os.environ["RBY1_TARGET"] = "sim"
    main(HERE, simulator)
