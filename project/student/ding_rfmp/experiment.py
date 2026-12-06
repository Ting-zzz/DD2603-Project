"""Train or run the Ding et al. basic visuomotor RFMP on RB-Y1."""
import argparse
import copy
import csv
import json
import os
import sys
from pathlib import Path

import av
import h5py
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("RBY1_PROJECT", str(Path(__file__).with_name("project.yaml")))

from policy import DingRFMP
from rbylearn.learning.data import episode_folders, load_dataset
from rbylearn.learning.features import pose_to_vector
from rbylearn.learning.policies import load_policy, save_policy
from rbylearn.learning.training import run_folder
from rbylearn.preprocessing import Pipeline
from rbylearn.preprocessing.steps import Normalize, Resample
from rbylearn.project import load_project
from rbylearn.vision.images import scale_image

POSE = "left.ee.pose"
PREV_POSE = "previous.ee.pose"
CAM = "camera_centre"
RGB = CAM + ".image"
PREV_RGB = "previous.image"
ARM, GRIP = "left.commands.arm.ee.pose", "left.commands.gripper"
IMAGE_SIZE = (240, 320)


def read_rgb(demo):
    folder = demo / (CAM + ".colour")
    with h5py.File(folder / "timestamps.h5") as h:
        stamps = h["timestamps"][:] * 1e-6
    with av.open(str(folder / "data.mp4")) as video:
        images = np.stack([scale_image(f.to_ndarray(format="rgb24"), IMAGE_SIZE)
                           for f in video.decode(video=0)])
    if len(images) != len(stamps):
        raise ValueError(f"{folder}: timestamp and video frame counts differ")
    return stamps, images


class Windows(Dataset):
    def __init__(self, episodes, ids, horizon):
        self.episodes, self.horizon = episodes, horizon
        self.windows = [(demo, k) for demo in ids for k in range(len(episodes[demo][0]) - horizon)
                        if episodes[demo][2][max(k-1, 0)] >= 0]
        if not self.windows:
            raise ValueError("No complete observation/action windows in this split.")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        demo, k = self.windows[idx]
        poses, images, frame, actions = self.episodes[demo]
        ref_context = [k, max(k-1, 0)]
        return poses[ref_context], images[frame[ref_context]], actions[k+1:k+1+self.horizon]


def prepare(cfg):
    folder = Path(cfg["dataset"])
    raw = load_dataset(folder, features=[POSE, ARM, GRIP])
    val = cfg["training"]["validation_demos"]
    train = [i for i in range(len(raw)) if i not in val]
    resample = Resample(dt=cfg["policy"]["dt"])
    demos = [resample.forward(d) for d in raw]
    # Fit only on training episodes. Quaternion geometry stays in native units.
    xyz = Normalize(features=[POSE, ARM], dims=[0, 1, 2], method="minmax")
    grip = Normalize(features=[GRIP], method="minmax")
    training = [demos[i] for i in train]
    xyz.fit(training)
    grip.fit(training)
    xyz.scale[PREV_POSE], xyz.offset[PREV_POSE] = xyz.scale[POSE], xyz.offset[POSE]
    pipeline = Pipeline([xyz, grip])
    episodes = []
    for path, d in zip(episode_folders(folder), demos):
        d = grip.forward(xyz.forward(d))
        stamps, images = read_rgb(path)
        frame = np.searchsorted(stamps, d[POSE + ".timestamps"] + 1e-9, side="right") - 1
        actions = np.concatenate((d[ARM], d[GRIP]), axis=-1).astype("float32")
        episodes.append((d[POSE].astype("float32"), images, frame, actions))
    n = cfg["policy"]["chunk_size"]
    return Windows(episodes, train, n), Windows(episodes, val, n), pipeline, train, val


def recorded_starts(cfg, pipe):
    """First recorded centre image and contemporaneous wrist pose for each held-out demo."""
    from rbylearn.utils.geometry import quat_slerp
    folder = Path(cfg["dataset"])
    raw = load_dataset(folder, features=[POSE])
    paths = episode_folders(folder)
    starts = []
    for demo in cfg["training"]["validation_demos"]:
        stamps, images = read_rgb(paths[demo])
        poses, times = raw[demo][POSE], raw[demo][POSE + ".timestamps"]
        i = min(np.searchsorted(stamps, times[0]), len(stamps) - 1)
        j = np.clip(np.searchsorted(times, stamps[i], side="right") - 1, 0, len(times) - 2)
        f = np.clip((stamps[i] - times[j]) / max(times[j+1] - times[j], 1e-12), 0, 1)
        pose = np.r_[poses[j,:3] * (1-f) + poses[j+1,:3] * f, quat_slerp(poses[j,3:], poses[j+1,3:], f)]
        processed_pose = pipe.process_observation({POSE:pose})[POSE]
        starts.append((demo, pose, processed_pose, images[i]))
    return starts


@torch.no_grad()
def check_starts(model, pipe, starts, samples=16):
    device = next(model.parameters()).device
    limits = yaml.safe_load((ROOT / "configs/safety_configs.yaml").read_text())
    was_training = model.training
    model.eval()
    try:
        with torch.random.fork_rng(devices=[device.index or 0] if device.type=="cuda" else []):
            torch.manual_seed(1234)
            for demo, pose, processed_pose, image in starts:
                # The controller duplicates the current observation on a fresh start.
                obs = model.condition(torch.tensor(processed_pose, device=device).float().expand(1,2,-1),
                                      torch.tensor(image, device=device).expand(1,2,-1,-1,-1))
                first = model.sample_plan(obs.expand(samples,-1))[:,0,:7].cpu().numpy()
                first = pipe.process_action({ARM:first})[ARM]
                distance = np.linalg.norm(first[:,:3] - pose[:3], axis=1)
                angle = np.degrees(2*np.arccos(np.clip(abs(first[:,3:] @ pose[3:]) /
                                   (np.linalg.norm(first[:,3:],axis=1)*np.linalg.norm(pose[3:])), 0, 1)))
                ok = (distance <= limits["max_ee_step"]) & (angle <= limits["max_ee_rotation_step_deg"])
                print(f"  demo {demo}: {ok.sum()}/{samples} within first-step pose limits; "
                      f"median {100*np.median(distance):.1f} cm, {np.median(angle):.1f} deg", flush=True)
    finally:
        model.train(was_training)


def train(cfg):
    t, p = cfg["training"], cfg["policy"]
    torch.manual_seed(t["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data, valid_data, pipe, train_ids, val_ids = prepare(cfg)
    model = DingRFMP(p["chunk_size"], p["nfe"], p["prior_std"],
                     observe_wrist_orientation=p.get("observe_wrist_orientation", False)).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    folder = run_folder(cfg.get("output_dir", "policies"), cfg["policy_name"], False)
    (folder / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (folder / "split.json").write_text(json.dumps(dict(training=train_ids, validation=val_ids)))
    print(f"{len(train_data)} training windows, {len(valid_data)} validation windows on {device} → {folder}", flush=True)

    def save(name):
        # The course loader also runs on CPU-only machines.
        ema.cpu()
        dest = folder / "checkpoints" / name
        tmp = dest.with_suffix(".tmp")
        save_policy(tmp, ema, pipe, {POSE:7, PREV_POSE:7, RGB:230400, PREV_RGB:230400},
                    {ARM:7, GRIP:1}, p["dt"], cfg, p["chunk_size"], p["execute_steps"],
                    images=[dict(name=RGB, camera=CAM, size=list(IMAGE_SIZE))],
                    initial_pose=json.loads((Path(cfg["dataset"])/"dataset_config.json").read_text()).get("initial_pose"))
        tmp.replace(dest)
        ema.to(device)

    starts = recorded_starts(cfg, pipe)
    best = float("inf")
    with (folder / "losses.csv").open("w") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_rfmp", "validation_ema_rfmp"])
        for epoch in range(t["epochs"]):
            indices = torch.randperm(len(train_data)).split(t["batch_size"])
            total = 0.0
            for batch in indices:
                opt.zero_grad(set_to_none=True)
                for poses, images, actions in DataLoader(train_data, sampler=batch.tolist(), batch_size=t["microbatch"]):
                    loss = model.loss(poses.to(device), images.to(device), actions.to(device))
                    (loss * (len(poses)/len(batch))).backward()
                    total += loss.item() * len(poses)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1-t["ema_decay"])
            score = 0.0
            with torch.no_grad(), torch.random.fork_rng(devices=[device.index or 0] if device.type=="cuda" else []):
                torch.manual_seed(t["seed"])
                for poses, images, actions in DataLoader(valid_data, batch_size=t["microbatch"]):
                    score += ema.loss(poses.to(device), images.to(device), actions.to(device)).item()*len(poses)
            score /= len(valid_data)
            writer.writerow([epoch, total/len(train_data), score])
            log.flush()
            if epoch % 25 == 0 or epoch == t["epochs"] - 1:
                for name, net in (("current", model), ("EMA", ema)):
                    print(f"Epoch {epoch} recorded starts ({name} weights)", flush=True)
                    check_starts(net, pipe, starts)
            if score < best:
                best = score
                save("best.pt")
            print(f"epoch {epoch:3d}  train {total/len(train_data):.5f}  validation {score:.5f}", flush=True)
        save("last.pt")
    return folder


def run(cfg, args):
    from run_policy import PolicyController
    from rbylearn.vision.pointclouds import camera_frames
    from rbylearn.vision.images import Images

    class RGBController(PolicyController):
        """Keep two consecutive control observations even during open-loop execution."""
        def __init__(self, *a, **kw):
            self.pair = None
            self.image_reader = Images([dict(name=RGB, camera=CAM, size=list(IMAGE_SIZE))])
            super().__init__(*a, **kw)
            self.policy.to("cuda" if torch.cuda.is_available() else "cpu")

        def get_observation(self, start_time=0.0, step=0):
            obs = super().get_observation(start_time, step)
            if start_time and obs.cameras and CAM in obs.cameras:
                current = (pose_to_vector(obs.ee_poses["left"]), self.image_reader(camera_frames(obs.cameras))[RGB])
                previous = current if step == 0 or self.pair is None else self.pair[0]
                self.pair = current, previous
            return obs

        def control_law(self, obs):
            if self.pair is None or not obs.cameras or CAM not in obs.cameras:
                raise RuntimeError("Missing centre RGB observation")
            current, previous = self.pair
            self.goal.update({RGB:current[1], PREV_POSE:previous[0], PREV_RGB:previous[1]})
            return super().control_law(obs)

    if args.command == "evaluate":
        import evaluate_sim
        from unittest.mock import patch
        with patch.object(evaluate_sim, "PolicyController", RGBController), patch.object(sys, "argv",
                ["evaluate_sim.py", "--checkpoint", args.checkpoint or cfg["evaluate"]["checkpoint"],
                 "--demos", *args.demos]):
            evaluate_sim.main()
        return
    r = cfg["run"]
    controller = RGBController(args.checkpoint or r["checkpoint"], args.demo, r["speed"], duration=r["duration"],
                               panel=r["panel"], wait_for_enter=r["wait_for_enter"])
    try:
        controller.run()
    finally:
        if controller.vision is not None:
            controller._vision_stop.set()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "check", "run", "evaluate"])
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("project.yaml"))
    parser.add_argument("--demo", type=int, default=0)
    parser.add_argument("--demos", nargs="+", default=["validation"])
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    cfg = load_project(args.config, defaults=False)
    if args.command == "train":
        train(cfg)
    elif args.command == "check":
        saved = load_policy(args.checkpoint or cfg["run"]["checkpoint"])
        net = saved["policy"].to("cuda" if torch.cuda.is_available() else "cpu")
        check_starts(net, saved["pipeline"], recorded_starts(saved["config"], saved["pipeline"]))
    else:
        run(cfg, args)
