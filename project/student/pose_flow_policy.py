"""Riemannian flow matching for wrist poses and gripper commands."""

import argparse
import json
import math
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from rbylearn.control_robot import ControlRobot
from rbylearn.learning.policies import POLICIES, feature_slices
from rbylearn.preprocessing import STEPS, Pipeline, ProcessStep
from rbylearn.preprocessing.steps import Normalize, TS
from rbylearn.project import load_project


# Training follows loss() from a noisy wrist pose to a demonstrated command.
# In the simulator, predict() uses forward() repeatedly to build one command chunk.

# A pose command stores XYZ, a unit quaternion in [w, x, y, z] order, and grip.
# An update stores XYZ, a three-component rotation update, and grip.
COMMAND_SIZE = 8
UPDATE_SIZE = 7
XYZ = slice(0, 3)
QUATERNION = slice(3, 7)
ROTATION_UPDATE = slice(3, 6)
COMMAND_GRIP = slice(7, 8)
UPDATE_GRIP = slice(6, 7)


def multiply_quaternions(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Compose rotations using the Hamilton product."""
    first_scalar, first_vector = first[..., :1], first[..., 1:]  # Split w from (x, y, z) on the last axis.
    second_scalar, second_vector = second[..., :1], second[..., 1:]
    scalar = first_scalar * second_scalar - (first_vector * second_vector).sum(dim=-1, keepdim=True)
    vector = (
        first_scalar * second_vector
        + second_scalar * first_vector
        + torch.linalg.cross(first_vector, second_vector)
    )
    return torch.cat((scalar, vector), dim=-1)


def quat_exp(start: torch.Tensor, rotation_update: torch.Tensor) -> torch.Tensor:
    """Apply the quaternion exponential at start using a three-component local tangent."""
    # The vector points along the rotation axis. Its length is half the physical angle in radians.
    half_angle = rotation_update.norm(dim=-1, keepdim=True)
    # torch.sinc gives sin(half_angle) / half_angle here, including the limit of 1 at zero.
    vector = torch.sinc(half_angle / math.pi) * rotation_update
    rotation_step = torch.cat((half_angle.cos(), vector), dim=-1)
    orientation = multiply_quaternions(start, rotation_step)
    # Remove numerical drift from repeated quaternion products during integration.
    return nn.functional.normalize(orientation, dim=-1)


def quat_log(start: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Return the shortest logarithm from start to goal in start's local tangent coordinates."""
    # For a unit quaternion, negating its vector part gives the inverse. Removing
    # the starting orientation leaves just the rotation needed to reach the goal.
    inverse_start = torch.cat((start[..., :1], -start[..., 1:]), dim=-1)
    relative_rotation = multiply_quaternions(inverse_start, goal)

    # Both signs describe the same rotation. The positive scalar gives the shorter arc.
    relative_rotation = torch.where(relative_rotation[..., :1] < 0, -relative_rotation, relative_rotation)
    vector = relative_rotation[..., 1:]
    vector_length = vector.norm(dim=-1, keepdim=True)
    half_angle = torch.atan2(vector_length, relative_rotation[..., :1])
    epsilon = torch.finfo(relative_rotation.dtype).eps
    # Recover axis times half-angle. For tiny rotations the vector already approximates that update.
    scale = torch.where(vector_length > epsilon, half_angle / vector_length.clamp_min(epsilon), 1.0)
    return scale * vector


def apply_pose_update(action: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
    """Add translation and grip, and compose the rotation with the current orientation."""
    position = action[..., XYZ] + update[..., XYZ]
    orientation = quat_exp(action[..., QUATERNION], update[..., ROTATION_UPDATE])
    grip = action[..., COMMAND_GRIP] + update[..., UPDATE_GRIP]
    return torch.cat((position, orientation, grip), dim=-1)


def pose_update_between(start: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Find the seven-component update that moves one action to another."""
    translation = goal[..., XYZ] - start[..., XYZ]
    rotation = quat_log(start[..., QUATERNION], goal[..., QUATERNION])
    grip_change = goal[..., COMMAND_GRIP] - start[..., COMMAND_GRIP]
    return torch.cat((translation, rotation, grip_change), dim=-1)

# I added a Swish activation function just to copy what they did in their paper. I don't think it's necessary
class LearnableSwish(nn.Module):
    """Smooth activation with a learned slope in the sigmoid."""

    def __init__(self):
        super().__init__()
        self.beta = nn.Parameter(torch.ones(()))  # Each hidden layer learns its own activation slope.

    def forward(self, inputs):
        return inputs * torch.sigmoid(self.beta * inputs)

# This is the Riemannian thingy
class RFMP(nn.Module):
    """Riemannian. Learn wrist-relative pose targets and return absolute poses and gripper commands."""

    def __init__(
        self,
        input_dim,
        output_dim,
        hidden=(64,) * 5,
        source_std=0.3,
        integration_steps=16,
        initialization_seed=0,
        features=None,
        release_weight=1.0,  # Equal weighting by default. The project YAML sets this to 4.
    ):
        super().__init__()
        # The trainer flattens the chunk. Every group of eight output values is one pose and grip.
        self.chunk_size = output_dim // COMMAND_SIZE
        self.wrist_pose_slice = feature_slices(features)["left.ee.pose"]
        self.source_std = source_std  # Spread of the starting action
        self.release_weight = release_weight  # Multiplier for gripper error when the demo commands open.
        self.integration_steps = integration_steps  # Number of integrtions before sending a command.
        # With one action, the network reads 26 observation values, 8 candidate action values and 1 flow time.
        layer_input_width = input_dim + output_dim + 1
        layers = []
        with torch.random.fork_rng(devices=[]):  # Seed the initial weights
            torch.random.default_generator.manual_seed(initialization_seed)
            for layer_output_width in hidden:
                layers.extend([nn.Linear(layer_input_width, layer_output_width), LearnableSwish()])
                layer_input_width = layer_output_width
            # Each predicted endpoint is an offset from the measured wrist (3 XYZ, 3 rotation, 1 grip).
            layers.append(nn.Linear(layer_input_width, UPDATE_SIZE * self.chunk_size))
        self.endpoint_network = nn.Sequential(*layers)

    def wrist_reference(self, observation):
        """Make an action-shaped reference with the measured wrist and zero grip."""
        wrist_pose = observation[:, None, self.wrist_pose_slice]  # Shape is (batch, 1, 7), ready to use across a chunk.
        # Zero is the grip reference for the calculation. The controller receives the final predicted grip.
        return torch.cat((wrist_pose, torch.zeros_like(wrist_pose[..., :1])), dim=-1)

    def sample_source(self, observation, std):
        """Draw one noisy wrist reference and share it across the action chunk."""
        noise = observation.new_empty(len(observation), 1, UPDATE_SIZE).normal_(std=std)
        starting_action = apply_pose_update(self.wrist_reference(observation), noise)
        return starting_action.expand(-1, self.chunk_size, -1)

    def remaining_update(self, observation, actions, flow_time):
        """Find the remaining move from the current sample to the predicted target."""
        # Flatten the chunk within each batch row, then put its values beside that row's observation and time.
        network_input = torch.cat((observation, actions.flatten(start_dim=1), flow_time), dim=-1)
        wrist_offsets = self.endpoint_network(network_input).reshape(-1, self.chunk_size, UPDATE_SIZE)
        # Build the predicted endpoint from the wrist. Measure the remaining move from the current flow sample.
        target_actions = apply_pose_update(self.wrist_reference(observation), wrist_offsets)
        return pose_update_between(actions, target_actions)

    def forward(self, observation, actions, flow_time):
        """Turn the remaining move into a flow rate for the Euler integrator."""
        # Flow time runs from 0 to 1 inside a prediction. Dividing by the fraction left gives the integration rate.
        time_left = 1 - flow_time.unsqueeze(-1)
        return self.remaining_update(observation, actions, flow_time) / time_left

    def loss(self, observation, demonstrated_actions):
        """Learn the remaining wrist and gripper update along the demonstrated flow path."""
        target_actions = demonstrated_actions.reshape(-1, self.chunk_size, COMMAND_SIZE)  # One row per example, one pose and grip per step.
        starting_actions = self.sample_source(observation, self.source_std)
        full_update = pose_update_between(starting_actions, target_actions)
        flow_time = torch.rand_like(observation[:, :1])  # sample a random time
        elapsed = flow_time.unsqueeze(-1)
        # For example, at t = 0.25 the sample has covered a quarter of the XYZ, rotation and grip update.
        intermediate_actions = apply_pose_update(starting_actions, elapsed * full_update)

        # Train on the remaining move so the loss stays finite as the flow approaches time 1.
        expected_remaining = (1 - elapsed) * full_update
        predicted_remaining = self.remaining_update(observation, intermediate_actions, flow_time)
        squared_error = (predicted_remaining - expected_remaining).square()  # One error per update component.

        # Code below added to fix the issue of gripper not opening at the end
        open_command = target_actions[..., COMMAND_GRIP] <= 0.36  # Read the demo's open/close label using the controller's threshold.
        weights = torch.ones_like(squared_error)  # Start all seven components at weight 1 for every action.
        # Set only the gripper column: an open label gets the release weight, a closed label gets 1.
        weights[..., UPDATE_GRIP] = torch.where(open_command, self.release_weight, 1.0)
        return (weights * squared_error).mean()  # Average over the batch, chunk steps, and seven components. MSE

    @torch.no_grad()
    def predict(self, observation):
        """Integrate the learned flow from the wrist reference to one chunk of commands."""
        observation = torch.as_tensor(observation).to(self.endpoint_network[0].weight).reshape(1, -1)
        # Use half the training spread for a less variable starting guess at each replan.
        actions = self.sample_source(observation, self.source_std / 2)

        # The observation is fixed during these Euler steps. Only the action sample changes.
        for step in range(self.integration_steps):
            flow_time = observation.new_full((1, 1), step / self.integration_steps)
            flow_rate = self(observation, actions, flow_time) # This predicts how fast the candidate pose and gripper should change
            actions = apply_pose_update(actions, flow_rate / self.integration_steps) # This advances the candidate by one euler step

        # The course runner splits this flat chunk into commands and converts wrist XYZ back to metres.
        return actions.flatten().cpu().numpy()

class EFMP(nn.Module):
    """Euclidean. Learn wrist-relative pose targets and return absolute poses and gripper commands."""
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden=(64,) * 5,
        source_std=0.3,
        integration_steps=16,
        initialization_seed=0,
        features=None,
        release_weight=1.0,  # Equal weighting by default. The project YAML sets this to 4.
    ):
        super().__init__()
        self.chunk_size = output_dim // COMMAND_SIZE
        self.wrist_pose_slice = feature_slices(features)["left.ee.pose"]
        self.source_std = source_std # Spread of the action during training
        self.integration_steps = integration_steps
        self.release_weight = release_weight # Multiplier for the gripper error to help train opening
        layer_input_width = input_dim + output_dim + 1
        layers = []
        with torch.random.fork_rng(devices=[]): # seed
            torch.random.default_generator.manual_seed(initialization_seed)
            for layer_output_width in hidden:
                layers.extend([nn.Linear(layer_input_width, layer_output_width), LearnableSwish()])
                layer_input_width = layer_output_width
            layers.append(nn.Linear(layer_input_width, output_dim))
            self.endpoint_network = nn.Sequential(*layers)

    def wrist_reference(self, observation):
        """Make an action-shaped reference with the measured wrist and zero grip."""
        wrist_pose = observation[:, None, self.wrist_pose_slice]
        return torch.cat((wrist_pose, torch.zeros_like(wrist_pose[..., :1])), dim=-1)

    def remaining_update(self, observation, actions, flow_time):
        network_input = torch.cat((observation, actions.flatten(start_dim=1), flow_time), dim=-1)
        wrist_offsets = self.endpoint_network(network_input).reshape(-1, self.chunk_size, COMMAND_SIZE) # This calls the network because the network predicts where the wrist should move
        target_actions = self.wrist_reference(observation) + wrist_offsets # This adds the offset to get the absolute pose
        return target_actions - actions

    def forward(self, observation, actions, flow_time):
        """Turn the remaining move into a flow rate for the Euler integrator"""
        time_left = 1 - flow_time.unsqueeze(-1)
        return self.remaining_update(observation, actions, flow_time) / time_left

    def sample_source(self, observation, std):
        """Draw one noisy wrist reference, we share this across the chunk"""
        noise = observation.new_empty(len(observation), 1, UPDATE_SIZE).normal_(std=std)
        starting_action = apply_pose_update(self.wrist_reference(observation), noise)
        return starting_action.expand(-1, self.chunk_size, -1)

    def loss(self, observation, demonstrated_actions):
        """Learn the remaining wrist and gripper update along the flow path"""
        target_actions = demonstrated_actions.reshape(-1, self.chunk_size, COMMAND_SIZE)
        starting_actions = self.sample_source(observation, self.source_std)
        # Choose the target quaternion sign closest to the starting quaternion.
        start_quaternion = starting_actions[..., QUATERNION]
        target_quaternion = target_actions[..., QUATERNION]
        dot = (start_quaternion * target_quaternion).sum(dim=-1, keepdim=True)
        aligned_quaternion = torch.where(dot < 0, -target_quaternion, target_quaternion)
        target_actions = torch.cat((target_actions[..., XYZ], aligned_quaternion, target_actions[..., COMMAND_GRIP]), dim=-1)

        full_update = target_actions - starting_actions  # Flow velocity x_1 - x_0.
        flow_time = torch.rand_like(observation[:, :1])
        elapsed = flow_time.unsqueeze(-1)

        intermediate_actions = starting_actions + elapsed * full_update  # x_t = x_0 + t * (x_1 - x_0).

        expected_remaining = (1 - elapsed) * full_update
        predicted_remaining = self.remaining_update(observation, intermediate_actions, flow_time)
        squared_error = (predicted_remaining - expected_remaining).square()

        # Now we need to fix the issue of gripper not opening again on EFMP Xd
        # I'm not proud of this solution - Diego
        open_command = target_actions[..., COMMAND_GRIP] <= 0.36
        weights = torch.ones_like(squared_error) # All actions weight 1
        weights[..., COMMAND_GRIP] = torch.where(open_command, self.release_weight, 1.0) # Set the weights of gripper error bigger
        return (weights * squared_error).mean() # MSE


    @torch.no_grad()
    def predict(self, observation):
        """Integrate the learned flow from the wrist reference"""
        observation = torch.as_tensor(observation).to(self.endpoint_network[0].weight).reshape(1, -1)
        actions = self.sample_source(observation, self.source_std / 2)
        starting_quaternion = actions[..., QUATERNION]

        for step in range(self.integration_steps):
            flow_time = observation.new_full((1, 1), step / self.integration_steps)
            flow_rate = self(observation, actions, flow_time)
            actions = actions + flow_rate / self.integration_steps

        # Project the final quaternion to unit length after the Euclidean steps.
        quaternion = actions[..., QUATERNION]
        norm = quaternion.norm(dim=-1, keepdim=True)
        quaternion = torch.where(norm <= torch.finfo(quaternion.dtype).eps, starting_quaternion, quaternion)
        quaternion = nn.functional.normalize(quaternion, dim=-1)
        commands = torch.cat((actions[..., XYZ], quaternion, actions[..., COMMAND_GRIP]), dim=-1)
        return commands.flatten().cpu().numpy()

# Everything below is just to connect to the course's pipeline.

# Observation preparation and history
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_CONFIG = PROJECT_ROOT / "student/project.yaml"
WRIST_POSE = "left.ee.pose"
TARGET_POSE = "left.commands.arm.ee.pose"
CONTAINER_POINTCLOUD = "container.pointcloud"
CONTAINER_EMBEDDING = "container.embedding"
PREVIOUS_OBSERVATION = "rfmp.context"

# Put wrist XYZ in robot's base frame, demonstrations have them normalized
class StockPoseCoordinates(Normalize):
    """Put wrist and target XYZ in the same frame and units after stock preprocessing."""

    type = "stock_pose_coordinates"

    def fit(self, episodes):
        # The course pipeline has already fitted the stock scalers on the training demos.
        # Save their XYZ parameters so inference can undo the same transformation.
        self.stock_offset = {}
        self.stock_scale = {}
        for feature, normalizer in self.normalizers.items():
            self.stock_offset[feature] = normalizer.offset[feature][:3].copy()
            self.stock_scale[feature] = normalizer.scale[feature][:3].copy()

        # Fit the wrist scale on base-frame positions from the training demos. Live observations reuse it.
        base_frame_episodes = [self.restore_wrist_in_base_frame(episode) for episode in episodes]
        super().fit(base_frame_episodes)
        # Use the measured wrist's fitted scale for the demonstrated targets as well.
        self.offset[TARGET_POSE] = self.offset[WRIST_POSE].copy()
        self.scale[TARGET_POSE] = self.scale[WRIST_POSE].copy()

    def restore_wrist_in_base_frame(self, frame):
        # Stock wrist XYZ is measured relative to the cloud centre. Undo the scaling,
        # then add the cloud centre in metres to recover the wrist in the robot base frame.
        scaled_centroid = frame[CONTAINER_EMBEDDING][:, :3]
        centroid = scaled_centroid * self.stock_scale[CONTAINER_EMBEDDING] + self.stock_offset[CONTAINER_EMBEDDING]
        wrist_pose = frame[WRIST_POSE].copy()
        wrist_relative_xyz = wrist_pose[:, :3] * self.stock_scale[WRIST_POSE] + self.stock_offset[WRIST_POSE]
        wrist_pose[:, :3] = wrist_relative_xyz + centroid
        return {**frame, WRIST_POSE: wrist_pose}

    def forward(self, frame):
        # Apply the shared XYZ scale. The full stock embedding stays available to the model.
        # Normalize.inverse converts the predicted XYZ back to metres before the controller uses it.
        result = super().forward(self.restore_wrist_in_base_frame(frame))
        # Express centred container XYZ in wrist units so small camera shifts stay small.
        embedding = result[CONTAINER_EMBEDDING].copy()
        # The first three entries are centroid XYZ; the following three keep their fitted PCA values.
        embedding[:, :3] *= self.stock_scale[CONTAINER_EMBEDDING] / self.scale[WRIST_POSE][:3]
        result[CONTAINER_EMBEDDING] = embedding
        return result

    def state(self):
        return {
            **super().state(),
            "stock_offset": {name: value.tolist() for name, value in self.stock_offset.items()},
            "stock_scale": {name: value.tolist() for name, value in self.stock_scale.items()},
        }

    def load_state(self, state):
        super().load_state(state)
        self.stock_offset = {name: np.asarray(value) for name, value in state["stock_offset"].items()}
        self.stock_scale = {name: np.asarray(value) for name, value in state["stock_scale"].items()}

# Pair current observation with the previous one.
class PreviousObservation(ProcessStep):
    """Pair each observation with what the policy saw at its previous replan."""

    type = "rfmp_previous"

    def __init__(self, features=None, stride=1, hooks=None):
        super().__init__(hooks=["dataset"] if hooks is None else hooks)
        self.features = list(features) if features is not None else []
        # With two executed actions per replan, look back two ticks in the demos.
        self.stride = stride
        self.reset()

    def reset(self):
        self.previous_observation: np.ndarray | None = None

    def state(self):
        # Save the history settings. Each new rollout starts with an empty observation buffer.
        return {"features": self.features, "stride": self.stride}

    def load_state(self, state):
        self.features = state.get("features", self.features)
        self.stride = state.get("stride", self.stride)
        self.reset()

    def forward(self, frame):
        feature_rows = [frame[name].reshape(len(frame[name]), -1) for name in self.features]
        observations = np.concatenate(feature_rows, axis=1)  # Each row holds the wrist (7) and container embedding (6).
        timestamps = frame.get(self.features[0] + TS)

        if timestamps is not None:
            # Demo timestamps restart for each corrective-noise copy. Keep the lookback
            # inside its own copy and use that copy's first observation until history exists.
            row_indices = np.arange(len(observations))
            starts_new_copy = np.r_[True, np.diff(timestamps) < 0]
            copy_start_indices = np.maximum.accumulate(np.where(starts_new_copy, row_indices, 0))
            previous_indices = np.maximum(row_indices - self.stride, copy_start_indices)
            previous = observations[previous_indices]
        else:
            # The live pipeline sees one observation per replan. The first uses itself twice.
            previous = observations if self.previous_observation is None else self.previous_observation
            self.previous_observation = observations.copy()

        # Keep the current features and add a separate 13-value history input under rfmp.context.
        return {**frame, PREVIOUS_OBSERVATION: previous}


# The course pipeline looks up these classes by name when it builds or loads its steps.
STEPS[StockPoseCoordinates.type] = StockPoseCoordinates
STEPS[PreviousObservation.type] = PreviousObservation


def reset_observation_history(pipeline):
    for step in pipeline.steps:
        if isinstance(step, PreviousObservation):
            step.reset()


def add_pose_policy_steps(course_steps, execute_steps, observation_features):
    """Keep the course steps in order, then add pose coordinates and replan history."""
    pose_coordinates = {
        "type": "stock_pose_coordinates",
        "features": [WRIST_POSE, TARGET_POSE],
        "method": "minmax",
        "dims": [0, 1, 2],
    }
    observation_history = {
        "type": "rfmp_previous",
        "features": [name for name in observation_features if name != PREVIOUS_OBSERVATION],
        "stride": execute_steps,
        "hooks": ["dataset", "observation"],
    }
    return [*course_steps, pose_coordinates, observation_history]


def link_stock_normalizers(pipeline):
    """Let the student coordinate step read the earlier course steps' fitted scalers."""
    normalizers_by_feature = {}
    for step in pipeline.steps:
        if isinstance(step, StockPoseCoordinates):
            step.normalizers = {
                feature: normalizers_by_feature[feature] for feature in (WRIST_POSE, CONTAINER_EMBEDDING)
            }
        elif isinstance(step, Normalize):
            for feature in step.features:
                normalizers_by_feature[feature] = step


# Training and simulator entry points

# Let the course trainer and checkpoint loader use the class already imported here.
POLICIES["student/pose_flow_policy.py:RFMP"] = RFMP
POLICIES["student/pose_flow_policy.py:EFMP"] = EFMP


def train_policy(config):
    from rbylearn.learning import evaluation, training

    preprocessing = config["preprocessing"]
    execute_steps = config["policy"]["execute_steps"]
    preprocessing["steps"] = add_pose_policy_steps(
        preprocessing["steps"], execute_steps, config["policy"]["input_features"],
    ) # This puts measured wrist and target wrist positions in the same frame / coordinates
    course_pipeline_factory = Pipeline.from_config
    course_offline_rollout = evaluation.rollout
    # The left gripper carries the rod. The container stays in the right hand
    # or stands on the table in the obstacle task.
    stationary_container = Path(config["dataset"]).name in {
        "insertion_container", "insertion_fixed_container_pose", "insertion_container_with_obstacle",
    }

    def build_training_pipeline(steps):
        pipeline = course_pipeline_factory(steps)
        link_stock_normalizers(pipeline)
        return pipeline

    def offline_rollout(saved, start, n_steps, goal=None, context=None):
        pipeline = saved["pipeline"]
        reset_observation_history(pipeline)
        if (
            stationary_container
            and context is not None
            and CONTAINER_POINTCLOUD in context
            and evaluation.moved_arms(saved) == ["left"]
        ):
            # The evaluator translates clouds in its context when the moving hand grips.
            # Feed this demo's stationary container cloud directly to preprocessing.
            context = context.copy()
            container_cloud = context.pop(CONTAINER_POINTCLOUD)
            process_observation = pipeline.process_observation

            def observe_with_stationary_container(frame):
                return process_observation({**frame, CONTAINER_POINTCLOUD: container_cloud})

            with patch.object(pipeline, "process_observation", observe_with_stationary_container):
                return course_offline_rollout(saved, start, n_steps, goal, context)
        return course_offline_rollout(saved, start, n_steps, goal, context)

    # Use the course trainer with our extra steps and clear history between its offline rollouts.
    with (
        patch.object(Pipeline, "from_config", build_training_pipeline),
        patch.object(evaluation, "rollout", offline_rollout),
    ):
        training.train_from_config(config)


def stop_camera_worker(controller):
    vision_thread = getattr(controller, "_vision_thread", None)
    if vision_thread is not None and vision_thread.is_alive():
        controller._vision_stop.set()
        vision_thread.join()


def simulator_rollout(controller, course_rollout, scale, *args, **kwargs):
    """Apply the two step limits only during a confirmed local simulator rollout."""
    reset_observation_history(controller.pipeline)
    if scale == 1.0:
        return course_rollout(controller, *args, **kwargs)
    if not 0 < scale <= 1.25:
        raise ValueError("simulator.ee_step_scale must be in (0, 1.25].")
    config = controller.config
    if (
        config.target != "sim"
        or config.address not in (f"localhost:{config.sim_port}", f"127.0.0.1:{config.sim_port}")
        or not controller.simulated()
        or controller._sets_joints is not True
    ):
        raise RuntimeError("Custom step limits require a confirmed local rby1-sim reset.")

    # Keep logged settings consistent and restore defaults between panel rollouts.
    settings = controller._safety_configs.copy()
    settings["max_ee_step"] *= scale
    settings["max_ee_rotation_step_deg"] *= scale
    distance = settings["max_ee_step"]
    angle = settings["max_ee_rotation_step_deg"]
    print(f"Simulator end-effector step limits: {distance:g} m, {angle:g} degrees")
    with (
        patch.object(controller, "_safety_configs", settings),
        patch.object(controller.safety, "max_ee_step", distance),
        patch.object(controller.safety, "max_ee_rotation_step", math.radians(angle)),
    ):
        return course_rollout(controller, *args, **kwargs)


def evaluate_simulated_grasps():
    """Include the simulator's grasp state alongside its insertion-depth score."""
    import evaluate_sim

    course_score = evaluate_sim.task_result
    course_last_pose = evaluate_sim.last_pose
    hands = None
    stop_reason = None
    stopped_poses = None
    limits = None
    released_inside = []

    course_run = evaluate_sim.PolicyController.run

    def run(controller):
        nonlocal hands, stop_reason, stopped_poses, limits
        course_run(controller)
        hands = controller._hands
        if controller.logger.path is None:
            raise KeyboardInterrupt
        meta = json.loads((controller.logger.path / "meta.json").read_text())
        ended = meta["ended"]
        if ended == "stopped (Ctrl+C)":
            raise KeyboardInterrupt
        stop_reason = ended if ended.startswith("safety stop:") else None
        limits = {key: meta["safety"][key] for key in ("max_ee_step", "max_ee_rotation_step_deg")}
        # A rejected first command precedes the course logger's first wrist sample.
        # Read the stopped simulator once for both wrists, only in that case.
        stopped_poses = controller.get_observation().ee_poses if stop_reason and meta["steps"] == 0 else None

    def last_pose(run, feature):
        if stopped_poses is not None and feature in ("left.ee.pose", "right.ee.pose"):
            return stopped_poses[feature.split(".")[0]]
        return course_last_pose(run, feature)

    def score(objects, right_wrist, starts):
        result = course_score(objects, right_wrist, starts)  # Uses the rod tip and container geometry at the end of the run.
        holding = hands.request({"cmd": "state"})["holding"]
        free = "rod" not in holding.values()
        success = result["rod_inside"] and free and stop_reason is None
        result.update(rod_free_at_end=free, rod_inside_and_free=success,
                      safety_stop=stop_reason is not None, stop_reason=stop_reason, step_limits=limits)
        released_inside.append(success)
        if stop_reason:
            print("Safety stop counted as a failed trial. Continuing evaluation.")
        print(f"Rod {'free' if free else 'held'} at end.")
        return result

    with (
        patch.object(evaluate_sim.PolicyController, "run", run),
        patch.object(evaluate_sim, "last_pose", last_pose),
        patch.object(evaluate_sim, "task_result", score),
    ):
        evaluate_sim.main()
    print(f"Rod inside and released in {sum(released_inside)}/{len(released_inside)} runs.")


def run_in_simulator(command, course_args):
    script_name = "run_policy.py" if command == "run" else "evaluate_sim.py"
    script = PROJECT_ROOT / "scripts" / script_name
    course_rollout = ControlRobot._rollout
    course_run = ControlRobot.run
    scale = float(load_project(PROJECT_CONFIG)["simulator"].get("ee_step_scale", 1.0))

    def simulator_run(controller, *args, **kwargs):
        try:
            return course_run(controller, *args, **kwargs)
        finally:
            # Let the camera worker finish its current frame before Python shuts down.
            stop_camera_worker(controller)

    def simulator_rollout_with_fresh_history(controller, *args, **kwargs):
        return simulator_rollout(controller, course_rollout, scale, *args, **kwargs)

    # The course runner checks each command. Only the local simulator gets the
    # configured step multiplier, scoped to one rollout at a time.
    os.environ["RBY1_TARGET"] = "sim"
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *course_args]
    with (
        patch.object(ControlRobot, "_rollout", simulator_rollout_with_fresh_history),
        patch.object(ControlRobot, "run", simulator_run),
    ):
        if command == "evaluate":
            evaluate_simulated_grasps()
        else:
            runpy.run_path(str(script), run_name="__main__")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=("train", "run", "evaluate"))
    args, course_args = parser.parse_known_args()  # Forward simulator options such as --demo to the course script.
    if args.command == "train" and course_args:
        parser.error(f"unrecognized arguments: {' '.join(course_args)}")
    if args.command == "train":
        train_policy(load_project(PROJECT_CONFIG))
    else:
        run_in_simulator(args.command, course_args)


if __name__ == "__main__":
    main()
