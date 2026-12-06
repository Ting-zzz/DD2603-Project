"""Flow matching for absolute hand actions on R³ × S³ × R."""

import math

import numpy as np
import torch
from torch import nn

from rbylearn.learning.policies import feature_slices, mlp


def quaternion_product(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Hamilton product of quaternions in [w, x, y, z] order."""
    qw, qv = q[..., :1], q[..., 1:]
    rw, rv = r[..., :1], r[..., 1:]
    scalar = qw * rw - (qv * rv).sum(dim=-1, keepdim=True)
    vector = qw * rv + rw * qv + torch.linalg.cross(qv, rv)
    return torch.cat((scalar, vector), dim=-1)


def s3_exp(tangent: torch.Tensor) -> torch.Tensor:
    """Map a 3D tangent vector at the identity to a unit quaternion."""
    length = tangent.norm(dim=-1, keepdim=True)
    return torch.cat((length.cos(), torch.sinc(length / math.pi) * tangent), dim=-1)


def s3_log(quaternion: torch.Tensor) -> torch.Tensor:
    """Map a unit quaternion in the identity hemisphere to a tangent vector."""
    vector = quaternion[..., 1:]
    length = vector.norm(dim=-1, keepdim=True)
    angle = torch.atan2(length, quaternion[..., :1])
    eps = torch.finfo(quaternion.dtype).eps
    scale = torch.where(length > eps, angle / length.clamp_min(eps), 1.0)
    return scale * vector


def shortest_tangent(start: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Logarithm of the shortest rotation from start to goal in body coordinates."""
    inverse = torch.cat((start[..., :1], -start[..., 1:]), dim=-1)
    relative = quaternion_product(inverse, goal)
    # q and -q encode the same rotation. Choose the shorter arc from the source.
    relative = torch.where(relative[..., :1] < 0, -relative, relative)
    return s3_log(relative)


class PoseFlow(nn.Module):
    """Product-manifold operations shared by both insertion policies."""

    @staticmethod
    def _source(noise: torch.Tensor) -> torch.Tensor:
        return torch.cat((noise[..., :3], s3_exp(noise[..., 3:6]), noise[..., 6:]), dim=-1)

    @staticmethod
    def _advance(action: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
        quaternion = quaternion_product(action[..., 3:7], s3_exp(tangent[..., 3:6]))
        # Renormalize to remove floating-point drift from repeated quaternion products.
        quaternion = nn.functional.normalize(quaternion, dim=-1)
        return torch.cat((
            action[..., :3] + tangent[..., :3],
            quaternion,
            action[..., 7:] + tangent[..., 6:],
        ), dim=-1)

class RiemannianPolicy(PoseFlow):
    action_width = 8      # XYZ, unit quaternion, gripper
    tangent_width = 7     # XYZ rate, three rotation rates, gripper rate

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden=(256, 256),
        source_std: float = 0.3,
        initialization_seed: int | None = None,
        features=None,
        release_weight: float = 1.0,
    ):
        super().__init__()
        self.chunk_size = features["chunk_size"] if features else 1
        self.integration_steps = 16
        self.source_std = source_std
        self.release_weight = release_weight
        self.config = {"source_std": source_std, "release_weight": release_weight}
        self.closing = feature_slices(features).get("left.gripper.closing") if features else None
        if release_weight != 1.0 and self.closing is None:
            raise ValueError("Release weighting requires left.gripper.closing as an input.")

        if output_dim != self.chunk_size * self.action_width or (
            features and list(features["outputs"].items()) != [
                ("left.commands.arm.ee.pose", [7]),
                ("left.commands.gripper", [1]),
            ]
        ):
            raise ValueError("Expected a left-hand pose followed by a gripper command in each action.")

        flow_dim = self.chunk_size * self.tangent_width
        with torch.random.fork_rng(devices=[], enabled=initialization_seed is not None):
            if initialization_seed is not None:
                torch.random.default_generator.manual_seed(initialization_seed)
            self.net = mlp(input_dim + output_dim + 1, flow_dim, hidden)

        # Average two opposite-sign pairs, fixed across control ticks.
        generator = torch.Generator().manual_seed(0)
        noise = self.source_std * torch.randn(2, self.chunk_size, self.tangent_width, generator=generator)
        self.register_buffer("initial_action", self._source(torch.cat((noise, -noise))), persistent=False)

    def forward(self, observation: torch.Tensor, action: torch.Tensor, flow_time: torch.Tensor) -> torch.Tensor:
        """Predict translation, rotation, and gripper rates at the current action."""
        return self.net(torch.cat((observation, action.flatten(1), flow_time), dim=-1))

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Match a straight path in XYZ and grip, and a geodesic in rotation."""
        target = y.reshape(-1, self.chunk_size, self.action_width)
        noise = self.source_std * torch.randn_like(target[..., :self.tangent_width])
        source = self._source(noise)

        goal_quat = nn.functional.normalize(target[..., 3:7], dim=-1)

        # The rotation rate is constant along the geodesic in body-frame coordinates.
        velocity = torch.cat((
            target[..., :3] - source[..., :3],
            shortest_tangent(source[..., 3:7], goal_quat),
            target[..., 7:] - source[..., 7:],
        ), dim=-1)
        time = torch.rand_like(y[:, :1])
        action = self._advance(source, time.unsqueeze(-1) * velocity)
        predicted = self(x, action, time).reshape_as(velocity)
        if self.release_weight == 1.0:
            return nn.functional.mse_loss(predicted, velocity)

        # Emphasize the demonstrated release while the observed gripper still holds the rod.
        holding = x[..., self.closing] > 0.36
        opening = target[..., 7] < 0.36
        weights = 1 + (self.release_weight - 1) * (holding & opening)
        error = (predicted - velocity).square()
        return (error[..., :6].sum() + (weights * error[..., 6]).sum()) / error.numel()

    def _sample(self, observation: torch.Tensor) -> torch.Tensor:
        action = self.initial_action
        sample_count = action.shape[0]
        observation = observation.expand(sample_count, -1)
        dt = 1.0 / self.integration_steps
        for step in range(self.integration_steps):
            time = action.new_full((sample_count, 1), step * dt)
            start_rate = self(observation, action, time).reshape(sample_count, self.chunk_size, self.tangent_width)
            predicted = self._advance(action, dt * start_rate)
            end_rate = self(observation, predicted, time + dt).reshape_as(start_rate)
            action = self._advance(action, 0.5 * dt * (start_rate + end_rate))
        return action

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Integrate and average four absolute pose and gripper samples."""
        observation = torch.as_tensor(x, dtype=self.initial_action.dtype, device=self.initial_action.device)
        samples = self._sample(observation.unsqueeze(0))
        rotations = samples[..., 3:7]
        reference = rotations[0]
        mean_tangent = shortest_tangent(reference.expand_as(rotations), rotations).mean(dim=0)
        quaternion = nn.functional.normalize(quaternion_product(reference, s3_exp(mean_tangent)), dim=-1)
        action = torch.cat((samples[..., :3].mean(dim=0), quaternion, samples[..., 7:].mean(dim=0)), dim=-1)
        return action.reshape(-1).cpu().numpy()


class LearnableSwish(nn.Module):
    def __init__(self):
        super().__init__()
        self.beta = nn.Parameter(torch.ones(()))

    def forward(self, x):
        return x * torch.sigmoid(self.beta * x)


class PaperRiemannianPolicy(PoseFlow):
    """Conditional flow over a chunk of absolute hand poses and gripper commands."""

    def __init__(self, input_dim, output_dim, hidden=(64,) * 5, source_std=0.3,
                 integration_steps=16, initialization_seed=0, features=None):
        super().__init__()
        self.chunk_size = output_dim // 8
        if output_dim != 8 * self.chunk_size or self.chunk_size < 1:
            raise ValueError("Each action must contain XYZ, a quaternion and a gripper command.")
        if features and (features["chunk_size"] != self.chunk_size or list(features["outputs"].items()) != [
            ("left.commands.arm.ee.pose", [7]), ("left.commands.gripper", [1])
        ]):
            raise ValueError("Expected a left-hand pose followed by a gripper command.")
        if integration_steps < 1 or source_std <= 0:
            raise ValueError("integration_steps and source_std must be positive.")
        self.source_std = source_std
        self.integration_steps = integration_steps
        width = input_dim + output_dim + 1
        layers = []
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(initialization_seed)
            for next_width in hidden:
                layers.extend([nn.Linear(width, next_width), LearnableSwish()])
                width = next_width
            layers.append(nn.Linear(width, 7 * self.chunk_size))
        self.net = nn.Sequential(*layers)

    def forward(self, observation, action, time):
        inputs = torch.cat((observation, action.flatten(1), time), dim=-1)
        return self.net(inputs).reshape(-1, self.chunk_size, 7)

    def sample_source(self, observation):
        # A plan starts at one random action repeated across the prediction horizon.
        noise = observation.new_empty(len(observation), 1, 7).normal_(std=self.source_std)
        return self._source(noise).expand(-1, self.chunk_size, -1)

    def loss(self, x, y):
        target = y.reshape(-1, self.chunk_size, 8)
        source = self.sample_source(x)
        rate = torch.cat((
            target[..., :3] - source[..., :3],
            shortest_tangent(source[..., 3:7], nn.functional.normalize(target[..., 3:7], dim=-1)),
            target[..., 7:] - source[..., 7:],
        ), dim=-1)
        time = torch.rand_like(x[:, :1])
        interpolated = self._advance(source, time.unsqueeze(-1) * rate)
        return nn.functional.mse_loss(self(x, interpolated, time), rate)

    @torch.no_grad()
    def predict(self, x):
        """Generate one fresh plan with Riemannian Euler integration."""
        observation = torch.as_tensor(x).to(self.net[0].weight).reshape(1, -1)
        action = self.sample_source(observation)
        for k in range(self.integration_steps):
            time = observation.new_full((1, 1), k / self.integration_steps)
            action = self._advance(action, self(observation, action, time) / self.integration_steps)
        return action.flatten().cpu().numpy()


class EndpointRiemannianPolicy(PaperRiemannianPolicy):
    """RFMP with a learned clean endpoint parameterizing the tangent field.

    Current and commanded XYZ must be in the same frame and units. Each endpoint
    is expressed relative to the measured wrist, then returned as an absolute pose.
    """

    def __init__(self, input_dim, output_dim, hidden=(64,) * 5, source_std=0.3,
                 integration_steps=16, initialization_seed=0, features=None, wrist_source=False):
        super().__init__(input_dim, output_dim, hidden, source_std, integration_steps,
                         initialization_seed, features)
        if not features or features["inputs"].get("left.ee.pose") != [7]:
            raise ValueError("Endpoint RFMP requires a seven-component left.ee.pose observation.")
        self.pose = feature_slices(features)["left.ee.pose"]
        self.wrist_source = wrist_source

    def sample_source(self, observation):
        if not self.wrist_source:
            return super().sample_source(observation)
        # Conditional wrapped Gaussian on the observed pose, shared across the chunk.
        pose = observation[:, None, self.pose]
        reference = torch.cat((pose, torch.zeros_like(pose[..., :1])), dim=-1)
        noise = observation.new_empty(len(observation), 1, 7).normal_(std=self.source_std)
        return self._advance(reference, noise).expand(-1, self.chunk_size, -1)

    @staticmethod
    def displacement(a, b):
        return torch.cat((b[..., :3] - a[..., :3],
                          shortest_tangent(a[..., 3:7], b[..., 3:7]),
                          b[..., 7:] - a[..., 7:]), dim=-1)

    def remaining(self, x, action, time):
        offsets = super().forward(x, action, time)
        pose = x[:, None, self.pose].expand(-1, self.chunk_size, -1)
        reference = torch.cat((pose, torch.zeros_like(pose[..., :1])), dim=-1)
        endpoint = self._advance(reference, offsets)
        return self.displacement(action, endpoint)

    def loss(self, x, y):
        target = y.reshape(-1, self.chunk_size, 8)
        source = self.sample_source(x)
        rate = self.displacement(source, target)
        time = torch.rand_like(x[:, :1])
        action = self._advance(source, time.unsqueeze(-1) * rate)
        # Regress (1-t) times the geodesic velocity on both sides. This is
        # time-weighted conditional flow matching, finite even near t=1.
        return nn.functional.mse_loss(self.remaining(x, action, time),
                                      (1 - time.unsqueeze(-1)) * rate)

    def forward(self, observation, action, time):
        # The inherited Euler sampler only queries t < 1.
        return self.remaining(observation, action, time) / (1 - time.unsqueeze(-1))
