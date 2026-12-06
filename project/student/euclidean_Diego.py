"""Euclidean flow matching for absolute hand poses and gripper commands."""

import numpy as np
import torch
from torch import nn

from rbylearn.learning.policies import feature_slices, mlp


class EuclideanPolicy(nn.Module):
    flow_action_width = 8

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden=(256, 256),
        embedding_noise: float = 0.0,
        features=None,
        release_weight: float = 8.0,
        source_std: float = 0.1,
        initialization_seed: int | None = None,
    ):
        super().__init__()
        self.chunk_size = features["chunk_size"] if features else 1
        self.integration_steps = 64
        self.source_std = source_std
        # Checkpoints need the same Gaussian source at inference as during training.
        self.config = {"source_std": source_std}
        self.embedding_noise = embedding_noise
        self.slices = feature_slices(features) if features else {}
        self.release_weight = release_weight

        if output_dim != 8 * self.chunk_size or (
            features and list(features["outputs"].items()) != [
                ("left.commands.arm.ee.pose", [7]),
                ("left.commands.gripper", [1]),
            ]
        ):
            raise ValueError("Expected a left-hand pose followed by a gripper command in each action.")

        flow_dim = self.chunk_size * self.flow_action_width
        with torch.random.fork_rng(devices=[], enabled=initialization_seed is not None):
            if initialization_seed is not None:
                torch.random.default_generator.manual_seed(initialization_seed)
            self.net = mlp(input_dim + flow_dim + 1, flow_dim, hidden)

        # Keep the same four Gaussian samples across control ticks to reduce sampling jitter.
        generator = torch.Generator().manual_seed(0)
        noise = self.source_std * torch.randn(2, flow_dim, generator=generator)
        self.register_buffer("initial_noise", torch.cat((noise, -noise)), persistent=False)

    def forward(self, observation, noisy_action, flow_time):
        """Predict the flow field given the observation, interpolated action, and flow time."""
        return self.net(torch.cat((observation, noisy_action, flow_time), dim=-1))

    def _flow_observation(self, x):
        if self.training and self.embedding_noise:
            x = x.clone()
            for name, part in self.slices.items():
                if name.endswith(".embedding"):
                    x[..., part] += self.embedding_noise * torch.randn_like(x[..., part])
        return x

    def loss(self, x, y):
        """Match the straight-line flow from Gaussian noise to the demo action."""
        x = self._flow_observation(x)

        noise = self.source_std * torch.randn_like(y)
        flow_time = torch.rand_like(y[..., :1])
        noisy_action = noise.lerp(y, flow_time)
        predicted = self(x, noisy_action, flow_time)
        target = y - noise
        closing = self.slices.get("left.gripper.closing")
        if self.release_weight == 1 or closing is None:
            return nn.functional.mse_loss(predicted, target)

        # Give the rare transition from holding to open more weight in the gripper loss.
        error = (predicted - target).square().reshape(-1, self.chunk_size, 8)
        holding = x[..., closing] > 0.36
        opening = y[..., 7::8] < 0.36
        gripper_weight = 1 + (self.release_weight - 1) * (holding & opening)
        return (error[..., :7].sum() + (gripper_weight * error[..., 7]).sum()) / error.numel()

    def _sample(self, observation: torch.Tensor) -> torch.Tensor:
        action = self.initial_noise
        sample_count = action.shape[0]
        observation = observation.expand(sample_count, -1)
        dt = 1.0 / self.integration_steps

        # Heun's method uses the average of the slopes at the start and predicted end.
        for step in range(self.integration_steps):
            time = action.new_full((sample_count, 1), step * dt)
            start_slope = self(observation, action, time)
            end_slope = self(observation, action + dt * start_slope, time + dt)
            action = action + 0.5 * dt * (start_slope + end_slope)

        return action.reshape(sample_count, self.chunk_size, self.flow_action_width)

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Integrate the flow and average the predicted pose and gripper commands."""
        observation = torch.as_tensor(x, dtype=self.initial_noise.dtype, device=self.initial_noise.device)
        samples = self._sample(observation)
        commands = samples.mean(dim=0)
        quaternions = nn.functional.normalize(samples[..., 3:7], dim=-1)
        # q and -q represent the same rotation, so align signs before averaging.
        dot = (quaternions * quaternions[0]).sum(dim=-1, keepdim=True)
        quaternion = torch.where(dot < 0, -quaternions, quaternions).mean(dim=0)
        norm = quaternion.norm(dim=-1, keepdim=True)
        identity = commands.new_tensor([1.0, 0.0, 0.0, 0.0])
        commands[:, 3:7] = torch.where(norm > 1e-8, quaternion / norm.clamp_min(1e-8), identity)
        return commands.reshape(-1).cpu().numpy()


class PCAEuclideanPolicy(EuclideanPolicy):
    """Learn a PCA-conditioned pose flow on top of a trained centroid policy."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden=(256, 256),
        embedding_noise: float = 0.005,
        features=None,
        release_weight: float = 8.0,
        source_std: float = 0.3,
        initialization_seed: int | None = None,
        pca_noise: float = 1.0,
        residual_scale: float = 0.01,
        centroid_checkpoint: str | None = None,
    ):
        vision = features["inputs"].get("container.embedding", []) if features else []
        if len(vision) != 1 or vision[0] <= 3:
            raise ValueError("The PCA policy requires a centroid followed by shape components.")
        shape_width = vision[0] - 3
        super().__init__(
            input_dim - shape_width, output_dim, hidden, embedding_noise,
            features, release_weight, source_std, initialization_seed,
        )
        embedding = self.slices["container.embedding"]
        self.shape = slice(embedding.start + 3, embedding.stop)
        self.centroid = slice(embedding.start, self.shape.start)
        self.centroid_inputs = {**features["inputs"], "container.embedding": [3]}
        self.centroid_checkpoint = centroid_checkpoint
        self.pca_noise = pca_noise
        self.residual_scale = residual_scale
        self.net.requires_grad_(False)
        self.register_buffer("trained_centroid_loaded", torch.tensor(False))

        context_width = input_dim + self.chunk_size * self.flow_action_width + 1
        with torch.random.fork_rng(devices=[], enabled=initialization_seed is not None):
            if initialization_seed is not None:
                torch.random.default_generator.manual_seed(initialization_seed)
            self.shape_net = mlp(context_width, self.chunk_size * 7, (64,))
        nn.init.zeros_(self.shape_net[-1].weight)
        nn.init.zeros_(self.shape_net[-1].bias)

    def _flow_observation(self, x):
        if self.training:
            x = x.clone()
            centre, shape = x[..., self.centroid], x[..., self.shape]
            centre += self.embedding_noise * torch.randn_like(centre)
            shape += self.pca_noise * torch.randn_like(shape)
        return x

    def loss(self, x, y):
        if self.training and not self.trained_centroid_loaded:
            if self.centroid_checkpoint is None:
                raise ValueError("Set centroid_checkpoint to a trained centroid-only policy before training.")
            base = torch.load(self.centroid_checkpoint, map_location="cpu", weights_only=False)
            settings = base["policy_config"]
            if (list(settings["features"]["inputs"].items()) != list(self.centroid_inputs.items())
                    or settings["source_std"] != self.source_std):
                raise ValueError("The centroid checkpoint needs matching features and source_std.")
            self.net.load_state_dict({k.removeprefix("net."): v for k, v in base["policy_weights"].items()})
            self.trained_centroid_loaded.fill_(True)
        return super().loss(x, y)

    def forward(self, observation, noisy_action, flow_time):
        before = observation[..., :self.shape.start]
        shape = observation[..., self.shape]
        after = observation[..., self.shape.stop:]
        base = self.net(torch.cat((before, after, noisy_action, flow_time), dim=-1))
        base = base.reshape(-1, self.chunk_size, self.flow_action_width)

        context = torch.cat((before, shape, after, noisy_action, flow_time), dim=-1)
        neutral = torch.cat((before, torch.zeros_like(shape), after, noisy_action, flow_time), dim=-1)
        delta = (self.shape_net(context) - self.shape_net(neutral)).tanh() * self.residual_scale
        pose = base[..., :7] + delta.reshape(-1, self.chunk_size, 7)
        return torch.cat((pose, base[..., 7:]), dim=-1).flatten(-2)
