"""
An example policy: a small MLP that maps the input vector straight to the action (behaviour cloning).

It is what student/project.yaml trains until you switch it to your own class:

    policy:
      type: student/example_policy.py:ExamplePolicy
      hidden: [256, 256]

Use it to see how a policy plugs into the course code, then write yours in student/my_policy.py. Its
three methods (__init__, loss, predict) are the whole interface; the guide's "Your policy's interface"
lists every input and output feature.
"""
import sys

import numpy as np
import torch
from torch import nn

from rbylearn.learning.policies import feature_slices
from rbylearn.utils.geometry import matrix_to_quat, quat_to_matrix, so3_exp, so3_log

# Same numbers run_policy.py applies to ee.velocity, turned into one pose step:
# |v| <= 0.3 m/s, |w| <= 60 deg/s, times speed 0.7, over dt = 0.05 s.
_POLICY_DT = 0.05
_SPEED = 0.7
_MAX_EE_STEP = 0.3 * _SPEED * _POLICY_DT              # 1.05 cm
_MAX_EE_ROT = np.deg2rad(60.0) * _SPEED * _POLICY_DT  # 2.1 deg


def _current_left_T():
    """4x4 left-hand pose from PolicyController.control_law (local name obs / current)."""
    frame = sys._getframe(1)
    for _ in range(30):
        if frame is None:
            break
        for key in ("obs", "current"):
            obj = frame.f_locals.get(key)
            if obj is None or not hasattr(obj, "ee_poses"):
                continue
            T = np.asarray(obj.ee_poses.get("left")) if isinstance(getattr(obj, "ee_poses", None), dict) else None
            if T is not None and T.shape == (4, 4):
                return T
        frame = frame.f_back
    return None


def _cap_pose_command(xyz, quat, T_now, max_step, max_rot):
    """Move from the current hand toward (xyz, quat) by at most max_step (m) and max_rot (rad)."""
    p_now, R_now = T_now[:3, 3], T_now[:3, :3]
    delta = xyz - p_now
    dist = np.linalg.norm(delta)
    if dist > max_step:
        xyz = p_now + delta * (max_step / dist)
    R_to = quat_to_matrix(quat)
    w = so3_log(R_now.T @ R_to)
    angle = np.linalg.norm(w)
    if angle > max_rot:
        R_to = R_now @ so3_exp(w * (max_rot / angle))
        quat = matrix_to_quat(R_to)
    else:
        quat = matrix_to_quat(R_to)
    n = np.linalg.norm(quat)
    quat = quat / n if n > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0])
    return xyz, quat


class ExamplePolicy(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden=(256, 256), dropout: float = 0.0, embedding_noise: float = 0.0, features=None):
        """
        Description
        -----------
        A feedforward network: input vector -> hidden layers (ReLU) -> output vector.

        Parameters
        ----------
        input_dim : int
            The size of the input vector x (the input_features of student/project.yaml, side by side).
        output_dim : int
            The size of the output vector y (chunk_size actions, each the output_features side by side).
        hidden : list of int
            The sizes of the hidden layers (policy: hidden: in student/project.yaml).
        dropout : float
            While training, the fraction of hidden units switched off at random (against overfitting).
        embedding_noise : float
            While training, the std of the random noise added to the (normalised) vision embeddings, so the
            policy does not memorise the exact embedding of each demo.
        features : dict, optional
            Where each feature sits in x and y, e.g.
            {"inputs": {"left.ee.pose": [7], "container.embedding": [6]},  # [1027] with embedding_dim: null
             "outputs": {"left.commands.arm.ee.velocity": [6]}, "chunk_size": 1}.
            feature_slices(features)["left.ee.pose"] is that feature's slice of x.
        """
        super().__init__()
        self.slices = feature_slices(features) if features else {}
        self.embedding_noise = embedding_noise
        self.chunk_size = features["chunk_size"] if features else 1
        names = list(features["outputs"]) if features and "outputs" in features else []
        self._pose_in_action = any(n.endswith("commands.arm.ee.pose") for n in names)
        self.action_dim = output_dim // self.chunk_size
        sizes = [input_dim, *hidden]
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout else [])
        self.net = nn.Sequential(*layers, nn.Linear(sizes[-1], output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Description
        -----------
        The loss of a training batch: the mean squared error between the predicted and the demonstrated outputs.

        Parameters
        ----------
        x : torch.Tensor
            The inputs, of shape (B, input_dim).
        y : torch.Tensor
            The demonstrated outputs, of shape (B, output_dim).

        Returns
        -------
        torch.Tensor
            The loss, a scalar.
        """
        if self.training and self.embedding_noise:  # training only: jitter the vision embeddings
            x = x.clone()
            for name, s in self.slices.items():
                if name.endswith(".embedding"):
                    x[:, s] += self.embedding_noise * torch.randn_like(x[:, s])
        return nn.functional.mse_loss(self(x), y)

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Description
        -----------
        The output for one input, on the robot (every dt seconds).

        Parameters
        ----------
        x : np.ndarray
            One input vector, of shape (input_dim,).

        Returns
        -------
        np.ndarray
            The output vector, of shape (output_dim,).
        """
        y = self(torch.as_tensor(x, dtype=torch.float32)[None])[0].numpy()
        if not self._pose_in_action:
            return y
        T_now = _current_left_T()
        if T_now is None:
            return y
        chunk = y.reshape(self.chunk_size, self.action_dim)
        for i in range(self.chunk_size):
            chunk[i, :3], chunk[i, 3:7] = _cap_pose_command(
                chunk[i, :3], chunk[i, 3:7], T_now, _MAX_EE_STEP, _MAX_EE_ROT)
            T_now = np.eye(4)
            T_now[:3, 3] = chunk[i, :3]
            T_now[:3, :3] = quat_to_matrix(chunk[i, 3:7])
        return chunk.reshape(-1)
