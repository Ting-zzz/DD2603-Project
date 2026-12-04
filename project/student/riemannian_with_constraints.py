"""
Riemannian Flow Matching on the orientation (S^3 / unit quaternions).
Position and gripper use the same Euclidean straight-line CFM as student/euclidean.py.

    policy:
      type: student/riemannian.py:RiemannianPolicy
      hidden: [256, 256]
"""
import sys

import numpy as np
import torch
from torch import nn

from rbylearn.learning.policies import feature_slices
from rbylearn.utils.geometry import matrix_to_quat, quat_to_matrix, so3_exp, so3_log

# Same pose-command clip as EuclideanPolicy / ExamplePolicy (run_policy does not clip pose).
_POLICY_DT = 0.05
_SPEED = 0.7
_MAX_EE_STEP = 0.3 * _SPEED * _POLICY_DT
_MAX_EE_ROT = np.deg2rad(60.0) * _SPEED * _POLICY_DT


def _current_left_T():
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


def _unit_quat(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.where(q[..., :1] < 0, -q, q)


def _quat_log(q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    """Tangent vector Log_{q0}(q1) in R^4 (orthogonal to q0)."""
    q0, q1 = _unit_quat(q0), _unit_quat(q1)
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = (q0 * q1).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    theta = torch.acos(dot)
    tangent = q1 - dot * q0
    n = tangent.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    log = theta * (tangent / n)
    return torch.where(theta < 1e-6, torch.zeros_like(log), log)


def _quat_exp(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exp_q(v) on S^3; v is in the tangent space at q (R^4)."""
    q = _unit_quat(q)
    v = v - (v * q).sum(dim=-1, keepdim=True) * q
    theta = v.norm(dim=-1, keepdim=True)
    out = torch.cos(theta) * q + torch.sin(theta) * v / theta.clamp_min(1e-8)
    return _unit_quat(torch.where(theta < 1e-6, q, out))


def _quat_geodesic(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor):
    """q(t)=Exp_{q0}(t Log_{q0}(q1)) and ambient velocity dq/dt."""
    v = _quat_log(q0, q1)
    theta = v.norm(dim=-1, keepdim=True)
    uhat = v / theta.clamp_min(1e-8)
    tth = t * theta
    q_t = torch.cos(tth) * q0 + torch.sin(tth) * uhat
    u_t = -theta * torch.sin(tth) * q0 + torch.cos(tth) * v
    small = theta < 1e-6
    q_t = torch.where(small, q0, _unit_quat(q_t))
    u_t = torch.where(small, v, u_t)
    return q_t, u_t


class RiemannianPolicy(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden=(64, 64), embedding_noise=0.1, features=None):
        super().__init__()
        self.output_dim = output_dim
        self.chunk_size = features["chunk_size"] if features else 1
        self.integration_steps = 20
        self.slices = feature_slices(features) if features else {}
        self.embedding_noise = embedding_noise
        if output_dim % self.chunk_size != 0:
            raise ValueError(f"output_dim {output_dim} is not divisible by chunk_size {self.chunk_size}")
        self.action_dim = output_dim // self.chunk_size
        names = list(features["outputs"]) if features and "outputs" in features else []
        self._pose_in_action = any(n.endswith("commands.arm.ee.pose") for n in names)

        size = [input_dim + output_dim + 1, *hidden]
        layers = []
        for i, j in zip(size[:-1], size[1:]):
            layers.extend([nn.Linear(i, j), nn.ReLU()])
        layers.append(nn.Linear(size[-1], output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, observation, noisy_action, flow_time):
        return self.net(torch.cat([observation, noisy_action, flow_time], dim=-1))

    def _split_actions(self, y: torch.Tensor) -> torch.Tensor:
        return y.reshape(y.shape[0], self.chunk_size, self.action_dim)

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Euclidean CFM on translation (and gripper / velocity). Riemannian CFM on unit quaternions
        when the action is a pose: geodesic interpolant Exp_{q0}(t Log_{q0}(q1)).
        """
        noise = torch.randn_like(y)
        t = torch.rand(y.shape[0], 1, dtype=y.dtype, device=y.device)
        if not self._pose_in_action:
            x_t = (1 - t) * noise + t * y
            u = y - noise
            return nn.functional.mse_loss(self(x, x_t, t), u)

        y_a = self._split_actions(y)
        n_a = self._split_actions(noise)
        t_b = t.unsqueeze(-1)
        xyz_t = (1 - t_b) * n_a[..., :3] + t_b * y_a[..., :3]
        u_xyz = y_a[..., :3] - n_a[..., :3]
        q_t, u_q = _quat_geodesic(_unit_quat(n_a[..., 3:7]), _unit_quat(y_a[..., 3:7]), t_b)
        x_t = torch.cat([xyz_t, q_t], dim=-1)
        u = torch.cat([u_xyz, u_q], dim=-1)
        if self.action_dim > 7:
            g_t = (1 - t_b) * n_a[..., 7:] + t_b * y_a[..., 7:]
            u_g = y_a[..., 7:] - n_a[..., 7:]
            x_t = torch.cat([x_t, g_t], dim=-1)
            u = torch.cat([u, u_g], dim=-1)
        x_t = x_t.reshape(y.shape[0], self.output_dim)
        u = u.reshape(y.shape[0], self.output_dim)
        return nn.functional.mse_loss(self(x, x_t, t), u)

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        parameter = next(self.parameters())
        observation = torch.as_tensor(x, dtype=parameter.dtype, device=parameter.device).unsqueeze(0)
        action = torch.randn(1, self.output_dim, dtype=parameter.dtype, device=parameter.device)
        if self._pose_in_action:
            a = action.reshape(self.chunk_size, self.action_dim)
            a[:, 3:7] = _unit_quat(a[:, 3:7])
            action = a.reshape(1, self.output_dim)

        dt = 1.0 / self.integration_steps
        for step in range(self.integration_steps):
            flow_time = torch.full((1, 1), step * dt, dtype=parameter.dtype, device=parameter.device)
            flow_vector = self(observation, action, flow_time)
            if not self._pose_in_action:
                action = action + flow_vector * dt
                continue
            a = action.reshape(self.chunk_size, self.action_dim)
            u = flow_vector.reshape(self.chunk_size, self.action_dim)
            a[:, :3] = a[:, :3] + u[:, :3] * dt
            a[:, 3:7] = _quat_exp(a[:, 3:7], u[:, 3:7] * dt)
            if self.action_dim > 7:
                a[:, 7:] = a[:, 7:] + u[:, 7:] * dt
            action = a.reshape(1, self.output_dim)

        y = action.reshape(-1).cpu().numpy()
        if not self._pose_in_action:
            return y
        T_now = _current_left_T()
        if T_now is None:
            return y
        out = y.reshape(self.chunk_size, self.action_dim)
        for i in range(self.chunk_size):
            out[i, :3], out[i, 3:7] = _cap_pose_command(
                out[i, :3], out[i, 3:7], T_now, _MAX_EE_STEP, _MAX_EE_ROT)
            T_now = np.eye(4)
            T_now[:3, 3] = out[i, :3]
            T_now[:3, :3] = quat_to_matrix(out[i, 3:7])
        return out.reshape(-1)
