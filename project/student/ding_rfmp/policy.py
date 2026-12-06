"""Section IV-A, Algorithm 1 of Ding et al. (arXiv:2412.10855v3)."""
import math

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

def sphere_exp(q, tangent):
    length = tangent.norm(dim=-1, keepdim=True)
    return nn.functional.normalize(q * length.cos() + tangent * torch.sinc(length / math.pi), dim=-1)


def geodesic(start, target, time):
    """Eq. 8 and its time derivative, in ambient coordinates on R³ × S³ × R."""
    q = start[..., 3:7]
    end = nn.functional.normalize(target[..., 3:7], dim=-1)
    dot = (q * end).sum(-1, keepdim=True).clamp(-1, 1)
    orthogonal = end - dot * q
    sine = orthogonal.norm(dim=-1, keepdim=True)
    angle = torch.atan2(sine, dot)
    # At exactly antipodal points any orthogonal great-circle direction is valid.
    axis = nn.functional.one_hot(q.abs().argmin(-1), 4).to(q)
    fallback = nn.functional.normalize(axis - (axis*q).sum(-1, keepdim=True)*q, dim=-1)
    unit = torch.where(sine > 1e-7, orthogonal / sine.clamp_min(1e-7), fallback)
    phase = time * angle
    orientation = q * phase.cos() + unit * phase.sin()
    rotation_rate = angle * (-q * phase.sin() + unit * phase.cos())
    delta = target - start
    point = start + time * delta
    return (torch.cat((point[..., :3], orientation, point[..., 7:]), -1),
            torch.cat((delta[..., :3], rotation_rate, delta[..., 7:]), -1))


class VisionEncoder(nn.Module):
    """ResNet-18 with GroupNorm and spatial softmax keypoints."""
    def __init__(self):
        super().__init__()
        net = resnet18(weights=None, norm_layer=lambda c: nn.GroupNorm(c // 16, c))
        self.features = nn.Sequential(*list(net.children())[:-2])
        self.keypoints = nn.Conv2d(512, 32, 1)

    def forward(self, image):
        maps = self.keypoints(self.features(image))
        h, w = maps.shape[-2:]
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=image.device),
                              torch.linspace(-1, 1, w, device=image.device), indexing="ij")
        weights = maps.flatten(2).softmax(-1)
        return (weights @ torch.stack((x.flatten(), y.flatten()), -1)).flatten(1)


class FiLMBlock(nn.Module):
    def __init__(self, cin, cout, cond):
        super().__init__()
        def conv(i):
            return nn.Sequential(nn.Conv1d(i, cout, 5, padding=2), nn.GroupNorm(8, cout), nn.Mish())
        self.first, self.second = conv(cin), conv(cout)
        self.modulate = nn.Sequential(nn.Mish(), nn.Linear(cond, 2 * cout))
        self.skip = nn.Identity() if cin == cout else nn.Conv1d(cin, cout, 1)

    def forward(self, x, condition):
        scale, bias = self.modulate(condition).unsqueeze(-1).chunk(2, 1)
        return self.skip(x) + self.second(scale * self.first(x) + bias)


class TemporalUNet(nn.Module):
    def __init__(self):
        super().__init__()
        td = 256
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(td//2) / (td//2-1)))
        self.time_embed = nn.Sequential(nn.Linear(td, td*4), nn.Mish(), nn.Linear(td*4, td))
        cond = td + 2 * (64 + 3)
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        for cin, cout in ((8, 128), (128, 256), (256, 512)):
            self.down.append(nn.ModuleList([FiLMBlock(cin, cout, cond), FiLMBlock(cout, cout, cond),
                nn.Conv1d(cout, cout, 3, 2, 1) if cout < 512 else nn.Identity()]))
        self.mid = nn.ModuleList([FiLMBlock(512, 512, cond) for _ in range(2)])
        for cin, cout in ((512, 256), (256, 128)):
            self.up.append(nn.ModuleList([FiLMBlock(2*cin, cout, cond), FiLMBlock(cout, cout, cond),
                                          nn.ConvTranspose1d(cout, cout, 4, 2, 1)]))
        self.out = nn.Sequential(nn.Conv1d(128, 128, 5, padding=2), nn.GroupNorm(8,128),
                                 nn.Mish(), nn.Conv1d(128, 8, 1))

    def forward(self, action, time, obs):
        phase = time * self.frequencies
        cond = torch.cat((self.time_embed(torch.cat((phase.sin(), phase.cos()), -1)), obs), -1)
        x, skips = action.transpose(1, 2), []
        for first, second, downsample in self.down:
            x = second(first(x, cond), cond)
            skips.append(x)
            x = downsample(x)
        for block in self.mid:
            x = block(x, cond)
        for first, second, upsample in self.up:
            x = first(torch.cat((x, skips.pop()), 1), cond)
            x = upsample(second(x, cond))
        return self.out(x).transpose(1, 2)


class DingRFMP(nn.Module):
    def __init__(self, horizon=16, nfe=5, prior_std=1.0, observe_wrist_orientation=False):
        super().__init__()
        if horizon < 4 or horizon % 4 or nfe < 1 or prior_std <= 0:
            raise ValueError("Use a positive prior scale and NFE, and a horizon divisible by four.")
        self.horizon, self.nfe, self.prior_std = horizon, nfe, prior_std
        self.config = dict(type="student/ding_rfmp/policy.py:DingRFMP", horizon=horizon, nfe=nfe, prior_std=prior_std)
        self.observe_wrist_orientation = observe_wrist_orientation
        self.config["observe_wrist_orientation"] = observe_wrist_orientation
        self.encoder, self.field = VisionEncoder(), TemporalUNet()
        if observe_wrist_orientation:
            # Append two quaternions to FiLM conditioning. Start from exactly
            # the baseline function and RNG state for a paired experiment.
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                for block in list(self.field.modules()):
                    if isinstance(block, FiLMBlock):
                        old = block.modulate[1]
                        wider = nn.Linear(old.in_features + 8, old.out_features)
                        wider.weight[:, :old.in_features].copy_(old.weight)
                        wider.weight[:, old.in_features:].zero_()
                        wider.bias.copy_(old.bias)
                        block.modulate[1] = wider

    def condition(self, poses, images):
        # Mug-flipping setup: 320x240 RGB, cropped to 256x192.
        b = len(poses)
        top, left = 24, 32
        if self.training:
            top = int(torch.randint(49, (1,)))
            left = int(torch.randint(65, (1,)))
        crop = images[..., top:top+192, left:left+256].flatten(0, 1).float() / 255
        obs = torch.cat((poses[..., :3], self.encoder(crop).reshape(b, 2, -1)), -1).flatten(1)
        if self.observe_wrist_orientation:
            quat = nn.functional.normalize(poses[..., 3:7], dim=-1)
            quat = torch.where(quat[..., :1] < 0, -quat, quat)
            obs = torch.cat((obs, quat.flatten(1)), dim=-1)
        return obs

    def source(self, obs):
        z = obs.new_empty(len(obs), 1, 7).normal_(std=self.prior_std)
        zero = torch.zeros_like(z[..., :1])
        identity = torch.cat((torch.ones_like(zero), torch.zeros_like(z[..., 3:6])), -1)
        rotation = sphere_exp(identity, torch.cat((zero, z[..., 3:6]), -1))
        action = torch.cat((z[..., :3], rotation, z[..., 6:]), -1)
        return action.expand(-1, self.horizon, -1)

    def velocity(self, action, time, obs):
        raw = self.field(action, time, obs)
        q, rotation = action[..., 3:7], raw[..., 3:7]
        tangent = rotation - (q * rotation).sum(-1, keepdim=True) * q
        return torch.cat((raw[..., :3], tangent, raw[..., 7:]), -1)

    def loss(self, poses, images, target):
        obs = self.condition(poses, images)
        start = self.source(obs)
        time = torch.rand_like(obs[:, :1])
        intermediate, target_rate = geodesic(start, target, time.unsqueeze(-1))
        # Equation 11 uses the product metric along the entire action horizon.
        return (self.velocity(intermediate, time, obs) - target_rate).square().sum((-1, -2)).mean()

    @torch.no_grad()
    def predict(self, x):
        # Course controller packs current pose, previous pose, current RGB, previous RGB.
        device = next(self.parameters()).device
        poses = torch.as_tensor(x[:14], dtype=torch.float32, device=device).reshape(1, 2, 7)
        images = torch.as_tensor(np.asarray(x[14:], dtype=np.uint8), device=device).reshape(1, 2, 3, 240, 320)
        obs = self.condition(poses, images)
        return self.sample_plan(obs).flatten().cpu().numpy()

    @torch.no_grad()
    def sample_plan(self, obs):
        action = self.source(obs)
        for k in range(self.nfe):
            time = obs.new_full((len(obs), 1), k / self.nfe)
            step = self.velocity(action, time, obs) / self.nfe
            action = torch.cat((action[..., :3] + step[..., :3],
                                sphere_exp(action[..., 3:7], step[..., 3:7]),
                                action[..., 7:] + step[..., 7:]), -1)
        return action
