"""RFMP conditioning from a reference observation and an earlier observation."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from rbylearn.preprocessing import ProcessStep, register_step
from rbylearn.preprocessing.steps import Normalize


@register_step("rfmp_context")
@dataclass
class ObservationContext(ProcessStep):
    features: list[str] = field(default_factory=list)
    window: int = 50
    stride: int = 1  # control steps between replans
    seed: int = 0
    hooks: list[str] = field(default_factory=lambda: ["dataset", "observation"])

    def __post_init__(self):
        if not self.features or not 1 <= self.stride < self.window:
            raise ValueError("RFMP context needs observation features and 1 <= stride < window.")
        self.max_lag = (self.window - 1) // self.stride
        self.rng = np.random.default_rng(self.seed)
        self.history = deque(maxlen=self.max_lag)

    def reset(self):
        self.history.clear()

    def forward(self, frame):
        observations = np.concatenate([
            frame[name].reshape(len(frame[name]), -1) for name in self.features
        ], axis=1)
        stamps = self.features[0] + ".timestamps"
        # Dataset frames have timestamps and a time axis. Live frames hold one observation.
        if stamps in frame:
            result = np.empty((len(observations), observations.shape[1] + 1), dtype=np.float32)
            start = 0
            for i, stamp in enumerate(frame[stamps]):
                if i and stamp < frame[stamps][i - 1]:  # corrective_noise starts a new copy
                    start = i
                available = min((i - start) // self.stride, self.max_lag)
                lag = self.stride * self.rng.integers(1, available + 1) if available else 0
                result[i, :-1] = observations[i - lag]
                result[i, -1] = (lag + 1) / self.window
        else:
            current = observations[0]
            lag = self.rng.integers(1, len(self.history) + 1) if self.history else 0
            earlier = self.history[-lag] if lag else current
            result = np.append(earlier, (lag * self.stride + 1) / self.window)[None].astype(np.float32)
            self.history.append(current.copy())
        return {**frame, "rfmp.context": result}


@register_step("shared_pose_xyz")
@dataclass
class SharedPoseXYZ(Normalize):
    """Use the wrist's fitted XYZ coordinates for both observation and command."""

    def fit(self, episodes):
        super().fit(episodes)
        wrist, command = self.features
        self.offset[command] = self.offset[wrist].copy()
        self.scale[command] = self.scale[wrist].copy()
