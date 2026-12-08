"""Exact action-step history, isolated by evaluation and environment."""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(eq=False)
class HistoryFrame:
    """One camera frame paired with its optional cached CPU AE history embedding."""

    image: np.ndarray
    embedding: object = None


class CameraHistory:
    def __init__(self, frames=20, action_interval=25):
        if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in (frames, action_interval)):
            raise ValueError("History frame count and interval must be positive integers")
        self.frames = frames
        self.action_interval = action_interval
        self._states = {}

    def update(self, image, *, evaluation_id, env_idx):
        # Called exactly once per control step, including the initial observation.
        key = (evaluation_id, env_idx)
        if key not in self._states:
            self._states[key] = deque(maxlen=self.frames * self.action_interval + 1)
        self._states[key].append(np.asarray(image).copy())

    def frames_for(self, *, evaluation_id, env_idx):
        images = self._states.get((evaluation_id, env_idx), ())
        return [
            images[-offset - 1] if len(images) > offset else None
            for offset in range(self.frames * self.action_interval, 0, -self.action_interval)
        ]

    def reset(self, evaluation_id=None):
        if evaluation_id is None:
            self._states.clear()
        else:
            for key in list(self._states):
                if key[0] == evaluation_id:
                    del self._states[key]


class CachedCameraHistory(CameraHistory):
    """Ring buffer owning each raw image together with its cached CPU AE tokens."""

    def update(self, image, *, evaluation_id, env_idx):
        super().update(image, evaluation_id=evaluation_id, env_idx=env_idx)
        queue = self._states[evaluation_id, env_idx]
        queue[-1] = HistoryFrame(queue[-1])

    def current(self, evaluation_id, env_idx):
        return self._states[evaluation_id, env_idx][-1]

    def selected(self, evaluation_id, env_idx):
        return super().frames_for(evaluation_id=evaluation_id, env_idx=env_idx)

    def frames_for(self, *, evaluation_id, env_idx):
        # Preserve the raw-image API while sharing the same ring buffer.
        return [
            frame.image if frame is not None else None
            for frame in self.selected(evaluation_id, env_idx)
        ]
