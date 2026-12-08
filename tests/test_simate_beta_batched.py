"""Unit tests for Simate_beta batched inference and cached AE history isolation."""

from __future__ import annotations

import threading
import weakref

import numpy as np
import torch

from policy.Simate_beta.history import CachedCameraHistory
from policy.Simate_beta.model import Model


def _obs(scope: str, index: int, tick: int) -> dict:
    rng = np.random.default_rng([index, tick, sum(scope.encode())])
    return {
        "evaluation_id": scope,
        "env_idx": index,
        "vision": {"cam_head": rng.integers(256, size=(32, 48, 3), dtype=np.uint8)},
        "state": rng.uniform(-1, 1, 14).astype(np.float32),
        "instruction": "Move the cup",
    }


def test_cached_camera_history_isolation_eviction_and_reset():
    for interval in (2, 20):
        model = Model.__new__(Model)
        model._state_lock = threading.RLock()
        model.observations, model.latest = {}, {}
        model.history = CachedCameraHistory(2, interval)
        refs = {}
        for tick in range(2 * interval + 1):
            for scope in ("A", "B"):
                model.update_obs_batch([_obs(scope, i, tick) for i in (0, 1)])
                if tick == 0:
                    for i in (0, 1):
                        first = model.history.current(scope, i)
                        first.embedding = torch.tensor([ord(scope), i])
                        refs[scope, i] = weakref.ref(first.embedding)
                    del first
        for (scope, i), ref in refs.items():
            first, second = model.history.selected(scope, i)
            assert first.embedding is ref() and first.embedding.tolist() == [ord(scope), i]
            assert second.embedding is None
            raw = model.history.frames_for(evaluation_id=scope, env_idx=i)
            assert len(raw) == 2 and raw[0] is first.image and raw[1] is second.image
        del first, second
        model.update_obs(_obs("A", 1, 2 * interval + 1))
        assert refs["A", 1]() is None
        assert refs["A", 0]() is not None
        model.reset_evaluation({"evaluation_id": "A"})
        assert refs["A", 0]() is None
        assert set(model.observations) == {("B", 0), ("B", 1)} and set(model.latest) == {"B"}
        assert all(refs["B", i]() is model.history.selected("B", i)[0].embedding for i in (0, 1))
        model.update_obs(_obs("A", 0, 0))
        assert model.history.selected("A", 0) == [None, None]
        assert model.history.current("A", 0).embedding is None
        model.reset()
        assert not model.observations and not model.latest
        assert all(ref() is None for ref in refs.values())
