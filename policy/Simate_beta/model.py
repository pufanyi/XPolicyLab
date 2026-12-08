"""Standalone, eval-only Simate_beta adapter for XPolicyLab."""

import math
import random
import threading
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import sentencepiece
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from .history import CachedCameraHistory
from .network import SimateBetaNetwork
from .processing import (
    CAMERAS,
    action_dict,
    camera_image,
    decode_actions,
    image_tensor,
    prepare,
)

POLICY_DIR = Path(__file__).resolve().parent


class _CachedPrefix(torch.nn.Module):
    """Batched Prefix forward that caches compressed AE history tokens on CPU."""

    def __init__(self, prefix, max_batch):
        super().__init__()
        self.prefix = prefix
        self.max_batch = max_batch

    def _store_embeddings(self, frames, vision_features):
        embeddings = self.prefix.history_compressor(vision_features).cpu()
        for frame, embedding in zip(frames, embeddings, strict=True):
            # Evicting one frame can release its storage independently of its batchmates.
            frame.embedding = embedding.clone(memory_format=torch.contiguous_format)

    def forward(self, images, current, histories, token_ids, token_mask):
        prefix = self.prefix
        parts = [prefix.vision_encoder(image) for image in images]
        device = parts[0].device

        fresh = [i for i, frame in enumerate(current) if frame.embedding is None]
        if fresh:
            head = parts[0] if len(fresh) == len(current) else parts[0][fresh]
            self._store_embeddings([current[i] for i in fresh], head)

        # update_obs_batch can advance the ring without running a policy query.
        # Only encode such frames once they are selected by the history interval.
        missing = list(
            dict.fromkeys(
                frame
                for row in histories
                for frame in row
                if frame is not None and frame.embedding is None
            )
        )
        for start in range(0, len(missing), self.max_batch):
            frames = missing[start : start + self.max_batch]
            pixels = torch.stack([image_tensor(frame.image) for frame in frames]).to(device)
            self._store_embeddings(frames, prefix.vision_encoder(pixels))

        batch = len(histories)
        tokens_per_frame = prefix.history_grid_size**2
        width = parts[0].shape[-1]
        pad = torch.zeros(tokens_per_frame, width, dtype=parts[0].dtype, device="cpu")
        history = (
            torch.stack(
                [frame.embedding if frame is not None else pad for row in histories for frame in row]
            )
            .reshape(batch, -1, width)
            .to(device)
        )
        history_mask = torch.tensor(
            [[frame is not None for frame in row] for row in histories],
            dtype=torch.bool,
            device=device,
        ).repeat_interleave(tokens_per_frame, dim=1)

        # Keep Prefix.forward's token layout and per-row positions for the shared Gemma layers.
        vision_masks = [torch.ones(part.shape[:2], dtype=torch.bool, device=device) for part in parts]
        hidden = torch.cat(
            [history, *parts, prefix.token_embedding(token_ids) * math.sqrt(width)], dim=1
        )
        mask = torch.cat([history_mask, *vision_masks, token_mask], dim=1)
        attention = mask[:, None, :] & mask[:, :, None]
        positions = torch.cumsum(mask.int(), dim=1) - 1
        caches = []
        for layer in prefix.layers:
            hidden, cache = layer(hidden, positions, attention)
            caches.append(cache)
        return mask, caches


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        self.model_cfg = dict(model_cfg)
        if model_cfg.get("action_type") != "joint":
            raise ValueError("Simate_beta requires action_type=joint")
        dims = get_robot_action_dim_info(model_cfg["env_cfg_type"])
        if list(dims["arm_dim"]) != [6, 6] or list(dims["ee_dim"]) != [1, 1]:
            raise ValueError("Checkpoint requires two six-joint arms and scalar grippers")
        self.robot_action_dim_info = dims
        root = resolve_checkpoint_root(
            model_cfg,
            POLICY_DIR / "checkpoints",
            policy_dir=POLICY_DIR,
            explicit_keys=("checkpoint_path",),
        )
        cfg = self.model_cfg
        if cfg["architecture"] != "simate_beta_memory_ae_joint_v1" or cfg["dtype"] != "float32":
            raise ValueError("Unsupported Simate_beta deployment architecture or precision")
        self.device = torch.device(model_cfg.get("device", "cuda:0"))
        self.exec_chunk_size = int(model_cfg.get("exec_chunk_size", 10))
        if not 1 <= self.exec_chunk_size <= 50:
            raise ValueError("exec_chunk_size must be between 1 and 50")
        self.max_infer_batch = int(model_cfg.get("max_infer_batch", 8))
        if self.max_infer_batch < 1:
            raise ValueError("max_infer_batch must be positive")
        self.token_length = int(cfg["max_token_len"])
        self.steps = int(cfg["num_inference_steps"])
        if self.token_length <= 0 or self.steps <= 0:
            raise ValueError("Invalid inference dimensions")
        self._state_lock = threading.RLock()
        self.history = CachedCameraHistory(cfg["history_frames"], cfg["history_interval"])
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(root / "tokenizer.model"))
        with torch.device("meta"):
            self.network = SimateBetaNetwork(cfg["history_grid_size"], cfg["history_compressor_hidden_dim"])
        with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as handle:
            if not any(key.startswith("backbone.history_compressor.") for key in handle.keys()):  # noqa: SIM118
                raise ValueError("This adapter requires AE policy weights; pooling checkpoints are incompatible")
        weights = load_file(str(root / "model.safetensors"), device="cpu")
        if any(value.dtype != torch.float32 for value in weights.values()):
            raise ValueError("This release expects FP32 weights")
        self.network.load_state_dict(weights, strict=True, assign=True)
        self.network.to(self.device).eval().requires_grad_(False)
        self.cached_prefix = _CachedPrefix(self.network.backbone, self.max_infer_batch)
        seed = int(model_cfg.get("seed") or 0)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.observations, self.latest = {}, {}
        print(
            f"[Simate_beta] standalone; history={cfg['history_frames']}"
            f"x{cfg['history_interval']} steps; "
            f"exec={self.exec_chunk_size}; max_infer_batch={self.max_infer_batch}; "
            f"AE history cache; fp32; gripper compensation=0",
            flush=True,
        )

    @staticmethod
    def _scope(scope):
        if scope is None:
            return None
        value = scope.get("evaluation_id")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Scope requires a non-empty evaluation_id")
        return value

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        with self._state_lock:
            rows = list(obs_list)
            if not rows:
                raise ValueError("Observation batch cannot be empty")
            scope = rows[0].get("evaluation_id")
            if scope is not None:
                self._scope(rows[0])
            indices = [int(row.get("env_idx", i)) for i, row in enumerate(rows)]
            if len(set(indices)) != len(indices) or any(row.get("evaluation_id") != scope for row in rows):
                raise ValueError("Batch requires unique environment IDs and one evaluation ID")
            images = [camera_image(row, CAMERAS[0]) for row in rows]
            for row, index, image in zip(rows, indices, images, strict=True):
                self.observations[scope, index] = dict(row)
                self.history.update(image, evaluation_id=scope, env_idx=index)
            self.latest[scope] = indices

    @torch.inference_mode()
    def _infer_chunk(self, scope, indices, seeds):
        rows, states, current, histories, noise = [], [], [], [], []
        for index, seed in zip(indices, seeds, strict=True):
            if (scope, index) not in self.observations:
                raise RuntimeError("Call update_obs before requesting actions")
            prepared, state = prepare(
                self.observations[scope, index], [None], self.tokenizer, self.token_length, "cpu"
            )
            rows.append(prepared)
            states.append(state)
            current.append(self.history.current(scope, index))
            histories.append(self.history.selected(scope, index))
            gen = None
            if seed is not None:
                gen = torch.Generator(device=self.device).manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
            noise.append(torch.randn((1, 50, 32), generator=gen, dtype=torch.float32, device=self.device))

        images = [
            torch.cat(view).to(self.device)
            for view in zip(*(row["images"] for row in rows), strict=True)
        ]
        token_ids = torch.cat([row["token_ids"] for row in rows]).to(self.device)
        token_mask = torch.cat([row["token_mask"] for row in rows]).to(self.device)
        mask, caches = self.cached_prefix(images, current, histories, token_ids, token_mask)
        normalized = self.network.action_head(mask, caches, torch.cat(noise), self.steps).cpu().numpy()
        if not np.isfinite(normalized).all():
            raise FloatingPointError("Simate_beta produced non-finite actions")
        return [
            [
                action_dict(step, self.robot_action_dim_info)
                for step in decode_actions(row[: self.exec_chunk_size], state)
            ]
            for row, state in zip(normalized, states, strict=True)
        ]

    def _infer(self, scope, index):
        with self._state_lock:
            return self._infer_chunk(scope, [int(index)], [None])[0]

    def get_action(self, scope=None):
        with self._state_lock:
            scope = self._scope(scope)
            return self._infer(scope, self.latest.get(scope, [0])[0])

    def get_action_batch(self, env_idx_list=None):
        with self._state_lock:
            scope = self._scope(env_idx_list) if isinstance(env_idx_list, Mapping) else None
            if isinstance(env_idx_list, Mapping) and "indices" in env_idx_list:
                indices = env_idx_list["indices"]
                seeds = env_idx_list["sampling_keys"]
                if len(indices) != len(seeds):
                    raise ValueError("Mismatched indices and sampling_keys")
                seeds = [int(k) for k in seeds]
            else:
                indices = (
                    env_idx_list.get("env_idx_list")
                    if isinstance(env_idx_list, Mapping)
                    else env_idx_list
                )
                if indices is None:
                    indices = self.latest.get(scope, [0])
                seeds = [None] * len(indices)
            indices = [int(index) for index in indices]
            chunks = []
            for offset in range(0, len(indices), self.max_infer_batch):
                end = offset + self.max_infer_batch
                chunks.extend(self._infer_chunk(scope, indices[offset:end], seeds[offset:end]))
            return chunks

    def infer_batch(self, payload):
        """Atomic update_obs_batch + get_action_batch for multi-env batched clients."""
        with self._state_lock:
            observations = payload.get("observations")
            if observations:
                self.update_obs_batch(observations)
            scope = observations[0].get("evaluation_id") if observations else payload.get("evaluation_id")
            request = {"evaluation_id": scope}
            if "indices" in payload:
                request["indices"] = payload["indices"]
                request["sampling_keys"] = payload["sampling_keys"]
            elif "env_idx_list" in payload:
                request["env_idx_list"] = payload["env_idx_list"]
            return self.get_action_batch(request)

    def reset(self):
        with self._state_lock:
            self.observations.clear()
            self.latest.clear()
            self.history.reset()

    def reset_evaluation(self, scope):
        with self._state_lock:
            scope = self._scope(scope)
            if scope is None:
                raise ValueError("reset_evaluation requires an evaluation ID")
            for key in list(self.observations):
                if key[0] == scope:
                    del self.observations[key]
            self.latest.pop(scope, None)
            self.history.reset(scope)
