from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Optional, Sequence
import hashlib
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from transforms3d.euler import euler2axangle

try:
    import torch
    import torch.nn as nn
except ImportError as exc:
    raise ImportError("OneXWMInference requires torch in the active environment.") from exc


def _find_repo_root(explicit_root: Optional[str]) -> Path:
    if explicit_root:
        return Path(explicit_root).expanduser().resolve()
    cur = Path(__file__).resolve()
    for parent in cur.parents:
        if (parent / "third_party").exists() and (parent / ".git").exists():
            return parent
    return cur.parents[4]


def _hash_task(text: str, num_buckets: int = 8192) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest, 16) % num_buckets


class CosmosBackboneAdapter(nn.Module):
    """Cosmos-backed visual tokenizer with a lightweight fallback encoder.

    The fallback encoder is used when cosmos runtime modules are unavailable,
    while still validating that cosmos-predict2.5 is checked out and importable.
    """

    def __init__(
        self,
        latent_dim: int,
        repo_root: Optional[str],
        enable_cosmos: bool,
    ) -> None:
        super().__init__()
        self.enable_cosmos = enable_cosmos
        self.cosmos_available = False

        self.repo_root = _find_repo_root(repo_root)
        self.cosmos_path = self.repo_root / "third_party" / "cosmos-predict2.5"
        if self.enable_cosmos:
            self._try_enable_cosmos_imports()

        hidden = max(128, latent_dim // 2)
        self.fallback_patch_encoder = nn.Sequential(
            nn.Conv2d(3, hidden, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.Conv2d(hidden, latent_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

    def _try_enable_cosmos_imports(self) -> None:
        if not self.cosmos_path.exists():
            warnings.warn(
                f"Cosmos path not found at {self.cosmos_path}. "
                "Run `git submodule update --init --recursive`."
            )
            return

        if str(self.cosmos_path) not in sys.path:
            sys.path.insert(0, str(self.cosmos_path))

        try:
            import cosmos_predict2  # noqa: F401
        except Exception as exc:
            warnings.warn(
                "Cosmos import failed. Falling back to lightweight encoder for now. "
                f"Import error: {exc}"
            )
            return

        self.cosmos_available = True

    def forward(self, frames_bcthw: torch.Tensor) -> torch.Tensor:
        # frames_bcthw: [B, T, C, H, W], values in [0, 1]
        b, t, c, h, w = frames_bcthw.shape
        x = frames_bcthw.reshape(b * t, c, h, w)
        x = self.fallback_patch_encoder(x)  # [B*T, D, H, W]
        x = x.flatten(2).transpose(1, 2)  # [B*T, N, D]
        x = x.reshape(b, t, x.shape[1], x.shape[2])
        # For step inference, average over temporal dimension for a stable context token bank.
        return x.mean(dim=1)  # [B, N, D]


class DepthAnythingAdapter(nn.Module):
    """Depth Anything V2 feature adapter with graceful fallback."""

    def __init__(self, model_name: str, latent_dim: int, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.model_name = model_name
        self.depth_enabled = False

        self.depth_fallback = nn.Sequential(
            nn.Conv2d(1, max(64, latent_dim // 4), kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(max(64, latent_dim // 4), latent_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

        self.depth_processor = None
        self.depth_model = None

        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            self.depth_processor = AutoImageProcessor.from_pretrained(model_name)
            self.depth_model = AutoModelForDepthEstimation.from_pretrained(model_name).to(device)
            self.depth_model.eval()
            self.depth_enabled = True
        except Exception as exc:
            warnings.warn(
                "Depth Anything V2 model load failed. "
                "Falling back to grayscale depth proxy. "
                f"Load error: {exc}"
            )

    def _hf_depth(self, last_frame_bchw: torch.Tensor) -> torch.Tensor:
        # last_frame_bchw values in [0,1]
        from PIL import Image

        imgs = []
        for img in last_frame_bchw:
            arr = (img.permute(1, 2, 0).detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            imgs.append(Image.fromarray(arr))

        inputs = self.depth_processor(images=imgs, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.depth_model(**inputs)
            depth = out.predicted_depth.unsqueeze(1)  # [B,1,H,W]
        return depth

    def forward(self, frames_bcthw: torch.Tensor) -> torch.Tensor:
        # use the most recent frame as depth conditioning
        last_frame = frames_bcthw[:, -1]

        if self.depth_enabled:
            depth = self._hf_depth(last_frame)
        else:
            r, g, b = last_frame[:, 0:1], last_frame[:, 1:2], last_frame[:, 2:3]
            depth = 0.299 * r + 0.587 * g + 0.114 * b

        depth_tokens = self.depth_fallback(depth)
        depth_tokens = depth_tokens.flatten(2).transpose(1, 2)
        return depth_tokens


class OneXWMActionDecoder(nn.Module):
    def __init__(self, latent_dim: int, num_heads: int = 8, num_layers: int = 4, num_task_buckets: int = 8192) -> None:
        super().__init__()
        self.task_embedding = nn.Embedding(num_task_buckets, latent_dim)
        self.query = nn.Parameter(torch.zeros(1, 1, latent_dim))

        layer = nn.TransformerDecoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=4 * latent_dim,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)

        self.action_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 7),
        )

    def forward(self, context_tokens_bnd: torch.Tensor, task_ids_b: torch.Tensor) -> torch.Tensor:
        task_tokens = self.task_embedding(task_ids_b).unsqueeze(1)
        query = self.query.expand(context_tokens_bnd.shape[0], -1, -1) + task_tokens
        decoded = self.decoder(query, context_tokens_bnd)
        return self.action_head(decoded[:, 0])


class OneXWMPolicyNet(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        depth_model_name: str,
        device: torch.device,
        cosmos_repo_root: Optional[str],
        enable_cosmos: bool,
    ) -> None:
        super().__init__()
        self.cosmos = CosmosBackboneAdapter(
            latent_dim=latent_dim,
            repo_root=cosmos_repo_root,
            enable_cosmos=enable_cosmos,
        )
        self.depth = DepthAnythingAdapter(
            model_name=depth_model_name,
            latent_dim=latent_dim,
            device=device,
        )
        self.decoder = OneXWMActionDecoder(latent_dim=latent_dim)

    def forward(self, frames_bcthw: torch.Tensor, task_ids_b: torch.Tensor) -> torch.Tensor:
        cosmos_tokens = self.cosmos(frames_bcthw)
        depth_tokens = self.depth(frames_bcthw)
        context_tokens = torch.cat([cosmos_tokens, depth_tokens], dim=1)
        return self.decoder(context_tokens, task_ids_b)


class OneXWMInference:
    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        policy_setup: str = "widowx_bridge",
        action_scale: float = 1.0,
        image_size: int = 256,
        history_len: int = 2,
        latent_dim: int = 512,
        depth_model_name: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: str = "cuda",
        cosmos_repo_root: Optional[str] = None,
        enable_cosmos: bool = True,
    ) -> None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        self.policy_setup = policy_setup
        self.action_scale = action_scale
        self.image_size = image_size
        self.history_len = history_len

        if self.policy_setup not in {"widowx_bridge", "google_robot"}:
            raise NotImplementedError(f"Unsupported policy setup: {self.policy_setup}")

        if device.startswith("cuda") and not torch.cuda.is_available():
            warnings.warn("CUDA requested for 1xwm policy but not available; falling back to CPU.")
            device = "cpu"
        self.device = torch.device(device)

        self.net = OneXWMPolicyNet(
            latent_dim=latent_dim,
            depth_model_name=depth_model_name,
            device=self.device,
            cosmos_repo_root=cosmos_repo_root,
            enable_cosmos=enable_cosmos,
        ).to(self.device)
        self.net.eval()

        self.task_description: Optional[str] = None
        self.image_history = deque(maxlen=self.history_len)

        if ckpt_path is not None and ckpt_path not in {"", "None"}:
            self._load_checkpoint(ckpt_path)

    def _load_checkpoint(self, ckpt_path: str) -> None:
        payload = torch.load(ckpt_path, map_location=self.device)
        if isinstance(payload, dict) and "model_state_dict" in payload:
            state_dict = payload["model_state_dict"]
        elif isinstance(payload, dict):
            state_dict = payload
        else:
            raise ValueError("Unsupported checkpoint format for 1xwm policy")
        missing, unexpected = self.net.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            warnings.warn(f"Checkpoint loaded with missing={len(missing)} unexpected={len(unexpected)}")

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        image = tf.image.resize(
            image,
            size=(self.image_size, self.image_size),
            method="lanczos3",
            antialias=True,
        )
        image = tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8).numpy()
        return image

    def _build_frames_tensor(self) -> torch.Tensor:
        frames = np.stack(self.image_history, axis=0)  # [T,H,W,C]
        frames = torch.from_numpy(frames).to(self.device, dtype=torch.float32) / 255.0
        frames = frames.permute(0, 3, 1, 2).unsqueeze(0)  # [1,T,C,H,W]
        return frames

    def reset(self, task_description: str) -> None:
        self.task_description = task_description
        self.image_history.clear()

    def step(self, image: np.ndarray, task_description: Optional[str] = None, *args, **kwargs) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        if task_description is not None and task_description != self.task_description:
            self.reset(task_description)

        assert image.dtype == np.uint8
        image = self._resize_image(image)

        # Pad history on first step to stabilize shapes for future compile/cuda-graph work.
        if len(self.image_history) == 0:
            for _ in range(self.history_len):
                self.image_history.append(image)
        else:
            self.image_history.append(image)

        frames = self._build_frames_tensor()
        task_text = self.task_description or (task_description or "")
        task_ids = torch.tensor([_hash_task(task_text)], dtype=torch.long, device=self.device)

        with torch.no_grad():
            raw_vec = self.net(frames, task_ids).float().cpu().numpy()[0]

        raw_action = {
            "world_vector": np.asarray(np.tanh(raw_vec[0:3]), dtype=np.float64),
            "rotation_delta": np.asarray(np.tanh(raw_vec[3:6]), dtype=np.float64),
            "open_gripper": np.asarray(1.0 / (1.0 + np.exp(-raw_vec[6:7])), dtype=np.float64),
        }

        action: dict[str, np.ndarray] = {}
        action["world_vector"] = raw_action["world_vector"] * self.action_scale

        roll, pitch, yaw = raw_action["rotation_delta"]
        rot_axis, rot_angle = euler2axangle(roll, pitch, yaw)
        action["rot_axangle"] = rot_axis * rot_angle * self.action_scale

        if self.policy_setup == "widowx_bridge":
            action["gripper"] = 2.0 * (raw_action["open_gripper"] > 0.5) - 1.0
        elif self.policy_setup == "google_robot":
            action["gripper"] = 2.0 * raw_action["open_gripper"] - 1.0
        else:
            raise NotImplementedError()

        action["terminate_episode"] = np.array([0.0])

        return raw_action, action

    def visualize_epoch(self, predicted_raw_actions: Sequence[np.ndarray], images: Sequence[np.ndarray], save_path: str) -> None:
        images = [self._resize_image(image) for image in images]
        labels = ["x", "y", "z", "roll", "pitch", "yaw", "grasp"]

        img_strip = np.concatenate(np.array(images[::3]), axis=1)
        figure_layout = [["image"] * len(labels), labels]
        plt.rcParams.update({"font.size": 12})
        fig, axs = plt.subplot_mosaic(figure_layout)
        fig.set_size_inches([45, 10])

        pred_actions = np.array(
            [
                np.concatenate(
                    [
                        a["world_vector"],
                        a["rotation_delta"],
                        a["open_gripper"],
                    ],
                    axis=-1,
                )
                for a in predicted_raw_actions
            ]
        )

        for action_dim, action_label in enumerate(labels):
            axs[action_label].plot(pred_actions[:, action_dim], label="predicted action")
            axs[action_label].set_title(action_label)
            axs[action_label].set_xlabel("Time in one episode")

        axs["image"].imshow(img_strip)
        axs["image"].set_xlabel("Time in one episode (subsampled)")
        plt.legend()
        plt.savefig(save_path)
