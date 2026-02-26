from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Any
import sys

import matplotlib.pyplot as plt
import numpy as np
import requests
from transforms3d.euler import euler2axangle


def _ensure_repo_root_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


_ensure_repo_root_on_path()
from shared import numpy_json  # noqa: E402


class OneXWMServerInference:
    def __init__(
        self,
        server_url: str = "http://127.0.0.1:8012",
        timeout_s: float = 30.0,
        retries: int = 2,
        policy_setup: str = "widowx_bridge",
        action_scale: float = 1.0,
    ) -> None:
        if policy_setup not in {"widowx_bridge", "google_robot"}:
            raise NotImplementedError(f"Unsupported policy setup for 1xwm server: {policy_setup}")

        self.server_url = server_url.rstrip("/")
        self.timeout_s = timeout_s
        self.retries = retries
        self.policy_setup = policy_setup
        self.action_scale = action_scale

        self.task_description: Optional[str] = None
        self._check_health()

    def _request(self, method: str, path: str, payload: Optional[dict[str, Any]] = None) -> Any:
        url = f"{self.server_url}{path}"
        err = None
        for _ in range(self.retries + 1):
            try:
                if method == "GET":
                    resp = requests.get(url, timeout=self.timeout_s)
                elif method == "POST":
                    body = numpy_json.dumps(payload or {})
                    resp = requests.post(url, data=body.encode("utf-8"), headers={"Content-Type": "application/json"}, timeout=self.timeout_s)
                else:
                    raise ValueError(f"Unsupported method {method}")
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                err = exc
        raise RuntimeError(f"Request failed after retries: {method} {url}; error={err}")

    def _check_health(self) -> None:
        health = self._request("GET", "/healthz")
        if not health.get("ok", False):
            raise RuntimeError(f"1xwm server unhealthy: {health}")

    def reset(self, task_description: str) -> None:
        self.task_description = task_description
        _ = self._request("POST", "/reset", {"task_description": task_description})

    def step(self, image: np.ndarray, task_description: Optional[str] = None, *args, **kwargs) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        if task_description is not None and task_description != self.task_description:
            self.reset(task_description)

        if image.dtype != np.uint8:
            raise ValueError(f"Expected uint8 image, got {image.dtype}")

        payload = {
            "image": image,
            "task_description": task_description,
        }
        response = self._request("POST", "/step", payload)

        raw_action = {
            "world_vector": np.asarray(response["world_vector"], dtype=np.float64),
            "rotation_delta": np.asarray(response["rotation_delta"], dtype=np.float64),
            "open_gripper": np.asarray(response["open_gripper"], dtype=np.float64),
        }

        action: dict[str, np.ndarray] = {}
        action["world_vector"] = raw_action["world_vector"] * self.action_scale

        roll, pitch, yaw = raw_action["rotation_delta"]
        axis, angle = euler2axangle(roll, pitch, yaw)
        action["rot_axangle"] = axis * angle * self.action_scale

        if self.policy_setup == "widowx_bridge":
            action["gripper"] = 2.0 * (raw_action["open_gripper"] > 0.5) - 1.0
        else:  # google_robot
            action["gripper"] = 2.0 * raw_action["open_gripper"] - 1.0

        action["terminate_episode"] = np.array([0.0])
        return raw_action, action

    def visualize_epoch(self, predicted_raw_actions: Sequence[np.ndarray], images: Sequence[np.ndarray], save_path: str) -> None:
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
