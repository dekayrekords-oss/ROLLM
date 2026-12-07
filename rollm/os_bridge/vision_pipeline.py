"""Isaac Perceptor & FoundationPose-inspired vision perception pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple
import numpy as np
import torch


@dataclass
class DetectedObject:
    """Estimated 2D/3D pose & bounding box for a detected scene object."""

    label: str
    color_class: str
    world_x: float
    world_y: float
    world_z: float
    yaw_rad: float
    pixel_bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float


@dataclass
class ScenePerception:
    """Structured perception output matching Isaac Perceptor + FoundationPose."""

    objects: List[DetectedObject]
    occupancy_grid: List[List[int]]  # 8x8 coarse obstacle occupancy (nvblox-style)
    mean_rgb: Tuple[float, float, float]
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "objects": [asdict(o) for o in self.objects],
            "occupancy_grid": self.occupancy_grid,
            "mean_rgb": [round(c, 3) for c in self.mean_rgb],
            "summary": self.summary,
        }


class PerceptorVisionPipeline:
    """Converts RGB robot camera frames into metric poses, occupancy maps, and VLA tensors.

    Color-semantic detector + spatial occupancy extractor that works identically
    on synthetic simulator frames AND user-uploaded camera images.
    """

    def __init__(self, world_size: float = 10.0, image_size: int = 32) -> None:
        self.world_size = world_size
        self.image_size = image_size

    def to_model_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        """Convert (H, W, 3) uint8/float image to (3, image_size, image_size) float tensor in [0, 1]."""
        arr = np.asarray(rgb, dtype=np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.shape[2] > 3:
            arr = arr[:, :, :3]

        h, w, _ = arr.shape
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        if h != self.image_size or w != self.image_size:
            tensor = torch.nn.functional.interpolate(
                tensor,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        return tensor.squeeze(0).clamp(0.0, 1.0)

    def _detect_color_mask(
        self,
        rgb_norm: np.ndarray,
        mask: np.ndarray,
        label: str,
        color_class: str,
        world_z: float,
    ) -> List[DetectedObject]:
        ys, xs = np.where(mask)
        if len(xs) < 2:
            return []
        h, w, _ = rgb_norm.shape
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        cx = float(xs.mean()) / max(w - 1, 1) * self.world_size
        cy = (1.0 - float(ys.mean()) / max(h - 1, 1)) * self.world_size
        # Principal orientation via covariance of mask pixels
        yaw = 0.0
        if len(xs) >= 4:
            dx = xs - xs.mean()
            dy = -(ys - ys.mean())
            yaw = float(0.5 * np.arctan2(2.0 * np.mean(dx * dy), np.mean(dx * dx - dy * dy) + 1e-6))
        conf = min(0.99, 0.55 + 0.04 * len(xs))
        return [
            DetectedObject(
                label=label,
                color_class=color_class,
                world_x=round(cx, 2),
                world_y=round(cy, 2),
                world_z=world_z,
                yaw_rad=round(yaw, 3),
                pixel_bbox=(x1, y1, x2, y2),
                confidence=round(conf, 3),
            )
        ]

    def analyze(self, rgb: np.ndarray) -> ScenePerception:
        arr = np.asarray(rgb, dtype=np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        objects: List[DetectedObject] = []
        # Red manipulation cube
        red_mask = (r > 0.65) & (g < 0.35) & (b < 0.35)
        objects.extend(self._detect_color_mask(arr, red_mask, "red_cube", "red", 0.25))

        # Blue manipulation cube
        blue_mask = (b > 0.65) & (r < 0.35) & (g < 0.45)
        objects.extend(self._detect_color_mask(arr, blue_mask, "blue_cube", "blue", 0.25))

        # Green target drop bin
        green_mask = (g > 0.60) & (r < 0.35) & (b < 0.35)
        objects.extend(self._detect_color_mask(arr, green_mask, "green_bin", "green", 0.15))

        # Yellow / amber parts
        yellow_mask = (r > 0.72) & (g > 0.62) & (b < 0.30)
        objects.extend(self._detect_color_mask(arr, yellow_mask, "yellow_part", "yellow", 0.20))

        # Cyan robot end-effector / AMR marker
        cyan_mask = (g > 0.65) & (b > 0.65) & (r < 0.30)
        objects.extend(self._detect_color_mask(arr, cyan_mask, "robot_amr", "cyan", 0.45))

        # Dark slate obstacles -> nvblox-inspired 8x8 occupancy grid
        obs_mask = (r > 0.38) & (r < 0.56) & (g > 0.38) & (g < 0.56) & (b > 0.42) & (b < 0.62)
        h, w, _ = arr.shape
        grid: List[List[int]] = []
        gh, gw = 8, 8
        for gy in range(gh):
            row: List[int] = []
            y_start = int(gy * h / gh)
            y_end = max(y_start + 1, int((gy + 1) * h / gh))
            for gx in range(gw):
                x_start = int(gx * w / gw)
                x_end = max(x_start + 1, int((gx + 1) * w / gw))
                occ = 1 if float(obs_mask[y_start:y_end, x_start:x_end].mean()) > 0.18 else 0
                row.append(occ)
            grid.append(row)

        mean_rgb = (float(r.mean()), float(g.mean()), float(b.mean()))
        if objects:
            parts = [
                f"{o.label}@({o.world_x:.1f},{o.world_y:.1f},conf={o.confidence:.2f})"
                for o in objects
            ]
            summary = "Perceptor detected " + ", ".join(parts)
        else:
            summary = "Perceptor observed clear workspace with no labeled targets."

        return ScenePerception(
            objects=objects,
            occupancy_grid=grid,
            mean_rgb=mean_rgb,
            summary=summary,
        )
