"""Canonical warped GDS frame conversions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GdsFrame:
    """Mapping between GDS microns and warped-image pixels."""

    bbox_um: tuple[float, float, float, float]
    pixel_size_um: float

    @classmethod
    def from_transform_json(cls, path: str | Path) -> GdsFrame:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        bbox = payload.get("bbox_um", {})
        required = ("xmin", "ymin", "xmax", "ymax")
        if any(key not in bbox for key in required):
            raise ValueError("transform.json must include bbox_um with xmin,ymin,xmax,ymax")
        pixel_size_um = float(payload.get("pixel_size_um", 0.0))
        if pixel_size_um <= 0:
            raise ValueError("transform.json must include positive pixel_size_um")
        return cls(
            bbox_um=(float(bbox["xmin"]), float(bbox["ymin"]), float(bbox["xmax"]), float(bbox["ymax"])),
            pixel_size_um=pixel_size_um,
        )

    @property
    def xmin(self) -> float:
        return float(self.bbox_um[0])

    @property
    def ymin(self) -> float:
        return float(self.bbox_um[1])

    @property
    def xmax(self) -> float:
        return float(self.bbox_um[2])

    @property
    def ymax(self) -> float:
        return float(self.bbox_um[3])

    def um_to_px(self, points_um: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_um, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("points_um must be Nx2")
        cols = (pts[:, 0] - self.xmin) / self.pixel_size_um - 0.5
        rows = (self.ymax - pts[:, 1]) / self.pixel_size_um - 0.5
        return np.column_stack([cols, rows])

    def px_to_um(self, points_px: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_px, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("points_px must be Nx2")
        x_um = self.xmin + (pts[:, 0] + 0.5) * self.pixel_size_um
        y_um = self.ymax - (pts[:, 1] + 0.5) * self.pixel_size_um
        return np.column_stack([x_um, y_um])

    def polygon_um_to_contour(self, polygon_um: np.ndarray) -> np.ndarray:
        pts_px = self.um_to_px(np.asarray(polygon_um, dtype=np.float64))
        return np.round(pts_px).astype(np.int32).reshape(-1, 1, 2)
