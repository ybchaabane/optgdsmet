"""Scale bars and review footers for user-facing output images."""

from __future__ import annotations

import math

import cv2
import numpy as np

_FOOTER_BG = (245, 246, 248)
_FOOTER_FG = (28, 32, 38)
_NICE_MANTISSAS = (1.0, 2.0, 5.0, 10.0)


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError("image must be 2D grayscale or 3/4-channel")


def choose_scale_bar_um(pixel_size_um: float, image_width_px: int) -> float:
    """Pick a readable scale-bar length in microns for the displayed image."""
    if pixel_size_um <= 0:
        raise ValueError("pixel_size_um must be positive")
    if image_width_px <= 0:
        raise ValueError("image_width_px must be positive")
    target_um = float(pixel_size_um) * float(image_width_px) * 0.16
    if target_um <= 0:
        return float(pixel_size_um)
    exponent = math.floor(math.log10(target_um))
    base = 10.0**exponent
    for mantissa in _NICE_MANTISSAS:
        candidate = mantissa * base
        if candidate >= target_um * 0.55:
            return float(candidate)
    return float(10.0 * base)


def display_pixel_size_um(
    pixel_size_um: float,
    original_width_px: int,
    display_width_px: int,
) -> float:
    """Convert a raster pixel size to the pixel size of a resized preview."""
    if original_width_px <= 0 or display_width_px <= 0:
        raise ValueError("image widths must be positive")
    return float(pixel_size_um) * float(original_width_px) / float(display_width_px)


def append_review_footer(
    image: np.ndarray,
    *,
    pixel_size_um: float,
    legend: list[tuple[tuple[int, int, int], str]] | None = None,
    metrics: list[str] | None = None,
) -> np.ndarray:
    """Append a footer with a scale bar, optional color key, and metrics.

    The footer sits below the image so it does not cover geometry. ``pixel_size_um``
    must match the pixel grid of ``image``.
    """
    canvas = _as_bgr(image)
    height, width = canvas.shape[:2]
    legend = legend or []
    metrics = [line for line in (metrics or []) if line]
    footer_h = 78 if metrics else 54
    footer = np.full((footer_h, width, 3), _FOOTER_BG, dtype=np.uint8)

    bar_um = choose_scale_bar_um(pixel_size_um, width)
    bar_px = max(8, int(round(bar_um / float(pixel_size_um))))
    bar_px = min(bar_px, max(8, width // 3))
    x0 = 16
    y_bar = 28
    cv2.line(footer, (x0, y_bar), (x0 + bar_px, y_bar), _FOOTER_FG, 3, cv2.LINE_AA)
    cv2.line(footer, (x0, y_bar - 6), (x0, y_bar + 6), _FOOTER_FG, 2, cv2.LINE_AA)
    cv2.line(
        footer,
        (x0 + bar_px, y_bar - 6),
        (x0 + bar_px, y_bar + 6),
        _FOOTER_FG,
        2,
        cv2.LINE_AA,
    )
    label = f"{bar_um:g} um"
    cv2.putText(
        footer,
        label,
        (x0, y_bar + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        _FOOTER_FG,
        1,
        cv2.LINE_AA,
    )

    legend_x = x0 + bar_px + 28
    for color, text in legend:
        if legend_x > width - 80:
            break
        cv2.rectangle(footer, (legend_x, 16), (legend_x + 16, 32), color, thickness=-1)
        cv2.rectangle(footer, (legend_x, 16), (legend_x + 16, 32), _FOOTER_FG, thickness=1)
        cv2.putText(
            footer,
            text,
            (legend_x + 22, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            _FOOTER_FG,
            1,
            cv2.LINE_AA,
        )
        legend_x += 22 + 8 * max(len(text), 4) + 18

    if metrics:
        metric_text = "   ".join(metrics)
        cv2.putText(
            footer,
            metric_text[: max(8, width // 8)],
            (16, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            _FOOTER_FG,
            1,
            cv2.LINE_AA,
        )

    return np.vstack([canvas, footer])


def format_metric(name: str, value: float | None, unit: str = "") -> str | None:
    """Format one footer metric, skipping missing or non-finite values."""
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    suffix = f" {unit}" if unit else ""
    return f"{name} {number:.3f}{suffix}"
