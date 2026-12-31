"""Dash-based GUI prototype for end-to-end optgdsmet runs."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import logging
import re
import subprocess
import sys
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from optgdsmet.cli.main import main as cli_main
from optgdsmet.config import FiducialSpec, load_config
from optgdsmet.gds.layout import read_gds_polygons
from optgdsmet.gds.rasterize import rasterize_polygons
from optgdsmet.metrology.printed import extract_printed_mask, load_raster_frame_from_transform
from optgdsmet.vision.fiducials import detect_fiducials
from optgdsmet.vision.microscope import load_microscope_image

try:
    import plotly.graph_objects as go
except Exception:  # pragma: no cover - optional GUI dependency
    go = None

_DEFAULT_CONFIG = Path("examples/config.yaml")
_SESSION_ROOT = Path("out/gui_sessions")
_MARKER_HALF_LEN_PX = 12.0
_MARKER_LINE_WIDTH = 1.2
_DRAG_HANDLE_RADIUS_PX = 16.0
_ZOOM_HALF_WINDOW_PX = 72
_SHAPE_KEY_RE = re.compile(r"^shapes\[(\d+)\]\.(x0|x1|y0|y1)$")
_STEP_RE = re.compile(r"Step\s+(\d+)/(\d+)\s*:")

_RUN_JOBS: dict[str, dict[str, Any]] = {}
_RUN_JOBS_LOCK = threading.Lock()
_SESSION_IMAGE_CACHE: dict[str, np.ndarray] = {}
_SESSION_IMAGE_CACHE_LOCK = threading.Lock()


def _decode_upload(contents: str) -> bytes:
    if "," not in contents:
        raise ValueError("Upload payload is malformed.")
    _, encoded = contents.split(",", maxsplit=1)
    return base64.b64decode(encoded)


def _save_upload(contents: str, filename: str | None, out_dir: Path, stem: str) -> Path:
    suffix = Path(filename or "").suffix or ""
    out_path = out_dir / f"{stem}{suffix}"
    out_path.write_bytes(_decode_upload(contents))
    return out_path


def _to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    raise ValueError("Unsupported image shape.")


def _try_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_metric_value(value: Any) -> str:
    parsed = _try_float(value)
    if parsed is None or not np.isfinite(parsed):
        return str(value)
    magnitude = abs(parsed)
    if magnitude >= 100.0:
        return f"{parsed:.1f}"
    if magnitude >= 1.0:
        return f"{parsed:.3f}"
    return f"{parsed:.4f}"


def _build_marker_ids(count: int, corner_mode: str) -> list[str]:
    out: list[str] = []
    for idx in range(count):
        if corner_mode == "tl_bl_br" and count >= 3 and idx < 3:
            out.append(["TL", "BL", "BR"][idx])
        else:
            out.append(f"F{idx + 1}")
    return out


def _marker_drag_handle_shape(x: float, y: float) -> dict[str, Any]:
    # Invisible circular handle for zoom-editor dragging.
    return {
        "type": "circle",
        "xref": "x",
        "yref": "y",
        "x0": x - _DRAG_HANDLE_RADIUS_PX,
        "x1": x + _DRAG_HANDLE_RADIUS_PX,
        "y0": y - _DRAG_HANDLE_RADIUS_PX,
        "y1": y + _DRAG_HANDLE_RADIUS_PX,
        "line": {"color": "rgba(239,68,68,0.0)", "width": 0},
        "fillcolor": "rgba(239,68,68,0.01)",
    }


def _shape_center(shape: dict[str, Any]) -> tuple[float, float]:
    x = 0.5 * (float(shape["x0"]) + float(shape["x1"]))
    y = 0.5 * (float(shape["y0"]) + float(shape["y1"]))
    return float(x), float(y)


def _zoom_bounds(
    anchor_xy: tuple[float, float],
    image_shape_hw: tuple[int, int],
) -> tuple[int, int, int, int]:
    h, w = image_shape_hw
    cx = int(round(float(anchor_xy[0])))
    cy = int(round(float(anchor_xy[1])))
    x0 = max(0, cx - _ZOOM_HALF_WINDOW_PX)
    x1 = min(w, cx + _ZOOM_HALF_WINDOW_PX + 1)
    y0 = max(0, cy - _ZOOM_HALF_WINDOW_PX)
    y1 = min(h, cy + _ZOOM_HALF_WINDOW_PX + 1)
    return x0, x1, y0, y1


def _extract_zoom_shape_center(
    relayout_data: dict[str, Any] | None,
    fallback_shape: dict[str, Any],
) -> tuple[float, float] | None:
    if not relayout_data:
        return None
    if "shapes" in relayout_data and isinstance(relayout_data["shapes"], list):
        shapes = relayout_data["shapes"]
        if not shapes:
            return None
        return _shape_center(dict(shapes[0]))

    updated = dict(fallback_shape)
    touched = False
    for key, value in relayout_data.items():
        match = _SHAPE_KEY_RE.match(str(key))
        if match is None:
            continue
        shape_idx = int(match.group(1))
        field = match.group(2)
        if shape_idx != 0:
            continue
        updated[field] = float(value)
        touched = True
    if not touched:
        return None
    return _shape_center(updated)


def _empty_figure(title: str) -> Any:
    if go is None:  # pragma: no cover - optional GUI dependency
        raise RuntimeError("Plotly is not installed.")
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white",
        title=title,
        xaxis={"visible": False},
        yaxis={"visible": False},
        margin={"l": 24, "r": 24, "t": 48, "b": 24},
        height=320,
        autosize=True,
    )
    return fig


def _build_marker_figure(
    image_rgb: np.ndarray,
    markers: list[dict[str, Any]],
    active_marker_idx: int | None = None,
) -> Any:
    if go is None:  # pragma: no cover - optional GUI dependency
        raise RuntimeError("Plotly is not installed.")
    h, w = image_rgb.shape[:2]
    fig = go.Figure(go.Image(z=image_rgb))
    fig.add_trace(
        go.Scatter(
            x=[float(m["x"]) for m in markers],
            y=[float(m["y"]) for m in markers],
            mode="markers",
            marker={
                "symbol": "cross",
                "size": 2 * _MARKER_HALF_LEN_PX,
                "color": "#ef4444",
                "line": {"width": _MARKER_LINE_WIDTH, "color": "#ef4444"},
            },
            hovertemplate="id=%{customdata}<br>x=%{x:.2f}<br>y=%{y:.2f}<extra></extra>",
            customdata=[str(m["id"]) for m in markers],
            showlegend=False,
        )
    )
    if active_marker_idx is not None and 0 <= active_marker_idx < len(markers):
        sel = markers[active_marker_idx]
        fig.add_trace(
            go.Scatter(
                x=[float(sel["x"])],
                y=[float(sel["y"])],
                mode="markers",
                marker={
                    "symbol": "cross",
                    "size": 2 * (_MARKER_HALF_LEN_PX + 2),
                    "color": "#f59e0b",
                    "line": {"width": _MARKER_LINE_WIDTH + 0.4, "color": "#f59e0b"},
                },
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.update_xaxes(visible=False, range=[-0.5, w - 0.5], fixedrange=True)
    fig.update_yaxes(
        visible=False,
        range=[h - 0.5, -0.5],
        scaleanchor="x",
        scaleratio=1,
        fixedrange=True,
    )
    fig.update_layout(
        template="plotly_white",
        title="Click a marker to edit",
        annotations=[
            {
                "x": float(m["x"]) + 20.0,
                "y": float(m["y"]) - 20.0,
                "text": str(m["id"]),
                "showarrow": False,
                "font": {"size": 12, "color": "#0f172a"},
                "bgcolor": "rgba(255,255,255,0.75)",
                "bordercolor": "rgba(15,23,42,0.25)",
                "borderwidth": 1,
            }
            for m in markers
        ],
        margin={"l": 24, "r": 24, "t": 56, "b": 24},
        dragmode=False,
        height=700,
        autosize=True,
        clickmode="event+select",
        uirevision="marker-selector",
    )
    return fig


def _build_zoom_figure(
    image_rgb: np.ndarray,
    markers: list[dict[str, Any]],
    active_marker_idx: int | None,
    anchor_xy: tuple[float, float] | None,
) -> Any:
    if go is None:  # pragma: no cover - optional GUI dependency
        raise RuntimeError("Plotly is not installed.")
    if active_marker_idx is None or active_marker_idx < 0 or active_marker_idx >= len(markers):
        return _empty_figure("Click a marker in the full image to edit it here.")

    selected = markers[active_marker_idx]
    anchor = (
        (float(anchor_xy[0]), float(anchor_xy[1]))
        if anchor_xy is not None
        else (float(selected["x"]), float(selected["y"]))
    )
    x0, x1, y0, y1 = _zoom_bounds(anchor, image_rgb.shape[:2])
    patch = image_rgb[y0:y1, x0:x1]

    px = float(np.clip(float(selected["x"]) - x0, 0.0, max(0.0, patch.shape[1] - 1)))
    py = float(np.clip(float(selected["y"]) - y0, 0.0, max(0.0, patch.shape[0] - 1)))
    handle = _marker_drag_handle_shape(px, py)

    fig = go.Figure(go.Image(z=patch))
    fig.add_trace(
        go.Scatter(
            x=[px],
            y=[py],
            mode="markers",
            marker={
                "symbol": "cross",
                "size": 2 * _MARKER_HALF_LEN_PX,
                "color": "#ef4444",
                "line": {"width": _MARKER_LINE_WIDTH, "color": "#ef4444"},
            },
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.update_xaxes(visible=False, fixedrange=True, range=[-0.5, patch.shape[1] - 0.5])
    fig.update_yaxes(
        visible=False,
        fixedrange=True,
        range=[patch.shape[0] - 0.5, -0.5],
        scaleanchor="x",
        scaleratio=1,
    )
    fig.update_layout(
        template="plotly_white",
        title=f"Zoom: {selected['id']}",
        margin={"l": 24, "r": 24, "t": 52, "b": 24},
        height=320,
        autosize=True,
        dragmode=False,
        shapes=[handle],
        uirevision=f"zoom-editor-{active_marker_idx}",
    )
    return fig


def _write_manual_fiducials_csv(path: Path, markers: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "x_px", "y_px"])
        for marker in markers:
            writer.writerow(
                [str(marker["id"]), f"{float(marker['x']):.4f}", f"{float(marker['y']):.4f}"]
            )
    return path


def _read_csv_rows(path: Path, limit: int | None = None) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if limit is not None:
        return rows[:limit]
    return rows


def _load_metrics_summary(path: Path) -> list[dict[str, str]]:
    rows = _read_csv_rows(path)
    if not rows:
        return []
    keys = set(rows[0])
    if {"metric_name", "value"}.issubset(keys):
        return [{"metric": str(row["metric_name"]), "value": str(row["value"])} for row in rows]
    if {"metric", "value"}.issubset(keys):
        return [{"metric": str(row["metric"]), "value": str(row["value"])} for row in rows]
    first = rows[0]
    return [{"metric": key, "value": value} for key, value in first.items()]


def _metric_lookup(rows: list[dict[str, str]]) -> dict[str, str]:
    return {str(row.get("metric", "")): str(row.get("value", "")) for row in rows}


def _encode_image(path: Path, max_side_px: int | None = None) -> str:
    if max_side_px is None:
        raw = path.read_bytes()
        ext = path.suffix.lower().lstrip(".") or "png"
        if ext == "jpg":
            ext = "jpeg"
        return f"data:image/{ext};base64,{base64.b64encode(raw).decode('ascii')}"

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read preview image: {path}")
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > max_side_px:
        scale = float(max_side_px) / float(longest)
        image = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Failed to encode preview for {path}")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def _encode_preview_image(path: Path, max_side_px: int = 1400) -> str:
    image = load_microscope_image(path)
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > max_side_px:
        scale = float(max_side_px) / float(longest)
        image = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Failed to encode preview for {path}")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def _demo_session(image_path: Path, label: str) -> tuple[dict[str, str] | None, str]:
    gds_path = Path("examples/synthetic/design.gds")
    config_path = Path("examples/synthetic/config.yaml")
    missing = [str(path) for path in (image_path, gds_path, config_path) if not path.exists()]
    if missing:
        return None, "Marker status: demo assets missing: " + ", ".join(missing)
    session_tag = datetime.now(UTC).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    session_dir = _SESSION_ROOT / session_tag
    session_dir.mkdir(parents=True, exist_ok=True)
    return (
        {
            "session_key": session_tag,
            "session_dir": str(session_dir),
            "image_path": str(image_path),
            "gds_path": str(gds_path),
            "config_path": str(config_path),
            "demo_label": label,
        },
        f"Marker status: {label} demo loaded. Click Detect Markers.",
    )


def _resolve_pipeline_out_dir(
    out_dir_value: str | None,
    session: dict[str, Any] | None,
) -> Path:
    if out_dir_value and out_dir_value.strip():
        return Path(out_dir_value.strip())
    if session and session.get("session_dir"):
        return Path(str(session["session_dir"])) / "run"
    raise ValueError("Output directory is not set and no active session is available.")


def _first_existing_path(candidates: list[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    joined = ", ".join(str(p) for p in candidates)
    raise ValueError(f"Could not find {label}. Looked at: {joined}")


def _extract_geometry_bitmap_for_sim(
    warped_image_path: Path,
    transform_json_path: Path,
    gds_path: Path,
    out_bitmap_path: Path,
    out_metadata_path: Path,
) -> dict[str, Any]:
    warped = cv2.imread(str(warped_image_path), cv2.IMREAD_UNCHANGED)
    if warped is None:
        raise ValueError(f"Failed to read warped image: {warped_image_path}")

    frame = load_raster_frame_from_transform(transform_json_path)
    polygons = read_gds_polygons(gds_path)
    design = rasterize_polygons(
        polygons=polygons,
        pixel_size_um=frame.pixel_size_um,
        bbox_um=frame.bbox_um,
    ).mask.astype(np.uint8)

    if design.shape != warped.shape[:2]:
        raise ValueError(
            f"GDS design mask shape {design.shape} does not match warped image shape {warped.shape[:2]}"
        )

    ys, xs = np.where(design > 0)
    if ys.size == 0 or xs.size == 0:
        raise ValueError("Rasterized GDS design mask is empty.")
    x0 = int(np.min(xs))
    x1 = int(np.max(xs))
    y0 = int(np.min(ys))
    y1 = int(np.max(ys))

    warped_roi = warped[y0 : y1 + 1, x0 : x1 + 1]
    design_roi = (design[y0 : y1 + 1, x0 : x1 + 1] * 255).astype(np.uint8)

    printed_mask = extract_printed_mask(
        warped_roi,
        design_prior_mask=design_roi,
        min_component_area_px=20,
    )
    printed_mask = cv2.bitwise_and(printed_mask, design_roi)

    # Requested convention: background=white, geometry=black.
    geometry_bitmap = np.full(printed_mask.shape, 255, dtype=np.uint8)
    geometry_bitmap[printed_mask > 0] = 0

    out_bitmap_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_bitmap_path), geometry_bitmap):
        raise ValueError(f"Failed to write geometry bitmap: {out_bitmap_path}")

    metadata = {
        "warped_image_path": str(warped_image_path),
        "transform_json_path": str(transform_json_path),
        "gds_path": str(gds_path),
        "output_bitmap_path": str(out_bitmap_path),
        "design_bbox_px": {
            "x0": x0,
            "x1": x1,
            "y0": y0,
            "y1": y1,
            "width": int(x1 - x0 + 1),
            "height": int(y1 - y0 + 1),
        },
        "pixel_size_um": float(frame.pixel_size_um),
        "bbox_um": {
            "xmin": float(frame.bbox_um[0]),
            "ymin": float(frame.bbox_um[1]),
            "xmax": float(frame.bbox_um[2]),
            "ymax": float(frame.bbox_um[3]),
        },
        "geometry_black_pixels": int(np.count_nonzero(geometry_bitmap == 0)),
        "background_white_pixels": int(np.count_nonzero(geometry_bitmap == 255)),
        "created_utc": datetime.now(UTC).isoformat(),
    }
    out_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    out_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _prepare_sim_geometry_from_run(out_dir: Path, gds_path: Path) -> dict[str, Any]:
    warped_path = _first_existing_path(
        [
            out_dir / "registration" / "warped_to_gds.png",
            out_dir / "warped_to_gds.png",
        ],
        label="warped design-frame image",
    )
    transform_path = _first_existing_path(
        [
            out_dir / "registration" / "transform.json",
            out_dir / "transform.json",
        ],
        label="transform JSON",
    )
    sim_dir = out_dir / "simulation"
    bitmap_path = sim_dir / "geometry_bitmap.png"
    metadata_path = sim_dir / "geometry_bitmap.json"
    metadata = _extract_geometry_bitmap_for_sim(
        warped_image_path=warped_path,
        transform_json_path=transform_path,
        gds_path=gds_path,
        out_bitmap_path=bitmap_path,
        out_metadata_path=metadata_path,
    )
    metadata["bitmap_path"] = str(bitmap_path)
    metadata["metadata_path"] = str(metadata_path)
    metadata["warped_path"] = str(warped_path)
    metadata["transform_path"] = str(transform_path)
    metadata["sim_dir"] = str(sim_dir)
    return metadata


def _tail_text(text: str, max_lines: int = 12) -> str:
    if not text.strip():
        return ""
    lines = [line for line in text.splitlines() if line.strip()]
    return "\n".join(lines[-max_lines:])


def _run_simulation_script(
    script_path: Path,
    geometry_bitmap_path: Path,
    gds_path: Path,
    warped_path: Path,
    transform_path: Path,
    sim_out_dir: Path,
) -> tuple[bool, str]:
    sim_out_dir.mkdir(parents=True, exist_ok=True)
    attempts = [
        (
            [
                sys.executable,
                str(script_path),
                "--geometry-bitmap",
                str(geometry_bitmap_path),
                "--gds",
                str(gds_path),
                "--warped-image",
                str(warped_path),
                "--transform-json",
                str(transform_path),
                "--out-dir",
                str(sim_out_dir),
            ],
            "named-args",
        ),
        ([sys.executable, str(script_path), str(geometry_bitmap_path)], "positional-geometry"),
    ]

    failures: list[str] = []
    for cmd, mode in attempts:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                cwd=str(script_path.parent),
                timeout=1800,
            )
        except subprocess.TimeoutExpired:
            failures.append(f"{mode}: timed out after 1800s")
            continue
        except Exception as exc:  # pragma: no cover - defensive
            failures.append(f"{mode}: failed to start ({exc})")
            continue

        if proc.returncode == 0:
            stdout_tail = _tail_text(proc.stdout)
            stderr_tail = _tail_text(proc.stderr)
            parts = [f"Simulation completed using {mode} invocation."]
            if stdout_tail:
                parts.append("stdout:\n" + stdout_tail)
            if stderr_tail:
                parts.append("stderr:\n" + stderr_tail)
            return True, "\n".join(parts)

        stderr_tail = _tail_text(proc.stderr)
        stdout_tail = _tail_text(proc.stdout)
        failures.append(
            f"{mode}: rc={proc.returncode}"
            + (f"\nstdout:\n{stdout_tail}" if stdout_tail else "")
            + (f"\nstderr:\n{stderr_tail}" if stderr_tail else "")
        )

    return False, "Simulation script failed.\n" + "\n\n".join(failures)


def _cache_session_image(session_key: str, image_rgb: np.ndarray) -> None:
    with _SESSION_IMAGE_CACHE_LOCK:
        _SESSION_IMAGE_CACHE[session_key] = image_rgb
        if len(_SESSION_IMAGE_CACHE) > 24:
            oldest = next(iter(_SESSION_IMAGE_CACHE))
            del _SESSION_IMAGE_CACHE[oldest]


def _get_cached_session_image(session_key: str | None) -> np.ndarray | None:
    if not session_key:
        return None
    with _SESSION_IMAGE_CACHE_LOCK:
        image = _SESSION_IMAGE_CACHE.get(session_key)
    return None if image is None else image


def _progress_bar_style(progress: float) -> dict[str, str]:
    clamped = float(np.clip(progress, 0.0, 100.0))
    return {
        "height": "100%",
        "width": f"{clamped:.1f}%",
        "borderRadius": "6px",
        "background": "linear-gradient(90deg, #0ea5e9 0%, #14b8a6 65%, #22c55e 100%)",
        "transition": "width 0.2s ease",
    }


def _append_run_message(job_id: str, message: str) -> None:
    timestamped = f"[{datetime.now(UTC).strftime('%H:%M:%S')}] {message}"
    with _RUN_JOBS_LOCK:
        job = _RUN_JOBS.get(job_id)
        if job is None:
            return
        messages = list(job.get("messages", []))
        messages.append(timestamped)
        if len(messages) > 120:
            messages = messages[-120:]
        job["messages"] = messages

        progress = float(job.get("progress", 0.0))
        step_match = _STEP_RE.search(message)
        if step_match:
            step = int(step_match.group(1))
            total = max(1, int(step_match.group(2)))
            progress = max(progress, ((step - 1) / total) * 100.0)
        else:
            lowered = message.lower()
            milestones = (
                ("overlay quality", 32.0),
                ("ecc", 40.0),
                ("extract printed", 58.0),
                ("cd/gap", 76.0),
                ("aggregating fabrication metrics", 94.0),
                ("loop_handoff", 98.0),
            )
            for needle, value in milestones:
                if needle in lowered:
                    progress = max(progress, value)
        job["progress"] = float(np.clip(progress, 0.0, 100.0))


def _set_run_job(job_id: str, **updates: Any) -> None:
    with _RUN_JOBS_LOCK:
        job = _RUN_JOBS.get(job_id)
        if job is None:
            return
        job.update(updates)


def _get_run_job(job_id: str) -> dict[str, Any] | None:
    with _RUN_JOBS_LOCK:
        job = _RUN_JOBS.get(job_id)
        return dict(job) if job is not None else None


class _RunLogHandler(logging.Handler):
    def __init__(self, job_id: str) -> None:
        super().__init__(level=logging.INFO)
        self._job_id = job_id

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
        except Exception:
            msg = str(record.msg)
        _append_run_message(self._job_id, msg)


def _run_pipeline_job(job_id: str, argv: list[str], out_dir: Path) -> None:
    handler = _RunLogHandler(job_id)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        _set_run_job(job_id, status="running", progress=2.0)
        _append_run_message(job_id, f"Starting pipeline run in {out_dir}")
        rc = cli_main(argv)
        if rc != 0:
            _set_run_job(job_id, status="error", done=True, rc=int(rc))
            _append_run_message(job_id, f"Pipeline exited with code {rc}")
            return
        _set_run_job(
            job_id,
            status="done",
            done=True,
            rc=0,
            progress=100.0,
            finished_utc=datetime.now(UTC).isoformat(),
        )
        _append_run_message(job_id, "Pipeline complete.")
    except Exception as exc:
        _set_run_job(job_id, status="error", done=True, error=str(exc))
        _append_run_message(job_id, f"Pipeline failed: {exc}")
    finally:
        root.removeHandler(handler)


def _format_run_status(job: dict[str, Any]) -> str:
    status = str(job.get("status", "idle"))
    progress = float(job.get("progress", 0.0))
    lines = [f"Status: {status} ({progress:.0f}%)"]
    messages = list(job.get("messages", []))
    lines.extend(messages[-10:])
    if status == "done":
        lines.append("Run finished successfully.")
    elif status == "error":
        err = str(job.get("error", "")).strip()
        if err:
            lines.append(f"Error: {err}")
    return "\n".join(lines)


def _build_results_views(out_dir: Path, html: Any, dash_table: Any, dcc: Any) -> tuple[Any, Any]:
    metrics_rows = _load_metrics_summary(out_dir / "metrics_summary.csv")
    edge_rows = _read_csv_rows(out_dir / "metrology" / "edge_distance_stats.csv")
    confidence_rows = _read_csv_rows(out_dir / "metrology" / "measurement_confidence_summary.csv")
    compare_rows = _read_csv_rows(out_dir / "metrology" / "compare" / "compare_metrics.csv")
    per_feature_rows = _read_csv_rows(out_dir / "metrics_per_feature.csv", limit=80)

    summary_blocks: list[Any] = [
        html.Div(f"Output directory: {out_dir}"),
        html.Div(f"QC report: {out_dir / 'qc' / 'qc_report.html'}"),
    ]
    handoff_path = out_dir / "loop_handoff.json"
    if handoff_path.exists():
        summary_blocks.append(html.Div(f"Loop handoff: {handoff_path}"))

    metric_map = _metric_lookup(metrics_rows)
    transform_payload: dict[str, Any] = {}
    transform_path = out_dir / "registration" / "transform.json"
    if transform_path.exists():
        try:
            transform_payload = json.loads(transform_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            transform_payload = {}

    card_items = [
        ("Overlay median residual (µm)", transform_payload.get("overlay_median_edge_residual_um")),
        ("Overlay p95 residual (µm)", transform_payload.get("overlay_p95_edge_residual_um")),
        ("Triangle scale ratio", transform_payload.get("triangle_scale_ratio")),
        ("IoU", metric_map.get("iou")),
        ("Edge p95 abs (µm)", metric_map.get("edge_distance_p95_abs_um")),
        ("CD bias mean (µm)", metric_map.get("cd_bias_mean_um")),
        ("XOR area (µm²)", metric_map.get("xor_area_um2")),
    ]
    cards = []
    for label, raw in card_items:
        if raw is None or str(raw).strip() in {"", "nan", "None"}:
            continue
        cards.append(
            html.Div(
                className="metric-card",
                children=[
                    html.Div(label, className="label"),
                    html.Div(_format_metric_value(raw), className="value"),
                ],
            )
        )
    if cards:
        summary_blocks.append(
            html.Div(
                style={
                    "display": "grid",
                    "gridTemplateColumns": "repeat(auto-fit, minmax(150px, 1fr))",
                    "gap": "8px",
                    "marginTop": "10px",
                },
                children=cards,
            )
        )

    def _table(title: str, rows: list[dict[str, str]], limit: int = 60) -> Any | None:
        if not rows:
            return None
        clipped = rows[:limit]
        return html.Div(
            style={
                "backgroundColor": "rgba(255,255,255,0.72)",
                "padding": "10px",
                "borderRadius": "8px",
                "marginTop": "10px",
            },
            children=[
                html.Div(title, style={"fontWeight": "bold", "marginBottom": "6px"}),
                dash_table.DataTable(
                    data=clipped,
                    columns=[{"name": key, "id": key} for key in clipped[0]],
                    style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "6px", "fontSize": "12px"},
                    style_header={"fontWeight": "bold"},
                    page_size=min(10, len(clipped)),
                ),
            ],
        )

    detail_tables = [
        candidate
        for candidate in (
            _table("Fabrication Metrics Summary", metrics_rows),
            _table("Edge Distance Stats", edge_rows),
            _table("Measurement Confidence", confidence_rows),
            _table("GDS Compare Metrics", compare_rows),
            _table("Per-Feature Metrics (sample)", per_feature_rows, limit=80),
        )
        if candidate is not None
    ]
    if detail_tables:
        summary_blocks.append(
            html.Details(
                [
                    html.Summary("Detailed metric tables"),
                    *detail_tables,
                ],
                open=False,
                style={"marginTop": "12px"},
            )
        )

    chart_cards: list[Any] = []
    if go is not None:
        cd_rows = _read_csv_rows(out_dir / "metrology" / "cd_feature_metrics.csv")
        cd_bias = [_try_float(row.get("width_bias_um")) for row in cd_rows]
        cd_bias = [v for v in cd_bias if v is not None]
        if cd_bias:
            fig = go.Figure(go.Histogram(x=cd_bias, nbinsx=24, marker={"color": "#ef4444"}))
            fig.update_layout(
                template="plotly_white",
                title="CD Width Bias Distribution (um)",
                margin={"l": 40, "r": 20, "t": 44, "b": 40},
                height=300,
            )
            chart_cards.append(dcc.Graph(figure=fig, config={"displayModeBar": False}))

        gap_rows = _read_csv_rows(out_dir / "metrology" / "gap_feature_metrics.csv")
        gap_bias = [_try_float(row.get("gap_bias_um")) for row in gap_rows]
        gap_bias = [v for v in gap_bias if v is not None]
        if gap_bias:
            fig = go.Figure(go.Histogram(x=gap_bias, nbinsx=24, marker={"color": "#14b8a6"}))
            fig.update_layout(
                template="plotly_white",
                title="Gap Bias Distribution (um)",
                margin={"l": 40, "r": 20, "t": 44, "b": 40},
                height=300,
            )
            chart_cards.append(dcc.Graph(figure=fig, config={"displayModeBar": False}))

        sweep_rows = _read_csv_rows(out_dir / "metrology" / "compare" / "bias_sweep.csv")
        sweep_xy: list[tuple[float, float]] = []
        for row in sweep_rows:
            bx = _try_float(row.get("bias_um"))
            by = _try_float(row.get("xor_area_um2"))
            if bx is not None and by is not None:
                sweep_xy.append((bx, by))
        if sweep_xy:
            sweep_xy.sort(key=lambda p: p[0])
            fig = go.Figure(
                go.Scatter(
                    x=[p[0] for p in sweep_xy],
                    y=[p[1] for p in sweep_xy],
                    mode="lines+markers",
                    line={"color": "#7c3aed", "width": 2},
                )
            )
            fig.update_layout(
                template="plotly_white",
                title="Bias Sweep (XOR area vs bias)",
                xaxis_title="Bias (um)",
                yaxis_title="XOR area (um^2)",
                margin={"l": 56, "r": 20, "t": 44, "b": 44},
                height=320,
            )
            chart_cards.append(dcc.Graph(figure=fig, config={"displayModeBar": False}))

        local_edge_rows = _read_csv_rows(out_dir / "metrology" / "local_edge_bias_map.csv")
        local_edge = [_try_float(row.get("edge_bias_um")) for row in local_edge_rows]
        local_edge = [v for v in local_edge if v is not None]
        if local_edge:
            fig = go.Figure(go.Histogram(x=local_edge, nbinsx=24, marker={"color": "#0f766e"}))
            fig.update_layout(
                template="plotly_white",
                title="Local Edge Bias Distribution (um)",
                margin={"l": 40, "r": 20, "t": 44, "b": 40},
                height=300,
            )
            chart_cards.append(dcc.Graph(figure=fig, config={"displayModeBar": False}))

    if chart_cards:
        summary_blocks.append(
            html.Div(
                style={
                    "display": "grid",
                    "gridTemplateColumns": "1fr 1fr",
                    "gap": "10px",
                    "marginTop": "10px",
                },
                children=chart_cards,
            )
        )

    preview_paths = [
        ("QC Overlay", out_dir / "qc" / "qc_overlay.png"),
        ("Warped (Full)", out_dir / "registration" / "warped_to_gds_full.png"),
        ("Printed Mask", out_dir / "metrology" / "printed_mask.png"),
        ("Design Raster", out_dir / "debug" / "gds_ingested.png"),
        ("Sim Geometry Bitmap", out_dir / "simulation" / "geometry_bitmap.png"),
        ("Edge Distance Map", out_dir / "metrology" / "edge_distance_map.png"),
        ("Local CD Bias Map", out_dir / "metrology" / "local_cd_bias_map.png"),
        ("Local Gap Bias Map", out_dir / "metrology" / "local_gap_bias_map.png"),
        ("XOR vs Bias", out_dir / "metrology" / "compare" / "xor_vs_bias.png"),
    ]
    preview_cards = []
    for title, path in preview_paths:
        if not path.exists():
            continue
        preview_cards.append(
            html.Div(
                style={"backgroundColor": "rgba(255,255,255,0.65)", "padding": "8px", "borderRadius": "8px"},
                children=[
                    html.Div(title, style={"fontWeight": "bold", "marginBottom": "4px"}),
                    html.Img(
                        src=_encode_image(path, max_side_px=1400),
                        style={"width": "100%", "borderRadius": "6px"},
                    ),
                    html.Div(str(path), style={"fontSize": "12px", "marginTop": "4px"}),
                ],
            )
        )

    return summary_blocks, preview_cards


def _build_marker_table(markers: list[dict[str, Any]], dash_table: Any, html: Any) -> Any:
    if not markers:
        return html.Div("No marker coordinates available yet.")
    rows = [
        {
            "id": str(marker["id"]),
            "x_px": f"{float(marker['x']):.3f}",
            "y_px": f"{float(marker['y']):.3f}",
            "score": f"{float(marker.get('score', 0.0)):.3f}",
        }
        for marker in markers
    ]
    return dash_table.DataTable(
        data=rows,
        columns=[
            {"name": "id", "id": "id"},
            {"name": "x_px", "id": "x_px"},
            {"name": "y_px", "id": "y_px"},
            {"name": "score", "id": "score"},
        ],
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left", "padding": "6px", "fontSize": "12px"},
        style_header={"fontWeight": "bold"},
        page_size=min(8, len(rows)),
    )


def build_app() -> Any:
    try:
        from dash import (
            Dash,
            Input,
            Output,
            State,
            callback_context,
            dash_table,
            dcc,
            html,
            no_update,
        )
        from dash.exceptions import PreventUpdate
    except Exception as exc:  # pragma: no cover - optional GUI dependency
        raise RuntimeError(
            "Dash GUI requires optional dependencies. Run: uv sync --extra gui"
        ) from exc

    if go is None:  # pragma: no cover - optional GUI dependency
        raise RuntimeError("Plotly is required for GUI rendering. Run: uv sync --extra gui")

    assets_dir = Path(__file__).resolve().parent / "assets"
    app = Dash(__name__, title="optgdsmet", assets_folder=str(assets_dir))
    upload_style = {
        "border": "1.5px dashed #94a3b8",
        "borderRadius": "12px",
        "padding": "18px 12px",
        "textAlign": "center",
        "backgroundColor": "#f8fafc",
        "minHeight": "72px",
    }
    app.layout = html.Div(
        className="app-shell",
        children=[
            html.Div(
                className="app-header",
                children=[
                    html.Div(
                        [
                            html.H1("optgdsmet"),
                            html.P(
                                "Compare a fabricated microscope image against the design GDS, "
                                "then export a loop handoff for the next stage."
                            ),
                        ]
                    ),
                    html.Div("1 Upload  →  2 Detect  →  3 Run  →  4 Review"),
                ],
            ),
            html.Pre(
                id="detect-status",
                children="Marker status: waiting for uploads.",
                className="status-box",
            ),
            dcc.Tabs(
                id="main-tabs",
                value="upload",
                className="step-tabs",
                children=[
                    dcc.Tab(
                        label="1 Upload",
                        value="upload",
                        children=[
                            html.Div(
                                className="panel",
                                children=[
                                    html.H2("Load a design and image"),
                                    html.Div(
                                        className="upload-grid",
                                        children=[
                                            dcc.Upload(
                                                id="upload-image",
                                                children=html.Div(["Drop or click: ", html.B("Microscope Image")]),
                                                style=upload_style,
                                            ),
                                            dcc.Upload(
                                                id="upload-gds",
                                                children=html.Div(["Drop or click: ", html.B("GDS File")]),
                                                style=upload_style,
                                            ),
                                            dcc.Upload(
                                                id="upload-config",
                                                children=html.Div(
                                                    [
                                                        "Optional: ",
                                                        html.B("Config YAML"),
                                                        html.Div("(defaults to examples/config.yaml)"),
                                                    ]
                                                ),
                                                style=upload_style,
                                            ),
                                            html.Div(
                                                className="panel",
                                                style={"marginTop": "0"},
                                                children=[
                                                    html.Div("Demo assets", style={"fontWeight": "bold"}),
                                                    html.Div(
                                                        className="action-row",
                                                        children=[
                                                            html.Button("Load SEM Demo", id="load-demo-btn", n_clicks=0),
                                                            html.Button(
                                                                "Load Phase Demo",
                                                                id="load-optical-btn",
                                                                n_clicks=0,
                                                            ),
                                                        ],
                                                    ),
                                                ],
                                            ),
                                        ],
                                    ),
                                    html.Div(id="asset-preview", className="preview-grid", style={"marginTop": "14px"}),
                                ],
                            )
                        ],
                    ),
                    dcc.Tab(
                        label="2 Detect",
                        value="detect",
                        children=[
                            html.Div(
                                className="panel",
                                children=[
                                    html.H2("Detect and adjust fiducials"),
                                    html.Div(
                                        className="action-row",
                                        children=[
                                            html.Button("Detect Markers", id="detect-btn", n_clicks=0),
                                        ],
                                    ),
                                    html.Div(
                                        className="detect-grid",
                                        style={"marginTop": "12px"},
                                        children=[
                                            dcc.Graph(
                                                id="fiducial-graph",
                                                figure=_empty_figure("Load assets and click Detect Markers."),
                                                style={"width": "100%", "maxWidth": "100%"},
                                                config={
                                                    "editable": False,
                                                    "scrollZoom": False,
                                                    "doubleClick": False,
                                                    "displayModeBar": False,
                                                },
                                            ),
                                            dcc.Graph(
                                                id="zoom-graph",
                                                figure=_empty_figure("Zoom preview appears here."),
                                                style={"width": "100%", "maxWidth": "100%"},
                                                config={
                                                    "editable": True,
                                                    "edits": {
                                                        "shapePosition": True,
                                                        "titleText": False,
                                                        "annotationPosition": False,
                                                    },
                                                    "scrollZoom": False,
                                                    "doubleClick": False,
                                                    "displayModeBar": False,
                                                },
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="panel",
                                        children=[
                                            html.Div(
                                                "Current Marker Coordinates",
                                                style={"fontWeight": "bold", "marginBottom": "6px"},
                                            ),
                                            html.Div(id="marker-table"),
                                        ],
                                    ),
                                ],
                            )
                        ],
                    ),
                    dcc.Tab(
                        label="3 Run",
                        value="run",
                        children=[
                            html.Div(
                                className="panel",
                                children=[
                                    html.H2("Register and compare"),
                                    html.Div(
                                        className="action-row",
                                        children=[
                                            dcc.Input(
                                                id="out-dir-input",
                                                type="text",
                                                value="out/gui_run",
                                                style={
                                                    "minWidth": "280px",
                                                    "padding": "8px 10px",
                                                    "borderRadius": "10px",
                                                    "border": "1px solid #cbd5e1",
                                                },
                                            ),
                                            html.Button("Run Pipeline", id="run-btn", n_clicks=0),
                                        ],
                                    ),
                                    dcc.Checklist(
                                        id="options-checklist",
                                        options=[
                                            {"label": "Skip manual marker adjustment", "value": "skip_manual"},
                                            {"label": "Enable CD/gap extraction", "value": "enable_cd"},
                                            {
                                                "label": "Auto-correct image before detection/registration",
                                                "value": "auto_correct",
                                            },
                                        ],
                                        value=["enable_cd"],
                                        style={"marginTop": "10px"},
                                    ),
                                    html.Div("Run Progress", style={"fontWeight": "bold", "marginTop": "14px"}),
                                    html.Div(
                                        style={
                                            "width": "100%",
                                            "height": "16px",
                                            "backgroundColor": "#e2e8f0",
                                            "borderRadius": "6px",
                                            "overflow": "hidden",
                                            "marginTop": "8px",
                                        },
                                        children=[html.Div(id="run-progress-bar", style=_progress_bar_style(0.0))],
                                    ),
                                    html.Div(
                                        "0%",
                                        id="run-progress-label",
                                        style={"marginTop": "6px", "fontWeight": "bold"},
                                    ),
                                    html.Pre(
                                        id="run-status",
                                        children="Pipeline status: idle.",
                                        className="status-box",
                                    ),
                                ],
                            )
                        ],
                    ),
                    dcc.Tab(
                        label="4 Review",
                        value="review",
                        children=[
                            html.Div(
                                className="panel",
                                children=[
                                    html.H2("Overlay and metrics"),
                                    html.Div(id="results-summary"),
                                    html.Div(
                                        id="results-images",
                                        className="review-grid",
                                        style={"marginTop": "12px"},
                                    ),
                                ],
                            )
                        ],
                    ),
                    dcc.Tab(
                        label="Advanced sim",
                        value="sim",
                        children=[
                            html.Div(
                                className="panel",
                                children=[
                                    html.H2("Optional performance hook"),
                                    html.P(
                                        "Extract a geometry bitmap from a finished compare run, "
                                        "then execute a user-supplied simulation script."
                                    ),
                                    dcc.Upload(
                                        id="upload-sim",
                                        children=html.Div(
                                            [
                                                "Optional drop: ",
                                                html.B("Simulation Script"),
                                                html.Div("(Python file, used by Run Sim)"),
                                            ]
                                        ),
                                        style=upload_style,
                                    ),
                                    html.Div(
                                        className="action-row",
                                        children=[
                                            html.Button("Extract Geometry", id="extract-geometry-btn", n_clicks=0),
                                            html.Button("Run Sim", id="run-sim-btn", n_clicks=0),
                                        ],
                                    ),
                                    html.Pre(
                                        id="sim-status",
                                        children="Simulation status: upload a sim script, extract geometry, then run.",
                                        className="status-box",
                                    ),
                                ],
                            )
                        ],
                    ),
                ],
            ),
            dcc.Store(id="session-store"),
            dcc.Store(id="markers-store"),
            dcc.Store(id="active-marker-store"),
            dcc.Store(id="zoom-anchor-store"),
            dcc.Store(id="run-store"),
            dcc.Store(id="sim-store"),
            dcc.Interval(id="run-poller", interval=900, disabled=True),
        ],
    )

    @app.callback(
        Output("session-store", "data"),
        Output("markers-store", "data"),
        Output("active-marker-store", "data"),
        Output("zoom-anchor-store", "data"),
        Output("fiducial-graph", "figure"),
        Output("zoom-graph", "figure"),
        Output("detect-status", "children"),
        Output("marker-table", "children"),
        Input("detect-btn", "n_clicks"),
        Input("fiducial-graph", "clickData"),
        Input("zoom-graph", "relayoutData"),
        State("session-store", "data"),
        State("markers-store", "data"),
        State("active-marker-store", "data"),
        State("zoom-anchor-store", "data"),
        State("upload-image", "contents"),
        State("upload-image", "filename"),
        State("upload-gds", "contents"),
        State("upload-gds", "filename"),
        State("upload-config", "contents"),
        State("upload-config", "filename"),
        prevent_initial_call=True,
    )
    def handle_detect_or_adjust(
        _detect_clicks: int,
        marker_click_data: dict[str, Any] | None,
        zoom_relayout_data: dict[str, Any] | None,
        session: dict[str, Any] | None,
        markers: list[dict[str, Any]] | None,
        active_marker_idx: int | None,
        zoom_anchor: list[float] | None,
        image_contents: str | None,
        image_name: str | None,
        gds_contents: str | None,
        gds_name: str | None,
        config_contents: str | None,
        config_name: str | None,
    ) -> tuple[Any, Any, Any, Any, Any, Any, str, Any]:
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0]

        if trigger == "detect-btn":
            has_uploads = image_contents is not None and gds_contents is not None
            has_session_files = bool(
                session and session.get("image_path") and session.get("gds_path")
            )
            if not has_uploads and not has_session_files:
                return (
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    "Marker status: upload both microscope image and GDS, or load a demo.",
                    no_update,
                )
            try:
                session_tag = datetime.now(UTC).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
                session_dir = _SESSION_ROOT / session_tag
                session_dir.mkdir(parents=True, exist_ok=True)
                if has_uploads:
                    image_path = _save_upload(image_contents, image_name, session_dir, "image")
                    gds_path = _save_upload(gds_contents, gds_name, session_dir, "design")
                    if config_contents is not None:
                        config_path = _save_upload(config_contents, config_name, session_dir, "config")
                    else:
                        config_path = _DEFAULT_CONFIG
                else:
                    image_path = Path(str(session["image_path"]))
                    gds_path = Path(str(session["gds_path"]))
                    config_path = Path(str(session.get("config_path") or _DEFAULT_CONFIG))
                if not config_path.exists():
                    raise ValueError(
                        "No config uploaded and default examples/config.yaml does not exist."
                    )

                cfg = load_config(config_path)
                image = load_microscope_image(image_path)
                detect_cfg = FiducialSpec(
                    expected_size_px=cfg.fiducial_spec.expected_size_px,
                    search_radius_px=cfg.fiducial_spec.search_radius_px,
                    min_contrast=cfg.fiducial_spec.min_contrast,
                    min_score=cfg.fiducial_spec.min_score,
                    max_detections=cfg.fiducial_spec.max_detections,
                    expected_count=cfg.fiducial_spec.expected_count,
                    corner_mode=cfg.fiducial_spec.corner_mode,
                    exclude_bottom_frac=cfg.fiducial_spec.exclude_bottom_frac,
                )
                detections = detect_fiducials(image, detect_cfg)
                ids = _build_marker_ids(len(detections), detect_cfg.corner_mode)
                detected_markers = [
                    {
                        "id": ids[idx],
                        "x": float(det.x_px),
                        "y": float(det.y_px),
                        "score": float(det.score),
                    }
                    for idx, det in enumerate(detections)
                ]
                image_rgb = _to_rgb(image)
                _cache_session_image(session_tag, image_rgb)

                active_idx = 0
                if detected_markers:
                    anchor = [
                        float(detected_markers[active_idx]["x"]),
                        float(detected_markers[active_idx]["y"]),
                    ]
                else:
                    anchor = [0.5 * image_rgb.shape[1], 0.5 * image_rgb.shape[0]]
                session_payload = {
                    "session_key": session_tag,
                    "session_dir": str(session_dir),
                    "image_path": str(image_path),
                    "gds_path": str(gds_path),
                    "config_path": str(config_path),
                }
                if detected_markers:
                    status = (
                        f"Marker status: detected {len(detected_markers)} fiducials. "
                        "Click a marker in the full image, then drag it in the zoom panel."
                    )
                else:
                    status = (
                        "Marker status: no fiducials detected. "
                        "Run will use contour registration."
                    )
                return (
                    session_payload,
                    detected_markers,
                    active_idx,
                    anchor,
                    _build_marker_figure(image_rgb, detected_markers, active_idx),
                    _build_zoom_figure(image_rgb, detected_markers, active_idx, (anchor[0], anchor[1])),
                    status,
                    _build_marker_table(detected_markers, dash_table, html),
                )
            except Exception as exc:
                return (
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    f"Marker status: detection failed - {exc}",
                    no_update,
                )

        if not session or not markers:
            raise PreventUpdate
        session_key = str(session.get("session_key", ""))
        image_rgb = _get_cached_session_image(session_key)
        if image_rgb is None:
            image_path = Path(session["image_path"])
            image_rgb = _to_rgb(load_microscope_image(image_path))
            _cache_session_image(session_key, image_rgb)

        if trigger == "fiducial-graph":
            if not marker_click_data or not marker_click_data.get("points"):
                raise PreventUpdate
            raw_idx = marker_click_data["points"][0].get("pointIndex")
            if raw_idx is None:
                raise PreventUpdate
            selected_idx = int(np.clip(int(raw_idx), 0, max(0, len(markers) - 1)))
            anchor = [float(markers[selected_idx]["x"]), float(markers[selected_idx]["y"])]
            return (
                session,
                markers,
                selected_idx,
                anchor,
                _build_marker_figure(image_rgb, markers, selected_idx),
                _build_zoom_figure(image_rgb, markers, selected_idx, (anchor[0], anchor[1])),
                f"Marker status: selected {markers[selected_idx]['id']} for zoom editing.",
                no_update,
            )

        if trigger == "zoom-graph":
            if active_marker_idx is None:
                raise PreventUpdate
            idx = int(np.clip(int(active_marker_idx), 0, max(0, len(markers) - 1)))
            if zoom_anchor is not None and len(zoom_anchor) >= 2:
                anchor_xy = (float(zoom_anchor[0]), float(zoom_anchor[1]))
            else:
                anchor_xy = (float(markers[idx]["x"]), float(markers[idx]["y"]))
            x0, x1, y0, y1 = _zoom_bounds(anchor_xy, image_rgb.shape[:2])
            marker = markers[idx]
            rel_x = float(np.clip(float(marker["x"]) - x0, 0.0, max(0.0, x1 - x0 - 1)))
            rel_y = float(np.clip(float(marker["y"]) - y0, 0.0, max(0.0, y1 - y0 - 1)))
            fallback_shape = _marker_drag_handle_shape(rel_x, rel_y)
            rel_center = _extract_zoom_shape_center(zoom_relayout_data, fallback_shape)
            if rel_center is None:
                raise PreventUpdate

            new_x = float(np.clip(x0 + rel_center[0], 0.0, image_rgb.shape[1] - 1.0))
            new_y = float(np.clip(y0 + rel_center[1], 0.0, image_rgb.shape[0] - 1.0))
            updated_markers = [dict(m) for m in markers]
            updated_markers[idx]["x"] = new_x
            updated_markers[idx]["y"] = new_y
            return (
                session,
                updated_markers,
                idx,
                [anchor_xy[0], anchor_xy[1]],
                _build_marker_figure(image_rgb, updated_markers, idx),
                _build_zoom_figure(image_rgb, updated_markers, idx, anchor_xy),
                f"Marker status: adjusted {updated_markers[idx]['id']} to ({new_x:.2f}, {new_y:.2f}). "
                "Click another marker in full image to continue.",
                no_update,
            )

        raise PreventUpdate

    @app.callback(
        Output("session-store", "data", allow_duplicate=True),
        Output("markers-store", "data", allow_duplicate=True),
        Output("active-marker-store", "data", allow_duplicate=True),
        Output("zoom-anchor-store", "data", allow_duplicate=True),
        Output("fiducial-graph", "figure", allow_duplicate=True),
        Output("zoom-graph", "figure", allow_duplicate=True),
        Output("detect-status", "children", allow_duplicate=True),
        Output("marker-table", "children", allow_duplicate=True),
        Input("load-demo-btn", "n_clicks"),
        Input("load-optical-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def load_demo_assets(
        _sem_clicks: int,
        _optical_clicks: int,
    ) -> tuple[Any, Any, Any, Any, Any, Any, str, Any]:
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0]
        if trigger == "load-optical-btn":
            session, status = _demo_session(Path("examples/synthetic/img_phase.png"), "Phase")
        else:
            session, status = _demo_session(Path("examples/synthetic/img_sem.png"), "SEM")
        empty_table = html.Div("No marker coordinates available yet.")
        if session is None:
            return (
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                status,
                no_update,
            )
        return (
            session,
            None,
            None,
            None,
            _empty_figure("Load assets and click Detect Markers."),
            _empty_figure("Zoom preview appears here."),
            status,
            empty_table,
        )

    @app.callback(
        Output("asset-preview", "children"),
        Input("session-store", "data"),
        Input("upload-image", "contents"),
        Input("upload-image", "filename"),
        Input("upload-gds", "filename"),
        Input("upload-config", "filename"),
    )
    def update_asset_preview(
        session: dict[str, Any] | None,
        image_contents: str | None,
        image_name: str | None,
        gds_name: str | None,
        config_name: str | None,
    ) -> Any:
        cards: list[Any] = []
        preview_src = None
        caption = "No image loaded yet."
        try:
            if image_contents:
                raw = _decode_upload(image_contents)
                decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if decoded is None:
                    preview_src = image_contents
                else:
                    height, width = decoded.shape[:2]
                    longest = max(height, width)
                    if longest > 1400:
                        scale = 1400.0 / float(longest)
                        decoded = cv2.resize(
                            decoded,
                            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                            interpolation=cv2.INTER_AREA,
                        )
                    ok, encoded = cv2.imencode(".png", decoded)
                    preview_src = (
                        f"data:image/png;base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}"
                        if ok
                        else image_contents
                    )
                caption = image_name or "Uploaded microscope image"
            elif session and session.get("image_path"):
                preview_src = _encode_preview_image(Path(str(session["image_path"])))
                caption = str(session.get("demo_label") or Path(str(session["image_path"])).name)
        except Exception as exc:
            caption = f"Preview unavailable: {exc}"
        if preview_src:
            cards.append(
                html.Div(
                    className="panel",
                    style={"marginTop": "0"},
                    children=[
                        html.Div(caption, style={"fontWeight": "bold", "marginBottom": "8px"}),
                        html.Img(src=preview_src, style={"width": "100%", "borderRadius": "10px"}),
                    ],
                )
            )
        meta_lines = [
            f"Image: {image_name or (session or {}).get('image_path') or 'not selected'}",
            f"GDS: {gds_name or (session or {}).get('gds_path') or 'not selected'}",
            f"Config: {config_name or (session or {}).get('config_path') or 'examples/config.yaml'}",
        ]
        cards.append(
            html.Div(
                className="panel",
                style={"marginTop": "0"},
                children=[html.Div(line) for line in meta_lines],
            )
        )
        return cards

    @app.callback(
        Output("main-tabs", "value"),
        Input("load-demo-btn", "n_clicks"),
        Input("load-optical-btn", "n_clicks"),
        Input("detect-status", "children"),
        Input("run-status", "children"),
        prevent_initial_call=True,
    )
    def advance_step_tab(
        _sem_clicks: int,
        _optical_clicks: int,
        detect_status: str | None,
        run_status: str | None,
    ) -> str:
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0]
        if trigger in {"load-demo-btn", "load-optical-btn"}:
            return "detect"
        if trigger == "detect-status" and detect_status and "detected" in detect_status.lower():
            return "detect"
        if trigger == "run-status" and run_status:
            lowered = run_status.lower()
            if "started job" in lowered or "status: running" in lowered:
                return "run"
            if "finished successfully" in lowered or "run finished successfully" in lowered:
                return "review"
        raise PreventUpdate

    @app.callback(
        Output("run-store", "data"),
        Output("run-poller", "disabled"),
        Output("run-status", "children"),
        Output("run-progress-bar", "style"),
        Output("run-progress-label", "children"),
        Output("results-summary", "children"),
        Output("results-images", "children"),
        Input("run-btn", "n_clicks"),
        Input("run-poller", "n_intervals"),
        State("session-store", "data"),
        State("markers-store", "data"),
        State("options-checklist", "value"),
        State("out-dir-input", "value"),
        State("run-store", "data"),
        prevent_initial_call=True,
    )
    def run_pipeline_lifecycle(
        n_clicks: int,
        _n_intervals: int,
        session: dict[str, Any] | None,
        markers: list[dict[str, Any]] | None,
        options: list[str] | None,
        out_dir_value: str | None,
        run_store: dict[str, Any] | None,
    ) -> tuple[Any, bool, str, dict[str, str], str, Any, Any]:
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0]

        if trigger == "run-btn":
            if n_clicks <= 0:
                raise PreventUpdate
            if not session:
                return (
                    no_update,
                    True,
                    "Pipeline status: detect markers first.",
                    _progress_bar_style(0.0),
                    "0%",
                    no_update,
                    no_update,
                )

            options = options or []
            skip_manual = "skip_manual" in options
            enable_cd = "enable_cd" in options
            auto_correct = "auto_correct" in options

            if out_dir_value and out_dir_value.strip():
                out_dir = Path(out_dir_value.strip())
            else:
                out_dir = Path(session["session_dir"]) / "run"
            out_dir.mkdir(parents=True, exist_ok=True)

            argv = [
                "run",
                "--image",
                str(session["image_path"]),
                "--gds",
                str(session["gds_path"]),
                "--config",
                str(session["config_path"]),
                "--out",
                str(out_dir),
            ]
            if enable_cd:
                argv.append("--enable-cd")
            if auto_correct:
                argv.append("--auto-correct-image")

            manual_csv: Path | None = None
            if not skip_manual and markers:
                manual_csv = _write_manual_fiducials_csv(
                    Path(session["session_dir"]) / "fiducials_px_manual.csv",
                    markers,
                )
                argv.extend(["--fiducials-px", str(manual_csv)])

            job_id = uuid.uuid4().hex
            with _RUN_JOBS_LOCK:
                _RUN_JOBS[job_id] = {
                    "status": "queued",
                    "progress": 0.0,
                    "messages": [],
                    "done": False,
                    "out_dir": str(out_dir),
                    "created_utc": datetime.now(UTC).isoformat(),
                    "manual_fiducials_csv": str(manual_csv) if manual_csv is not None else None,
                    "marker_count": len(markers or []),
                }

            worker = threading.Thread(
                target=_run_pipeline_job,
                args=(job_id, argv, out_dir),
                daemon=True,
            )
            worker.start()

            kickoff = (
                f"Pipeline status: started job {job_id[:8]}.\n"
                f"Output: {out_dir}\n"
                f"Manual fiducials: {manual_csv if manual_csv is not None else 'disabled (auto detect in pipeline)'}"
            )
            return (
                {"job_id": job_id, "out_dir": str(out_dir)},
                False,
                kickoff,
                _progress_bar_style(2.0),
                "2%",
                "",
                [],
            )

        if run_store is None or "job_id" not in run_store:
            raise PreventUpdate

        job = _get_run_job(str(run_store["job_id"]))
        if job is None:
            return (
                no_update,
                True,
                "Pipeline status: run state unavailable.",
                _progress_bar_style(0.0),
                "0%",
                no_update,
                no_update,
            )

        progress = float(job.get("progress", 0.0))
        status_text = _format_run_status(job)
        status = str(job.get("status", "unknown"))
        if status in {"running", "queued"}:
            return (
                no_update,
                False,
                status_text,
                _progress_bar_style(progress),
                f"{progress:.0f}%",
                no_update,
                no_update,
            )

        if status == "done":
            out_dir = Path(str(run_store.get("out_dir", "")))
            summary, images = _build_results_views(out_dir, html, dash_table, dcc)
            return (
                no_update,
                True,
                status_text,
                _progress_bar_style(100.0),
                "100%",
                summary,
                images,
            )

        return (
            no_update,
            True,
            status_text,
            _progress_bar_style(progress),
            f"{progress:.0f}%",
            no_update,
            no_update,
        )

    @app.callback(
        Output("sim-store", "data"),
        Output("sim-status", "children"),
        Input("upload-sim", "contents"),
        Input("extract-geometry-btn", "n_clicks"),
        Input("run-sim-btn", "n_clicks"),
        State("upload-sim", "filename"),
        State("session-store", "data"),
        State("out-dir-input", "value"),
        State("sim-store", "data"),
        prevent_initial_call=True,
    )
    def handle_simulation_actions(
        sim_contents: str | None,
        _extract_clicks: int,
        _run_clicks: int,
        sim_filename: str | None,
        session: dict[str, Any] | None,
        out_dir_value: str | None,
        sim_store: dict[str, Any] | None,
    ) -> tuple[Any, str]:
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0]
        payload = dict(sim_store or {})

        if trigger == "upload-sim":
            if sim_contents is None:
                raise PreventUpdate
            if not session or not session.get("session_dir"):
                return (
                    no_update,
                    "Simulation status: detect markers first so a session exists for storing the script.",
                )
            try:
                session_dir = Path(str(session["session_dir"]))
                sim_script_path = _save_upload(
                    sim_contents,
                    sim_filename,
                    session_dir,
                    "simulation_script",
                )
            except Exception as exc:
                return no_update, f"Simulation status: failed to save script - {exc}"

            payload["sim_script_path"] = str(sim_script_path)
            payload["sim_script_name"] = sim_filename or sim_script_path.name
            return (
                payload,
                f"Simulation status: script ready at {sim_script_path}.",
            )

        if trigger == "extract-geometry-btn":
            if not session or not session.get("gds_path"):
                return (
                    no_update,
                    "Simulation status: detect markers first (GDS/session metadata required).",
                )
            try:
                out_dir = _resolve_pipeline_out_dir(out_dir_value, session)
                gds_path = Path(str(session["gds_path"]))
                if not gds_path.exists():
                    raise ValueError(f"GDS file does not exist: {gds_path}")
                meta = _prepare_sim_geometry_from_run(out_dir=out_dir, gds_path=gds_path)
            except Exception as exc:
                return no_update, f"Simulation status: geometry extraction failed - {exc}"

            payload["geometry_bitmap_path"] = str(meta["bitmap_path"])
            payload["geometry_metadata_path"] = str(meta["metadata_path"])
            payload["sim_warped_path"] = str(meta["warped_path"])
            payload["sim_transform_path"] = str(meta["transform_path"])
            payload["sim_out_dir"] = str(meta["sim_dir"])
            payload["sim_gds_path"] = str(gds_path)
            return (
                payload,
                "Simulation status: geometry extracted.\n"
                f"Bitmap: {meta['bitmap_path']}\n"
                f"Metadata: {meta['metadata_path']}\n"
                f"Design ROI: {meta['design_bbox_px']['width']} x {meta['design_bbox_px']['height']} px",
            )

        if trigger == "run-sim-btn":
            script_path_raw = payload.get("sim_script_path")
            geometry_path_raw = payload.get("geometry_bitmap_path")
            if not script_path_raw:
                return no_update, "Simulation status: upload a simulation script first."
            if not geometry_path_raw:
                return no_update, "Simulation status: extract geometry first."

            script_path = Path(str(script_path_raw))
            geometry_path = Path(str(geometry_path_raw))
            gds_path_raw = payload.get("sim_gds_path") or (
                session.get("gds_path") if session else None
            )
            gds_path = Path(str(gds_path_raw or ""))
            warped_path = Path(str(payload.get("sim_warped_path", "")))
            transform_path = Path(str(payload.get("sim_transform_path", "")))
            sim_out_dir = Path(str(payload.get("sim_out_dir") or geometry_path.parent))

            missing: list[str] = []
            for name, path in [
                ("simulation script", script_path),
                ("geometry bitmap", geometry_path),
                ("GDS", gds_path),
                ("warped image", warped_path),
                ("transform JSON", transform_path),
            ]:
                if not str(path) or not path.exists():
                    missing.append(f"{name}: {path}")
            if missing:
                return (
                    no_update,
                    "Simulation status: missing required file(s) before run:\n" + "\n".join(missing),
                )

            ok, message = _run_simulation_script(
                script_path=script_path,
                geometry_bitmap_path=geometry_path,
                gds_path=gds_path,
                warped_path=warped_path,
                transform_path=transform_path,
                sim_out_dir=sim_out_dir,
            )
            if ok:
                return payload, "Simulation status: success.\n" + message
            return payload, "Simulation status: failed.\n" + message

        raise PreventUpdate

    return app


def main(argv: list[str] | None = None) -> int:
    """Run the local Dash GUI server."""
    parser = argparse.ArgumentParser(description="Run optgdsmet GUI prototype server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=8050, help="Bind port.")
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug mode.")
    args = parser.parse_args(argv)

    # Silence periodic Dash polling route logs (POST /_dash-update-component).
    logging.getLogger("werkzeug").setLevel(logging.ERROR)

    app = build_app()
    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug,
        dev_tools_silence_routes_logging=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
