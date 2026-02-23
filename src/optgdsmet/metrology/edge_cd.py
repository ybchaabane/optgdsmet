"""Design-guided edge metrology for width and gap estimation."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import gdstk
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from optgdsmet.gds.layout import read_gds_polygons
from optgdsmet.geometry.frame import GdsFrame
from optgdsmet.io.metadata import write_metrics_metadata


@dataclass(frozen=True)
class FrameInfo:
    """Warped image frame mapping metadata."""

    bbox_um: tuple[float, float, float, float]
    pixel_size_um: float


@dataclass(frozen=True)
class FeatureMeasurement:
    """Per-feature CD measurement summary."""

    feature_id: str
    design_width_um: float
    measured_width_mean_um: float
    measured_width_std_um: float
    width_bias_um: float
    num_samples: int
    center_um: tuple[float, float]
    tangent_um: tuple[float, float]
    length_um: float
    feature_class: str
    confidence_score: float


@dataclass(frozen=True)
class GapMeasurement:
    """Pairwise gap measurement summary."""

    gap_id: str
    feature_a: str
    feature_b: str
    design_gap_um: float
    measured_gap_um: float
    gap_bias_um: float
    confidence_score: float


def _load_transform_frame(transform_json: str | Path) -> FrameInfo:
    frame = GdsFrame.from_transform_json(transform_json)
    return FrameInfo(bbox_um=frame.bbox_um, pixel_size_um=frame.pixel_size_um)


def _um_to_px(points_um: np.ndarray, frame: FrameInfo) -> np.ndarray:
    return GdsFrame(bbox_um=frame.bbox_um, pixel_size_um=frame.pixel_size_um).um_to_px(points_um)


def _load_design_polygons(gds_path: str | Path, layer: int, datatype: int, cell_name: str | None) -> list[np.ndarray]:
    library = gdstk.read_gds(Path(gds_path))
    if cell_name is None:
        tops = library.top_level()
        if not tops:
            raise ValueError("No top-level cells in GDS")
        cell = tops[0]
    else:
        cell = library.cell_dict.get(cell_name)
        if cell is None:
            raise ValueError(f"Cell not found in GDS: {cell_name}")

    polygons = cell.get_polygons(apply_repetitions=True, include_paths=True, layer=layer, datatype=datatype)
    out = [np.asarray(poly.points, dtype=np.float64) for poly in polygons if poly.points.shape[0] >= 3]
    if out:
        return out

    # Fallback: many real GDS files use unexpected datatypes; keep layer match.
    try:
        layer_only = read_gds_polygons(gds_path, cell_name=cell_name, layers=[layer])
        if layer_only:
            return layer_only
    except ValueError:
        pass

    all_polys = cell.get_polygons(apply_repetitions=True, include_paths=True)
    combos = sorted({(int(poly.layer), int(poly.datatype)) for poly in all_polys})
    combos_str = ", ".join(f"{layer_id}/{datatype_id}" for layer_id, datatype_id in combos[:16])
    if len(combos) > 16:
        combos_str = f"{combos_str}, ..."
    raise ValueError(
        f"No polygons found for layer/datatype {layer}/{datatype}. "
        f"Available layer/datatype pairs in selected cell: {combos_str or 'none'}"
    )
    


def _grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError("Unsupported image format")


def _profile_samples(
    gray: np.ndarray,
    center_um: np.ndarray,
    normal_um: np.ndarray,
    half_span_um: float,
    frame: FrameInfo,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.linspace(-half_span_um, half_span_um, n_samples, dtype=np.float64)
    points_um = center_um[None, :] + offsets[:, None] * normal_um[None, :]
    coords_px = _um_to_px(points_um, frame)
    rows = coords_px[:, 1]
    cols = coords_px[:, 0]
    profile = map_coordinates(gray.astype(np.float64), [rows, cols], order=1, mode="nearest")
    return offsets, profile


def _detect_edges_from_profile(offsets: np.ndarray, profile: np.ndarray, design_width_um: float) -> tuple[float, float] | None:
    smooth = gaussian_filter1d(profile, sigma=1.0)
    grad = np.gradient(smooth, offsets)

    center_idx = int(np.argmin(np.abs(offsets)))
    center_val = float(smooth[center_idx])
    edge_band = max(2, int(0.1 * len(offsets)))
    outer_val = float(np.mean(np.concatenate([smooth[:edge_band], smooth[-edge_band:]])))
    dark_feature = center_val < outer_val

    half = 0.5 * design_width_um
    margin = max(0.5, 0.75 * half)

    left_window = (offsets >= -(half + margin)) & (offsets <= -(half - min(margin, half)))
    right_window = (offsets >= (half - min(margin, half))) & (offsets <= (half + margin))

    if int(np.sum(left_window)) < 3 or int(np.sum(right_window)) < 3:
        return None

    left_indices = np.where(left_window)[0]
    right_indices = np.where(right_window)[0]

    if dark_feature:
        left_i = left_indices[int(np.argmin(grad[left_indices]))]
        right_i = right_indices[int(np.argmax(grad[right_indices]))]
    else:
        left_i = left_indices[int(np.argmax(grad[left_indices]))]
        right_i = right_indices[int(np.argmin(grad[right_indices]))]

    left = float(offsets[min(left_i, right_i)])
    right = float(offsets[max(left_i, right_i)])
    if right - left <= 0:
        return None
    return left, right


def _rect_from_polygon(poly_um: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    rect = cv2.minAreaRect(poly_um.astype(np.float32))
    center = np.asarray(rect[0], dtype=np.float64)
    w, h = float(rect[1][0]), float(rect[1][1])
    if w <= 0 or h <= 0:
        raise ValueError("Degenerate polygon rectangle")

    box = cv2.boxPoints(rect).astype(np.float64)
    edges = [box[(i + 1) % 4] - box[i] for i in range(4)]
    lengths = [float(np.linalg.norm(e)) for e in edges]
    idx = int(np.argmax(lengths))
    tangent = edges[idx] / (lengths[idx] + 1e-12)
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)

    length = max(w, h)
    width = min(w, h)
    return center, tangent, normal, length, width


def _measure_single_feature(
    gray: np.ndarray,
    poly_um: np.ndarray,
    feature_id: str,
    frame: FrameInfo,
    sample_spacing_um: float,
    min_length_um: float,
) -> tuple[FeatureMeasurement | None, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    center, tangent, normal, length_um, design_width_um = _rect_from_polygon(poly_um)
    if length_um < min_length_um:
        return None, []

    usable_len = max(0.0, length_um - 2.0 * design_width_um)
    if usable_len <= sample_spacing_um:
        sample_positions = np.array([0.0], dtype=np.float64)
    else:
        n = max(3, int(np.floor(usable_len / sample_spacing_um)) + 1)
        sample_positions = np.linspace(-0.5 * usable_len, 0.5 * usable_len, n)

    widths: list[float] = []
    debug_segments: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    half_span = max(1.5 * design_width_um, 2.0)
    for s in sample_positions:
        p_center = center + s * tangent
        offsets, profile = _profile_samples(
            gray,
            center_um=p_center,
            normal_um=normal,
            half_span_um=half_span,
            frame=frame,
            n_samples=121,
        )
        edges = _detect_edges_from_profile(offsets, profile, design_width_um=design_width_um)
        if edges is None:
            continue

        left, right = edges
        width = right - left
        if width <= 0:
            continue
        widths.append(width)

        p_left = p_center + left * normal
        p_right = p_center + right * normal
        debug_segments.append((p_center, p_left, p_right))

    if not widths:
        return None, debug_segments

    w = np.asarray(widths, dtype=np.float64)
    mean_w = float(np.mean(w))
    std_w = float(np.std(w, ddof=0))
    sample_score = min(1.0, float(len(widths)) / 12.0)
    std_rel = std_w / max(1e-6, float(design_width_um))
    stability_score = float(np.exp(-std_rel / 0.30))
    bias_rel = abs(mean_w - design_width_um) / max(1e-6, float(design_width_um))
    bias_score = float(np.exp(-bias_rel / 0.40))
    confidence = float(np.clip(0.45 * sample_score + 0.40 * stability_score + 0.15 * bias_score, 0.0, 1.0))

    meas = FeatureMeasurement(
        feature_id=feature_id,
        design_width_um=float(design_width_um),
        measured_width_mean_um=mean_w,
        measured_width_std_um=std_w,
        width_bias_um=float(mean_w - design_width_um),
        num_samples=int(len(widths)),
        center_um=(float(center[0]), float(center[1])),
        tangent_um=(float(tangent[0]), float(tangent[1])),
        length_um=float(length_um),
        feature_class="straight_rect",
        confidence_score=confidence,
    )
    return meas, debug_segments


def _compute_gap_measurements(features: list[FeatureMeasurement], max_angle_deg: float = 8.0) -> list[GapMeasurement]:
    if len(features) < 2:
        return []
    out: list[GapMeasurement] = []
    cos_thr = math.cos(math.radians(max_angle_deg))
    gap_idx = 0

    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            a = features[i]
            b = features[j]

            ta = np.asarray(a.tangent_um, dtype=np.float64)
            tb = np.asarray(b.tangent_um, dtype=np.float64)
            ta = ta / (np.linalg.norm(ta) + 1e-12)
            tb = tb / (np.linalg.norm(tb) + 1e-12)
            if abs(float(np.dot(ta, tb))) < cos_thr:
                continue

            na = np.array([-ta[1], ta[0]], dtype=np.float64)
            ca = np.asarray(a.center_um, dtype=np.float64)
            cb = np.asarray(b.center_um, dtype=np.float64)
            delta = cb - ca
            along = abs(float(np.dot(delta, ta)))
            normal_dist = abs(float(np.dot(delta, na)))

            if along > 0.5 * (a.length_um + b.length_um):
                continue

            design_gap = normal_dist - 0.5 * (a.design_width_um + b.design_width_um)
            if design_gap <= 0:
                continue

            measured_gap = normal_dist - 0.5 * (a.measured_width_mean_um + b.measured_width_mean_um)
            gap_conf = float(min(a.confidence_score, b.confidence_score))
            out.append(
                GapMeasurement(
                    gap_id=f"gap_{gap_idx}",
                    feature_a=a.feature_id,
                    feature_b=b.feature_id,
                    design_gap_um=float(design_gap),
                    measured_gap_um=float(measured_gap),
                    gap_bias_um=float(measured_gap - design_gap),
                    confidence_score=gap_conf,
                )
            )
            gap_idx += 1

    return out


def measure_cd_on_warped(
    warped_image: np.ndarray,
    design_polygons_um: list[np.ndarray],
    frame: FrameInfo,
    sample_spacing_um: float = 1.0,
    min_length_um: float = 8.0,
) -> tuple[list[FeatureMeasurement], list[GapMeasurement], np.ndarray]:
    """Measure feature widths and parallel-feature gaps in a warped image."""
    gray = _grayscale(warped_image)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    debug = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    features: list[FeatureMeasurement] = []

    for idx, poly in enumerate(design_polygons_um):
        feature_id = f"feature_{idx}"
        meas, segments = _measure_single_feature(
            gray,
            poly_um=poly,
            feature_id=feature_id,
            frame=frame,
            sample_spacing_um=sample_spacing_um,
            min_length_um=min_length_um,
        )

        poly_px = _um_to_px(poly, frame).round().astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(debug, [poly_px], isClosed=True, color=(0, 180, 255), thickness=1)

        for center_um, left_um, right_um in segments[:: max(1, len(segments) // 25)]:
            cpx = _um_to_px(center_um[None, :], frame)[0]
            lpx = _um_to_px(left_um[None, :], frame)[0]
            rpx = _um_to_px(right_um[None, :], frame)[0]
            cv2.line(debug, tuple(np.round(lpx).astype(int)), tuple(np.round(rpx).astype(int)), (0, 255, 0), 1)
            cv2.circle(debug, tuple(np.round(cpx).astype(int)), 1, (0, 0, 255), -1)

        if meas is not None:
            features.append(meas)
            cpx = _um_to_px(np.asarray([[meas.center_um[0], meas.center_um[1]]], dtype=np.float64), frame)[0]
            cv2.putText(
                debug,
                f"{meas.feature_id}: {meas.measured_width_mean_um:.3f}um",
                tuple(np.round(cpx).astype(int)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    gaps = _compute_gap_measurements(features)
    return features, gaps, debug


def write_cd_metrics_csv(
    out_csv: str | Path,
    features: list[FeatureMeasurement],
    gaps: list[GapMeasurement],
) -> Path:
    """Write per-feature width and gap metrics to CSV."""
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "type",
                "id",
                "feature_a",
                "feature_b",
                "design_um",
                "measured_um",
                "std_um",
                "bias_um",
                "n_samples",
                "confidence_score",
            ]
        )
        for f in features:
            writer.writerow(
                [
                    "width",
                    f.feature_id,
                    "",
                    "",
                    f"{f.design_width_um:.6f}",
                    f"{f.measured_width_mean_um:.6f}",
                    f"{f.measured_width_std_um:.6f}",
                    f"{f.width_bias_um:.6f}",
                    f.num_samples,
                    f"{f.confidence_score:.6f}",
                ]
            )
        for g in gaps:
            writer.writerow(
                [
                    "gap",
                    g.gap_id,
                    g.feature_a,
                    g.feature_b,
                    f"{g.design_gap_um:.6f}",
                    f"{g.measured_gap_um:.6f}",
                    "",
                    f"{g.gap_bias_um:.6f}",
                    "",
                    f"{g.confidence_score:.6f}",
                ]
            )
    write_metrics_metadata(
        out_path,
        metric_scope="mixed_global_per_feature",
        sign_conventions={"cd_bias_um": "positive=wider_than_design", "gap_bias_um": "positive=larger_gap_than_design"},
    )

    return out_path


def write_cd_feature_metrics_csv(out_csv: str | Path, features: list[FeatureMeasurement]) -> Path:
    """Write per-feature CD metrics with stable IDs and tags."""
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "feature_id",
                "feature_class",
                "center_x_um",
                "center_y_um",
                "tangent_x",
                "tangent_y",
                "length_um",
                "design_width_um",
                "measured_width_mean_um",
                "measured_width_std_um",
                "width_bias_um",
                "num_samples",
                "confidence_score",
            ]
        )
        for f in features:
            writer.writerow(
                [
                    f.feature_id,
                    f.feature_class,
                    f"{f.center_um[0]:.6f}",
                    f"{f.center_um[1]:.6f}",
                    f"{f.tangent_um[0]:.6f}",
                    f"{f.tangent_um[1]:.6f}",
                    f"{f.length_um:.6f}",
                    f"{f.design_width_um:.6f}",
                    f"{f.measured_width_mean_um:.6f}",
                    f"{f.measured_width_std_um:.6f}",
                    f"{f.width_bias_um:.6f}",
                    f"{f.num_samples}",
                    f"{f.confidence_score:.6f}",
                ]
            )
    write_metrics_metadata(
        out_path,
        metric_scope="per_feature",
        sign_conventions={"width_bias_um": "positive=wider_than_design"},
    )
    return out_path


def write_gap_feature_metrics_csv(out_csv: str | Path, gaps: list[GapMeasurement]) -> Path:
    """Write per-gap metrics with linked feature IDs."""
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "gap_id",
                "feature_a",
                "feature_b",
                "design_gap_um",
                "measured_gap_um",
                "gap_bias_um",
                "confidence_score",
            ]
        )
        for g in gaps:
            writer.writerow(
                [
                    g.gap_id,
                    g.feature_a,
                    g.feature_b,
                    f"{g.design_gap_um:.6f}",
                    f"{g.measured_gap_um:.6f}",
                    f"{g.gap_bias_um:.6f}",
                    f"{g.confidence_score:.6f}",
                ]
            )
    write_metrics_metadata(
        out_path,
        metric_scope="per_feature",
        sign_conventions={"gap_bias_um": "positive=larger_gap_than_design"},
    )
    return out_path


def run_measure_cd_cli(
    warped_image_path: str | Path,
    gds_path: str | Path,
    layer: int,
    datatype: int,
    out_csv_path: str | Path,
    debug_path: str | Path,
    out_feature_csv_path: str | Path | None = None,
    out_gap_csv_path: str | Path | None = None,
    transform_json_path: str | Path | None = None,
    cell_name: str | None = None,
) -> tuple[Path, Path, Path, Path, list[FeatureMeasurement], list[GapMeasurement]]:
    """CLI-facing wrapper for CD and gap metrology."""
    warped_path = Path(warped_image_path)
    image = cv2.imread(str(warped_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read warped image: {warped_path}")

    if transform_json_path is None:
        candidate = warped_path.parent / "transform.json"
        if not candidate.exists():
            raise ValueError("transform.json not found next to warped image; pass --transform-json")
        transform_json_path = candidate

    frame = _load_transform_frame(transform_json_path)
    polygons = _load_design_polygons(gds_path, layer=layer, datatype=datatype, cell_name=cell_name)

    features, gaps, debug = measure_cd_on_warped(
        warped_image=image,
        design_polygons_um=polygons,
        frame=frame,
    )

    csv_path = write_cd_metrics_csv(out_csv_path, features=features, gaps=gaps)
    out_csv_base = Path(out_csv_path)
    feature_csv = write_cd_feature_metrics_csv(
        out_feature_csv_path if out_feature_csv_path is not None else out_csv_base.with_name("cd_feature_metrics.csv"),
        features=features,
    )
    gap_csv = write_gap_feature_metrics_csv(
        out_gap_csv_path if out_gap_csv_path is not None else out_csv_base.with_name("gap_feature_metrics.csv"),
        gaps=gaps,
    )
    dbg_path = Path(debug_path)
    dbg_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dbg_path), debug):
        raise ValueError(f"Failed to write debug image: {dbg_path}")

    return csv_path, feature_csv, gap_csv, dbg_path, features, gaps
