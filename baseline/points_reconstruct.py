"""BLAS-free, thread-safe point-cloud reconstruction and tight-crop image decoding for ``wsim_episode_v1``.

Implements Contract Updates 17 and 18 for ``points_layout='reconstruct_v1'`` and
``image_layout='tight_crop_v1'`` inside the isolated Python 3.10 simulator
environment without importing the parent repository.

All lifting arithmetic uses fixed parenthesized IEEE-754 float64 operations
with closed-form intrinsics and SE(3) inversion (zero BLAS or LAPACK calls),
matching ``belt_perception.world_simulator_baseline.lifting.reconstruct_frame_points``
bit-for-bit on both Intel and AMD processors and safely across worker threads.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import struct
from typing import Any, Sequence

import cv2
import h5py
import numpy as np

POINTS_LAYOUT_STORED = "stored"
POINTS_LAYOUT_RECONSTRUCT_V1 = "reconstruct_v1"
POINTS_LAYOUTS = frozenset({POINTS_LAYOUT_STORED, POINTS_LAYOUT_RECONSTRUCT_V1})

IMAGE_LAYOUT_FULL_CROP_V1 = "full_crop_v1"
IMAGE_LAYOUT_TIGHT_CROP_V1 = "tight_crop_v1"
IMAGE_LAYOUTS = frozenset({IMAGE_LAYOUT_FULL_CROP_V1, IMAGE_LAYOUT_TIGHT_CROP_V1})

POINTS_DIGEST_PREFIX = b"wsim_points_reconstruct_v1\0"


@dataclass(frozen=True)
class CameraLiftParams:
    """Precomputed scalar float64 lifting coefficients for one calibrated camera (no BLAS/LAPACK)."""

    k00: float
    k01: float
    k02: float
    k11: float
    k12: float
    r00: float
    r01: float
    r02: float
    tx: float
    r10: float
    r11: float
    r12: float
    ty: float
    r20: float
    r21: float
    r22: float
    tz: float


@dataclass(frozen=True)
class ReconstructPointsMeta:
    """Per-frame digest and point-count tables validated for ``points_layout='reconstruct_v1'``."""

    frame_sha256: tuple[str, ...]
    n_points_total: np.ndarray  # int64 [T]
    n_points_in_bounds: np.ndarray  # int64 [T]
    n_points_out_of_bounds: np.ndarray  # int64 [T]


def _decode_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return _decode_str(value.item())
    return str(value)


def validate_intrinsics_no_blas(K: np.ndarray, *, label: str = "K") -> np.ndarray:
    """Validate a 3x3 upper-triangular pinhole intrinsics matrix in float64."""
    mat = np.asarray(K, dtype=np.float64)
    if mat.shape != (3, 3) or not np.all(np.isfinite(mat)):
        raise ValueError(f"{label}: expected finite 3x3 intrinsics, got shape {mat.shape}")
    if mat[0, 0] <= 0.0 or mat[1, 1] <= 0.0:
        raise ValueError(f"{label}: focal lengths must be positive, got fx={mat[0, 0]}, fy={mat[1, 1]}")
    if abs(float(mat[1, 0])) > 1e-12:
        raise ValueError(f"{label}: expected upper-triangular intrinsics with K[1, 0] == 0, got {mat[1, 0]}")
    if not np.allclose(mat[2], [0.0, 0.0, 1.0], atol=1e-9):
        raise ValueError(f"{label}: bottom row must be [0, 0, 1], got {mat[2].tolist()}")
    return mat


def validate_rigid_transform_no_blas(
    T: np.ndarray,
    *,
    label: str = "T",
    atol: float = 1e-4,
) -> np.ndarray:
    """Validate a 4x4 SE(3) matrix using explicit scalar float64 arithmetic (no BLAS/LAPACK)."""
    mat = np.asarray(T, dtype=np.float64)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        raise ValueError(f"{label}: expected finite 4x4 transform, got shape {mat.shape}")
    r00, r01, r02 = float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2])
    r10, r11, r12 = float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2])
    r20, r21, r22 = float(mat[2, 0]), float(mat[2, 1]), float(mat[2, 2])
    cols = ((r00, r10, r20), (r01, r11, r21), (r02, r12, r22))
    ortho_err = 0.0
    for i in range(3):
        ci = cols[i]
        for j in range(3):
            cj = cols[j]
            dot = (ci[0] * cj[0] + ci[1] * cj[1]) + ci[2] * cj[2]
            err = abs(dot - (1.0 if i == j else 0.0))
            if err > ortho_err:
                ortho_err = err
    det = (
        r00 * (r11 * r22 - r12 * r21)
        - r01 * (r10 * r22 - r12 * r20)
        + r02 * (r10 * r21 - r11 * r20)
    )
    bottom_err = max(
        abs(float(mat[3, 0])),
        abs(float(mat[3, 1])),
        abs(float(mat[3, 2])),
        abs(float(mat[3, 3]) - 1.0),
    )
    if ortho_err > atol or abs(det - 1.0) > atol or bottom_err > atol:
        raise ValueError(
            f"{label}: invalid SE(3) transform (ortho_err={ortho_err:.3e}, det={det:.6f}, bottom_err={bottom_err:.3e})"
        )
    return np.ascontiguousarray(mat, dtype=np.float64)


def compute_camera_lift_params(K: np.ndarray, camera_T_world: np.ndarray) -> CameraLiftParams:
    """Precompute closed-form inverse intrinsics and ``world_T_camera`` coefficients (no BLAS/LAPACK)."""
    Km = validate_intrinsics_no_blas(K, label="compute_camera_lift_params(K)")
    Tm = validate_rigid_transform_no_blas(camera_T_world, label="compute_camera_lift_params(camera_T_world)")

    fx = float(Km[0, 0])
    skew = float(Km[0, 1])
    cx = float(Km[0, 2])
    fy = float(Km[1, 1])
    cy = float(Km[1, 2])
    inv_fx = 1.0 / fx
    inv_fy = 1.0 / fy
    k00 = inv_fx
    k01 = -skew * inv_fx * inv_fy
    k02 = (skew * cy * inv_fy - cx) * inv_fx
    k11 = inv_fy
    k12 = -cy * inv_fy

    r00, r01, r02 = float(Tm[0, 0]), float(Tm[0, 1]), float(Tm[0, 2])
    r10, r11, r12 = float(Tm[1, 0]), float(Tm[1, 1]), float(Tm[1, 2])
    r20, r21, r22 = float(Tm[2, 0]), float(Tm[2, 1]), float(Tm[2, 2])
    t0, t1, t2 = float(Tm[0, 3]), float(Tm[1, 3]), float(Tm[2, 3])
    # world_T_camera = [R^T, -R^T t]
    tx = -((r00 * t0 + r10 * t1) + r20 * t2)
    ty = -((r01 * t0 + r11 * t1) + r21 * t2)
    tz = -((r02 * t0 + r12 * t1) + r22 * t2)

    return CameraLiftParams(
        k00=k00,
        k01=k01,
        k02=k02,
        k11=k11,
        k12=k12,
        r00=r00,
        r01=r10,
        r02=r20,
        tx=tx,
        r10=r01,
        r11=r11,
        r12=r21,
        ty=ty,
        r20=r02,
        r21=r12,
        r22=r22,
        tz=tz,
    )


def precompute_camera_lift_params(K_full: np.ndarray, camera_T_world: np.ndarray) -> tuple[CameraLiftParams, ...]:
    """Precompute per-camera lifting coefficients for all ``V`` views."""
    n_cams = int(K_full.shape[0])
    return tuple(compute_camera_lift_params(K_full[v], camera_T_world[v]) for v in range(n_cams))


def lift_pixels_with_params(
    rows: np.ndarray,
    cols: np.ndarray,
    depth_m64: np.ndarray,
    params: CameraLiftParams,
    *,
    offset_xy: tuple[int, int] = (0, 0),
    return_uv: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Lift pixel coordinates ``(rows, cols)`` and float64 depths to ``(xyz_f32, uv_i32_or_none)``."""
    n = int(rows.shape[0])
    if n == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 2), dtype=np.int32) if return_uv else None,
        )

    ox, oy = int(offset_xy[0]), int(offset_xy[1])
    u_i32 = cols.astype(np.int32, copy=False) + np.int32(ox)
    v_i32 = rows.astype(np.int32, copy=False) + np.int32(oy)
    u64 = u_i32.astype(np.float64)
    v64 = v_i32.astype(np.float64)
    d = np.asarray(depth_m64, dtype=np.float64)

    px_c = ((u64 * params.k00 + v64 * params.k01) + params.k02) * d
    py_c = (v64 * params.k11 + params.k12) * d
    pz_c = d

    xyz = np.empty((n, 3), dtype=np.float32)
    xyz[:, 0] = (((params.r00 * px_c + params.r01 * py_c) + params.r02 * pz_c) + params.tx).astype(np.float32)
    xyz[:, 1] = (((params.r10 * px_c + params.r11 * py_c) + params.r12 * pz_c) + params.ty).astype(np.float32)
    xyz[:, 2] = (((params.r20 * px_c + params.r21 * py_c) + params.r22 * pz_c) + params.tz).astype(np.float32)

    uv: np.ndarray | None = None
    if return_uv:
        uv = np.empty((n, 2), dtype=np.int32)
        uv[:, 0] = u_i32
        uv[:, 1] = v_i32
    return xyz, uv


def reconstruct_frame_points(
    depth_mm_views: Sequence[np.ndarray | None],
    object_mask_views: Sequence[np.ndarray | None],
    rgb_views: Sequence[np.ndarray | None] | None,
    K: np.ndarray,
    camera_T_world: np.ndarray,
    crop_xyxy: np.ndarray,
    exposure_available: np.ndarray,
    *,
    depth_unit_m: float = 0.001,
    tight_crop_xyxy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Pure BLAS-free frame point reconstruction identical to the parent package's ``reconstruct_frame_points``.

    Returns:
        ``(xyz_f32 [N, 3], uv_i32 [N, 2], camera_u8 [N], rgb_u8 [N, 3] | None)``
        in ascending camera order and strict row-major pixel order.
    """
    K_arr = np.asarray(K, dtype=np.float64)
    cTw_arr = np.asarray(camera_T_world, dtype=np.float64)
    crop_arr = np.asarray(crop_xyxy, dtype=np.int32)
    avail_arr = np.asarray(exposure_available, dtype=np.uint8)
    num_views = int(K_arr.shape[0])
    if num_views == 0 or num_views > 255:
        raise ValueError(f"Expected 1..255 cameras, got {num_views}")
    has_rgb = rgb_views is not None
    tight_arr = None if tight_crop_xyxy is None else np.asarray(tight_crop_xyxy, dtype=np.int32)
    unit = float(depth_unit_m)

    params_all = precompute_camera_lift_params(K_arr, cTw_arr)
    xyz_parts: list[np.ndarray] = []
    uv_parts: list[np.ndarray] = []
    cam_parts: list[np.ndarray] = []
    rgb_parts: list[np.ndarray] = []

    for v in range(num_views):
        if not bool(avail_arr[v]):
            continue
        x0, y0, x1, y1 = (int(c) for c in crop_arr[v])
        if tight_arr is not None:
            tx0, ty0, tx1, ty1 = (int(c) for c in tight_arr[v])
            if tx1 <= tx0 or ty1 <= ty0:
                continue
            exp_hw = (ty1 - ty0, tx1 - tx0)
            ox, oy = x0 + tx0, y0 + ty0
        else:
            exp_hw = (y1 - y0, x1 - x0)
            ox, oy = x0, y0

        d_view = depth_mm_views[v]
        m_view = object_mask_views[v]
        if d_view is None or m_view is None:
            raise ValueError(f"view {v}: available exposure missing depth_mm or object_mask")
        depth_mm = np.asarray(d_view)
        if depth_mm.dtype != np.uint16 or depth_mm.shape != exp_hw:
            raise ValueError(f"view {v}: depth_mm must be uint16 {exp_hw}, got {depth_mm.dtype}{depth_mm.shape}")
        mask = np.asarray(m_view, dtype=bool)
        if mask.shape != exp_hw:
            raise ValueError(f"view {v}: object_mask shape {mask.shape} != expected {exp_hw}")

        rows, cols = np.nonzero(mask & (depth_mm > 0))
        n = int(rows.shape[0])
        if n == 0:
            continue
        d_m64 = depth_mm[rows, cols].astype(np.float64) * unit
        xyz_v, uv_v = lift_pixels_with_params(rows, cols, d_m64, params_all[v], offset_xy=(ox, oy), return_uv=True)
        assert uv_v is not None
        xyz_parts.append(xyz_v)
        uv_parts.append(uv_v)
        cam_parts.append(np.full((n,), v, dtype=np.uint8))
        if has_rgb:
            assert rgb_views is not None
            r_view = rgb_views[v]
            if r_view is None:
                raise ValueError(f"view {v}: available exposure missing rgb")
            rgb_arr = np.asarray(r_view)
            if rgb_arr.dtype != np.uint8 or rgb_arr.shape != (*exp_hw, 3):
                raise ValueError(f"view {v}: rgb must be uint8 {(*exp_hw, 3)}, got {rgb_arr.dtype}{rgb_arr.shape}")
            rgb_parts.append(np.ascontiguousarray(rgb_arr[rows, cols], dtype=np.uint8))

    if not xyz_parts:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 2), dtype=np.int32),
            np.empty((0,), dtype=np.uint8),
            np.empty((0, 3), dtype=np.uint8) if has_rgb else None,
        )

    return (
        np.concatenate(xyz_parts, axis=0),
        np.concatenate(uv_parts, axis=0),
        np.concatenate(cam_parts, axis=0),
        np.concatenate(rgb_parts, axis=0) if has_rgb else None,
    )


def compute_frame_points_digest_parts(
    xyz_parts: Sequence[np.ndarray],
    uv_parts: Sequence[np.ndarray],
    cam_parts: Sequence[np.ndarray],
    rgb_parts: Sequence[np.ndarray] | None,
) -> str:
    """Streaming SHA-256 hex digest over per-view arrays without concatenating ``uv`` or ``camera``."""
    n_total = sum(int(p.shape[0]) for p in xyz_parts)
    has_rgb = rgb_parts is not None
    h = hashlib.sha256()
    h.update(POINTS_DIGEST_PREFIX)
    h.update(struct.pack("<QB", n_total, 1 if has_rgb else 0))
    for part in xyz_parts:
        if part.shape[0] > 0:
            h.update(np.ascontiguousarray(part, dtype="<f4").tobytes())
    for part in uv_parts:
        if part.shape[0] > 0:
            h.update(np.ascontiguousarray(part, dtype="<i4").tobytes())
    for part in cam_parts:
        if part.shape[0] > 0:
            h.update(np.ascontiguousarray(part, dtype="|u1").tobytes())
    if has_rgb:
        assert rgb_parts is not None
        for part in rgb_parts:
            if part.shape[0] > 0:
                h.update(np.ascontiguousarray(part, dtype="|u1").tobytes())
    return h.hexdigest()


def compute_frame_points_digest(
    xyz: np.ndarray,
    uv: np.ndarray,
    camera: np.ndarray,
    rgb: np.ndarray | None = None,
) -> str:
    """Compute the deterministic little-endian SHA-256 hex digest matching the parent package."""
    return compute_frame_points_digest_parts(
        [xyz],
        [uv],
        [camera],
        None if rgb is None else [rgb],
    )


def resolve_points_and_image_layouts(h5_file: h5py.File, path_str: str) -> tuple[str, str]:
    """Read and validate ``points_layout`` and ``image_layout`` attributes from an episode HDF5."""
    points_layout = (
        _decode_str(h5_file.attrs["points_layout"]) if "points_layout" in h5_file.attrs else POINTS_LAYOUT_STORED
    )
    if points_layout not in POINTS_LAYOUTS:
        raise ValueError(f"{path_str}: unsupported points_layout={points_layout!r}, expected one of {sorted(POINTS_LAYOUTS)}.")

    g_img = h5_file["images"] if "images" in h5_file else None
    if "image_layout" in h5_file.attrs:
        image_layout = _decode_str(h5_file.attrs["image_layout"])
    elif g_img is not None and "image_layout" in g_img.attrs:
        image_layout = _decode_str(g_img.attrs["image_layout"])
    else:
        image_layout = IMAGE_LAYOUT_FULL_CROP_V1
    if image_layout not in IMAGE_LAYOUTS:
        raise ValueError(f"{path_str}: unsupported image_layout={image_layout!r}, expected one of {sorted(IMAGE_LAYOUTS)}.")
    return points_layout, image_layout


def read_reconstruct_points_meta(
    h5_file: h5py.File,
    path_str: str,
    n_frames: int,
    n_cameras: int,
    *,
    color_available: bool,
    image_layout: str,
) -> ReconstructPointsMeta:
    """Validate and load per-frame digests and counts for a ``reconstruct_v1`` episode."""
    if "points" not in h5_file:
        raise ValueError(f"{path_str}: points_layout='reconstruct_v1' requires points/ metadata group.")
    g_pts = h5_file["points"]
    for forbidden in ("offsets", "xyz", "uv", "rgb", "camera"):
        if forbidden in g_pts:
            raise ValueError(f"{path_str}: points_layout='reconstruct_v1' must not store points/{forbidden}.")
    for required in ("frame_sha256", "n_points_total", "n_points_in_bounds", "n_points_out_of_bounds"):
        if required not in g_pts:
            raise ValueError(f"{path_str}: points_layout='reconstruct_v1' missing points/{required}.")

    digests = tuple(_decode_str(v) for v in g_pts["frame_sha256"][:])
    n_total = np.asarray(g_pts["n_points_total"][:], dtype=np.int64)
    n_in = np.asarray(g_pts["n_points_in_bounds"][:], dtype=np.int64)
    n_oob = np.asarray(g_pts["n_points_out_of_bounds"][:], dtype=np.int64)
    if (
        len(digests) != n_frames
        or n_total.shape != (n_frames,)
        or n_in.shape != (n_frames,)
        or n_oob.shape != (n_frames,)
    ):
        raise ValueError(f"{path_str}: reconstruct_v1 metadata lengths disagree with T={n_frames}.")
    if (
        np.any(n_total < 0)
        or np.any(n_in < 0)
        or np.any(n_oob < 0)
        or not np.array_equal(n_in + n_oob, n_total)
    ):
        raise ValueError(f"{path_str}: invalid reconstruct_v1 per-frame point counts.")
    for pos, d in enumerate(digests):
        if len(d) != 64:
            raise ValueError(f"{path_str}: invalid points/frame_sha256 at slot {pos}: {d!r}.")

    if "images" not in h5_file:
        raise ValueError(f"{path_str}: points_layout='reconstruct_v1' requires images/ group.")
    g_img = h5_file["images"]
    if "depth_png" not in g_img or "object_png" not in g_img:
        raise ValueError(f"{path_str}: points_layout='reconstruct_v1' requires images/depth_png and images/object_png.")
    if color_available and "rgb_png" not in g_img:
        raise ValueError(f"{path_str}: points_layout='reconstruct_v1' with color_available=True requires images/rgb_png.")
    if image_layout == IMAGE_LAYOUT_TIGHT_CROP_V1:
        if "tight_crop_xyxy" not in g_img:
            raise ValueError(f"{path_str}: image_layout='tight_crop_v1' requires images/tight_crop_xyxy.")
        expected_shape = (n_frames, n_cameras, 4)
        if tuple(g_img["tight_crop_xyxy"].shape) != expected_shape:
            raise ValueError(
                f"{path_str}: images/tight_crop_xyxy shape {g_img['tight_crop_xyxy'].shape} != {expected_shape}."
            )

    return ReconstructPointsMeta(
        frame_sha256=digests,
        n_points_total=n_total,
        n_points_in_bounds=n_in,
        n_points_out_of_bounds=n_oob,
    )


def _decode_png_depth_mm(raw_bytes: np.ndarray, expected_hw: tuple[int, int]) -> np.ndarray:
    buf = np.asarray(raw_bytes, dtype=np.uint8)
    if buf.size == 0:
        raise ValueError("Empty depth PNG payload for non-empty view.")
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 2 or img.dtype != np.uint16 or img.shape != expected_hw:
        got = None if img is None else f"{img.dtype}{img.shape}"
        raise ValueError(f"Decoded depth PNG must be uint16 {expected_hw}, got {got}.")
    return img


def _decode_png_mask_bool(raw_bytes: np.ndarray, expected_hw: tuple[int, int]) -> np.ndarray:
    buf = np.asarray(raw_bytes, dtype=np.uint8)
    if buf.size == 0:
        raise ValueError("Empty mask PNG payload for non-empty view.")
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Failed to decode binary mask PNG payload.")
    if img.ndim == 3:
        img = img[..., 0]
    if img.shape != expected_hw:
        raise ValueError(f"Decoded mask PNG shape {img.shape} != expected {expected_hw}.")
    return img > 0


def _decode_png_rgb_u8(raw_bytes: np.ndarray, expected_hw: tuple[int, int]) -> np.ndarray:
    buf = np.asarray(raw_bytes, dtype=np.uint8)
    if buf.size == 0:
        raise ValueError("Empty RGB PNG payload for non-empty view.")
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode RGB PNG payload.")
    rgb = np.ascontiguousarray(img[..., ::-1], dtype=np.uint8)
    if rgb.shape != (expected_hw[0], expected_hw[1], 3):
        raise ValueError(f"Decoded RGB PNG shape {rgb.shape} != expected {(expected_hw[0], expected_hw[1], 3)}.")
    return rgb


def decode_tight_crop_arrays(
    *,
    crop_hw: tuple[int, int],
    tight_xyxy: np.ndarray,
    depth_png: np.ndarray | None,
    obj_png: np.ndarray | None,
    rgb_png: np.ndarray | None,
    depth_unit_m: float = 0.001,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Decode tight-cropped PNG payloads and zero-pad back to full workspace crop ``(hc, wc)``.

    Returns:
        ``(rgb01 [hc, wc, 3] | None, depth_m [hc, wc] | None, obj_mask [hc, wc] | None)``
        matching the full-crop reader bit-for-bit.
    """
    hc, wc = int(crop_hw[0]), int(crop_hw[1])
    tx0, ty0, tx1, ty1 = (int(c) for c in tight_xyxy)
    empty_box = tx1 <= tx0 or ty1 <= ty0
    if not empty_box and (tx0 < 0 or ty0 < 0 or tx1 > wc or ty1 > hc):
        raise ValueError(f"tight_crop_xyxy {[tx0, ty0, tx1, ty1]} outside crop {(hc, wc)}.")
    sub_hw = (ty1 - ty0, tx1 - tx0)

    obj_mask: np.ndarray | None = None
    if obj_png is not None:
        obj_mask = np.zeros((hc, wc), dtype=bool)
        if not empty_box:
            obj_mask[ty0:ty1, tx0:tx1] = _decode_png_mask_bool(obj_png, sub_hw)

    rgb01: np.ndarray | None = None
    if rgb_png is not None:
        rgb_full = np.zeros((hc, wc, 3), dtype=np.uint8)
        if not empty_box:
            rgb_full[ty0:ty1, tx0:tx1] = _decode_png_rgb_u8(rgb_png, sub_hw)
        rgb01 = rgb_full.astype(np.float32) / 255.0

    depth_m: np.ndarray | None = None
    if depth_png is not None:
        depth_m = np.zeros((hc, wc), dtype=np.float32)
        if not empty_box:
            d_mm = _decode_png_depth_mm(depth_png, sub_hw)
            depth_m[ty0:ty1, tx0:tx1] = (d_mm.astype(np.float32) * np.float32(depth_unit_m)).astype(np.float32)

    return rgb01, depth_m, obj_mask


def _decode_and_lift_view_task(
    task: tuple[
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        tuple[int, int],
        tuple[int, int],
        CameraLiftParams,
        float,
        bool,
        bool,
    ],
) -> tuple[int, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Thread-safe worker: decode one camera's PNGs and lift valid pixels without BLAS/LAPACK."""
    cam_idx, depth_png, obj_png, rgb_png, sub_hw, offset_xy, params, unit, need_rgb, need_uv_cam = task
    depth_mm = _decode_png_depth_mm(depth_png, sub_hw)
    mask = _decode_png_mask_bool(obj_png, sub_hw)
    rows, cols = np.nonzero(mask & (depth_mm > 0))
    n = int(rows.shape[0])
    if n == 0:
        return (
            cam_idx,
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 2), dtype=np.int32) if need_uv_cam else None,
            np.empty((0,), dtype=np.uint8) if need_uv_cam else None,
            np.empty((0, 3), dtype=np.uint8) if need_rgb else None,
        )

    d_m64 = depth_mm[rows, cols].astype(np.float64) * unit
    xyz_v, uv_v = lift_pixels_with_params(rows, cols, d_m64, params, offset_xy=offset_xy, return_uv=need_uv_cam)
    cam_v = np.full((n,), cam_idx, dtype=np.uint8) if need_uv_cam else None
    rgb_v: np.ndarray | None = None
    if need_rgb:
        if rgb_png is None:
            raise ValueError(f"view {cam_idx}: missing rgb_png for colored reconstruction")
        rgb_arr = _decode_png_rgb_u8(rgb_png, sub_hw)
        rgb_v = np.ascontiguousarray(rgb_arr[rows, cols], dtype=np.uint8)
    return cam_idx, xyz_v, uv_v, cam_v, rgb_v


def reconstruct_frame_points_from_h5(
    *,
    h5_file: h5py.File,
    io_lock: Any,
    path_str: str,
    slot: int,
    avail_mask_row: np.ndarray,
    crop_xyxy: np.ndarray,
    lift_params: tuple[CameraLiftParams, ...],
    depth_unit_m: float,
    image_layout: str,
    color_available: bool,
    reconstruct_meta: ReconstructPointsMeta,
    include_aux: bool = True,
    need_rgb: bool = True,
    verify_digest: bool = True,
    decode_pool: ThreadPoolExecutor | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, int, int]:
    """Read compressed view PNGs under ``io_lock``, reconstruct points in parallel, and verify digest.

    Computes only what the caller needs when safe:
    - When ``verify_digest=True`` (default), ALWAYS verifies ``points/frame_sha256`` (including
      RGB bytes on colored files) even when ``need_rgb=False`` so a damaged compact file can
      never silently corrupt geometry-only passes such as normalization statistics. When
      ``need_rgb=False``, RGB arrays are hashed per view and not concatenated/returned.
    - When ``include_aux=False`` and ``verify_digest=False``, skips ``uv`` and ``camera`` allocation.
    - When ``verify_digest=True`` and ``include_aux=False``, hashes per-view ``uv`` and ``camera``
      chunks directly without allocating concatenated ``uv`` or ``camera`` arrays.

    Returns:
        ``(xyz_world [N,3], rgb_u8 [N,3]|None, cam_idx [N]|None, uv [N,2]|None, n_total_meta, n_oob_meta)``.
    """
    n_cams = len(lift_params)
    return_rgb = bool(color_available and need_rgb)
    do_verify = bool(verify_digest)
    decode_rgb = bool(color_available and (return_rgb or do_verify))
    need_uv_cam = bool(include_aux or do_verify)
    use_tight = image_layout == IMAGE_LAYOUT_TIGHT_CROP_V1

    tasks: list[
        tuple[
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            tuple[int, int],
            tuple[int, int],
            CameraLiftParams,
            float,
            bool,
            bool,
        ]
    ] = []

    with io_lock:
        g_img = h5_file["images"]
        ds_depth = g_img["depth_png"]
        ds_obj = g_img["object_png"]
        ds_rgb = g_img["rgb_png"] if decode_rgb else None
        tight_row = np.asarray(g_img["tight_crop_xyxy"][slot], dtype=np.int32) if use_tight else None

        for v in range(n_cams):
            if not bool(avail_mask_row[v]):
                continue
            x0, y0, x1, y1 = (int(c) for c in crop_xyxy[v])
            if use_tight:
                assert tight_row is not None
                tx0, ty0, tx1, ty1 = (int(c) for c in tight_row[v])
                if tx1 <= tx0 or ty1 <= ty0:
                    continue
                if tx0 < 0 or ty0 < 0 or tx1 > (x1 - x0) or ty1 > (y1 - y0):
                    raise ValueError(
                        f"{path_str}: tight_crop_xyxy[{slot},{v}]={[tx0, ty0, tx1, ty1]} outside crop {(y1 - y0, x1 - x0)}."
                    )
                sub_hw = (ty1 - ty0, tx1 - tx0)
                offset_xy = (x0 + tx0, y0 + ty0)
            else:
                sub_hw = (y1 - y0, x1 - x0)
                offset_xy = (x0, y0)

            d_png = np.asarray(ds_depth[slot, v], dtype=np.uint8)
            m_png = np.asarray(ds_obj[slot, v], dtype=np.uint8)
            r_png = np.asarray(ds_rgb[slot, v], dtype=np.uint8) if ds_rgb is not None else None
            tasks.append(
                (v, d_png, m_png, r_png, sub_hw, offset_xy, lift_params[v], float(depth_unit_m), decode_rgb, need_uv_cam)
            )

    if decode_pool is not None and len(tasks) > 1:
        results = list(decode_pool.map(_decode_and_lift_view_task, tasks))
    else:
        results = [_decode_and_lift_view_task(t) for t in tasks]

    # Results preserve task order = strictly ascending camera index.
    xyz_parts: list[np.ndarray] = []
    uv_parts: list[np.ndarray] = []
    cam_parts: list[np.ndarray] = []
    rgb_parts: list[np.ndarray] = []
    for _, xyz_v, uv_v, cam_v, rgb_v in results:
        if xyz_v.shape[0] == 0:
            continue
        xyz_parts.append(xyz_v)
        if need_uv_cam:
            assert uv_v is not None and cam_v is not None
            uv_parts.append(uv_v)
            cam_parts.append(cam_v)
        if decode_rgb:
            assert rgb_v is not None
            rgb_parts.append(rgb_v)

    n_reconstructed = sum(int(p.shape[0]) for p in xyz_parts)
    expected_n = int(reconstruct_meta.n_points_in_bounds[slot])
    if n_reconstructed != expected_n:
        raise ValueError(
            f"{path_str}: slot {slot} reconstructed {n_reconstructed} points != recorded n_points_in_bounds={expected_n}."
        )
    if do_verify:
        actual_digest = compute_frame_points_digest_parts(
            xyz_parts,
            uv_parts,
            cam_parts,
            rgb_parts if color_available else None,
        )
        expected_digest = reconstruct_meta.frame_sha256[slot]
        if actual_digest != expected_digest:
            raise ValueError(
                f"{path_str}: slot {slot} reconstruct_v1 digest mismatch: "
                f"reconstructed={actual_digest} != stored={expected_digest}."
            )

    if n_reconstructed == 0:
        xyz_world = np.zeros((0, 3), dtype=np.float32)
        rgb_u8 = np.zeros((0, 3), dtype=np.uint8) if return_rgb else None
        cam_idx = np.zeros((0,), dtype=np.uint8) if include_aux else None
        uv = np.zeros((0, 2), dtype=np.int32) if include_aux else None
    else:
        xyz_world = np.concatenate(xyz_parts, axis=0)
        rgb_u8 = np.concatenate(rgb_parts, axis=0) if return_rgb else None
        cam_idx = np.concatenate(cam_parts, axis=0) if include_aux else None
        uv = np.concatenate(uv_parts, axis=0) if include_aux else None

    return (
        xyz_world,
        rgb_u8,
        cam_idx,
        uv,
        int(reconstruct_meta.n_points_total[slot]),
        int(reconstruct_meta.n_points_out_of_bounds[slot]),
    )
