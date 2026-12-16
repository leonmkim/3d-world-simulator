"""Prediction file writer, reader, single-pass inference filter, and frame transforms.

Implements the ``wsim_prediction_v1`` HDF5 schema (Section 4.9 and Contract Update 7),
the shared Task 2 status vocabulary (``observed_history``, ``predicted``, ``failed:<reason>``),
the single-pass ``WorldModel.decode`` inference filter (``scale.max() <= 0.02`` m and
``opacity > 0.003``), separate logging of raw, retained, and active
(``opacity >= 1/255``) Gaussian counts, and exact rigid frame conversion from simulator
coordinates back to native recording coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import h5py
import numpy as np

PREDICTION_FORMAT_VERSION = "wsim_prediction_v1"
MAX_GAUSSIAN_SCALE_M = 0.02
MIN_GAUSSIAN_OPACITY = 0.003
ACTIVE_GAUSSIAN_OPACITY = 1.0 / 255.0

# Shared status vocabulary matching belt_perception.world_simulator_baseline.formats (Task 2).
STATUS_OBSERVED_HISTORY = "observed_history"
STATUS_PREDICTED = "predicted"
STATUS_FAILED = "failed"
STATUS_EMPTY_RAW = "failed:empty_raw"
STATUS_EMPTY_RETAINED = "failed:empty_retained"
STATUS_NONFINITE_RAW = "failed:nonfinite_raw"
STATUS_INVALID_SCALE = "failed:invalid_scale"
STATUS_INVALID_QUATERNION = "failed:invalid_quaternion"
STATUS_INVALID_OPACITY = "failed:invalid_opacity"
STATUS_INVALID_RGB = "failed:invalid_rgb"
STATUS_NONFINITE_LATENT = "failed:nonfinite_latent"
STATUS_MISSING = "failed:missing"

# Basis ordering in gsplat degree-1 SH: [Y_{1,-1}, Y_{1,0}, Y_{1,1}] = c1 * [-y, +z, -x].
_SH1_BASIS_PERM = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

REQUIRED_METADATA_FIELDS = (
    "format_version",
    "method",
    "trained_on",
    "recording_id",
    "case_id",
    "source",
    "start_rule",
    "control_rule",
    "first_frame",
    "split_frame",
    "end_frame",
    "stop_frame",
    "source_start",
    "checkpoint",
    "run_id",
)


def is_valid_prediction_status(status: str) -> bool:
    """Return True iff ``status`` conforms to the shared ``wsim_prediction_v1`` vocabulary."""
    return (
        status == STATUS_OBSERVED_HISTORY
        or status == STATUS_PREDICTED
        or status == STATUS_FAILED
        or status.startswith(f"{STATUS_FAILED}:")
    )


def count_active_gaussians(opacity: np.ndarray) -> int:
    """Count Gaussians in a retained set with opacity >= 1/255 (Contract Update 7)."""
    arr = np.asarray(opacity)
    if arr.size == 0:
        return 0
    cmp = arr if np.issubdtype(arr.dtype, np.floating) else arr.astype(np.float64)
    return int(np.sum(cmp >= cmp.dtype.type(ACTIVE_GAUSSIAN_OPACITY)))


@dataclass(frozen=True)
class PredictionMetadata:
    """Root attributes of a ``wsim_prediction_v1`` HDF5 file."""

    method: str
    trained_on: str
    recording_id: str
    case_id: str
    source: str
    start_rule: str
    control_rule: str
    first_frame: int
    split_frame: int
    end_frame: int
    source_start: int
    checkpoint: str
    run_id: str
    stop_frame: int | None = None
    format_version: str = PREDICTION_FORMAT_VERSION

    def __post_init__(self) -> None:
        if self.stop_frame is None:
            object.__setattr__(self, "stop_frame", int(self.end_frame))
        s = int(self.first_frame)
        b = int(self.split_frame)
        e = int(self.end_frame)
        stop = int(self.stop_frame)
        if s < 0 or not (s < b <= e):
            raise ValueError(
                f"Prediction interval must satisfy 0 <= first_frame < split_frame <= end_frame, got {s}, {b}, {e}."
            )
        min_seed = 1 if self.start_rule == "one_frame_repeat_5" else 5
        if not (s + min_seed <= stop <= e):
            raise ValueError(
                f"Prediction stop_frame must satisfy first_frame + {min_seed} ({s + min_seed}) "
                f"<= stop_frame <= end_frame ({e}), got {stop}."
            )

    @property
    def effective_stop_frame(self) -> int:
        return int(self.end_frame if self.stop_frame is None else self.stop_frame)

    def to_attrs(self) -> dict[str, str | int]:
        return {
            "format_version": str(self.format_version),
            "method": str(self.method),
            "trained_on": str(self.trained_on),
            "recording_id": str(self.recording_id),
            "case_id": str(self.case_id),
            "source": str(self.source),
            "start_rule": str(self.start_rule),
            "control_rule": str(self.control_rule),
            "first_frame": int(self.first_frame),
            "split_frame": int(self.split_frame),
            "end_frame": int(self.end_frame),
            "stop_frame": self.effective_stop_frame,
            "source_start": int(self.source_start),
            "checkpoint": str(self.checkpoint),
            "run_id": str(self.run_id),
        }


@dataclass(frozen=True)
class PredictionFrame:
    """One endpoint in a prediction rollout, stored in native recording coordinates.

    Logs ``raw_count``, ``kept_count`` (retained: scale.max() <= 0.02 m and opacity > 0.003),
    and ``active_count`` (retained subset with opacity >= 1/255) separately.
    """

    index: int
    status: str
    raw_count: int
    kept_count: int
    xyz: np.ndarray  # float32 [K, 3]
    scale: np.ndarray  # float32 [K, 3]
    quaternion_wxyz: np.ndarray  # float32 [K, 4]
    opacity: np.ndarray  # float32 [K]
    rgb: np.ndarray  # float32 [K, 3] in [0, 1]
    active_count: int | None = None
    sh1: np.ndarray | None = None  # optional float32 [K, 3, 3]
    occupied_xyz: np.ndarray | None = None  # optional float32 [M, 3]

    def __post_init__(self) -> None:
        if self.active_count is None:
            object.__setattr__(self, "active_count", count_active_gaussians(self.opacity))

    @property
    def retained_count(self) -> int:
        return int(self.kept_count)

    @property
    def is_valid(self) -> bool:
        return self.status in (STATUS_PREDICTED, STATUS_OBSERVED_HISTORY)


@dataclass(frozen=True)
class PredictionRecord:
    """In-memory representation of a ``wsim_prediction_v1`` HDF5 file."""

    metadata: PredictionMetadata
    frames: tuple[PredictionFrame, ...]

    @property
    def last_valid_frame(self) -> int | None:
        valid = [f.index for f in self.frames if f.status == STATUS_PREDICTED]
        return valid[-1] if valid else None

    @property
    def first_failed_frame(self) -> int | None:
        for f in self.frames:
            if not f.is_valid:
                return f.index
        return None


def _to_numpy(arr) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr)


def _decode_str(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    return str(value)


def check_proper_rigid_transform(transform: np.ndarray, *, name: str = "model_T_world") -> np.ndarray:
    """Validate that ``transform`` is a proper 4x4 rigid matrix in SE(3)."""
    T = np.asarray(transform, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError(f"{name} must be a finite (4, 4) matrix, got shape {T.shape}.")
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1], got {T[3]!r}.")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-5):
        raise ValueError(f"{name} rotation block is not orthonormal.")
    det = float(np.linalg.det(R))
    if not np.isclose(det, 1.0, atol=1e-5):
        raise ValueError(f"{name} rotation must have det=+1, got det={det:.6f}.")
    return T


def invert_rigid_transform(a_T_b: np.ndarray) -> np.ndarray:
    """Invert a proper 4x4 rigid transform."""
    T = check_proper_rigid_transform(a_T_b, name="a_T_b")
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ t
    return inv


def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert scalar-first unit quaternion(s) ``[..., 4]`` to rotation matrix ``[..., 3, 3]``."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm <= 1e-12):
        raise ValueError("Cannot convert zero-norm quaternion to rotation matrix.")
    q = q / norm
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return np.stack(
        [
            np.stack([r00, r01, r02], axis=-1),
            np.stack([r10, r11, r12], axis=-1),
            np.stack([r20, r21, r22], axis=-1),
        ],
        axis=-2,
    )


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to a unit scalar-first quaternion ``(4,)``."""
    m = np.asarray(R, dtype=np.float64)
    if m.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) rotation matrix, got {m.shape}.")
    t = float(np.trace(m))
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        q = np.array(
            [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s],
            dtype=np.float64,
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array(
            [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s],
            dtype=np.float64,
        )
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array(
            [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s],
            dtype=np.float64,
        )
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array(
            [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s],
            dtype=np.float64,
        )
    return q / np.linalg.norm(q)


def quat_wxyz_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of scalar-first quaternions ``q1 * q2``."""
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def rotate_sh1(sh1: np.ndarray, dst_R_src: np.ndarray) -> np.ndarray:
    """Rotate degree-1 spherical harmonic coefficients ``[N, 3, 3]`` by ``dst_R_src``."""
    coeffs = np.asarray(sh1, dtype=np.float64)
    if coeffs.ndim != 3 or coeffs.shape[1:] != (3, 3):
        raise ValueError(f"Expected sh1 shape (N, 3, 3), got {coeffs.shape}.")
    R = np.asarray(dst_R_src, dtype=np.float64)
    M = _SH1_BASIS_PERM @ R @ _SH1_BASIS_PERM.T
    return np.einsum("ij,njc->nic", M, coeffs).astype(np.float32)


def transform_gaussians_rigid(
    *,
    xyz: np.ndarray,
    scale: np.ndarray,
    quaternion_wxyz: np.ndarray,
    opacity: np.ndarray,
    rgb: np.ndarray,
    dst_T_src: np.ndarray,
    sh1: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Apply a proper rigid transform ``dst_T_src`` to Gaussian splat parameters."""
    T = check_proper_rigid_transform(dst_T_src, name="dst_T_src")
    R = T[:3, :3]
    t = T[:3, 3]
    xyz_in = np.asarray(xyz, dtype=np.float64)
    q_in = np.asarray(quaternion_wxyz, dtype=np.float64)
    q_in = q_in / np.linalg.norm(q_in, axis=-1, keepdims=True)
    q_rot = rotmat_to_quat_wxyz(R)
    q_out = quat_wxyz_mul(np.broadcast_to(q_rot, q_in.shape), q_in)
    q_out = q_out / np.linalg.norm(q_out, axis=-1, keepdims=True)

    out: dict[str, np.ndarray] = {
        "xyz": (xyz_in @ R.T + t).astype(np.float32),
        "scale": np.asarray(scale, dtype=np.float32).copy(),
        "quaternion_wxyz": q_out.astype(np.float32),
        "opacity": np.asarray(opacity, dtype=np.float32).copy(),
        "rgb": np.asarray(rgb, dtype=np.float32).copy(),
    }
    if sh1 is not None:
        out["sh1"] = rotate_sh1(sh1, R)
    return out


def make_failed_frame(
    index: int,
    *,
    status: str,
    raw_count: int = 0,
    has_sh1: bool = False,
    has_occupied: bool = False,
) -> PredictionFrame:
    """Create an explicit failure endpoint with zero retained Gaussians."""
    if not (status == STATUS_FAILED or status.startswith(f"{STATUS_FAILED}:")):
        raise ValueError(
            f"make_failed_frame requires status 'failed' or 'failed:<reason>', got {status!r}."
        )
    return PredictionFrame(
        index=int(index),
        status=str(status),
        raw_count=int(raw_count),
        kept_count=0,
        active_count=0,
        xyz=np.zeros((0, 3), dtype=np.float32),
        scale=np.zeros((0, 3), dtype=np.float32),
        quaternion_wxyz=np.zeros((0, 4), dtype=np.float32),
        opacity=np.zeros((0,), dtype=np.float32),
        rgb=np.zeros((0, 3), dtype=np.float32),
        sh1=np.zeros((0, 3, 3), dtype=np.float32) if has_sh1 else None,
        occupied_xyz=np.zeros((0, 3), dtype=np.float32) if has_occupied else None,
    )


def filter_and_transform_gaussians(
    raw_gaussians: Mapping[str, object] | None,
    *,
    frame_index: int,
    model_T_world: np.ndarray,
    is_observed_history: bool = False,
    signed_rgb: bool = False,
    already_filtered: bool = False,
    occupied_xyz_model: np.ndarray | None = None,
) -> PredictionFrame:
    """Apply the Section 4.9 / Update 7 decode filter once and map retained Gaussians to native frame.

    Checks raw finiteness, positive scales, nonzero quaternion norms, opacity in ``[0, 1]``,
    and direct RGB in ``[0, 1]`` BEFORE filtering. Retains one decoded set with
    ``scale.max() <= 0.02`` m and ``opacity > 0.003`` for distance, silhouette, and rendering,
    and logs ``raw_count``, ``kept_count`` (retained), and ``active_count``
    (``opacity >= 1/255``) separately. Converts retained centers, orientations, optional
    ``sh1``, and optional ``occupied_xyz_model`` via ``inv(model_T_world)``.
    """
    if already_filtered:
        raise ValueError(
            "Refusing to apply the WorldModel.decode inference filter twice (already_filtered=True)."
        )

    world_T_model = invert_rigid_transform(model_T_world)
    has_occ = occupied_xyz_model is not None

    if raw_gaussians is None:
        return make_failed_frame(frame_index, status=STATUS_EMPTY_RAW, raw_count=0, has_occupied=has_occ)

    if "xyz" not in raw_gaussians or "scale" not in raw_gaussians or "opacity" not in raw_gaussians:
        raise KeyError("raw_gaussians must contain 'xyz', 'scale', and 'opacity'.")

    quat_key = "quaternion_wxyz" if "quaternion_wxyz" in raw_gaussians else "quat"
    if quat_key not in raw_gaussians:
        raise KeyError("raw_gaussians must contain 'quaternion_wxyz' or 'quat'.")

    rgb_key = "rgb" if "rgb" in raw_gaussians else "rgb01"
    if rgb_key not in raw_gaussians:
        raise KeyError("raw_gaussians must contain 'rgb' or 'rgb01'.")

    xyz_raw = _to_numpy(raw_gaussians["xyz"])
    scale_raw = _to_numpy(raw_gaussians["scale"])
    quat_raw = _to_numpy(raw_gaussians[quat_key])
    opacity_raw = _to_numpy(raw_gaussians["opacity"]).reshape(-1)
    rgb_raw = _to_numpy(raw_gaussians[rgb_key])

    xyz = xyz_raw.astype(np.float64, copy=False)
    scale = scale_raw.astype(np.float64, copy=False)
    quat = quat_raw.astype(np.float64, copy=False)
    opacity = opacity_raw.astype(np.float64, copy=False)
    rgb = rgb_raw.astype(np.float64, copy=False)
    has_sh1 = raw_gaussians.get("sh1") is not None
    sh1 = None if not has_sh1 else _to_numpy(raw_gaussians["sh1"]).astype(np.float64, copy=False)

    raw_count = int(xyz.shape[0]) if xyz.ndim >= 1 else 0
    if raw_count == 0:
        return make_failed_frame(
            frame_index, status=STATUS_EMPTY_RAW, raw_count=0, has_sh1=has_sh1, has_occupied=has_occ
        )

    if (
        xyz.shape != (raw_count, 3)
        or scale.shape != (raw_count, 3)
        or quat.shape != (raw_count, 4)
        or opacity.shape != (raw_count,)
        or rgb.shape != (raw_count, 3)
        or (sh1 is not None and sh1.shape != (raw_count, 3, 3))
    ):
        raise ValueError(
            f"Mismatched raw Gaussian shapes at frame {frame_index}: "
            f"xyz={xyz.shape}, scale={scale.shape}, quat={quat.shape}, opacity={opacity.shape}, rgb={rgb.shape}"
        )

    arrays_to_check = [xyz, scale, quat, opacity, rgb]
    if sh1 is not None:
        arrays_to_check.append(sh1)
    if any(not np.isfinite(a).all() for a in arrays_to_check):
        return make_failed_frame(
            frame_index,
            status=STATUS_NONFINITE_RAW,
            raw_count=raw_count,
            has_sh1=has_sh1,
            has_occupied=has_occ,
        )

    if not (scale > 0.0).all():
        return make_failed_frame(
            frame_index,
            status=STATUS_INVALID_SCALE,
            raw_count=raw_count,
            has_sh1=has_sh1,
            has_occupied=has_occ,
        )

    q_norms = np.linalg.norm(quat, axis=-1)
    if not (q_norms > 1e-8).all():
        return make_failed_frame(
            frame_index,
            status=STATUS_INVALID_QUATERNION,
            raw_count=raw_count,
            has_sh1=has_sh1,
            has_occupied=has_occ,
        )

    if not ((opacity >= 0.0).all() and (opacity <= 1.0).all()):
        return make_failed_frame(
            frame_index,
            status=STATUS_INVALID_OPACITY,
            raw_count=raw_count,
            has_sh1=has_sh1,
            has_occupied=has_occ,
        )

    if signed_rgb:
        rgb01 = (np.clip(rgb, -1.0, 1.0) + 1.0) * 0.5
    else:
        if not ((rgb >= 0.0).all() and (rgb <= 1.0).all()):
            return make_failed_frame(
                frame_index,
                status=STATUS_INVALID_RGB,
                raw_count=raw_count,
                has_sh1=has_sh1,
                has_occupied=has_occ,
            )
        rgb01 = rgb

    # Single-pass WorldModel.decode inference filter (Section 4.9 / Update 7), preserving input
    # float precision so float32 boundary values (0.02 m, 0.003) match PyTorch WorldModel.decode.
    scale_cmp = scale_raw if np.issubdtype(scale_raw.dtype, np.floating) else scale
    opacity_cmp = opacity_raw if np.issubdtype(opacity_raw.dtype, np.floating) else opacity
    keep = (scale_cmp.max(axis=1) <= scale_cmp.dtype.type(MAX_GAUSSIAN_SCALE_M)) & (
        opacity_cmp > opacity_cmp.dtype.type(MIN_GAUSSIAN_OPACITY)
    )
    kept_count = int(keep.sum())
    if kept_count == 0:
        return make_failed_frame(
            frame_index,
            status=STATUS_EMPTY_RETAINED,
            raw_count=raw_count,
            has_sh1=has_sh1,
            has_occupied=has_occ,
        )

    active_count = count_active_gaussians(opacity_cmp[keep])
    transformed = transform_gaussians_rigid(
        xyz=xyz[keep],
        scale=scale[keep],
        quaternion_wxyz=quat[keep],
        opacity=opacity[keep],
        rgb=rgb01[keep],
        dst_T_src=world_T_model,
        sh1=None if sh1 is None else sh1[keep],
    )

    occ_native = None
    if occupied_xyz_model is not None:
        occ_m = _to_numpy(occupied_xyz_model).astype(np.float64, copy=False)
        if occ_m.ndim != 2 or occ_m.shape[1] != 3:
            raise ValueError(f"occupied_xyz_model must have shape (M, 3), got {occ_m.shape}.")
        if not np.isfinite(occ_m).all():
            raise ValueError("occupied_xyz_model contains non-finite values.")
        R_inv = world_T_model[:3, :3]
        t_inv = world_T_model[:3, 3]
        occ_native = (occ_m @ R_inv.T + t_inv).astype(np.float32)

    return PredictionFrame(
        index=int(frame_index),
        status=STATUS_OBSERVED_HISTORY if is_observed_history else STATUS_PREDICTED,
        raw_count=raw_count,
        kept_count=kept_count,
        active_count=active_count,
        xyz=transformed["xyz"],
        scale=transformed["scale"],
        quaternion_wxyz=transformed["quaternion_wxyz"],
        opacity=transformed["opacity"],
        rgb=transformed["rgb"],
        sh1=transformed.get("sh1"),
        occupied_xyz=occ_native,
    )


def write_prediction(
    path: Path | str,
    metadata: PredictionMetadata,
    frames: Sequence[PredictionFrame],
) -> Path:
    """Write a ``wsim_prediction_v1`` HDF5 file compatible with Task 2's shared reader."""
    if not frames:
        raise ValueError("Cannot write a prediction file with zero frames.")
    if metadata.format_version != PREDICTION_FORMAT_VERSION:
        raise ValueError(
            f"Expected format_version={PREDICTION_FORMAT_VERSION!r}, got {metadata.format_version!r}."
        )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    indices = np.array([f.index for f in frames], dtype=np.int64)
    if len(indices) > 1 and np.any(np.diff(indices) <= 0):
        raise ValueError("Prediction frame indices must be strictly increasing.")
    stop_bound = min(int(metadata.end_frame), metadata.effective_stop_frame)
    if int(indices[0]) < metadata.first_frame or int(indices[-1]) >= stop_bound:
        raise ValueError(
            f"Prediction frame indices [{int(indices[0])}, {int(indices[-1])}] fall outside "
            f"[{metadata.first_frame}, {stop_bound})."
        )

    statuses = [str(f.status) for f in frames]
    for pos, st in enumerate(statuses):
        if not is_valid_prediction_status(st):
            raise ValueError(
                f"Invalid status {st!r} at row {pos}; expected 'observed_history', 'predicted', or 'failed[:reason]'."
            )
        if st == STATUS_PREDICTED and frames[pos].kept_count == 0:
            raise ValueError(f"Predicted row {pos} (frame {frames[pos].index}) has zero retained Gaussians.")

    raw_counts = np.array([f.raw_count for f in frames], dtype=np.int64)
    kept_counts = np.array([f.kept_count for f in frames], dtype=np.int64)
    active_counts = np.array(
        [count_active_gaussians(f.opacity) if f.active_count is None else int(f.active_count) for f in frames],
        dtype=np.int64,
    )
    if np.any(active_counts < 0) or np.any(active_counts > kept_counts) or np.any(kept_counts > raw_counts):
        raise ValueError("Invalid Gaussian counts: require 0 <= active_count <= kept_count <= raw_count.")

    offsets = np.zeros(len(frames) + 1, dtype=np.int64)
    for i, fr in enumerate(frames):
        if len(fr.xyz) != fr.kept_count:
            raise ValueError(
                f"Frame {fr.index}: len(xyz)={len(fr.xyz)} != kept_count={fr.kept_count}."
            )
        offsets[i + 1] = offsets[i] + fr.kept_count

    total_n = int(offsets[-1])
    has_sh1 = any(f.sh1 is not None for f in frames)
    if has_sh1:
        for f in frames:
            if f.kept_count > 0 and f.sh1 is None:
                raise ValueError(
                    f"Inconsistent sh1 presence: frame {f.index} has kept_count={f.kept_count} without sh1."
                )

    has_occ = any(f.occupied_xyz is not None for f in frames)

    if total_n > 0:
        xyz_all = np.concatenate([f.xyz for f in frames if f.kept_count > 0], axis=0).astype(np.float32)
        scale_all = np.concatenate([f.scale for f in frames if f.kept_count > 0], axis=0).astype(np.float32)
        quat_all = np.concatenate([f.quaternion_wxyz for f in frames if f.kept_count > 0], axis=0).astype(np.float32)
        opacity_all = np.concatenate([f.opacity for f in frames if f.kept_count > 0], axis=0).astype(np.float32)
        rgb_all = np.concatenate([f.rgb for f in frames if f.kept_count > 0], axis=0).astype(np.float32)
        sh1_all = (
            np.concatenate([f.sh1 for f in frames if f.kept_count > 0], axis=0).astype(np.float32)
            if has_sh1
            else None
        )
    else:
        xyz_all = np.zeros((0, 3), dtype=np.float32)
        scale_all = np.zeros((0, 3), dtype=np.float32)
        quat_all = np.zeros((0, 4), dtype=np.float32)
        opacity_all = np.zeros((0,), dtype=np.float32)
        rgb_all = np.zeros((0, 3), dtype=np.float32)
        sh1_all = np.zeros((0, 3, 3), dtype=np.float32) if has_sh1 else None

    str_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(out_path, "w") as h5:
        for k, v in metadata.to_attrs().items():
            h5.attrs[k] = v

        fg = h5.create_group("frames")
        fg.create_dataset("index", data=indices, dtype=np.int64)
        fg.create_dataset("status", data=np.asarray(statuses, dtype=object), dtype=str_dtype)
        fg.create_dataset("raw_count", data=raw_counts, dtype=np.int64)
        fg.create_dataset("kept_count", data=kept_counts, dtype=np.int64)
        fg.create_dataset("active_count", data=active_counts, dtype=np.int64)

        gg = h5.create_group("gaussians")
        gg.create_dataset("offsets", data=offsets, dtype=np.int64)
        gg.create_dataset("xyz", data=xyz_all, dtype=np.float32)
        gg.create_dataset("scale", data=scale_all, dtype=np.float32)
        gg.create_dataset("quaternion_wxyz", data=quat_all, dtype=np.float32)
        gg.create_dataset("opacity", data=opacity_all, dtype=np.float32)
        gg.create_dataset("rgb", data=rgb_all, dtype=np.float32)
        if sh1_all is not None:
            gg.create_dataset("sh1", data=sh1_all, dtype=np.float32)

        if has_occ:
            occ_offsets = np.zeros(len(frames) + 1, dtype=np.int64)
            occ_chunks: list[np.ndarray] = []
            for i, fr in enumerate(frames):
                n_occ = 0 if fr.occupied_xyz is None else len(fr.occupied_xyz)
                occ_offsets[i + 1] = occ_offsets[i] + n_occ
                if n_occ > 0 and fr.occupied_xyz is not None:
                    occ_chunks.append(fr.occupied_xyz.astype(np.float32))
            occ_all = (
                np.concatenate(occ_chunks, axis=0).astype(np.float32)
                if occ_chunks
                else np.zeros((0, 3), dtype=np.float32)
            )
            og = h5.create_group("occupied")
            og.create_dataset("offsets", data=occ_offsets, dtype=np.int64)
            og.create_dataset("xyz", data=occ_all, dtype=np.float32)

    return out_path


def read_prediction(path: Path | str) -> PredictionRecord:
    """Read a ``wsim_prediction_v1`` HDF5 file back into a ``PredictionRecord``."""
    in_path = Path(path)
    with h5py.File(in_path, "r") as h5:
        for field in REQUIRED_METADATA_FIELDS:
            if field not in h5.attrs:
                raise KeyError(f"Missing required root attribute {field!r} in {in_path}.")
        fmt = _decode_str(h5.attrs["format_version"])
        if fmt != PREDICTION_FORMAT_VERSION:
            raise ValueError(f"Unsupported prediction format_version {fmt!r} in {in_path}.")
        metadata = PredictionMetadata(
            format_version=fmt,
            method=_decode_str(h5.attrs["method"]),
            trained_on=_decode_str(h5.attrs["trained_on"]),
            recording_id=_decode_str(h5.attrs["recording_id"]),
            case_id=_decode_str(h5.attrs["case_id"]),
            source=_decode_str(h5.attrs["source"]),
            start_rule=_decode_str(h5.attrs["start_rule"]),
            control_rule=_decode_str(h5.attrs["control_rule"]),
            first_frame=int(h5.attrs["first_frame"]),
            split_frame=int(h5.attrs["split_frame"]),
            end_frame=int(h5.attrs["end_frame"]),
            stop_frame=int(h5.attrs["stop_frame"]),
            source_start=int(h5.attrs["source_start"]),
            checkpoint=_decode_str(h5.attrs["checkpoint"]),
            run_id=_decode_str(h5.attrs["run_id"]),
        )

        indices = np.asarray(h5["frames/index"][:], dtype=np.int64)
        raw_statuses = h5["frames/status"][:]
        statuses = [_decode_str(s) for s in raw_statuses]
        for pos, st in enumerate(statuses):
            if not is_valid_prediction_status(st):
                raise ValueError(f"{in_path}: invalid status {st!r} at row {pos}.")
        raw_counts = np.asarray(h5["frames/raw_count"][:], dtype=np.int64)
        kept_counts = np.asarray(h5["frames/kept_count"][:], dtype=np.int64)
        active_counts = (
            np.asarray(h5["frames/active_count"][:], dtype=np.int64)
            if "frames/active_count" in h5
            else None
        )

        offsets = np.asarray(h5["gaussians/offsets"][:], dtype=np.int64)
        xyz_all = np.asarray(h5["gaussians/xyz"][:], dtype=np.float32)
        scale_all = np.asarray(h5["gaussians/scale"][:], dtype=np.float32)
        quat_all = np.asarray(h5["gaussians/quaternion_wxyz"][:], dtype=np.float32)
        opacity_all = np.asarray(h5["gaussians/opacity"][:], dtype=np.float32)
        rgb_all = np.asarray(h5["gaussians/rgb"][:], dtype=np.float32)
        sh1_all = (
            np.asarray(h5["gaussians/sh1"][:], dtype=np.float32)
            if "gaussians/sh1" in h5
            else None
        )

        has_occ = "occupied/offsets" in h5 and "occupied/xyz" in h5
        occ_offsets = np.asarray(h5["occupied/offsets"][:], dtype=np.int64) if has_occ else None
        occ_all = np.asarray(h5["occupied/xyz"][:], dtype=np.float32) if has_occ else None

    frames: list[PredictionFrame] = []
    for i in range(len(indices)):
        a, b = int(offsets[i]), int(offsets[i + 1])
        occ_slice = None
        if has_occ and occ_offsets is not None and occ_all is not None:
            oa, ob = int(occ_offsets[i]), int(occ_offsets[i + 1])
            occ_slice = occ_all[oa:ob]
        opac_slice = opacity_all[a:b]
        act_c = int(active_counts[i]) if active_counts is not None else count_active_gaussians(opac_slice)
        frames.append(
            PredictionFrame(
                index=int(indices[i]),
                status=statuses[i],
                raw_count=int(raw_counts[i]),
                kept_count=int(kept_counts[i]),
                active_count=act_c,
                xyz=xyz_all[a:b],
                scale=scale_all[a:b],
                quaternion_wxyz=quat_all[a:b],
                opacity=opac_slice,
                rgb=rgb_all[a:b],
                sh1=None if sh1_all is None else sh1_all[a:b],
                occupied_xyz=occ_slice,
            )
        )
    return PredictionRecord(metadata=metadata, frames=tuple(frames))
