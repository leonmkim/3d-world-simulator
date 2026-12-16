"""Bounded numerical reader for ``wsim_episode_v1`` HDF5 files.

Reads only the shared numerical contract defined in Section 4.5 of the
3D World Simulator baseline preparation plan. Enforces role and observation
bounds before touching any frame, point, exposure, or image array, and maps
native recording coordinates and cameras into the simulator frame once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Iterable, Sequence

import cv2
import h5py
import numpy as np

from baseline.points_reconstruct import (
    IMAGE_LAYOUT_TIGHT_CROP_V1,
    POINTS_LAYOUT_RECONSTRUCT_V1,
    ReconstructPointsMeta,
    decode_tight_crop_arrays,
    precompute_camera_lift_params,
    read_reconstruct_points_meta,
    reconstruct_frame_points_from_h5,
    resolve_points_and_image_layouts,
)

FORMAT_VERSION = "wsim_episode_v1"

# Process-wide lock serializing h5py/libhdf5 calls across threads and across readers.
_HDF5_IO_LOCK = threading.Lock()

ALLOWED_SOURCES = frozenset({"deform360", "inlab_robot"})
ALLOWED_ROLES = frozenset(
    {
        "development_train",
        "development_reference",
        "development_reconstruction",
        "evaluation_fit",
        "forecast_seed",
    }
)
TRAINING_ROLES = frozenset(
    {
        "development_train",
        "development_reconstruction",
        "evaluation_fit",
    }
)
ORDINARY_EXPORT_ROLES = frozenset(
    {
        "development_train",
        "development_reconstruction",
        "evaluation_fit",
        "forecast_seed",
    }
)
TRUE_HISTORY_ROLES = frozenset({"development_reference"})


class EpisodeAccessError(ValueError):
    """Raised when an episode role, schema, or observation boundary gate fails."""


@dataclass(frozen=True)
class WorkspaceBounds:
    """Fixed axis-aligned workspace in simulator coordinates (meters)."""

    min_m: np.ndarray  # float32 (3,)
    max_m: np.ndarray  # float32 (3,)

    def __post_init__(self) -> None:
        lo = np.asarray(self.min_m, dtype=np.float32).reshape(3)
        hi = np.asarray(self.max_m, dtype=np.float32).reshape(3)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError("Workspace bounds must be finite.")
        if np.any(hi <= lo):
            raise ValueError(f"Workspace max_m must strictly exceed min_m: {lo} vs {hi}")
        object.__setattr__(self, "min_m", lo)
        object.__setattr__(self, "max_m", hi)

    @property
    def x_range(self) -> tuple[float, float]:
        return (float(self.min_m[0]), float(self.max_m[0]))

    @property
    def y_range(self) -> tuple[float, float]:
        return (float(self.min_m[1]), float(self.max_m[1]))

    @property
    def z_range(self) -> tuple[float, float]:
        return (float(self.min_m[2]), float(self.max_m[2]))

    @property
    def extent_m(self) -> np.ndarray:
        return (self.max_m - self.min_m).astype(np.float32)

    @classmethod
    def from_ranges(
        cls,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        z_range: tuple[float, float],
    ) -> "WorkspaceBounds":
        return cls(
            min_m=np.array([x_range[0], y_range[0], z_range[0]], dtype=np.float32),
            max_m=np.array([x_range[1], y_range[1], z_range[1]], dtype=np.float32),
        )


@dataclass(frozen=True)
class EpisodeHeader:
    """Root metadata validated before any array read."""

    path: str
    format_version: str
    source: str
    recording_id: str
    case_id: str
    role: str
    first_frame: int
    split_frame: int
    end_frame: int
    source_start: int
    observation_stop: int
    fps: float
    color_available: bool
    mask_status: str
    exporter_commit: str
    object_id: str
    workspace: WorkspaceBounds | None

    @property
    def uuid(self) -> str:
        """Canonical latent/segment identifier per Section 4.7."""
        if self.source == "deform360":
            if "/" in self.recording_id:
                return self.recording_id
            if self.object_id:
                return f"{self.object_id}/{self.recording_id}"
        return self.recording_id


@dataclass(frozen=True)
class FramePointCloud:
    """Complete frame point cloud mapped once into simulator coordinates."""

    slot: int
    frame_index: int
    xyz_world: np.ndarray  # float32 (N, 3) native recording frame
    xyz_model: np.ndarray  # float32 (N, 3) simulator frame
    rgb_u8: np.ndarray | None  # uint8 (N, 3) or None when geometry-only
    in_bounds_mask: np.ndarray  # bool (N,)
    n_total: int
    n_in_bounds: int
    n_out_of_bounds: int
    camera_index: np.ndarray | None = None
    uv: np.ndarray | None = None
    already_filtered: bool = False

    @property
    def xyz_model_in_bounds(self) -> np.ndarray:
        if self.already_filtered:
            return self.xyz_model
        return self.xyz_model[self.in_bounds_mask]

    @property
    def rgb_u8_in_bounds(self) -> np.ndarray | None:
        if self.rgb_u8 is None:
            return None
        if self.already_filtered:
            return self.rgb_u8
        return self.rgb_u8[self.in_bounds_mask]

    @property
    def compact_nbytes(self) -> int:
        total = int(self.xyz_model.nbytes)
        if self.rgb_u8 is not None:
            total += int(self.rgb_u8.nbytes)
        return total


@dataclass(frozen=True)
class RawRenderViewPayload:
    """Compressed raw per-view payloads read from HDF5 for thread-safe decode and compact caching."""

    slot: int
    cam_index: int
    obj_png: np.ndarray | None
    ignore_png: np.ndarray | None
    rgb_png: np.ndarray | None
    depth_png: np.ndarray | None
    depth_m_raw: np.ndarray | None
    tight_xyxy: np.ndarray | None = None

    @property
    def nbytes(self) -> int:
        total = 0
        for arr in (self.obj_png, self.ignore_png, self.rgb_png, self.depth_png, self.depth_m_raw, self.tight_xyxy):
            if arr is not None:
                total += int(arr.nbytes)
        return total


@dataclass(frozen=True)
class RenderView:
    """Single calibrated cropped view mapped once into simulator coordinates."""

    cam_index: int
    name: str
    K_crop: np.ndarray  # float32 (3, 3) shifted for the workspace crop
    K_full: np.ndarray  # float32 (3, 3) original uncropped intrinsics
    viewmat_model: np.ndarray  # float32 (4, 4) camera_T_model
    crop_xyxy: np.ndarray  # int32 (4,) [x0, y0, x1, y1]
    image_size_hw: tuple[int, int]  # full (H, W)
    height: int  # crop height y1 - y0
    width: int  # crop width x1 - x0
    rgb01: np.ndarray | None  # float32 (Hc, Wc, 3) in [0, 1] or None
    depth_m: np.ndarray | None  # float32 (Hc, Wc) metric optical-axis depth
    object_mask: np.ndarray | None  # bool (Hc, Wc)
    valid_mask: np.ndarray  # bool (Hc, Wc), True for visible pixels (object takes precedence over ignore)
    ignore_mask: np.ndarray | None  # bool (Hc, Wc) sliced from full-resolution exclusion mask


@dataclass(frozen=True)
class ControllerData:
    """Prescribed controller trajectory stored in the episode file."""

    frame_index: np.ndarray  # int64 (U,)
    gripper: np.ndarray  # float32 (U, A, 5, 3)
    pose_kind: str
    arm_id: tuple[str, ...]
    time_ns: np.ndarray | None = None
    full_gripper: np.ndarray | None = None  # float32 (L, A, 5, 3), Deform360 only


def _decode_str(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return _decode_str(value.item())
    return str(value)


def _decode_str_array(arr) -> tuple[str, ...]:
    return tuple(_decode_str(v) for v in arr)


def validate_rigid_transform(T: np.ndarray, *, atol: float = 1e-4) -> np.ndarray:
    """Validate and return a proper 4x4 rigid transformation matrix (float64).

    Uses explicit 3x3 float64 arithmetic (no BLAS/LAPACK calls) so worker threads
    never invoke OpenBLAS from parallel data-loading paths.
    """
    mat = np.asarray(T, dtype=np.float64)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise EpisodeAccessError(f"Expected finite 4x4 transform, got shape {mat.shape}.")
    R = mat[:3, :3]
    r00, r01, r02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    r10, r11, r12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    r20, r21, r22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    cols = ((r00, r10, r20), (r01, r11, r21), (r02, r12, r22))
    ortho_err = 0.0
    for i in range(3):
        ci = cols[i]
        for j in range(3):
            cj = cols[j]
            dot_ij = ci[0] * cj[0] + ci[1] * cj[1] + ci[2] * cj[2]
            err = abs(dot_ij - (1.0 if i == j else 0.0))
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
        raise EpisodeAccessError(
            f"Transform is not a proper rigid matrix (ortho_err={ortho_err:.2e}, det={det:.6f}, bottom_err={bottom_err:.2e})."
        )
    return mat


def invert_rigid_transform(T: np.ndarray) -> np.ndarray:
    """Exact inverse of a validated 4x4 rigid transformation matrix."""
    mat = validate_rigid_transform(T)
    R = mat[:3, :3]
    t = mat[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -(R.T @ t)
    return inv


def transform_points_rigid(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid matrix ``dst_T_src`` to ``(N, 3)`` points once.

    Computes the 3-column product directly in float64 without calling BLAS DGEMM so
    concurrent worker threads never race on non-reentrant OpenBLAS thread buffers.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points of shape (N, 3), got {pts.shape}.")
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    mat = validate_rigid_transform(T)
    R = mat[:3, :3]
    t = mat[:3, 3]
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    out = np.empty_like(pts)
    out[:, 0] = x * R[0, 0] + y * R[0, 1] + z * R[0, 2] + t[0]
    out[:, 1] = x * R[1, 0] + y * R[1, 1] + z * R[1, 2] + t[1]
    out[:, 2] = x * R[2, 0] + y * R[2, 1] + z * R[2, 2] + t[2]
    return out.astype(np.float32)


def camera_to_model_viewmat(camera_T_world: np.ndarray, model_T_world: np.ndarray) -> np.ndarray:
    """Compute ``camera_T_model = camera_T_world @ inv(model_T_world)`` (Section 4.4)."""
    cam_T_w = validate_rigid_transform(camera_T_world)
    w_T_m = invert_rigid_transform(model_T_world)
    return (cam_T_w @ w_T_m).astype(np.float32)


def crop_intrinsics(K: np.ndarray, crop_xyxy: Sequence[int]) -> tuple[np.ndarray, int, int]:
    """Shift a copy of ``K`` for a fixed half-open crop ``[x0, y0, x1, y1]`` (Section 4.5)."""
    x0, y0, x1, y1 = (int(v) for v in crop_xyxy)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid crop_xyxy {[x0, y0, x1, y1]}: width and height must be positive.")
    K_copy = np.array(K, dtype=np.float64, copy=True)
    if K_copy.shape != (3, 3):
        raise ValueError(f"Expected 3x3 intrinsics K, got {K_copy.shape}.")
    K_copy[0, 2] -= float(x0)
    K_copy[1, 2] -= float(y0)
    return K_copy.astype(np.float32), x1 - x0, y1 - y0


def _read_workspace_from_h5(f: h5py.File) -> WorkspaceBounds | None:
    lo = hi = None
    if "workspace_min_m" in f.attrs and "workspace_max_m" in f.attrs:
        lo = np.asarray(f.attrs["workspace_min_m"], dtype=np.float32)
        hi = np.asarray(f.attrs["workspace_max_m"], dtype=np.float32)
    elif "workspace_min_m" in f and "workspace_max_m" in f:
        lo = np.asarray(f["workspace_min_m"][:], dtype=np.float32)
        hi = np.asarray(f["workspace_max_m"][:], dtype=np.float32)
    if lo is None or hi is None:
        return None
    return WorkspaceBounds(lo, hi)


def read_episode_header(path: str | Path) -> EpisodeHeader:
    """Read and validate root attributes only, touching no frame or observation arrays."""
    p = Path(path)
    with h5py.File(p, "r") as f:
        return _parse_header(f, str(p))


def _parse_header(f: h5py.File, path_str: str) -> EpisodeHeader:
    required_attrs = (
        "format_version",
        "source",
        "recording_id",
        "case_id",
        "role",
        "first_frame",
        "split_frame",
        "end_frame",
        "source_start",
        "observation_stop",
        "fps",
        "color_available",
        "mask_status",
        "exporter_commit",
    )
    missing = [k for k in required_attrs if k not in f.attrs]
    if missing:
        raise EpisodeAccessError(f"{path_str}: missing required root attributes: {missing}")

    fmt = _decode_str(f.attrs["format_version"])
    if fmt != FORMAT_VERSION:
        raise EpisodeAccessError(f"{path_str}: unsupported format_version={fmt!r}, expected {FORMAT_VERSION!r}.")
    source = _decode_str(f.attrs["source"])
    if source not in ALLOWED_SOURCES:
        raise EpisodeAccessError(f"{path_str}: unsupported source={source!r}, expected one of {sorted(ALLOWED_SOURCES)}.")
    role = _decode_str(f.attrs["role"])
    if role not in ALLOWED_ROLES:
        raise EpisodeAccessError(f"{path_str}: unsupported role={role!r}, expected one of {sorted(ALLOWED_ROLES)}.")

    recording_id = _decode_str(f.attrs["recording_id"])
    case_id = _decode_str(f.attrs["case_id"])
    first_frame = int(f.attrs["first_frame"])
    split_frame = int(f.attrs["split_frame"])
    end_frame = int(f.attrs["end_frame"])
    source_start = int(f.attrs["source_start"])
    observation_stop = int(f.attrs["observation_stop"])
    fps = float(f.attrs["fps"])
    color_available = bool(f.attrs["color_available"])
    mask_status = _decode_str(f.attrs["mask_status"])
    exporter_commit = _decode_str(f.attrs["exporter_commit"])
    object_id = _decode_str(f.attrs["object_id"]) if "object_id" in f.attrs else ""

    if role == "evaluation_fit":
        if not case_id:
            raise EpisodeAccessError(f"{path_str}: evaluation_fit requires a non-empty case_id.")
        if observation_stop != split_frame:
            raise EpisodeAccessError(
                f"{path_str}: evaluation_fit must have observation_stop ({observation_stop}) == split_frame ({split_frame})."
            )
    if role == "forecast_seed":
        if observation_stop != first_frame + 5:
            raise EpisodeAccessError(
                f"{path_str}: forecast_seed must have observation_stop ({observation_stop}) == first_frame + 5 ({first_frame + 5})."
            )
    if observation_stop < first_frame or observation_stop > end_frame:
        raise EpisodeAccessError(
            f"{path_str}: invalid observation_stop={observation_stop} for [{first_frame}, {end_frame})."
        )

    ws = _read_workspace_from_h5(f)
    return EpisodeHeader(
        path=path_str,
        format_version=fmt,
        source=source,
        recording_id=recording_id,
        case_id=case_id,
        role=role,
        first_frame=first_frame,
        split_frame=split_frame,
        end_frame=end_frame,
        source_start=source_start,
        observation_stop=observation_stop,
        fps=fps,
        color_available=color_available,
        mask_status=mask_status,
        exporter_commit=exporter_commit,
        object_id=object_id,
        workspace=ws,
    )


def enforce_role_gate(
    header: EpisodeHeader,
    *,
    allowed_roles: Iterable[str],
    true_history: bool = False,
    context: str = "episode_read",
) -> None:
    """Validate episode role before any array reads occur."""
    allowed = frozenset(allowed_roles)
    if true_history:
        if header.role != "development_reference":
            raise EpisodeAccessError(
                f"{context}: --true-history is restricted strictly to role='development_reference', "
                f"refused role={header.role!r} ({header.path})."
            )
        if header.case_id:
            raise EpisodeAccessError(
                f"{context}: --true-history cannot unlock evaluation files (case_id={header.case_id!r}, {header.path})."
            )
    if header.role not in allowed:
        raise EpisodeAccessError(
            f"{context}: role={header.role!r} is rejected (allowed={sorted(allowed)}) for {header.path}."
        )


def _decode_png_rgb01(raw_bytes: np.ndarray, expected_hw: tuple[int, int]) -> np.ndarray:
    buf = np.asarray(raw_bytes, dtype=np.uint8)
    if buf.size == 0:
        raise EpisodeAccessError("Empty RGB PNG payload for an available color view.")
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise EpisodeAccessError("Failed to decode RGB PNG payload.")
    rgb = np.ascontiguousarray(img[..., ::-1])
    if rgb.shape[:2] != expected_hw:
        raise EpisodeAccessError(f"Decoded RGB shape {rgb.shape[:2]} != expected crop shape {expected_hw}.")
    return rgb.astype(np.float32) / 255.0


def _decode_png_depth_m(
    raw_bytes: np.ndarray,
    expected_hw: tuple[int, int],
    depth_unit_m: float = 0.001,
) -> np.ndarray:
    buf = np.asarray(raw_bytes, dtype=np.uint8)
    if buf.size == 0:
        return np.zeros(expected_hw, dtype=np.float32)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise EpisodeAccessError("Failed to decode 16-bit depth PNG payload.")
    if img.ndim != 2 or img.dtype != np.uint16:
        raise EpisodeAccessError(
            f"Expected single-channel uint16 depth PNG, got shape={img.shape} dtype={img.dtype}."
        )
    if img.shape != expected_hw:
        raise EpisodeAccessError(f"Decoded depth PNG shape {img.shape} != expected crop shape {expected_hw}.")
    return (img.astype(np.float32) * np.float32(depth_unit_m)).astype(np.float32)


def _resolve_depth_unit_m(f: h5py.File) -> float:
    for obj in (f.get("images/depth_png"), f.get("images"), f):
        if obj is not None and "depth_unit_m" in obj.attrs:
            unit = float(obj.attrs["depth_unit_m"])
            if not np.isfinite(unit) or unit <= 0.0:
                raise EpisodeAccessError(f"Invalid depth_unit_m={unit}.")
            return unit
    return 0.001


def _decode_png_mask(raw_bytes: np.ndarray, expected_hw: tuple[int, int]) -> np.ndarray:
    buf = np.asarray(raw_bytes, dtype=np.uint8)
    if buf.size == 0:
        return np.zeros(expected_hw, dtype=bool)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise EpisodeAccessError("Failed to decode binary mask PNG payload.")
    if img.ndim == 3:
        img = img[..., 0]
    if img.shape[:2] != expected_hw:
        raise EpisodeAccessError(f"Decoded mask shape {img.shape[:2]} != expected shape {expected_hw}.")
    return img > 0


class EpisodeReader:
    """Bounded reader for one ``wsim_episode_v1`` file.

    Role validation runs on root attributes inside ``__init__`` *before* any
    observation array is opened or indexed. Frame index bounds are verified
    before reading point clouds, exposures, or render images.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        allowed_roles: Iterable[str] = TRAINING_ROLES,
        true_history: bool = False,
        workspace: WorkspaceBounds | None = None,
        context: str = "EpisodeReader",
    ) -> None:
        self.path = Path(path)
        self._io_lock = _HDF5_IO_LOCK
        with self._io_lock:
            self._file = h5py.File(self.path, "r")
        try:
            self.header = _parse_header(self._file, str(self.path))
            enforce_role_gate(
                self.header,
                allowed_roles=allowed_roles,
                true_history=true_history,
                context=context,
            )
            if workspace is not None:
                if self.header.workspace is not None:
                    if not (
                        np.allclose(workspace.min_m, self.header.workspace.min_m, atol=1e-5)
                        and np.allclose(workspace.max_m, self.header.workspace.max_m, atol=1e-5)
                    ):
                        raise EpisodeAccessError(
                            f"{self.path}: supplied workspace {workspace} disagrees with file workspace {self.header.workspace}."
                        )
                self.workspace = workspace
            elif self.header.workspace is not None:
                self.workspace = self.header.workspace
            else:
                raise EpisodeAccessError(
                    f"{self.path}: workspace bounds missing from both episode file and supplied settings."
                )

            self.model_T_world = validate_rigid_transform(self._file["model_T_world"][:])
            self.world_T_model = invert_rigid_transform(self.model_T_world)

            self.frame_indices = np.asarray(self._file["frames/index"][:], dtype=np.int64)
            if self.frame_indices.ndim != 1:
                raise EpisodeAccessError(f"{self.path}: frames/index must be 1-D, got {self.frame_indices.shape}.")
            if len(self.frame_indices) > 1 and not np.all(np.diff(self.frame_indices) > 0):
                raise EpisodeAccessError(f"{self.path}: frames/index must be strictly increasing.")
            for idx in self.frame_indices:
                self._check_frame_bound(int(idx))
            if self.header.role == "forecast_seed" and len(self.frame_indices) != 5:
                raise EpisodeAccessError(
                    f"{self.path}: forecast_seed requires exactly 5 admitted frames, got {len(self.frame_indices)}."
                )

            self._frame_to_slot = {int(fi): slot for slot, fi in enumerate(self.frame_indices)}
            self.points_layout, self.image_layout = resolve_points_and_image_layouts(self._file, str(self.path))
            self._has_tight_crop = self.image_layout == IMAGE_LAYOUT_TIGHT_CROP_V1
            self._reconstruct_meta: ReconstructPointsMeta | None = None
            self.point_offsets: np.ndarray | None = None
            if self.points_layout != POINTS_LAYOUT_RECONSTRUCT_V1:
                self.point_offsets = np.asarray(self._file["points/offsets"][:], dtype=np.int64)
                if len(self.point_offsets) != len(self.frame_indices) + 1:
                    raise EpisodeAccessError(
                        f"{self.path}: points/offsets length {len(self.point_offsets)} != T+1 ({len(self.frame_indices) + 1})."
                    )

            self.camera_names = _decode_str_array(self._file["cameras/name"][:])
            self.K_full = np.asarray(self._file["cameras/K"][:], dtype=np.float64)
            self.camera_T_world = np.asarray(self._file["cameras/camera_T_world"][:], dtype=np.float64)
            self.image_size_hw = np.asarray(self._file["cameras/image_size_hw"][:], dtype=np.int32)
            self.n_cameras = len(self.camera_names)
            if self.K_full.shape != (self.n_cameras, 3, 3):
                raise EpisodeAccessError(f"{self.path}: unexpected cameras/K shape {self.K_full.shape}.")
            if self.camera_T_world.shape != (self.n_cameras, 4, 4):
                raise EpisodeAccessError(
                    f"{self.path}: unexpected cameras/camera_T_world shape {self.camera_T_world.shape}."
                )
            if self.image_size_hw.shape != (self.n_cameras, 2):
                raise EpisodeAccessError(
                    f"{self.path}: unexpected cameras/image_size_hw shape {self.image_size_hw.shape}."
                )
            self._camera_lift_params = (
                precompute_camera_lift_params(self.K_full, self.camera_T_world)
                if self.points_layout == POINTS_LAYOUT_RECONSTRUCT_V1
                else None
            )
            if self.points_layout == POINTS_LAYOUT_RECONSTRUCT_V1:
                self._reconstruct_meta = read_reconstruct_points_meta(
                    self._file,
                    str(self.path),
                    len(self.frame_indices),
                    self.n_cameras,
                    color_available=self.header.color_available,
                    image_layout=self.image_layout,
                )

            # Map cameras once to simulator coordinates.
            self.camera_T_model = np.stack(
                [camera_to_model_viewmat(self.camera_T_world[v], self.model_T_world) for v in range(self.n_cameras)],
                axis=0,
            )
            self.has_images = "images" in self._file and "images/crop_xyxy" in self._file
            self.crop_xyxy = (
                np.asarray(self._file["images/crop_xyxy"][:], dtype=np.int32) if self.has_images else None
            )
            self._has_rgb_points = self.header.color_available and (
                self.points_layout == POINTS_LAYOUT_RECONSTRUCT_V1 or ("points/rgb" in self._file)
            )
            self._has_camera_points = (
                self.points_layout == POINTS_LAYOUT_RECONSTRUCT_V1 or ("points/camera" in self._file)
            )
            self._has_uv_points = (
                self.points_layout == POINTS_LAYOUT_RECONSTRUCT_V1 or ("points/uv" in self._file)
            )
            self._has_avail = "exposures/available" in self._file
            if self._has_avail:
                self._avail_mask = np.asarray(self._file["exposures/available"][:], dtype=np.uint8) > 0
            else:
                self._avail_mask = np.ones((len(self.frame_indices), self.n_cameras), dtype=bool)
            self._has_rgb_images = self.has_images and self.header.color_available and ("images/rgb_png" in self._file)
            self._has_depth_png = self.has_images and ("images/depth_png" in self._file)
            self._has_depth_m = self.has_images and ("images/depth_m" in self._file)
            self._depth_unit_m = _resolve_depth_unit_m(self._file) if self._has_depth_png else 0.001
            self._has_obj_png = self.has_images and ("images/object_png" in self._file)
            self._has_ignore_png = self.has_images and ("images/ignore_png" in self._file)
            self._k_crops: list[tuple[np.ndarray, int, int]] | None = (
                [crop_intrinsics(self.K_full[v], self.crop_xyxy[v]) for v in range(self.n_cameras)]
                if self.has_images and self.crop_xyxy is not None
                else None
            )
        except Exception:
            self._file.close()
            raise

    def close(self) -> None:
        with self._io_lock:
            if getattr(self, "_file", None) is not None:
                self._file.close()
                self._file = None

    def __enter__(self) -> "EpisodeReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __len__(self) -> int:
        return int(len(self.frame_indices))

    def _check_frame_bound(self, frame_index: int) -> None:
        h = self.header
        if frame_index < h.first_frame or frame_index >= h.observation_stop:
            raise EpisodeAccessError(
                f"{self.path}: frame_index={frame_index} outside admitted observation window "
                f"[{h.first_frame}, {h.observation_stop})."
            )
        if h.role == "evaluation_fit" and frame_index >= h.split_frame:
            raise EpisodeAccessError(
                f"{self.path}: frame_index={frame_index} reaches/exceeds evaluation split_frame={h.split_frame}."
            )

    def slot_for_frame(self, frame_index: int) -> int:
        """Resolve an admitted state index to its slot, checking bounds before lookup."""
        self._check_frame_bound(int(frame_index))
        slot = self._frame_to_slot.get(int(frame_index))
        if slot is None:
            raise EpisodeAccessError(
                f"{self.path}: frame_index={frame_index} is within bounds but not present in frames/index."
            )
        return slot

    def _resolve_slot(self, slot: int) -> tuple[int, int]:
        if slot < 0 or slot >= len(self.frame_indices):
            raise EpisodeAccessError(f"{self.path}: slot={slot} out of range [0, {len(self.frame_indices)}).")
        frame_index = int(self.frame_indices[slot])
        self._check_frame_bound(frame_index)
        return slot, frame_index

    def read_frame_points(
        self,
        slot: int,
        *,
        include_aux: bool = True,
        compact_in_bounds: bool = False,
        need_rgb: bool = True,
        verify_digest: bool = True,
        decode_pool=None,
    ) -> FramePointCloud:
        """Read (or reconstruct) one frame's lifted cloud and map it once into simulator coordinates."""
        slot, frame_index = self._resolve_slot(slot)
        n_total_override: int | None = None
        if self.points_layout == POINTS_LAYOUT_RECONSTRUCT_V1:
            assert self._reconstruct_meta is not None and self._camera_lift_params is not None and self.crop_xyxy is not None
            xyz_world, rgb_u8, cam_idx, uv, n_total_override, _ = reconstruct_frame_points_from_h5(
                h5_file=self._file,
                io_lock=self._io_lock,
                path_str=str(self.path),
                slot=slot,
                avail_mask_row=self._avail_mask[slot],
                crop_xyxy=self.crop_xyxy,
                lift_params=self._camera_lift_params,
                depth_unit_m=self._depth_unit_m,
                image_layout=self.image_layout,
                color_available=self.header.color_available,
                reconstruct_meta=self._reconstruct_meta,
                include_aux=include_aux,
                need_rgb=need_rgb,
                verify_digest=verify_digest,
                decode_pool=decode_pool,
            )
        else:
            assert self.point_offsets is not None
            p0, p1 = int(self.point_offsets[slot]), int(self.point_offsets[slot + 1])
            if p1 < p0:
                raise EpisodeAccessError(f"{self.path}: corrupt points/offsets [{p0}, {p1}) at slot {slot}.")
            with self._io_lock:
                xyz_world = np.asarray(self._file["points/xyz"][p0:p1], dtype=np.float32)
                rgb_u8 = (
                    np.asarray(self._file["points/rgb"][p0:p1], dtype=np.uint8)
                    if (need_rgb and self._has_rgb_points)
                    else None
                )
                cam_idx = (
                    np.asarray(self._file["points/camera"][p0:p1], dtype=np.uint8)
                    if include_aux and self._has_camera_points
                    else None
                )
                uv = (
                    np.asarray(self._file["points/uv"][p0:p1], dtype=np.int32)
                    if include_aux and self._has_uv_points
                    else None
                )

        if xyz_world.size == 0:
            xyz_world = np.zeros((0, 3), dtype=np.float32)
        xyz_model = transform_points_rigid(xyz_world, self.model_T_world)

        if rgb_u8 is not None and rgb_u8.size == 0:
            rgb_u8 = np.zeros((0, 3), dtype=np.uint8)

        lo, hi = self.workspace.min_m, self.workspace.max_m
        if len(xyz_model):
            finite = np.isfinite(xyz_model).all(axis=1)
            in_bounds = finite & np.all((xyz_model >= lo) & (xyz_model <= hi), axis=1)
        else:
            in_bounds = np.zeros((0,), dtype=bool)
        n_total = int(len(xyz_model)) if n_total_override is None else int(n_total_override)
        n_in = int(in_bounds.sum())
        if compact_in_bounds:
            xyz_in = np.ascontiguousarray(xyz_model[in_bounds]) if n_in > 0 else np.zeros((0, 3), dtype=np.float32)
            rgb_in = (
                (np.ascontiguousarray(rgb_u8[in_bounds]) if n_in > 0 else np.zeros((0, 3), dtype=np.uint8))
                if rgb_u8 is not None
                else None
            )
            return FramePointCloud(
                slot=slot,
                frame_index=frame_index,
                xyz_world=np.zeros((0, 3), dtype=np.float32),
                xyz_model=xyz_in,
                rgb_u8=rgb_in,
                in_bounds_mask=np.zeros((0,), dtype=bool),
                n_total=n_total,
                n_in_bounds=n_in,
                n_out_of_bounds=n_total - n_in,
                camera_index=None,
                uv=None,
                already_filtered=True,
            )
        return FramePointCloud(
            slot=slot,
            frame_index=frame_index,
            xyz_world=xyz_world,
            xyz_model=xyz_model,
            rgb_u8=rgb_u8,
            in_bounds_mask=in_bounds,
            n_total=n_total,
            n_in_bounds=n_in,
            n_out_of_bounds=n_total - n_in,
            camera_index=cam_idx,
            uv=uv,
            already_filtered=False,
        )

    def available_camera_indices(self, slot: int) -> list[int]:
        """Return ascending camera indices available at ``slot`` without reading image payloads."""
        slot, _ = self._resolve_slot(slot)
        if not self.has_images:
            return []
        avail = self._avail_mask[slot]
        return [v for v in range(self.n_cameras) if bool(avail[v])]

    def read_raw_render_view(self, slot: int, cam_index: int) -> RawRenderViewPayload:
        """Read compressed raw PNG/depth payloads for one ``(slot, cam_index)`` under ``_io_lock``."""
        slot, _ = self._resolve_slot(slot)
        v = int(cam_index)
        if not self.has_images:
            raise EpisodeAccessError(f"{self.path}: episode contains no render images.")
        if v < 0 or v >= self.n_cameras:
            raise EpisodeAccessError(f"{self.path}: cam_index={v} out of range [0, {self.n_cameras}).")
        if not bool(self._avail_mask[slot, v]):
            raise EpisodeAccessError(f"{self.path}: camera {v} is not marked available at slot {slot}.")
        with self._io_lock:
            tight_xyxy = (
                np.asarray(self._file["images/tight_crop_xyxy"][slot, v], dtype=np.int32)
                if self._has_tight_crop
                else None
            )
            obj_png = np.asarray(self._file["images/object_png"][slot, v], dtype=np.uint8) if self._has_obj_png else None
            ignore_png = (
                np.asarray(self._file["images/ignore_png"][slot, v], dtype=np.uint8) if self._has_ignore_png else None
            )
            rgb_png = np.asarray(self._file["images/rgb_png"][slot, v], dtype=np.uint8) if self._has_rgb_images else None
            depth_png = (
                np.asarray(self._file["images/depth_png"][slot, v], dtype=np.uint8) if self._has_depth_png else None
            )
            depth_m_raw = (
                np.asarray(self._file["images/depth_m"][slot, v], dtype=np.float32)
                if (not self._has_depth_png and self._has_depth_m)
                else None
            )
        return RawRenderViewPayload(
            slot=slot,
            cam_index=v,
            obj_png=obj_png,
            ignore_png=ignore_png,
            rgb_png=rgb_png,
            depth_png=depth_png,
            depth_m_raw=depth_m_raw,
            tight_xyxy=tight_xyxy,
        )

    def decode_raw_render_view(self, raw: RawRenderViewPayload) -> RenderView:
        """Decode one ``RawRenderViewPayload`` into a ``RenderView`` (pure CPU, thread-safe)."""
        assert self.crop_xyxy is not None and self._k_crops is not None
        v = int(raw.cam_index)
        crop = self.crop_xyxy[v]
        x0, y0, x1, y1 = (int(c) for c in crop)
        full_h, full_w = int(self.image_size_hw[v, 0]), int(self.image_size_hw[v, 1])
        K_crop, wc, hc = self._k_crops[v]

        ignore_crop: np.ndarray | None = None
        if raw.ignore_png is not None:
            if raw.ignore_png.size > 0:
                ign_full = _decode_png_mask(raw.ignore_png, (full_h, full_w))
                ignore_crop = np.ascontiguousarray(ign_full[y0:y1, x0:x1])
            else:
                ignore_crop = np.zeros((hc, wc), dtype=bool)

        if raw.tight_xyxy is not None:
            rgb01, depth_m, obj_mask = decode_tight_crop_arrays(
                crop_hw=(hc, wc),
                tight_xyxy=raw.tight_xyxy,
                depth_png=raw.depth_png,
                obj_png=raw.obj_png,
                rgb_png=raw.rgb_png,
                depth_unit_m=self._depth_unit_m,
            )
            if ignore_crop is not None:
                excluded = ignore_crop & (~obj_mask) if obj_mask is not None else ignore_crop
                valid_mask = ~excluded
            else:
                valid_mask = np.ones((hc, wc), dtype=bool)
            if depth_m is not None:
                invalid = (~np.isfinite(depth_m)) | (depth_m <= 0.0) | (~valid_mask)
                depth_m[invalid] = 0.0
        else:
            obj_mask = _decode_png_mask(raw.obj_png, (hc, wc)) if raw.obj_png is not None else None
            # Section 4.5: object mask takes precedence over qualified exclusion mask.
            if ignore_crop is not None:
                excluded = ignore_crop & (~obj_mask) if obj_mask is not None else ignore_crop
                valid_mask = ~excluded
            else:
                valid_mask = np.ones((hc, wc), dtype=bool)

            rgb01 = _decode_png_rgb01(raw.rgb_png, (hc, wc)) if raw.rgb_png is not None else None
            depth_m = None
            if raw.depth_png is not None:
                depth_m = _decode_png_depth_m(raw.depth_png, (hc, wc), depth_unit_m=self._depth_unit_m)
                invalid = (~np.isfinite(depth_m)) | (depth_m <= 0.0) | (~valid_mask)
                depth_m[invalid] = 0.0
            elif raw.depth_m_raw is not None:
                if raw.depth_m_raw.size == 0:
                    depth_m = np.zeros((hc, wc), dtype=np.float32)
                else:
                    if raw.depth_m_raw.size != hc * wc:
                        raise EpisodeAccessError(
                            f"{self.path}: depth_m size {raw.depth_m_raw.size} != crop area {hc * wc} "
                            f"at slot={raw.slot}, cam={v}."
                        )
                    depth_m = raw.depth_m_raw.reshape(hc, wc).copy()
                    invalid = (~np.isfinite(depth_m)) | (depth_m <= 0.0) | (~valid_mask)
                    depth_m[invalid] = 0.0

        return RenderView(
            cam_index=v,
            name=self.camera_names[v],
            K_crop=K_crop.copy(),
            K_full=self.K_full[v].astype(np.float32),
            viewmat_model=self.camera_T_model[v].astype(np.float32),
            crop_xyxy=crop.astype(np.int32),
            image_size_hw=(full_h, full_w),
            height=hc,
            width=wc,
            rgb01=rgb01,
            depth_m=depth_m,
            object_mask=obj_mask,
            valid_mask=valid_mask,
            ignore_mask=ignore_crop,
        )

    def read_frame_render_views(
        self,
        slot: int,
        *,
        camera_indices: Sequence[int] | None = None,
    ) -> list[RenderView]:
        """Read calibrated cropped render views for one admitted frame (all available or a chosen subset)."""
        slot, _ = self._resolve_slot(slot)
        if not self.has_images:
            return []
        cams = self.available_camera_indices(slot) if camera_indices is None else [int(v) for v in camera_indices]
        views: list[RenderView] = []
        for v in cams:
            if not bool(self._avail_mask[slot, v]):
                continue
            raw = self.read_raw_render_view(slot, v)
            views.append(self.decode_raw_render_view(raw))
        return views

    def read_controller(self) -> ControllerData | None:
        """Read the prescribed controller stream (optional for reconstruction-only files)."""
        with self._io_lock:
            if "controller" not in self._file:
                return None
            grp = self._file["controller"]
            frame_index = np.asarray(grp["frame_index"][:], dtype=np.int64)
            gripper = np.asarray(grp["gripper"][:], dtype=np.float32)
            pose_kind = _decode_str(grp["pose_kind"][()])
            arm_id = _decode_str_array(grp["arm_id"][:])
            time_ns = np.asarray(grp["time_ns"][:], dtype=np.int64) if "time_ns" in grp else None
            full_gripper = np.asarray(grp["full_gripper"][:], dtype=np.float32) if "full_gripper" in grp else None
        return ControllerData(
            frame_index=frame_index,
            gripper=gripper,
            pose_kind=pose_kind,
            arm_id=arm_id,
            time_ns=time_ns,
            full_gripper=full_gripper,
        )

    def gripper_at_admitted_frames(self) -> tuple[np.ndarray | None, ControllerData | None]:
        """Align controller gripper poses to ``frames/index`` (shape ``[T, A, 5, 3]``)."""
        ctrl = self.read_controller()
        if ctrl is None:
            return None, None
        lookup = {int(f): i for i, f in enumerate(ctrl.frame_index)}
        missing = [int(f) for f in self.frame_indices if int(f) not in lookup]
        if missing:
            raise EpisodeAccessError(
                f"{self.path}: controller/frame_index is missing admitted observation indices (first 5: {missing[:5]})."
            )
        rows = [lookup[int(f)] for f in self.frame_indices]
        return ctrl.gripper[rows].astype(np.float32), ctrl
