"""Object-only dynamics segment selection, action conversion, and seeded dataset wrapper.

Builds exact ``deform360.data.SegmentDataset`` HDF5 files from Task 8 latent files
and full prescribed gripper trajectories, reusing ``deform360.prepare`` for
Deform360 recordings and applying the Section 4.8 ``lab_pad`` descriptor for lab
robot sessions.

Contract Update 2:
  The default closed-gripper erosion order (``erosion_order="released"``) estimates
  opening levels on the complete prescribed robot stream, indexes the closed mask by
  the admitted aligned raw indices, erodes once with 7 ones and zero borders, splits
  on index and raw-index discontinuities, and keeps runs of length >= 30 with no
  episode exceptions (22 eligible Deform360 evaluation prefixes, 1,932 states, 1,712
  starts). ``erosion_order="full_stream"`` (erode the complete stream first, then
  intersect with admitted indices: 23 prefixes, 2,067 states) is retained as a
  labelled option (off by default) and for preserving pre-clipped development spans.

Contract Update 6:
  ``SeededSegmentDataset`` wraps ``deform360.data.SegmentDataset`` without modifying
  any released file to provide deterministic seeded window sampling and draw logging.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable, Sequence

import h5py
import numpy as np
from scipy.ndimage import binary_erosion
import torch
from torch.utils.data import Dataset

from deform360.data import MAX_STRIDE, SegmentDataset, with_stride
from deform360.prepare import (
    CONTACT_OFFSET,
    EDGE_FRAMES,
    MIN_FRAMES,
    MIN_GAP,
    Y_UP_TO_Z_UP,
    closed_frames,
    gripper_actions,
    opening_levels,
    robot_actions,
)

POSE_KIND_DEFORM360 = "deform360_raw"
POSE_KIND_LAB = "lab_pad"
VALID_POSE_KINDS = frozenset({POSE_KIND_DEFORM360, POSE_KIND_LAB})

EROSION_ORDER_RELEASED = "released"
EROSION_ORDER_FULL_STREAM = "full_stream"
VALID_EROSION_ORDERS = frozenset({EROSION_ORDER_RELEASED, EROSION_ORDER_FULL_STREAM})

TRAINING_ROLES = frozenset({"development_train", "evaluation_fit"})
FORBIDDEN_TRAINING_ROLES = frozenset(
    {"development_reference", "forecast_seed", "development_reconstruction"}
)
DEFAULT_SEQ_LEN = 11


@dataclass(frozen=True)
class SegmentSpan:
    """One contiguous accepted run inside an episode's admitted frame array."""

    start_pos: int
    stop_pos: int
    raw_start: int
    raw_stop: int  # exclusive: raw_frame[stop_pos - 1] + 1
    length: int


@dataclass(frozen=True)
class SegmentationResult:
    """Closed-gripper segmentation summary for one episode."""

    pose_kind: str
    erosion_order: str
    case_id: str | None
    opening_detector_defined: bool
    strict_segments: tuple[SegmentSpan, ...]
    effective_segments: tuple[SegmentSpan, ...]
    strict_frames: int
    effective_frames: int
    strict_starts: int
    effective_starts: int
    exception_applied: str | None


@dataclass(frozen=True)
class WindowDrawRecord:
    """Logged random window selection draw from ``SeededSegmentDataset``."""

    sample_index: int
    epoch: int
    file_index: int
    base_start: int
    stride: int
    start: int
    ref: int
    enc: int
    seq_len: int
    train: bool


def _decode_attr(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    return str(value)


def require_training_role(h5_file: h5py.File, *, context: str = "training segment assembly") -> str:
    """Enforce role guard on an open HDF5 handle before reading any array datasets."""
    if "role" not in h5_file.attrs:
        raise ValueError(
            f"Missing required 'role' attribute in {h5_file.filename} during {context}."
        )
    role = _decode_attr(h5_file.attrs["role"])
    if role not in TRAINING_ROLES:
        raise ValueError(
            f"Refused role {role!r} in {h5_file.filename} before reading arrays during {context}; "
            f"allowed roles are {sorted(TRAINING_ROLES)}."
        )
    return role


def _check_proper_rigid_transform(transform: np.ndarray, *, name: str = "model_T_world") -> np.ndarray:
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
        raise ValueError(f"{name} rotation block must be proper (det=+1), got det={det:.6f}.")
    return T


def normalize_gripper_array(gripper: np.ndarray) -> np.ndarray:
    """Normalize gripper poses to float32 shape (T, A, 5, 3) with A in {1, 2}."""
    arr = np.asarray(gripper, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[1:] == (5, 3):
        arr = arr[:, None, :, :]
    if arr.ndim != 4 or arr.shape[2:] != (5, 3) or arr.shape[1] not in (1, 2):
        raise ValueError(
            f"Expected gripper array of shape (T, 1|2, 5, 3) or (T, 5, 3), got {arr.shape}."
        )
    return arr


def deform360_actions(
    gripper: np.ndarray, *, model_T_world: np.ndarray | None = None
) -> np.ndarray:
    """Convert Deform360 native poses (T, A, 5, 3) to (T, 22) simulator actions via ``gripper_actions``."""
    g = normalize_gripper_array(gripper)
    if model_T_world is not None:
        T = _check_proper_rigid_transform(model_T_world)
        if not np.allclose(T[:3, :3], Y_UP_TO_Z_UP, atol=1e-5) or not np.allclose(
            T[:3, 3], np.zeros(3), atol=1e-6
        ):
            raise ValueError(
                "deform360_raw requires model_T_world equal to Y_UP_TO_Z_UP with zero translation; "
                "refusing to apply an alternate transform or double-rotate."
            )
    return gripper_actions(g)


def lab_pad_actions(
    gripper: np.ndarray, *, model_T_world: np.ndarray | None = None
) -> np.ndarray:
    """Convert Section 4.8 ``lab_pad`` poses (T, A, 5, 3) to (T, 22) simulator actions.

    Applies ``model_T_world`` once to pad center midpoint (row 0) and tool rotation (rows 1:4),
    copies the opening in meters (row 4, col 0), and sets arm presence flags (cols 20, 21).
    Never applies Deform360's Y-up rotation or 17 cm fingertip offset.
    """
    g = normalize_gripper_array(gripper)
    if not np.isfinite(g).all():
        raise ValueError("lab_pad gripper array contains non-finite values.")
    if (g[:, :, 4, 0] < 0.0).any():
        raise ValueError(
            "lab_pad opening must be non-negative in meters (Section 4.8 clamps negative nominal gaps to zero)."
        )
    T = np.eye(4, dtype=np.float64) if model_T_world is None else _check_proper_rigid_transform(model_T_world)
    R = T[:3, :3]
    t = T[:3, 3]
    act = np.zeros((len(g), 22), dtype=np.float32)
    for arm in range(g.shape[1]):
        pos_m = g[:, arm, 0].astype(np.float64) @ R.T + t
        rot_m = R[None, :, :] @ g[:, arm, 1:4].astype(np.float64)
        act[:, arm * 10 : arm * 10 + 3] = pos_m.astype(np.float32)
        act[:, arm * 10 + 3 : arm * 10 + 9] = rot_m[:, :2, :].reshape(-1, 6).astype(np.float32)
        act[:, arm * 10 + 9] = g[:, arm, 4, 0]
        act[:, 20 + arm] = 1.0
    return act


def gripper_to_actions(
    gripper: np.ndarray, *, pose_kind: str, model_T_world: np.ndarray | None = None
) -> np.ndarray:
    """Convert source-specific gripper array (T, A, 5, 3) to the 22-column dynamics action vector."""
    if pose_kind == POSE_KIND_DEFORM360:
        return deform360_actions(gripper, model_T_world=model_T_world)
    if pose_kind == POSE_KIND_LAB:
        return lab_pad_actions(gripper, model_T_world=model_T_world)
    raise ValueError(f"Unsupported pose_kind {pose_kind!r}; expected one of {sorted(VALID_POSE_KINDS)}.")


def _split_contiguous_spans(valid_mask: np.ndarray, raw_frame: np.ndarray) -> list[SegmentSpan]:
    """Split True entries of ``valid_mask`` at index or raw-frame gaps."""
    ids = np.flatnonzero(valid_mask)
    if len(ids) == 0:
        return []
    breaks = np.flatnonzero((np.diff(ids) != 1) | (np.diff(raw_frame[ids]) != 1)) + 1
    spans: list[SegmentSpan] = []
    for seg in np.split(ids, breaks):
        if len(seg) == 0:
            continue
        start_pos = int(seg[0])
        stop_pos = int(seg[-1]) + 1
        raw_start = int(raw_frame[start_pos])
        raw_stop = int(raw_frame[stop_pos - 1]) + 1
        spans.append(
            SegmentSpan(
                start_pos=start_pos,
                stop_pos=stop_pos,
                raw_start=raw_start,
                raw_stop=raw_stop,
                length=stop_pos - start_pos,
            )
        )
    return spans


def _count_starts(spans: Sequence[SegmentSpan], seq_len: int = DEFAULT_SEQ_LEN) -> int:
    return int(sum(max(0, s.length - seq_len + 1) for s in spans))


def select_closed_segments(
    raw_frame: np.ndarray,
    *,
    pose_kind: str,
    full_gripper: np.ndarray | None = None,
    admitted_gripper: np.ndarray | None = None,
    case_id: str | None = None,
    erosion_order: str = EROSION_ORDER_RELEASED,
    allow_lab_sustained_grasp: bool = True,
    min_frames: int = MIN_FRAMES,
    edge_frames: int = EDGE_FRAMES,
    seq_len: int = DEFAULT_SEQ_LEN,
) -> SegmentationResult:
    """Select closed-gripper training runs under Contract Update 2.

    For ``deform360_raw``, ``full_gripper`` covering aligned indices ``0..L-1`` is required
    so opening levels are always estimated on the complete prescribed robot stream:
    - ``erosion_order="released"`` (default): index ``closed[raw_frame]``, erode once with
      7 ones and zero border, split on index and raw-frame discontinuities, keep runs >= 30.
      No episode exceptions (22 evaluation prefixes, 1,932 states, 1,712 starts).
    - ``erosion_order="full_stream"`` (labelled option, off by default): erode ``closed``
      once on the full stream first, then index ``[raw_frame]``, split, and keep runs >= 30
      (23 evaluation prefixes, 2,067 states, 1,837 starts). Also used to preserve a
      pre-clipped development span without eroding it a second time.

    For ``lab_pad``, reports the strict two-level detector result first; when ``closed_frames``
    is undefined on sustained grasps and ``allow_lab_sustained_grasp`` is True, keeps
    contiguous finite runs of length ``>= min_frames``.
    """
    if pose_kind not in VALID_POSE_KINDS:
        raise ValueError(f"Unsupported pose_kind {pose_kind!r}.")
    if erosion_order not in VALID_EROSION_ORDERS:
        raise ValueError(
            f"Unsupported erosion_order {erosion_order!r}; expected one of {sorted(VALID_EROSION_ORDERS)}."
        )

    raw = np.asarray(raw_frame, dtype=np.int64)
    if raw.ndim != 1 or len(raw) == 0:
        raise ValueError("raw_frame must be a non-empty 1D int64 array.")
    if len(raw) > 1 and np.any(np.diff(raw) <= 0):
        raise ValueError("raw_frame must be strictly increasing.")

    kernel = np.ones(2 * edge_frames + 1, dtype=bool)
    exception_applied: str | None = None

    if pose_kind == POSE_KIND_DEFORM360:
        if full_gripper is None:
            raise ValueError(
                "full_gripper covering the complete prescribed Deform360 action timeline is required "
                "for deform360_raw segmentation."
            )
        full_g = normalize_gripper_array(full_gripper)
        if int(raw[0]) < 0 or int(raw[-1]) >= len(full_g):
            raise ValueError(
                f"raw_frame range [{int(raw[0])}, {int(raw[-1])}] exceeds full_gripper length {len(full_g)}."
            )
        closed = closed_frames(full_g)
        detector_defined = closed is not None
        if closed is not None:
            if erosion_order == EROSION_ORDER_RELEASED:
                valid_admitted = binary_erosion(closed[raw], structure=kernel, border_value=0)
            else:
                valid_admitted = binary_erosion(closed, structure=kernel, border_value=0)[raw]
            strict_spans = [
                s for s in _split_contiguous_spans(valid_admitted, raw) if s.length >= min_frames
            ]
        else:
            strict_spans = []
        effective_spans = list(strict_spans)
    else:
        # lab_pad: sustained grasps often have no alternating open/closed levels.
        if full_gripper is not None:
            full_g = normalize_gripper_array(full_gripper)
            if int(raw[0]) >= 0 and int(raw[-1]) < len(full_g):
                closed_full = closed_frames(full_g)
                detector_defined = closed_full is not None
                if closed_full is not None:
                    if erosion_order == EROSION_ORDER_RELEASED:
                        valid_admitted = binary_erosion(closed_full[raw], structure=kernel, border_value=0)
                    else:
                        valid_admitted = binary_erosion(closed_full, structure=kernel, border_value=0)[raw]
                    strict_spans = [
                        s for s in _split_contiguous_spans(valid_admitted, raw) if s.length >= min_frames
                    ]
                else:
                    strict_spans = []
                admitted_g = full_g[raw]
            else:
                if admitted_gripper is None:
                    raise ValueError(
                        "lab_pad raw_frame indices fall outside full_gripper and admitted_gripper was not provided."
                    )
                admitted_g = normalize_gripper_array(admitted_gripper)
                closed_full = closed_frames(full_g)
                detector_defined = closed_full is not None
                strict_spans = []
        else:
            if admitted_gripper is None:
                raise ValueError("lab_pad segmentation requires either full_gripper or admitted_gripper.")
            admitted_g = normalize_gripper_array(admitted_gripper)
            if len(admitted_g) != len(raw):
                raise ValueError(
                    f"admitted_gripper length {len(admitted_g)} does not match raw_frame length {len(raw)}."
                )
            closed_adm = closed_frames(admitted_g)
            detector_defined = closed_adm is not None
            if closed_adm is not None:
                eroded_adm = binary_erosion(closed_adm, structure=kernel, border_value=0)
                strict_spans = [
                    s for s in _split_contiguous_spans(eroded_adm, raw) if s.length >= min_frames
                ]
            else:
                strict_spans = []

        effective_spans = list(strict_spans)
        if allow_lab_sustained_grasp and not detector_defined and not strict_spans:
            finite_mask = np.isfinite(admitted_g).all(axis=(1, 2, 3)) & (admitted_g[:, :, 4, 0] >= 0.0).all(axis=1)
            fallback_runs = [s for s in _split_contiguous_spans(finite_mask, raw) if s.length >= min_frames]
            if fallback_runs:
                effective_spans = fallback_runs
                exception_applied = "lab_sustained_grasp_fallback"

    strict_t = tuple(strict_spans)
    eff_t = tuple(effective_spans)
    return SegmentationResult(
        pose_kind=pose_kind,
        erosion_order=erosion_order,
        case_id=case_id,
        opening_detector_defined=detector_defined,
        strict_segments=strict_t,
        effective_segments=eff_t,
        strict_frames=int(sum(s.length for s in strict_t)),
        effective_frames=int(sum(s.length for s in eff_t)),
        strict_starts=_count_starts(strict_t, seq_len=seq_len),
        effective_starts=_count_starts(eff_t, seq_len=seq_len),
        exception_applied=exception_applied,
    )


def _resolve_full_gripper_for_latent_file(
    h5_file: h5py.File,
    *,
    pose_kind: str,
    uuid: str,
    raw_root: Path | None = None,
    episode_path: Path | None = None,
) -> np.ndarray | None:
    if "full_gripper" in h5_file:
        return normalize_gripper_array(h5_file["full_gripper"][:])
    if episode_path is not None:
        with h5py.File(episode_path, "r") as ef:
            if "controller/full_gripper" in ef:
                return normalize_gripper_array(ef["controller/full_gripper"][:])
    if pose_kind == POSE_KIND_DEFORM360 and raw_root is not None:
        return robot_actions(raw_root, uuid)
    return None


def write_segments_from_latents(
    latent_paths: Iterable[Path | str],
    out_dir: Path | str,
    *,
    raw_root: Path | str | None = None,
    episode_paths: dict[str, Path | str] | None = None,
    erosion_order: str = EROSION_ORDER_RELEASED,
    allow_lab_sustained_grasp: bool = True,
    min_frames: int = MIN_FRAMES,
    edge_frames: int = EDGE_FRAMES,
    seq_len: int = DEFAULT_SEQ_LEN,
) -> dict:
    """Convert Task 8 latent files into exact ``SegmentDataset`` HDF5 segment files.

    Checks every file's ``role`` attribute before reading any array datasets, refusing
    ``development_reference`` and any non-training role. Writes ``segment_XXXXX.h5`` files
    and ``summary.json`` recording segment/frame/start counts and ``erosion_order``.
    """
    if erosion_order not in VALID_EROSION_ORDERS:
        raise ValueError(
            f"Unsupported erosion_order {erosion_order!r}; expected one of {sorted(VALID_EROSION_ORDERS)}."
        )
    paths = [Path(p) for p in latent_paths]
    if not paths:
        raise ValueError("No latent HDF5 files supplied.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_root_p = None if raw_root is None else Path(raw_root)
    ep_map = {} if episode_paths is None else {k: Path(v) for k, v in episode_paths.items()}

    # Fail closed on role across all inputs before reading any arrays or writing outputs.
    for fp in paths:
        with h5py.File(fp, "r") as f:
            require_training_role(f, context="training segment assembly")

    seg_idx = 0
    total_strict_segments = 0
    total_strict_frames = 0
    total_strict_starts = 0
    total_effective_segments = 0
    total_effective_frames = 0
    total_effective_starts = 0
    records = []

    for fp in paths:
        with h5py.File(fp, "r") as f:
            role = require_training_role(f, context="training segment assembly")
            uuid = _decode_attr(f.attrs["uuid"])
            pose_kind = _decode_attr(f.attrs["pose_kind"])
            case_id = _decode_attr(f.attrs["case_id"]) if "case_id" in f.attrs and str(f.attrs["case_id"]) else None
            data_source = _decode_attr(f.attrs["source"]) if "source" in f.attrs else (
                "deform360" if pose_kind == POSE_KIND_DEFORM360 else "inlab_robot"
            )
            model_T_world = f["model_T_world"][:] if "model_T_world" in f else None

            raw_frame = np.asarray(f["raw_frame"][:], dtype=np.int64)
            admitted_gripper = normalize_gripper_array(f["gripper"][:])
            if len(admitted_gripper) != len(raw_frame):
                raise ValueError(
                    f"In {fp}: gripper length {len(admitted_gripper)} != raw_frame length {len(raw_frame)}."
                )

            ep_path = ep_map.get(uuid) or ep_map.get(str(fp))
            full_gripper = _resolve_full_gripper_for_latent_file(
                f,
                pose_kind=pose_kind,
                uuid=uuid,
                raw_root=raw_root_p,
                episode_path=ep_path,
            )

            seg_res = select_closed_segments(
                raw_frame,
                pose_kind=pose_kind,
                full_gripper=full_gripper,
                admitted_gripper=admitted_gripper,
                case_id=case_id,
                erosion_order=erosion_order,
                allow_lab_sustained_grasp=allow_lab_sustained_grasp,
                min_frames=min_frames,
                edge_frames=edge_frames,
                seq_len=seq_len,
            )

            actions_22 = gripper_to_actions(
                admitted_gripper, pose_kind=pose_kind, model_T_world=model_T_world
            )

            written_files: list[str] = []
            for span in seg_res.effective_segments:
                b, e = span.start_pos, span.stop_pos
                z_slice = f["z"][b:e]
                if z_slice.ndim == 5:
                    z_slice = z_slice[:, None]
                z_slice = np.asarray(z_slice, dtype=np.float16)
                obj_occ_slice = np.asarray(f["obj_occ"][b:e], dtype=np.uint8)
                seg_path = out / f"segment_{seg_idx:05d}.h5"
                with h5py.File(seg_path, "w") as g:
                    g.create_dataset(
                        "z",
                        data=z_slice,
                        dtype=np.float16,
                        chunks=(1,) + z_slice.shape[1:],
                    )
                    g.create_dataset("action", data=actions_22[b:e].astype(np.float32), dtype=np.float32)
                    g.create_dataset("obj_occ", data=obj_occ_slice, dtype=np.uint8, compression="lzf")
                    g.create_dataset("raw_frame", data=raw_frame[b:e].astype(np.int64), dtype=np.int64)
                    g.attrs["uuid"] = uuid
                    g.attrs["source"] = str(fp)
                    g.attrs["role"] = role
                    g.attrs["pose_kind"] = pose_kind
                    g.attrs["data_source"] = data_source
                    g.attrs["erosion_order"] = erosion_order
                    if case_id is not None:
                        g.attrs["case_id"] = case_id
                    g.attrs["segment_rule"] = seg_res.exception_applied or erosion_order
                written_files.append(seg_path.name)
                seg_idx += 1

            total_strict_segments += len(seg_res.strict_segments)
            total_strict_frames += seg_res.strict_frames
            total_strict_starts += seg_res.strict_starts
            total_effective_segments += len(seg_res.effective_segments)
            total_effective_frames += seg_res.effective_frames
            total_effective_starts += seg_res.effective_starts
            records.append(
                {
                    "uuid": uuid,
                    "case_id": case_id,
                    "role": role,
                    "pose_kind": pose_kind,
                    "erosion_order": erosion_order,
                    "source": str(fp),
                    "opening_detector_defined": seg_res.opening_detector_defined,
                    "strict_segments": [asdict(s) for s in seg_res.strict_segments],
                    "effective_segments": [asdict(s) for s in seg_res.effective_segments],
                    "strict_frames": seg_res.strict_frames,
                    "effective_frames": seg_res.effective_frames,
                    "strict_starts": seg_res.strict_starts,
                    "effective_starts": seg_res.effective_starts,
                    "exception_applied": seg_res.exception_applied,
                    "written_files": written_files,
                }
            )

    summary = {
        "segments": total_effective_segments,
        "frames": total_effective_frames,
        "starts": total_effective_starts,
        "strict_segments": total_strict_segments,
        "strict_frames": total_strict_frames,
        "strict_starts": total_strict_starts,
        "erosion_order": erosion_order,
        "seq_len": seq_len,
        "min_frames": min_frames,
        "edge_frames": edge_frames,
        "allow_lab_sustained_grasp": allow_lab_sustained_grasp,
        "episodes": records,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _verify_segment_directory_roles(segment_dir: Path | str, *, context: str) -> list[Path]:
    folder = Path(segment_dir)
    files = sorted(folder.glob("*.h5"))
    if not files:
        raise ValueError(f"No segment *.h5 files found in {folder} during {context}.")
    for fp in files:
        with h5py.File(fp, "r") as f:
            if "role" in f.attrs:
                role = _decode_attr(f.attrs["role"])
                if role not in TRAINING_ROLES:
                    raise ValueError(
                        f"Refused segment file {fp} with role {role!r} before reading arrays during {context}."
                    )
    return files


class SeededSegmentDataset(Dataset):
    """Deterministic seeded wrapper around ``deform360.data.SegmentDataset`` (Contract Update 6).

    Preserves the exact sampling formulas of ``SegmentDataset.__getitem__`` without modifying
    ``deform360/data.py``, replaces ``default_rng(None)`` during training with a deterministic
    seed keyed by ``(seed, epoch, sample_index)``, and optionally records every drawn window.
    """

    def __init__(
        self,
        folder: Path | str,
        seq_len: int,
        action_mean: np.ndarray | None = None,
        action_std: np.ndarray | None = None,
        *,
        train: bool = True,
        seed: int = 0,
        record_draws: bool = True,
    ) -> None:
        _verify_segment_directory_roles(folder, context="seeded segment dataset initialization")
        self.inner = SegmentDataset(folder, seq_len, action_mean=action_mean, action_std=action_std, train=train)
        self.seed = int(seed)
        self.epoch = 0
        self.record_draws = bool(record_draws)
        self.draw_log: list[WindowDrawRecord] = []

    @property
    def files(self) -> list[Path]:
        return self.inner.files

    @property
    def index(self) -> list[tuple[int, int]]:
        return self.inner.index

    @property
    def seq_len(self) -> int:
        return int(self.inner.seq_len)

    @property
    def train(self) -> bool:
        return bool(self.inner.train)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.inner)

    def compute_action_norm_params(self) -> tuple[np.ndarray, np.ndarray]:
        return self.inner.compute_action_norm_params()

    def close(self) -> None:
        for h in self.inner.handles.values():
            h.close()
        self.inner.handles.clear()

    def _rng_for(self, i: int) -> np.random.Generator:
        if not self.inner.train:
            return np.random.default_rng(1200 + int(i))
        ss = np.random.SeedSequence([self.seed, self.epoch, int(i)])
        return np.random.default_rng(ss)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        ei, base = self.inner.index[i]
        if ei not in self.inner.handles:
            self.inner.handles[ei] = h5py.File(self.inner.files[ei], "r")
        f = self.inner.handles[ei]
        T = len(f["z"])
        rng = self._rng_for(i)
        d = int(rng.integers(1, min(MAX_STRIDE, (T - 1) // (self.inner.seq_len - 1)) + 1)) if self.inner.train else 1
        s = int(rng.integers(0, T - (self.inner.seq_len - 1) * d)) if self.inner.train else base
        ix = s + np.arange(self.inner.seq_len) * d
        ref = int(rng.integers(0, s + 4 * d + 1))
        enc = int(rng.integers(f["z"].shape[1])) if self.inner.train else 0
        raw = f["action"][:]
        act, anchor_act = with_stride(raw[ix], d), with_stride(raw[[ref]], 1)
        if self.inner.action_mean is not None:
            act = (act - self.inner.action_mean) / self.inner.action_std
            anchor_act = (anchor_act - self.inner.action_mean) / self.inner.action_std
        if self.record_draws:
            self.draw_log.append(
                WindowDrawRecord(
                    sample_index=int(i),
                    epoch=self.epoch,
                    file_index=int(ei),
                    base_start=int(base),
                    stride=d,
                    start=s,
                    ref=ref,
                    enc=enc,
                    seq_len=int(self.inner.seq_len),
                    train=bool(self.inner.train),
                )
            )
        return dict(
            z_seq=torch.from_numpy(np.stack([f["z"][t, enc] for t in ix]).astype(np.float32)),
            actions=torch.from_numpy(act),
            anchor=torch.from_numpy(f["z"][ref, enc].astype(np.float32)[None]),
            anchor_action=torch.from_numpy(anchor_act),
            obj_occ=torch.from_numpy(f["obj_occ"][ix].astype(np.float32)),
        )

    def write_draw_log_tsv(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = ["sample_index\tepoch\tfile_index\tbase_start\tstride\tstart\tref\tenc\tseq_len\ttrain"]
        for r in self.draw_log:
            lines.append(
                f"{r.sample_index}\t{r.epoch}\t{r.file_index}\t{r.base_start}\t{r.stride}\t"
                f"{r.start}\t{r.ref}\t{r.enc}\t{r.seq_len}\t{r.train}"
            )
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out


def compute_action_norm_from_segments(
    segment_dir: Path | str, *, seq_len: int = DEFAULT_SEQ_LEN
) -> tuple[np.ndarray, np.ndarray]:
    """Compute released action normalization from a training segment directory only.

    Rejects any segment file tagged with ``development_reference`` or another non-training role
    before reading datasets, then delegates to ``SegmentDataset.compute_action_norm_params()``.
    """
    _verify_segment_directory_roles(segment_dir, context="action normalization estimation")
    ds = SegmentDataset(segment_dir, seq_len=seq_len, train=False)
    return ds.compute_action_norm_params()


def verify_segment_batches(
    train_dir: Path | str,
    val_dir: Path | str | None = None,
    *,
    seq_len: int = DEFAULT_SEQ_LEN,
    batch_size: int = 8,
) -> dict[str, int]:
    """Verify train (and optional val) segment directories form at least one complete batch.

    ``deform360/train.py`` constructs ``DataLoader(..., drop_last=True)`` for both train and
    validation; fewer than ``batch_size`` valid sequence starts produces zero batches.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    _verify_segment_directory_roles(train_dir, context="train batch verification")
    train_ds = SegmentDataset(train_dir, seq_len=seq_len, train=True)
    n_train = len(train_ds)
    if n_train < batch_size:
        raise ValueError(
            f"Train segment directory {train_dir} has only {n_train} sequence starts "
            f"(seq_len={seq_len}), fewer than batch_size={batch_size} with drop_last=True."
        )
    result = {
        "train_segments": len(train_ds.files),
        "train_starts": n_train,
        "train_complete_batches": n_train // batch_size,
    }
    if val_dir is not None:
        _verify_segment_directory_roles(val_dir, context="validation batch verification")
        val_ds = SegmentDataset(val_dir, seq_len=seq_len, train=False)
        n_val = len(val_ds)
        if n_val < batch_size:
            raise ValueError(
                f"Validation segment directory {val_dir} has only {n_val} sequence starts "
                f"(seq_len={seq_len}), fewer than batch_size={batch_size} with drop_last=True."
            )
        result.update(
            {
                "val_segments": len(val_ds.files),
                "val_starts": n_val,
                "val_complete_batches": n_val // batch_size,
            }
        )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latents", required=True, help="Directory of Task 8 latent *.h5 files.")
    parser.add_argument("--out", required=True, help="Output directory for SegmentDataset *.h5 files.")
    parser.add_argument(
        "--raw",
        default=None,
        help="Optional Deform360 processed root (<raw>/<uuid>/robot/robot.npy) when full_gripper is not embedded.",
    )
    parser.add_argument(
        "--erosion-order",
        choices=sorted(VALID_EROSION_ORDERS),
        default=EROSION_ORDER_RELEASED,
        help="Closed-gripper erosion order: 'released' (default, index admitted then erode) or 'full_stream' (erode whole stream first).",
    )
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--batch-size", type=int, default=None, help="If set, verify at least one complete batch.")
    args = parser.parse_args(argv)

    latent_files = sorted(Path(args.latents).glob("*.h5"))
    summary = write_segments_from_latents(
        latent_files,
        args.out,
        raw_root=args.raw,
        erosion_order=args.erosion_order,
        seq_len=args.seq_len,
    )
    if args.batch_size is not None:
        verify_segment_batches(args.out, seq_len=args.seq_len, batch_size=args.batch_size)
    print(
        f"[segments] order={args.erosion_order} effective={summary['segments']} segments "
        f"({summary['frames']} frames, {summary['starts']} starts); "
        f"strict={summary['strict_segments']} segments ({summary['strict_frames']} frames, {summary['strict_starts']} starts)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
