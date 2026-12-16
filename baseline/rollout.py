"""Open-loop rollout, stationary control, decoded persistence, true-history diagnostic,
and final-stage checkpoint selection for the released Deform360 dynamics (``SpatialCoarse``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import h5py
import numpy as np
import torch

from baseline.prediction import (
    PredictionFrame,
    PredictionMetadata,
    STATUS_NONFINITE_LATENT,
    STATUS_OBSERVED_HISTORY,
    STATUS_VALID,
    filter_and_transform_gaussians,
    make_failed_frame,
    write_prediction,
)
from baseline.segments import (
    POSE_KIND_DEFORM360,
    POSE_KIND_LAB,
    gripper_to_actions,
    normalize_gripper_array,
)
from deform360.data import with_stride
from deform360.model import ACTION_DIM, BOUNDS, GRID, N_HISTORY, SpatialCoarse
from deform360.prepare import Y_UP_TO_Z_UP
from deform360.train import INFER_HIST_NOISE, step as dynamics_step

DEFAULT_AR_SCHEDULE = (1, 2, 3, 4, 5)
DEFAULT_AR_SCHEDULE_EPOCHS = (20, 40, 60, 80, 240)
ROLLING_OR_MIXED_CHECKPOINT_NAMES = frozenset({"best.pth", "latest.pth"})

CONTROL_RECORDED = "recorded"
CONTROL_STATIONARY = "stationary"
CONTROL_PERSISTENCE = "persistence"
CONTROL_TRUE_HISTORY = "true_history_recorded"

METHOD_OPEN_LOOP = "world_simulator_open_loop"
METHOD_STATIONARY = "world_simulator_stationary_control"
METHOD_PERSISTENCE = "world_simulator_decoded_persistence"
METHOD_TRUE_HISTORY = "world_simulator_true_history_diagnostic"

DecodeFn = Callable[[torch.Tensor], Mapping[str, object] | None]


@dataclass(frozen=True)
class ActionTraceRow:
    """Per-step causal record of history, anchor, reads, and target action."""

    step_index: int  # 1-based prediction step (1 corresponds to target s+5)
    target_frame: int
    anchor_frame: int
    history_frames: tuple[int, ...]
    history_sources: tuple[str, ...]
    read_observation_frames: tuple[int, ...]
    action_source_frame: int
    stride: int
    control_rule: str
    action_raw_22: tuple[float, ...]


@dataclass(frozen=True)
class RolloutResult:
    """Output of an open-loop, stationary-control, persistence, or true-history rollout."""

    frame_indices: np.ndarray  # int64 [U] covering [s, ..., e-1]
    latents: np.ndarray  # float32 [U, 8, 32, 32, 32] (NaN on failed steps)
    statuses: tuple[str, ...]  # length U
    trace: tuple[ActionTraceRow, ...]  # length U - 5
    control_rule: str
    method: str
    frames: tuple[PredictionFrame, ...] | None = None


@dataclass(frozen=True)
class CheckpointScore:
    """Validation record for one candidate dynamics checkpoint."""

    path: str
    epoch: int
    eval_horizon: int
    val_loss: float
    val_batches: int
    val_population_id: str = "default"
    is_rolling_or_mixed: bool = False


@dataclass(frozen=True)
class CheckpointSelectionResult:
    """Audit-ready outcome of final-stage checkpoint selection."""

    selected: CheckpointScore
    eligible: tuple[CheckpointScore, ...]
    rejected: tuple[tuple[str, str], ...]
    final_stage_start_epoch: int
    required_horizon: int


def _decode_attr(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    return str(value)


def _default_model_T_world(pose_kind: str) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if pose_kind == POSE_KIND_DEFORM360:
        T[:3, :3] = Y_UP_TO_Z_UP.astype(np.float64)
    return T


def bind_workspace(
    model: SpatialCoarse,
    workspace_min_m: Sequence[float],
    workspace_max_m: Sequence[float],
) -> SpatialCoarse:
    """Bind ``SpatialCoarse.lo`` and ``vs`` to a fixed workspace after loading weights."""
    lo = np.asarray(workspace_min_m, dtype=np.float32)
    hi = np.asarray(workspace_max_m, dtype=np.float32)
    if lo.shape != (3,) or hi.shape != (3,) or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError(f"Workspace bounds must be finite 3-vectors, got lo={lo}, hi={hi}.")
    if not (hi > lo).all():
        raise ValueError(f"Workspace maximum must exceed minimum on all axes: lo={lo}, hi={hi}.")
    lo_t = torch.from_numpy(lo).to(device=model.lo.device, dtype=model.lo.dtype)
    vs_t = torch.from_numpy((hi - lo) / float(GRID)).to(device=model.vs.device, dtype=model.vs.dtype)
    model.lo.copy_(lo_t)
    model.vs.copy_(vs_t)
    return model


def _validate_action_norm(action_mean: np.ndarray, action_std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(action_mean, dtype=np.float32)
    std = np.asarray(action_std, dtype=np.float32)
    if mean.shape != (ACTION_DIM,) or std.shape != (ACTION_DIM,):
        raise ValueError(
            f"action_mean and action_std must have shape ({ACTION_DIM},), got {mean.shape} and {std.shape}."
        )
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise ValueError("action_mean and action_std must be finite.")
    if not (std > 0.0).all():
        raise ValueError("action_std must be strictly positive.")
    return mean, std


def load_frozen_dynamics(
    checkpoint_path: Path | str | None = None,
    *,
    width: int = 176,
    action_mean: np.ndarray | None = None,
    action_std: np.ndarray | None = None,
    workspace_min_m: Sequence[float] | None = None,
    workspace_max_m: Sequence[float] | None = None,
    device: str | torch.device = "cuda",
) -> tuple[SpatialCoarse, np.ndarray, np.ndarray]:
    """Build or load a frozen ``SpatialCoarse`` model in eval mode with frozen normalization.

    Never enables gradients or optimizer state. Applies workspace binding after loading
    weights (Section 4.4).
    """
    dev = torch.device(device)
    ck = None
    if checkpoint_path is not None:
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if isinstance(ck, dict) and "args" in ck and isinstance(ck["args"], dict) and "width" in ck["args"]:
            width = int(ck["args"]["width"])
    model = SpatialCoarse(width=width).to(dev)
    if ck is not None:
        state_dict = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
        clean_sd = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(clean_sd)
        if action_mean is None and isinstance(ck, dict) and "action_mean" in ck:
            action_mean = np.asarray(ck["action_mean"], dtype=np.float32)
        if action_std is None and isinstance(ck, dict) and "action_std" in ck:
            action_std = np.asarray(ck["action_std"], dtype=np.float32)

    if action_mean is None:
        action_mean = np.zeros(ACTION_DIM, dtype=np.float32)
    if action_std is None:
        action_std = np.ones(ACTION_DIM, dtype=np.float32)
    mean, std = _validate_action_norm(action_mean, action_std)
    model.set_action_norm(mean, std)

    if workspace_min_m is not None or workspace_max_m is not None:
        if workspace_min_m is None or workspace_max_m is None:
            raise ValueError("Both workspace_min_m and workspace_max_m must be provided together.")
        bind_workspace(model, workspace_min_m, workspace_max_m)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, mean, std


def _extract_latent_variant(z: np.ndarray | torch.Tensor, *, variant: int = 0) -> np.ndarray:
    arr = z.detach().cpu().numpy() if hasattr(z, "detach") else np.asarray(z)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 6:
        if variant < 0 or variant >= arr.shape[1]:
            raise IndexError(f"Latent variant {variant} out of range for M={arr.shape[1]}.")
        arr = arr[:, variant]
    if arr.ndim != 5 or arr.shape[1:] != (8, GRID, GRID, GRID):
        raise ValueError(
            f"Expected latents of shape (T, 8, {GRID}, {GRID}, {GRID}) or (T, M, 8, {GRID}, {GRID}, {GRID}), "
            f"got {arr.shape}."
        )
    return arr


def _validate_seed_and_controls(
    seed_frame_indices: np.ndarray,
    controller_frame_indices: np.ndarray,
    controller_gripper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seed_idx = np.asarray(seed_frame_indices, dtype=np.int64)
    if seed_idx.ndim != 1 or len(seed_idx) != N_HISTORY:
        raise ValueError(
            f"A forecast seed must contain exactly {N_HISTORY} real states, got shape {seed_idx.shape}."
        )
    if not np.all(np.diff(seed_idx) == 1):
        raise ValueError(f"Seed frame indices must be strictly consecutive step 1, got {seed_idx.tolist()}.")

    ctrl_idx = np.asarray(controller_frame_indices, dtype=np.int64)
    if ctrl_idx.ndim != 1 or len(ctrl_idx) <= N_HISTORY:
        raise ValueError(
            f"Controller trajectory must cover the {N_HISTORY} seed frames plus at least one target "
            f"(length >= {N_HISTORY + 1}), got length {len(ctrl_idx)}."
        )
    if not np.all(np.diff(ctrl_idx) == 1):
        raise ValueError("Controller frame indices must be strictly consecutive step 1.")
    if not np.array_equal(ctrl_idx[:N_HISTORY], seed_idx):
        raise ValueError(
            f"Controller trajectory must start with the 5 seed frames {seed_idx.tolist()}, "
            f"got {ctrl_idx[:N_HISTORY].tolist()}."
        )

    grip = normalize_gripper_array(controller_gripper)
    if len(grip) != len(ctrl_idx):
        raise ValueError(
            f"controller_gripper length {len(grip)} != controller_frame_indices length {len(ctrl_idx)}."
        )
    return seed_idx, ctrl_idx, grip


def _decode_frame_from_latent(
    z_frame: torch.Tensor,
    *,
    frame_index: int,
    decode_fn: DecodeFn,
    model_T_world: np.ndarray,
    is_observed_history: bool,
    signed_rgb: bool,
) -> PredictionFrame:
    raw = decode_fn(z_frame)
    occ = None
    if isinstance(raw, Mapping) and "occupied_xyz" in raw:
        occ = raw["occupied_xyz"]
    return filter_and_transform_gaussians(
        raw,
        frame_index=frame_index,
        model_T_world=model_T_world,
        is_observed_history=is_observed_history,
        signed_rgb=signed_rgb,
        occupied_xyz_model=occ,
    )


def run_open_loop_rollout(
    *,
    seed_latents: np.ndarray | torch.Tensor,
    seed_frame_indices: np.ndarray,
    controller_frame_indices: np.ndarray,
    controller_gripper: np.ndarray,
    pose_kind: str,
    model: SpatialCoarse,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    model_T_world: np.ndarray | None = None,
    control_rule: str = CONTROL_RECORDED,
    decode_fn: DecodeFn | None = None,
    signed_rgb: bool = False,
    device: str | torch.device | None = None,
    bf16: bool = False,
    variant: int = 0,
) -> RolloutResult:
    """Run normal open-loop rollout (or stationary-control comparison) from a 5-frame seed.

    Accepts ONLY the five-frame seed, prescribed controls, frozen model, and frozen
    action statistics; has no reference-file argument and never reads observations beyond
    ``s+4``. Feeds back only predicted latents with unit stride, clean history, noise label
    ``0.02``, and fixed reference anchor at ``s``.
    """
    if control_rule not in (CONTROL_RECORDED, CONTROL_STATIONARY):
        raise ValueError(
            f"control_rule must be {CONTROL_RECORDED!r} or {CONTROL_STATIONARY!r}, got {control_rule!r}."
        )

    seed_idx, ctrl_idx, grip = _validate_seed_and_controls(
        seed_frame_indices, controller_frame_indices, controller_gripper
    )
    z_seed_np = _extract_latent_variant(seed_latents, variant=variant)
    if len(z_seed_np) != N_HISTORY:
        raise ValueError(f"Expected {N_HISTORY} seed latents, got {len(z_seed_np)}.")
    if not np.isfinite(z_seed_np).all():
        raise ValueError("Seed latents contain non-finite values.")

    mean, std = _validate_action_norm(action_mean, action_std)
    T_mw = _default_model_T_world(pose_kind) if model_T_world is None else np.asarray(model_T_world, dtype=np.float64)

    actions_22 = gripper_to_actions(grip, pose_kind=pose_kind, model_T_world=T_mw)
    if not np.isfinite(actions_22).all():
        raise ValueError("Converted prescribed actions contain non-finite values.")

    effective_actions_22 = actions_22.copy()
    if control_rule == CONTROL_STATIONARY:
        effective_actions_22[N_HISTORY:] = actions_22[N_HISTORY - 1]

    actions_23 = with_stride(effective_actions_22, 1)
    norm_act_np = ((actions_23 - mean) / std).astype(np.float32)

    dev = next(model.parameters()).device if device is None else torch.device(device)
    model.eval()
    model.set_action_norm(mean, std)

    use_autocast = bool(bf16 and dev.type == "cuda")
    U = len(ctrl_idx)
    out_latents = np.full((U, 8, GRID, GRID, GRID), np.nan, dtype=np.float32)
    out_latents[:N_HISTORY] = z_seed_np
    statuses: list[str] = [STATUS_OBSERVED_HISTORY] * N_HISTORY
    pred_frames: list[PredictionFrame] | None = [] if decode_fn is not None else None

    z_seed_t = torch.from_numpy(z_seed_np).to(dev)
    norm_act_t = torch.from_numpy(norm_act_np).to(dev)

    if decode_fn is not None and pred_frames is not None:
        for i in range(N_HISTORY):
            pred_frames.append(
                _decode_frame_from_latent(
                    z_seed_t[i],
                    frame_index=int(seed_idx[i]),
                    decode_fn=decode_fn,
                    model_T_world=T_mw,
                    is_observed_history=True,
                    signed_rgb=signed_rgb,
                )
            )

    anchor = z_seed_t[0:1].unsqueeze(0)  # (1, 1, 8, 32, 32, 32)
    anchor_action = norm_act_t[0:1].unsqueeze(0)  # (1, 1, 23)
    z_hist = z_seed_t.unsqueeze(0)  # (1, 5, 8, 32, 32, 32)
    a_hist = norm_act_t[:N_HISTORY].unsqueeze(0)  # (1, 5, 23)
    noise = torch.full((1, N_HISTORY), INFER_HIST_NOISE, device=dev, dtype=torch.float32)

    anchor_frame = int(seed_idx[0])
    hist_frames = [int(x) for x in seed_idx]
    hist_sources = ["observed"] * N_HISTORY
    trace: list[ActionTraceRow] = []
    failed = False

    with torch.no_grad():
        for k in range(N_HISTORY, U):
            target_frame = int(ctrl_idx[k])
            action_src_frame = int(seed_idx[-1]) if control_rule == CONTROL_STATIONARY else target_frame
            trace.append(
                ActionTraceRow(
                    step_index=k - N_HISTORY + 1,
                    target_frame=target_frame,
                    anchor_frame=anchor_frame,
                    history_frames=tuple(hist_frames),
                    history_sources=tuple(hist_sources),
                    read_observation_frames=(),
                    action_source_frame=action_src_frame,
                    stride=1,
                    control_rule=control_rule,
                    action_raw_22=tuple(float(v) for v in effective_actions_22[k]),
                )
            )

            if failed:
                statuses.append(STATUS_NONFINITE_LATENT)
                if pred_frames is not None:
                    pred_frames.append(make_failed_frame(target_frame, status=STATUS_NONFINITE_LATENT))
                hist_frames = hist_frames[1:] + [target_frame]
                hist_sources = hist_sources[1:] + ["failed"]
                continue

            a_target = norm_act_t[k : k + 1].unsqueeze(0)  # (1, 1, 23)
            actions_6 = torch.cat([a_hist, a_target], dim=1)  # (1, 6, 23)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
                z_pred = dynamics_step(model, z_hist, actions_6, anchor, anchor_action, noise)
            z_pred = z_pred.float()  # (1, 8, 32, 32, 32)

            if not bool(torch.isfinite(z_pred).all()):
                failed = True
                statuses.append(STATUS_NONFINITE_LATENT)
                if pred_frames is not None:
                    pred_frames.append(make_failed_frame(target_frame, status=STATUS_NONFINITE_LATENT))
                hist_frames = hist_frames[1:] + [target_frame]
                hist_sources = hist_sources[1:] + ["failed"]
                continue

            out_latents[k] = z_pred[0].detach().cpu().numpy()
            if decode_fn is not None and pred_frames is not None:
                fr = _decode_frame_from_latent(
                    z_pred[0],
                    frame_index=target_frame,
                    decode_fn=decode_fn,
                    model_T_world=T_mw,
                    is_observed_history=False,
                    signed_rgb=signed_rgb,
                )
                pred_frames.append(fr)
                statuses.append(fr.status)
            else:
                statuses.append(STATUS_VALID)

            z_hist = torch.cat([z_hist[:, 1:], z_pred.unsqueeze(1)], dim=1)
            a_hist = torch.cat([a_hist[:, 1:], a_target], dim=1)
            hist_frames = hist_frames[1:] + [target_frame]
            hist_sources = hist_sources[1:] + ["predicted"]

    method = METHOD_STATIONARY if control_rule == CONTROL_STATIONARY else METHOD_OPEN_LOOP
    return RolloutResult(
        frame_indices=ctrl_idx.copy(),
        latents=out_latents,
        statuses=tuple(statuses),
        trace=tuple(trace),
        control_rule=control_rule,
        method=method,
        frames=None if pred_frames is None else tuple(pred_frames),
    )


def run_decoded_persistence(
    *,
    seed_latents: np.ndarray | torch.Tensor,
    seed_frame_indices: np.ndarray,
    controller_frame_indices: np.ndarray,
    decode_fn: DecodeFn,
    pose_kind: str,
    model_T_world: np.ndarray | None = None,
    signed_rgb: bool = False,
    device: str | torch.device = "cpu",
    variant: int = 0,
) -> RolloutResult:
    """Hold the decoded object at state ``s+4`` still across all predicted endpoints ``[s+5, e)``."""
    seed_idx = np.asarray(seed_frame_indices, dtype=np.int64)
    ctrl_idx = np.asarray(controller_frame_indices, dtype=np.int64)
    if len(seed_idx) != N_HISTORY or not np.all(np.diff(seed_idx) == 1):
        raise ValueError(f"Persistence requires {N_HISTORY} consecutive seed frames.")
    if len(ctrl_idx) <= N_HISTORY or not np.all(np.diff(ctrl_idx) == 1) or not np.array_equal(
        ctrl_idx[:N_HISTORY], seed_idx
    ):
        raise ValueError("controller_frame_indices must start with the 5 seed frames and include >= 1 target.")

    z_seed_np = _extract_latent_variant(seed_latents, variant=variant)
    if len(z_seed_np) != N_HISTORY or not np.isfinite(z_seed_np).all():
        raise ValueError("Seed latents must have 5 finite frames.")

    T_mw = _default_model_T_world(pose_kind) if model_T_world is None else np.asarray(model_T_world, dtype=np.float64)
    dev = torch.device(device)
    z_seed_t = torch.from_numpy(z_seed_np).to(dev)

    U = len(ctrl_idx)
    out_latents = np.empty((U, 8, GRID, GRID, GRID), dtype=np.float32)
    out_latents[:N_HISTORY] = z_seed_np
    out_latents[N_HISTORY:] = z_seed_np[N_HISTORY - 1]

    frames: list[PredictionFrame] = []
    statuses: list[str] = []
    for i in range(N_HISTORY):
        fr = _decode_frame_from_latent(
            z_seed_t[i],
            frame_index=int(seed_idx[i]),
            decode_fn=decode_fn,
            model_T_world=T_mw,
            is_observed_history=True,
            signed_rgb=signed_rgb,
        )
        frames.append(fr)
        statuses.append(fr.status)

    held_src = frames[N_HISTORY - 1]
    held_status = STATUS_VALID if held_src.is_valid else held_src.status
    for k in range(N_HISTORY, U):
        target_frame = int(ctrl_idx[k])
        frames.append(
            PredictionFrame(
                index=target_frame,
                status=held_status,
                raw_count=held_src.raw_count,
                kept_count=held_src.kept_count,
                xyz=held_src.xyz.copy(),
                scale=held_src.scale.copy(),
                quaternion_wxyz=held_src.quaternion_wxyz.copy(),
                opacity=held_src.opacity.copy(),
                rgb=held_src.rgb.copy(),
                sh1=None if held_src.sh1 is None else held_src.sh1.copy(),
                occupied_xyz=None if held_src.occupied_xyz is None else held_src.occupied_xyz.copy(),
            )
        )
        statuses.append(held_status)

    return RolloutResult(
        frame_indices=ctrl_idx.copy(),
        latents=out_latents,
        statuses=tuple(statuses),
        trace=(),
        control_rule=CONTROL_PERSISTENCE,
        method=METHOD_PERSISTENCE,
        frames=tuple(frames),
    )


def require_development_reference_for_true_history(h5_file: h5py.File) -> str:
    """Allow ONLY ``development_reference`` files in ``--true-history``; refuse evaluation files."""
    if "role" not in h5_file.attrs:
        raise ValueError(
            f"Missing 'role' attribute in {h5_file.filename}; --true-history requires role='development_reference'."
        )
    role = _decode_attr(h5_file.attrs["role"])
    if role != "development_reference":
        raise ValueError(
            f"--true-history refused role {role!r} in {h5_file.filename} before reading arrays; "
            "only 'development_reference' is permitted (never evaluation files)."
        )
    case_id = _decode_attr(h5_file.attrs["case_id"]) if "case_id" in h5_file.attrs else ""
    if case_id.strip():
        raise ValueError(
            f"--true-history refused file {h5_file.filename} with evaluation case_id={case_id!r}."
        )
    return role


def run_true_history_rollout(
    *,
    reference_frame_indices: np.ndarray,
    read_reference_latent: Callable[[int], np.ndarray | torch.Tensor],
    controller_gripper: np.ndarray,
    pose_kind: str,
    model: SpatialCoarse,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    role: str,
    case_id: str = "",
    model_T_world: np.ndarray | None = None,
    decode_fn: DecodeFn | None = None,
    signed_rgb: bool = False,
    device: str | torch.device | None = None,
    bf16: bool = False,
) -> RolloutResult:
    """Flagged ``--true-history`` diagnostic restricted to ``development_reference``.

    For each target ``t_target = s + k`` (``k >= 5``), feeds the five REAL latents and actions
    ending at ``t_target - 1`` (i.e. ``[t_target - 5, ..., t_target - 1]``), the target action
    at ``t_target``, and the fixed reference anchor at ``s``. Observation ``t_target`` is NEVER
    read to predict ``t_target``; it first enters history when predicting ``t_target + 1``.
    """
    if role != "development_reference":
        raise ValueError(
            f"True-history diagnostic refused role {role!r} before reading any latents; "
            "only 'development_reference' is permitted."
        )
    if case_id.strip():
        raise ValueError(
            f"True-history diagnostic refused evaluation case_id={case_id!r} before reading any latents."
        )

    ref_idx = np.asarray(reference_frame_indices, dtype=np.int64)
    if ref_idx.ndim != 1 or len(ref_idx) <= N_HISTORY or not np.all(np.diff(ref_idx) == 1):
        raise ValueError(
            f"reference_frame_indices must be strictly consecutive step 1 with length >= {N_HISTORY + 1}."
        )
    grip = normalize_gripper_array(controller_gripper)
    if len(grip) != len(ref_idx):
        raise ValueError(
            f"controller_gripper length {len(grip)} != reference_frame_indices length {len(ref_idx)}."
        )

    mean, std = _validate_action_norm(action_mean, action_std)
    T_mw = _default_model_T_world(pose_kind) if model_T_world is None else np.asarray(model_T_world, dtype=np.float64)
    actions_22 = gripper_to_actions(grip, pose_kind=pose_kind, model_T_world=T_mw)
    actions_23 = with_stride(actions_22, 1)
    norm_act_np = ((actions_23 - mean) / std).astype(np.float32)

    dev = next(model.parameters()).device if device is None else torch.device(device)
    model.eval()
    model.set_action_norm(mean, std)
    use_autocast = bool(bf16 and dev.type == "cuda")

    U = len(ref_idx)
    out_latents = np.full((U, 8, GRID, GRID, GRID), np.nan, dtype=np.float32)
    statuses: list[str] = [STATUS_OBSERVED_HISTORY] * N_HISTORY
    pred_frames: list[PredictionFrame] | None = [] if decode_fn is not None else None

    cached_real: dict[int, torch.Tensor] = {}

    def _fetch_real_latent(pos: int) -> torch.Tensor:
        if pos not in cached_real:
            raw_z = read_reference_latent(pos)
            z_arr = raw_z.detach().cpu().numpy() if hasattr(raw_z, "detach") else np.asarray(raw_z)
            z_arr = np.asarray(z_arr, dtype=np.float32)
            if z_arr.shape != (8, GRID, GRID, GRID):
                raise ValueError(f"Expected single latent shape (8, 32, 32, 32), got {z_arr.shape}.")
            if not np.isfinite(z_arr).all():
                raise ValueError(f"Non-finite reference latent at local position {pos}.")
            cached_real[pos] = torch.from_numpy(z_arr).to(dev)
        return cached_real[pos]

    # Seed with real observations s .. s+4 only.
    for i in range(N_HISTORY):
        zi = _fetch_real_latent(i)
        out_latents[i] = zi.detach().cpu().numpy()
        if decode_fn is not None and pred_frames is not None:
            pred_frames.append(
                _decode_frame_from_latent(
                    zi,
                    frame_index=int(ref_idx[i]),
                    decode_fn=decode_fn,
                    model_T_world=T_mw,
                    is_observed_history=True,
                    signed_rgb=signed_rgb,
                )
            )

    norm_act_t = torch.from_numpy(norm_act_np).to(dev)
    anchor = cached_real[0].unsqueeze(0).unsqueeze(0)  # (1, 1, 8, 32, 32, 32)
    anchor_action = norm_act_t[0:1].unsqueeze(0)  # (1, 1, 23)
    noise = torch.full((1, N_HISTORY), INFER_HIST_NOISE, device=dev, dtype=torch.float32)
    anchor_frame = int(ref_idx[0])

    trace: list[ActionTraceRow] = []
    with torch.no_grad():
        for k in range(N_HISTORY, U):
            target_frame = int(ref_idx[k])
            hist_positions = list(range(k - N_HISTORY, k))
            newly_read: list[int] = []
            hist_tensors: list[torch.Tensor] = []
            for pos in hist_positions:
                if pos not in cached_real:
                    newly_read.append(int(ref_idx[pos]))
                hist_tensors.append(_fetch_real_latent(pos))

            z_hist = torch.stack(hist_tensors, dim=0).unsqueeze(0)  # (1, 5, 8, 32, 32, 32)
            actions_6 = norm_act_t[k - N_HISTORY : k + 1].unsqueeze(0)  # (1, 6, 23)
            trace.append(
                ActionTraceRow(
                    step_index=k - N_HISTORY + 1,
                    target_frame=target_frame,
                    anchor_frame=anchor_frame,
                    history_frames=tuple(int(ref_idx[p]) for p in hist_positions),
                    history_sources=("observed_true_history",) * N_HISTORY,
                    read_observation_frames=tuple(newly_read),
                    action_source_frame=target_frame,
                    stride=1,
                    control_rule=CONTROL_TRUE_HISTORY,
                    action_raw_22=tuple(float(v) for v in actions_22[k]),
                )
            )

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
                z_pred = dynamics_step(model, z_hist, actions_6, anchor, anchor_action, noise)
            z_pred = z_pred.float()

            if not bool(torch.isfinite(z_pred).all()):
                statuses.append(STATUS_NONFINITE_LATENT)
                if pred_frames is not None:
                    pred_frames.append(make_failed_frame(target_frame, status=STATUS_NONFINITE_LATENT))
                continue

            out_latents[k] = z_pred[0].detach().cpu().numpy()
            if decode_fn is not None and pred_frames is not None:
                fr = _decode_frame_from_latent(
                    z_pred[0],
                    frame_index=target_frame,
                    decode_fn=decode_fn,
                    model_T_world=T_mw,
                    is_observed_history=False,
                    signed_rgb=signed_rgb,
                )
                pred_frames.append(fr)
                statuses.append(fr.status)
            else:
                statuses.append(STATUS_VALID)

    return RolloutResult(
        frame_indices=ref_idx.copy(),
        latents=out_latents,
        statuses=tuple(statuses),
        trace=tuple(trace),
        control_rule=CONTROL_TRUE_HISTORY,
        method=METHOD_TRUE_HISTORY,
        frames=None if pred_frames is None else tuple(pred_frames),
    )


def load_seed_latent_file(seed_latent_path: Path | str, *, variant: int = 0) -> dict:
    """Read a 5-frame ``forecast_seed`` latent HDF5 file, rejecting other roles before reads."""
    fp = Path(seed_latent_path)
    with h5py.File(fp, "r") as f:
        if "role" not in f.attrs:
            raise ValueError(
                f"Missing required 'role' attribute in {fp}; normal rollout requires role='forecast_seed'."
            )
        role = _decode_attr(f.attrs["role"])
        if role != "forecast_seed":
            raise ValueError(
                f"Normal rollout refused role {role!r} in {fp} before reading arrays; "
                "use a five-frame forecast_seed input."
            )
        raw_frame = np.asarray(f["raw_frame"][:], dtype=np.int64)
        if len(raw_frame) != N_HISTORY:
            raise ValueError(
                f"Seed latent file {fp} must contain exactly {N_HISTORY} observations, got {len(raw_frame)}."
            )
        z = _extract_latent_variant(f["z"][:], variant=variant)
        pose_kind = _decode_attr(f.attrs["pose_kind"])
        uuid = _decode_attr(f.attrs["uuid"]) if "uuid" in f.attrs else fp.stem
        case_id = _decode_attr(f.attrs["case_id"]) if "case_id" in f.attrs else ""
        source = _decode_attr(f.attrs["source"]) if "source" in f.attrs else (
            "deform360" if pose_kind == POSE_KIND_DEFORM360 else "inlab_robot"
        )
        model_T_world = f["model_T_world"][:] if "model_T_world" in f else _default_model_T_world(pose_kind)
    return {
        "z": z,
        "raw_frame": raw_frame,
        "pose_kind": pose_kind,
        "uuid": uuid,
        "case_id": case_id,
        "source": source,
        "role": role,
        "model_T_world": np.asarray(model_T_world, dtype=np.float64),
    }


def load_seed_controls_file(seed_episode_path: Path | str) -> dict:
    """Read prescribed controls from a ``forecast_seed`` episode HDF5 file, rejecting references."""
    fp = Path(seed_episode_path)
    with h5py.File(fp, "r") as f:
        if "role" not in f.attrs:
            raise ValueError(f"Missing 'role' attribute in {fp}.")
        role = _decode_attr(f.attrs["role"])
        if role != "forecast_seed":
            raise ValueError(
                f"Normal rollout refused episode file {fp} with role {role!r} before reading arrays; "
                "expected 'forecast_seed'."
            )
        ctrl_idx = np.asarray(f["controller/frame_index"][:], dtype=np.int64)
        ctrl_grip = normalize_gripper_array(f["controller/gripper"][:])
        pose_kind = _decode_attr(f["controller/pose_kind"][()])
        model_T_world = np.asarray(f["model_T_world"][:], dtype=np.float64)
        ws_min = (
            np.asarray(f.attrs["workspace_min_m"], dtype=np.float32)
            if "workspace_min_m" in f.attrs
            else (np.asarray(f["workspace_min_m"][:], dtype=np.float32) if "workspace_min_m" in f else None)
        )
        ws_max = (
            np.asarray(f.attrs["workspace_max_m"], dtype=np.float32)
            if "workspace_max_m" in f.attrs
            else (np.asarray(f["workspace_max_m"][:], dtype=np.float32) if "workspace_max_m" in f else None)
        )
        meta = {
            "recording_id": _decode_attr(f.attrs["recording_id"]),
            "case_id": _decode_attr(f.attrs.get("case_id", "")),
            "source": _decode_attr(f.attrs["source"]),
            "first_frame": int(f.attrs["first_frame"]),
            "split_frame": int(f.attrs["split_frame"]),
            "end_frame": int(f.attrs["end_frame"]),
            "source_start": int(f.attrs["source_start"]),
        }
    return {
        "controller_frame_index": ctrl_idx,
        "controller_gripper": ctrl_grip,
        "pose_kind": pose_kind,
        "model_T_world": model_T_world,
        "workspace_min_m": ws_min,
        "workspace_max_m": ws_max,
        "metadata": meta,
    }


def run_true_history_from_file(
    reference_latent_path: Path | str,
    *,
    model: SpatialCoarse,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    decode_fn: DecodeFn | None = None,
    signed_rgb: bool = False,
    device: str | torch.device | None = None,
    bf16: bool = False,
    variant: int = 0,
) -> RolloutResult:
    """Open a ``development_reference`` latent file lazily and execute ``--true-history`` rollout."""
    fp = Path(reference_latent_path)
    with h5py.File(fp, "r") as f:
        role = require_development_reference_for_true_history(f)
        case_id = _decode_attr(f.attrs["case_id"]) if "case_id" in f.attrs else ""
        pose_kind = _decode_attr(f.attrs["pose_kind"])
        raw_frame = np.asarray(f["raw_frame"][:], dtype=np.int64)
        gripper = normalize_gripper_array(f["gripper"][:])
        model_T_world = f["model_T_world"][:] if "model_T_world" in f else _default_model_T_world(pose_kind)
        z_ds = f["z"]

        def _read_single_latent(pos: int) -> np.ndarray:
            arr = np.asarray(z_ds[pos], dtype=np.float32)
            if arr.ndim == 5:
                return arr[variant]
            return arr

        return run_true_history_rollout(
            reference_frame_indices=raw_frame,
            read_reference_latent=_read_single_latent,
            controller_gripper=gripper,
            pose_kind=pose_kind,
            model=model,
            action_mean=action_mean,
            action_std=action_std,
            role=role,
            case_id=case_id,
            model_T_world=model_T_world,
            decode_fn=decode_fn,
            signed_rgb=signed_rgb,
            device=device,
            bf16=bf16,
        )


def select_final_stage_checkpoint(
    candidates: Sequence[CheckpointScore],
    *,
    ar_schedule: Sequence[int] = DEFAULT_AR_SCHEDULE,
    ar_schedule_epochs: Sequence[int] = DEFAULT_AR_SCHEDULE_EPOCHS,
) -> CheckpointSelectionResult:
    """Select the lowest fixed-horizon validation loss among eligible final-stage checkpoints.

    Excludes rolling/mixed files (``best.pth``, ``latest.pth``), early-stage epochs prior to
    the final feedback stage, mismatched validation horizons, empty validation batches, and
    non-finite losses. Requires identical ``val_population_id`` across eligible checkpoints.
    Breaks ties by earliest epoch (Section 4.7).
    """
    if not ar_schedule or len(ar_schedule) != len(ar_schedule_epochs):
        raise ValueError("ar_schedule and ar_schedule_epochs must be non-empty and equal length.")
    final_stage_start = int(ar_schedule_epochs[-2]) if len(ar_schedule_epochs) >= 2 else 0
    required_horizon = 1 + int(ar_schedule[-1])

    eligible: list[CheckpointScore] = []
    rejected: list[tuple[str, str]] = []
    for cand in candidates:
        name = Path(cand.path).name
        if cand.is_rolling_or_mixed or name in ROLLING_OR_MIXED_CHECKPOINT_NAMES:
            rejected.append((cand.path, "rolling_or_mixed_checkpoint"))
            continue
        if cand.epoch < final_stage_start:
            rejected.append(
                (cand.path, f"early_stage_epoch_{cand.epoch}_lt_{final_stage_start}")
            )
            continue
        if cand.eval_horizon != required_horizon:
            rejected.append(
                (cand.path, f"horizon_{cand.eval_horizon}_ne_{required_horizon}")
            )
            continue
        if cand.val_batches <= 0:
            rejected.append((cand.path, f"empty_validation_batches_{cand.val_batches}"))
            continue
        if not np.isfinite(cand.val_loss):
            rejected.append((cand.path, "nonfinite_val_loss"))
            continue
        eligible.append(cand)

    if not eligible:
        raise ValueError(
            f"No eligible final-stage checkpoints (start_epoch={final_stage_start}, "
            f"required_horizon={required_horizon}). Rejected: {rejected}"
        )

    populations = {c.val_population_id for c in eligible}
    if len(populations) > 1:
        raise ValueError(
            f"Eligible checkpoints were evaluated on different validation populations: {sorted(populations)}."
        )

    selected = min(eligible, key=lambda c: (float(c.val_loss), int(c.epoch)))
    return CheckpointSelectionResult(
        selected=selected,
        eligible=tuple(eligible),
        rejected=tuple(rejected),
        final_stage_start_epoch=final_stage_start,
        required_horizon=required_horizon,
    )


def write_action_trace_tsv(path: Path | str, trace: Sequence[ActionTraceRow]) -> Path:
    """Write human-inspectable per-step rollout action and causal read trace as TSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = "\t".join(
        [
            "step_index",
            "target_frame",
            "anchor_frame",
            "history_frames",
            "history_sources",
            "read_observation_frames",
            "action_source_frame",
            "stride",
            "control_rule",
            "arm0_present",
            "arm0_x",
            "arm0_y",
            "arm0_z",
            "arm0_opening",
            "arm1_present",
            "arm1_x",
            "arm1_y",
            "arm1_z",
            "arm1_opening",
        ]
    )
    lines = [header]
    for row in trace:
        a = row.action_raw_22
        lines.append(
            "\t".join(
                [
                    str(row.step_index),
                    str(row.target_frame),
                    str(row.anchor_frame),
                    ",".join(str(x) for x in row.history_frames),
                    ",".join(row.history_sources),
                    ",".join(str(x) for x in row.read_observation_frames),
                    str(row.action_source_frame),
                    str(row.stride),
                    row.control_rule,
                    f"{a[20]:.0f}",
                    f"{a[0]:.6f}",
                    f"{a[1]:.6f}",
                    f"{a[2]:.6f}",
                    f"{a[9]:.6f}",
                    f"{a[21]:.0f}",
                    f"{a[10]:.6f}",
                    f"{a[11]:.6f}",
                    f"{a[12]:.6f}",
                    f"{a[19]:.6f}",
                ]
            )
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="Frozen SpatialCoarse checkpoint (.pth).")
    parser.add_argument("--action-norm", default=None, help="Frozen action_norm_params.npz file.")
    parser.add_argument("--seed-latents", default=None, help="Five-frame seed latent HDF5 (normal rollout).")
    parser.add_argument("--seed-episode", default=None, help="forecast_seed episode HDF5 for prescribed controls.")
    parser.add_argument(
        "--true-history",
        default=None,
        metavar="DEV_REF_LATENTS_H5",
        help="Flagged development_reference latent file for diagnostic true-history rollout only.",
    )
    parser.add_argument(
        "--control-rule",
        choices=[CONTROL_RECORDED, CONTROL_STATIONARY],
        default=CONTROL_RECORDED,
    )
    parser.add_argument("--width", type=int, default=176)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--out-latents", required=True, help="Output HDF5 path for rolled-out latents.")
    parser.add_argument("--out-trace", default=None, help="Optional TSV path for per-step action trace.")
    args = parser.parse_args(argv)

    amean = astd = None
    if args.action_norm is not None:
        norm = np.load(args.action_norm)
        amean, astd = norm["action_mean"], norm["action_std"]

    if args.true_history is not None:
        if args.seed_latents is not None or args.seed_episode is not None:
            raise ValueError("--true-history cannot be combined with --seed-latents or --seed-episode.")
        model, mean, std = load_frozen_dynamics(
            args.checkpoint, width=args.width, action_mean=amean, action_std=astd, device=args.device
        )
        result = run_true_history_from_file(
            args.true_history,
            model=model,
            action_mean=mean,
            action_std=std,
            device=args.device,
            bf16=args.bf16,
        )
    else:
        if args.seed_latents is None or args.seed_episode is None:
            raise ValueError("Normal rollout requires --seed-latents and --seed-episode.")
        seed_lat = load_seed_latent_file(args.seed_latents)
        seed_ctrl = load_seed_controls_file(args.seed_episode)
        model, mean, std = load_frozen_dynamics(
            args.checkpoint,
            width=args.width,
            action_mean=amean,
            action_std=astd,
            workspace_min_m=seed_ctrl["workspace_min_m"],
            workspace_max_m=seed_ctrl["workspace_max_m"],
            device=args.device,
        )
        result = run_open_loop_rollout(
            seed_latents=seed_lat["z"],
            seed_frame_indices=seed_lat["raw_frame"],
            controller_frame_indices=seed_ctrl["controller_frame_index"],
            controller_gripper=seed_ctrl["controller_gripper"],
            pose_kind=seed_ctrl["pose_kind"],
            model=model,
            action_mean=mean,
            action_std=std,
            model_T_world=seed_ctrl["model_T_world"],
            control_rule=args.control_rule,
            device=args.device,
            bf16=args.bf16,
        )

    out_h5 = Path(args.out_latents)
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as h5:
        h5.create_dataset("frame_index", data=result.frame_indices, dtype=np.int64)
        h5.create_dataset("latents", data=result.latents, dtype=np.float32)
        h5.create_dataset(
            "status",
            data=np.asarray(result.statuses, dtype=object),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
        h5.attrs["method"] = result.method
        h5.attrs["control_rule"] = result.control_rule
    if args.out_trace is not None:
        write_action_trace_tsv(args.out_trace, result.trace)
    print(f"[rollout] method={result.method} frames={len(result.frame_indices)} steps={len(result.trace)} -> {out_h5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
