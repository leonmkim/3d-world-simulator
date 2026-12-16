"""Open-loop rollout, stationary control, decoded persistence, true-history diagnostic,
trainer curve parsing, history-noise logging, and final-stage checkpoint selection for
the released Deform360 dynamics (``SpatialCoarse``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Callable, Mapping, Sequence

import h5py
import numpy as np
import torch

from baseline.prediction import (
    PredictionFrame,
    STATUS_NONFINITE_LATENT,
    STATUS_OBSERVED_HISTORY,
    STATUS_PREDICTED,
    filter_and_transform_gaussians,
    make_failed_frame,
)
from baseline.segments import (
    POSE_KIND_DEFORM360,
    gripper_to_actions,
    normalize_gripper_array,
)
from deform360.data import with_stride
from deform360.model import ACTION_DIM, GRID, N_HISTORY, SpatialCoarse
from deform360.prepare import Y_UP_TO_Z_UP
from deform360.train import INFER_HIST_NOISE, MAX_HIST_NOISE, step as dynamics_step

DEFAULT_AR_SCHEDULE = (1, 2, 3, 4, 5)
DEFAULT_AR_SCHEDULE_EPOCHS = (20, 40, 60, 80, 240)
ROLLING_OR_MIXED_CHECKPOINT_NAMES = frozenset({"best.pth", "latest.pth"})

START_RULE_FIVE_FRAME = "five_real_seed"
START_RULE_ONE_FRAME = "one_frame_repeat_5"
VALID_START_RULES = frozenset({START_RULE_FIVE_FRAME, START_RULE_ONE_FRAME})

CONTROL_RECORDED = "recorded"
CONTROL_STATIONARY = "stationary"
CONTROL_PERSISTENCE = "persistence"
CONTROL_TRUE_HISTORY = "true_history_recorded"

METHOD_OPEN_LOOP = "world_simulator_open_loop"
METHOD_STATIONARY = "world_simulator_stationary_control"
METHOD_OPEN_LOOP_ONE_FRAME = "world_simulator_open_loop_one_frame_start"
METHOD_STATIONARY_ONE_FRAME = "world_simulator_stationary_control_one_frame_start"
METHOD_PERSISTENCE = "world_simulator_decoded_persistence"
METHOD_TRUE_HISTORY = "world_simulator_true_history_diagnostic"

DecodeFn = Callable[[torch.Tensor], Mapping[str, object] | None]

_TRAINER_LINE_RE = re.compile(
    r"\[ep\s+(?P<epoch>\d+)\]\s+ar\s+(?P<max_ar>\d+)\s+"
    r"train\s+(?P<train>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)\s+"
    r"val\s+(?P<val>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)\s+"
    r"lr\s+(?P<lr>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ActionTraceRow:
    """Per-step causal record of history, anchor, reads, and target action."""

    step_index: int  # 1-based prediction step (1 corresponds to first target)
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
    statuses: tuple[str, ...]  # length U, shared Task 2 vocabulary
    trace: tuple[ActionTraceRow, ...]
    control_rule: str
    method: str
    start_rule: str = START_RULE_FIVE_FRAME
    end_frame: int | None = None  # roster's original exclusive end
    stop_frame: int | None = None  # explicit exclusive rollout stop (<= end_frame)
    run_seed: int = 0
    generator_reset_before_frame: int | None = None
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


@dataclass(frozen=True)
class TrainerCurveRow:
    """One epoch parsed from ``deform360/train.py`` stdout."""

    epoch: int
    max_ar: int
    eval_horizon: int
    train_loss: float
    val_loss: float
    lr: float
    train_finite: bool
    val_finite: bool


@dataclass(frozen=True)
class HistoryNoiseDraw:
    """Recorded history-noise draw for training or inference auditing (Contract Update 6)."""

    step_index: int
    epoch: int
    ar_step: int
    mode: str  # "train" | "infer"
    seed: int
    noise_std: tuple[float, ...]  # 5 history slots
    perturbation_l2: float


class HistoryNoiseRecorder:
    """Deterministic history-noise sampler and recorder (Contract Update 6).

    Samples training history noise ``U(0, MAX_HIST_NOISE)`` and Gaussian perturbations using
    a dedicated seeded ``torch.Generator``, or records inference noise labels
    ``INFER_HIST_NOISE = 0.02`` without modifying ``deform360/train.py``.
    """

    def __init__(self, *, seed: int = 0, device: str | torch.device = "cpu") -> None:
        self.seed = int(seed)
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.seed)
        self.draws: list[HistoryNoiseDraw] = []

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.seed)

    def sample_train(
        self,
        z_hist: torch.Tensor,
        *,
        step_index: int,
        epoch: int = 0,
        ar_step: int = 0,
        max_hist_noise: float = MAX_HIST_NOISE,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw and record training history noise for ``z_hist`` ``[B, 5, 8, 32, 32, 32]``."""
        if z_hist.ndim != 6 or z_hist.shape[1] != N_HISTORY:
            raise ValueError(f"Expected z_hist shape (B, {N_HISTORY}, ...), got {tuple(z_hist.shape)}.")
        dev = z_hist.device
        if self.generator.device != dev:
            self.device = dev
            self.generator = torch.Generator(device=dev)
            self.generator.manual_seed(self.seed)
        B = z_hist.shape[0]
        noise = torch.rand((B, N_HISTORY), generator=self.generator, device=dev, dtype=torch.float32) * float(
            max_hist_noise
        )
        eps = torch.randn(z_hist.shape, generator=self.generator, device=dev, dtype=z_hist.dtype)
        pert = eps * noise[:, :, None, None, None, None].to(z_hist.dtype)
        noisy = z_hist + pert
        for b in range(B):
            self.draws.append(
                HistoryNoiseDraw(
                    step_index=int(step_index),
                    epoch=int(epoch),
                    ar_step=int(ar_step),
                    mode="train",
                    seed=self.seed,
                    noise_std=tuple(float(v) for v in noise[b].detach().cpu().tolist()),
                    perturbation_l2=float(torch.linalg.vector_norm(pert[b].float()).item()),
                )
            )
        return noisy, noise

    def sample_train_from_batch(
        self,
        z_hist: torch.Tensor,
        *,
        hist_noise_std: torch.Tensor,
        noise_seed: torch.Tensor,
        ar_step: int = 0,
        epoch: int = 0,
        batch_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply per-sample worker-order-independent history noise keyed by ``(seed, epoch, batch, sample_pos)``.

        Consumes ``hist_noise_std`` ``[B, n_ar_steps, 5]`` and ``noise_seed`` ``[B]`` produced by
        ``SeededSegmentDataset`` + ``SeededDynamicsBatchSampler`` (Contract Update 9).
        """
        if z_hist.ndim != 6 or z_hist.shape[1] != N_HISTORY:
            raise ValueError(f"Expected z_hist shape (B, {N_HISTORY}, ...), got {tuple(z_hist.shape)}.")
        B = z_hist.shape[0]
        dev = z_hist.device
        noise_std = hist_noise_std[:, int(ar_step), :].to(device=dev, dtype=torch.float32)
        seeds = noise_seed.detach().cpu().tolist()
        noisy_chunks: list[torch.Tensor] = []
        for b in range(B):
            sample_seed = (int(seeds[b]) + int(ar_step) * 0x9E3779B9) & ((1 << 63) - 1)
            gen = torch.Generator(device="cpu")
            gen.manual_seed(sample_seed)
            eps = torch.randn(z_hist[b].shape, generator=gen, device="cpu", dtype=torch.float32).to(
                device=dev, dtype=z_hist.dtype
            )
            pert = eps * noise_std[b, :, None, None, None, None].to(z_hist.dtype)
            noisy_chunks.append(z_hist[b] + pert)
            self.draws.append(
                HistoryNoiseDraw(
                    step_index=int(batch_idx),
                    epoch=int(epoch),
                    ar_step=int(ar_step),
                    mode="train",
                    seed=sample_seed,
                    noise_std=tuple(float(v) for v in noise_std[b].detach().cpu().tolist()),
                    perturbation_l2=float(torch.linalg.vector_norm(pert.float()).item()),
                )
            )
        return torch.stack(noisy_chunks, dim=0), noise_std

    def record_infer(
        self,
        *,
        step_index: int,
        ar_step: int = 0,
        infer_hist_noise: float = INFER_HIST_NOISE,
    ) -> None:
        self.draws.append(
            HistoryNoiseDraw(
                step_index=int(step_index),
                epoch=-1,
                ar_step=int(ar_step),
                mode="infer",
                seed=self.seed,
                noise_std=(float(infer_hist_noise),) * N_HISTORY,
                perturbation_l2=0.0,
            )
        )

    def write_tsv(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        header = "step_index\tepoch\tar_step\tmode\tseed\tn0\tn1\tn2\tn3\tn4\tperturbation_l2"
        lines = [header]
        for d in self.draws:
            ns = "\t".join(f"{v:.8f}" for v in d.noise_std)
            lines.append(
                f"{d.step_index}\t{d.epoch}\t{d.ar_step}\t{d.mode}\t{d.seed}\t{ns}\t{d.perturbation_l2:.8f}"
            )
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out


def check_finite_loss_and_grads(loss: torch.Tensor, model: torch.nn.Module) -> tuple[bool, str]:
    """Verify loss and all non-None parameter gradients are finite before an optimizer step."""
    if not bool(torch.isfinite(loss).all()):
        return False, f"nonfinite_loss:{float(loss.detach().cpu().item())}"
    for name, param in model.named_parameters():
        if param.grad is not None and not bool(torch.isfinite(param.grad).all()):
            return False, f"nonfinite_grad:{name}"
    return True, "ok"


def parse_trainer_log(log_text: str) -> list[TrainerCurveRow]:
    """Parse stdout lines emitted by ``deform360/train.py`` into structured curve rows."""
    rows: list[TrainerCurveRow] = []
    for match in _TRAINER_LINE_RE.finditer(log_text):
        ep = int(match.group("epoch"))
        max_ar = int(match.group("max_ar"))
        tr = float(match.group("train"))
        va = float(match.group("val"))
        lr = float(match.group("lr"))
        rows.append(
            TrainerCurveRow(
                epoch=ep,
                max_ar=max_ar,
                eval_horizon=1 + max_ar,
                train_loss=tr,
                val_loss=va,
                lr=lr,
                train_finite=math.isfinite(tr),
                val_finite=math.isfinite(va),
            )
        )
    return rows


def write_training_curve_tsv(log_path: Path | str, out_tsv: Path | str) -> list[TrainerCurveRow]:
    """Parse a ``deform360/train.py`` log file and write a tab-separated curve file."""
    rows = parse_trainer_log(Path(log_path).read_text(encoding="utf-8"))
    out = Path(out_tsv)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["epoch\tmax_ar\teval_horizon\ttrain_loss\tval_loss\tlr\ttrain_finite\tval_finite"]
    for r in rows:
        lines.append(
            f"{r.epoch}\t{r.max_ar}\t{r.eval_horizon}\t{r.train_loss:.6f}\t"
            f"{r.val_loss:.6f}\t{r.lr:.6e}\t{r.train_finite}\t{r.val_finite}"
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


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


def _numpy_safe_globals_for_trainer_checkpoint() -> list[object]:
    """Exact NumPy types needed for ``weights_only=True`` loading of ``deform360/train.py`` checkpoints."""
    reconstruct = np._core.multiarray._reconstruct
    scalar = np._core.multiarray.scalar
    return [
        reconstruct,
        (reconstruct, "numpy.core.multiarray._reconstruct"),
        scalar,
        (scalar, "numpy.core.multiarray.scalar"),
        np.ndarray,
        np.dtype,
        np.dtypes.Float32DType,
        np.dtypes.Float64DType,
        np.dtypes.Int64DType,
        np.dtypes.Int32DType,
        np.dtypes.UInt8DType,
        np.dtypes.BoolDType,
        np.float32,
        np.float64,
        np.int64,
        np.int32,
    ]


def restricted_load_dynamics_checkpoint(checkpoint_path: Path | str) -> dict:
    """Load a ``deform360/train.py`` checkpoint with ``weights_only=True`` and NumPy array allowlist.

    Never disables ``weights_only=True``. Allows only the NumPy array/scalar reconstruction
    types that the released trainer writes for ``action_mean`` and ``action_std``.
    """
    with torch.serialization.safe_globals(_numpy_safe_globals_for_trainer_checkpoint()):
        return torch.load(checkpoint_path, map_location="cpu", weights_only=True)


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


@dataclass(frozen=True)
class LabWorkspaceSpec:
    """Frozen lab workspace box bound to ``SpatialCoarse`` (Contract Update 5)."""

    workspace_min_m: tuple[float, float, float]
    workspace_max_m: tuple[float, float, float]
    frozen_without_eval_objects: bool = True
    label: str = "lab_fixed_box"

    def __post_init__(self) -> None:
        if not self.frozen_without_eval_objects:
            raise ValueError(
                "Lab workspace transfer bounds must be frozen without evaluation-object observations."
            )
        lo = np.asarray(self.workspace_min_m, dtype=np.float64)
        hi = np.asarray(self.workspace_max_m, dtype=np.float64)
        if lo.shape != (3,) or hi.shape != (3,) or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError(f"Invalid lab workspace bounds: lo={lo}, hi={hi}.")
        if not (hi > lo).all():
            raise ValueError(f"workspace_max_m must exceed workspace_min_m on all axes: lo={lo}, hi={hi}.")

    @property
    def spacing_m(self) -> np.ndarray:
        lo = np.asarray(self.workspace_min_m, dtype=np.float64)
        hi = np.asarray(self.workspace_max_m, dtype=np.float64)
        return (hi - lo) / float(GRID)


def reload_lab_dynamics_weights(
    model: SpatialCoarse,
    checkpoint_path: Path | str,
    workspace: LabWorkspaceSpec,
    *,
    action_mean: np.ndarray | None = None,
    action_std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load weights into a lab ``SpatialCoarse`` model and re-bind ``lo`` and ``vs`` afterward."""
    ck = restricted_load_dynamics_checkpoint(checkpoint_path)
    state_dict = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    clean_sd = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_sd)
    # Re-bind lab workspace origin and spacing AFTER weight load (checkpoint buffers may hold Deform360 BOUNDS).
    bind_workspace(model, workspace.workspace_min_m, workspace.workspace_max_m)
    if action_mean is None and isinstance(ck, dict) and "action_mean" in ck:
        action_mean = np.asarray(ck["action_mean"], dtype=np.float32)
    if action_std is None and isinstance(ck, dict) and "action_std" in ck:
        action_std = np.asarray(ck["action_std"], dtype=np.float32)
    if action_mean is None:
        action_mean = model.action_mean.detach().cpu().numpy().astype(np.float32)
    if action_std is None:
        action_std = model.action_std.detach().cpu().numpy().astype(np.float32)
    mean, std = _validate_action_norm(action_mean, action_std)
    model.set_action_norm(mean, std)
    return mean, std


def build_lab_dynamics_adapter(
    workspace: LabWorkspaceSpec,
    *,
    checkpoint_path: Path | str | None = None,
    width: int = 176,
    action_mean: np.ndarray | None = None,
    action_std: np.ndarray | None = None,
    device: str | torch.device = "cuda",
    freeze: bool = True,
) -> tuple[SpatialCoarse, np.ndarray, np.ndarray]:
    """Construct a lab-bound ``SpatialCoarse`` adapter (Contract Update 5).

    Binds ``SpatialCoarse.lo`` and ``vs`` to ``workspace`` at construction AND after every
    weight load so Deform360 checkpoints never overwrite lab geometry buffers.
    """
    dev = torch.device(device)
    if checkpoint_path is not None:
        ck_probe = restricted_load_dynamics_checkpoint(checkpoint_path)
        if isinstance(ck_probe, dict) and isinstance(ck_probe.get("args"), dict) and "width" in ck_probe["args"]:
            width = int(ck_probe["args"]["width"])
    model = SpatialCoarse(width=width).to(dev)
    bind_workspace(model, workspace.workspace_min_m, workspace.workspace_max_m)
    if checkpoint_path is not None:
        mean, std = reload_lab_dynamics_weights(
            model, checkpoint_path, workspace, action_mean=action_mean, action_std=action_std
        )
    else:
        mean_in = np.zeros(ACTION_DIM, dtype=np.float32) if action_mean is None else action_mean
        std_in = np.ones(ACTION_DIM, dtype=np.float32) if action_std is None else action_std
        mean, std = _validate_action_norm(mean_in, std_in)
        model.set_action_norm(mean, std)
    if freeze:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model, mean, std


def verify_lab_workspace_binding(
    model: SpatialCoarse,
    workspace: LabWorkspaceSpec,
    *,
    encoder_bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    test_cell_xyz: tuple[int, int, int] = (8, 19, 13),
    decoded_cell_xyz_m: Sequence[float] | None = None,
    atol: float = 1e-5,
) -> dict[str, object]:
    """Verify encoder bounds, contact-map peak, gripper loss box, and decoded coordinates (Update 5)."""
    lo_exp = np.asarray(workspace.workspace_min_m, dtype=np.float64)
    hi_exp = np.asarray(workspace.workspace_max_m, dtype=np.float64)
    vs_exp = (hi_exp - lo_exp) / float(GRID)

    lo_actual = model.lo.detach().cpu().numpy().astype(np.float64)
    vs_actual = model.vs.detach().cpu().numpy().astype(np.float64)
    if not (np.allclose(lo_actual, lo_exp, atol=atol) and np.allclose(vs_actual, vs_exp, atol=atol)):
        raise ValueError(
            f"SpatialCoarse buffers do not match lab workspace: lo={lo_actual} vs {lo_exp}, vs={vs_actual} vs {vs_exp}."
        )

    if encoder_bounds is not None:
        enc_lo = np.asarray(encoder_bounds[0], dtype=np.float64)
        enc_hi = np.asarray(encoder_bounds[1], dtype=np.float64)
        if not (np.allclose(enc_lo, lo_exp, atol=atol) and np.allclose(enc_hi, hi_exp, atol=atol)):
            raise ValueError(
                f"Encoder bounds ({enc_lo}, {enc_hi}) disagree with lab workspace ({lo_exp}, {hi_exp})."
            )

    cx, cy, cz = (int(test_cell_xyz[0]), int(test_cell_xyz[1]), int(test_cell_xyz[2]))
    if not (0 <= cx < GRID and 0 <= cy < GRID and 0 <= cz < GRID):
        raise ValueError(f"test_cell_xyz {test_cell_xyz} outside [0, {GRID}).")

    center_m = lo_exp + (np.array([cx, cy, cz], dtype=np.float64) + 0.5) * vs_exp
    if decoded_cell_xyz_m is not None:
        dec_m = np.asarray(decoded_cell_xyz_m, dtype=np.float64)
        if not np.allclose(dec_m, center_m, atol=atol):
            raise ValueError(f"Decoded metric coordinate {dec_m} disagrees with box cell center {center_m}.")

    dev = model.lo.device
    amean = model.action_mean.detach().cpu().numpy().astype(np.float64)
    astd = model.action_std.detach().cpu().numpy().astype(np.float64)
    raw_act = np.zeros((1, ACTION_DIM), dtype=np.float64)
    raw_act[0, 0:3] = center_m
    raw_act[0, 9] = 0.04
    raw_act[0, 20] = 1.0
    raw_act[0, 22] = 1.0
    norm_act = torch.from_numpy(((raw_act - amean) / astd).astype(np.float32)).to(dev)

    with torch.no_grad():
        maps = model.spatial_action(norm_act)[0].detach().cpu().numpy()  # (4, Z, Y, X)
        region = model.gripper_region(norm_act, radius=4)[0].detach().cpu().numpy()  # (Z, Y, X)

    peak_idx = tuple(int(v) for v in np.unravel_index(int(np.argmax(maps[0])), maps[0].shape))
    if peak_idx != (cz, cy, cx) or not np.isclose(float(maps[0, cz, cy, cx]), 1.0, atol=1e-4):
        raise ValueError(
            f"Contact-map peak at {peak_idx} (val={maps[0, cz, cy, cx]:.6f}) disagrees with expected {(cz, cy, cx)}."
        )
    if not np.isclose(float(maps[1, cz, cy, cx]), 0.4, atol=1e-4):
        raise ValueError(f"Opening-modulated contact-map peak {maps[1, cz, cy, cx]:.6f} != 0.4.")

    expected_region = np.zeros((GRID, GRID, GRID), dtype=bool)
    z0, z1 = max(0, cz - 4), min(GRID, cz + 5)
    y0, y1 = max(0, cy - 4), min(GRID, cy + 5)
    x0, x1 = max(0, cx - 4), min(GRID, cx + 5)
    expected_region[z0:z1, y0:y1, x0:x1] = True
    if not np.array_equal(region, expected_region):
        raise ValueError("SpatialCoarse.gripper_region loss box disagrees with lab workspace cell bounds.")

    return {
        "label": workspace.label,
        "lo_m": [float(v) for v in lo_actual],
        "vs_m": [float(v) for v in vs_actual],
        "contact_peak_zyx": list(peak_idx),
        "contact_peak_value": float(maps[0, cz, cy, cx]),
        "gripper_region_voxels": int(region.sum()),
        "decoded_center_m": [float(v) for v in center_m],
        "encoder_bounds_checked": encoder_bounds is not None,
    }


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

    Uses restricted ``weights_only=True`` loading with NumPy array allowlist so checkpoints
    written by ``deform360/train.py`` restore both weights and saved ``action_mean``/``action_std``
    without disabling restricted unpickling. Applies workspace binding after loading weights.
    """
    dev = torch.device(device)
    ck = None
    if checkpoint_path is not None:
        ck = restricted_load_dynamics_checkpoint(checkpoint_path)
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


def _enforce_exclusive_stop_frame(
    frame_indices: np.ndarray,
    *,
    stop_frame: int | None,
    end_frame: int | None = None,
    min_first_target: int,
) -> tuple[int, int]:
    """Validate explicit exclusive ``stop_frame`` and roster ``end_frame`` (Contract Update 11).

    Accepts action rows up to ``stop_frame`` exclusive, keeps the roster's original
    ``end_frame`` in metadata, and refuses any extra action row at or beyond ``stop_frame``.
    """
    eff_stop = int(frame_indices[-1]) + 1 if stop_frame is None else int(stop_frame)
    eff_end = eff_stop if end_frame is None else int(end_frame)
    if eff_stop > eff_end:
        raise ValueError(
            f"Exclusive stop_frame={eff_stop} cannot exceed roster end_frame={eff_end}."
        )
    if eff_stop <= min_first_target:
        raise ValueError(
            f"Exclusive stop_frame={eff_stop} leaves no target frame (first target is {min_first_target})."
        )
    max_req = int(frame_indices[-1])
    if max_req >= eff_stop:
        raise ValueError(
            f"Refused rollout request reaching frame {max_req} at or beyond exclusive stop_frame={eff_stop}."
        )
    return eff_stop, eff_end


def _validate_seed_and_controls(
    seed_frame_indices: np.ndarray,
    controller_frame_indices: np.ndarray,
    controller_gripper: np.ndarray,
    *,
    start_rule: str = START_RULE_FIVE_FRAME,
    stop_frame: int | None = None,
    end_frame: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    if start_rule not in VALID_START_RULES:
        raise ValueError(f"Unsupported start_rule {start_rule!r}; expected one of {sorted(VALID_START_RULES)}.")
    required_seed_len = N_HISTORY if start_rule == START_RULE_FIVE_FRAME else 1

    seed_idx = np.asarray(seed_frame_indices, dtype=np.int64)
    if seed_idx.ndim != 1 or len(seed_idx) != required_seed_len:
        raise ValueError(
            f"start_rule={start_rule!r} requires exactly {required_seed_len} real seed state(s), "
            f"got shape {seed_idx.shape}."
        )
    if len(seed_idx) > 1 and not np.all(np.diff(seed_idx) == 1):
        raise ValueError(f"Seed frame indices must be strictly consecutive step 1, got {seed_idx.tolist()}.")

    ctrl_idx = np.asarray(controller_frame_indices, dtype=np.int64)
    if ctrl_idx.ndim != 1 or len(ctrl_idx) <= required_seed_len:
        raise ValueError(
            f"Controller trajectory must cover the {required_seed_len} seed frame(s) plus at least one target "
            f"(length >= {required_seed_len + 1}), got length {len(ctrl_idx)}."
        )
    if not np.all(np.diff(ctrl_idx) == 1):
        raise ValueError("Controller frame indices must be strictly consecutive step 1.")
    if not np.array_equal(ctrl_idx[:required_seed_len], seed_idx):
        raise ValueError(
            f"Controller trajectory must start with the seed frames {seed_idx.tolist()}, "
            f"got {ctrl_idx[:required_seed_len].tolist()}."
        )

    eff_stop, eff_end = _enforce_exclusive_stop_frame(
        ctrl_idx, stop_frame=stop_frame, end_frame=end_frame, min_first_target=int(seed_idx[-1]) + 1
    )

    grip = normalize_gripper_array(controller_gripper)
    if len(grip) != len(ctrl_idx):
        raise ValueError(
            f"controller_gripper length {len(grip)} != controller_frame_indices length {len(ctrl_idx)}."
        )
    return seed_idx, ctrl_idx, grip, eff_stop, eff_end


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
    start_rule: str = START_RULE_FIVE_FRAME,
    stop_frame: int | None = None,
    end_frame: int | None = None,
    run_seed: int = 0,
    noise_recorder: HistoryNoiseRecorder | None = None,
    decode_fn: DecodeFn | None = None,
    signed_rgb: bool = False,
    device: str | torch.device | None = None,
    bf16: bool = False,
    variant: int = 0,
) -> RolloutResult:
    """Run normal open-loop rollout (or stationary-control comparison) from a seed.

    Accepts ONLY the seed latents, prescribed controls, frozen model, and frozen action
    statistics; has no reference-file argument and never reads observations beyond the seed.
    - ``start_rule="five_real_seed"`` (default): 5 real states ``[s..s+4]``, first target ``s+5``.
    - ``start_rule="one_frame_repeat_5"`` (labelled inference-only option): 1 real state ``[s]``
      repeated 5 times into history with fixed anchor ``s``, first target ``s+1``.
    - ``stop_frame``: explicit exclusive upper bound; any request reaching ``stop_frame`` is
      refused before running dynamics (Contract Update 7).
    - Resets a dedicated generator to ``run_seed`` immediately before the first predicted step
      (``s+5`` for five-frame seed, ``s+1`` for one-frame start) under an isolated RNG fork
      (Contract Update 6).
    """
    if control_rule not in (CONTROL_RECORDED, CONTROL_STATIONARY):
        raise ValueError(
            f"control_rule must be {CONTROL_RECORDED!r} or {CONTROL_STATIONARY!r}, got {control_rule!r}."
        )

    seed_idx, ctrl_idx, grip, eff_stop, eff_end = _validate_seed_and_controls(
        seed_frame_indices,
        controller_frame_indices,
        controller_gripper,
        start_rule=start_rule,
        stop_frame=stop_frame,
        end_frame=end_frame,
    )
    n_seed = len(seed_idx)
    z_seed_np = _extract_latent_variant(seed_latents, variant=variant)
    if len(z_seed_np) != n_seed:
        raise ValueError(f"Expected {n_seed} seed latent(s) for start_rule={start_rule!r}, got {len(z_seed_np)}.")
    if not np.isfinite(z_seed_np).all():
        raise ValueError("Seed latents contain non-finite values.")

    mean, std = _validate_action_norm(action_mean, action_std)
    T_mw = _default_model_T_world(pose_kind) if model_T_world is None else np.asarray(model_T_world, dtype=np.float64)

    actions_22 = gripper_to_actions(grip, pose_kind=pose_kind, model_T_world=T_mw)
    if not np.isfinite(actions_22).all():
        raise ValueError("Converted prescribed actions contain non-finite values.")

    effective_actions_22 = actions_22.copy()
    if control_rule == CONTROL_STATIONARY:
        effective_actions_22[n_seed:] = actions_22[n_seed - 1]

    actions_23 = with_stride(effective_actions_22, 1)
    norm_act_np = ((actions_23 - mean) / std).astype(np.float32)

    dev = next(model.parameters()).device if device is None else torch.device(device)
    model.eval()
    model.set_action_norm(mean, std)

    use_autocast = bool(bf16 and dev.type == "cuda")
    U = len(ctrl_idx)
    out_latents = np.full((U, 8, GRID, GRID, GRID), np.nan, dtype=np.float32)
    out_latents[:n_seed] = z_seed_np
    statuses: list[str] = [STATUS_OBSERVED_HISTORY] * n_seed
    pred_frames: list[PredictionFrame] | None = [] if decode_fn is not None else None

    z_seed_t = torch.from_numpy(z_seed_np).to(dev)
    norm_act_t = torch.from_numpy(norm_act_np).to(dev)

    if decode_fn is not None and pred_frames is not None:
        for i in range(n_seed):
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
    if start_rule == START_RULE_FIVE_FRAME:
        z_hist = z_seed_t.unsqueeze(0)  # (1, 5, 8, 32, 32, 32)
        a_hist = norm_act_t[:N_HISTORY].unsqueeze(0)  # (1, 5, 23)
        hist_frames = [int(x) for x in seed_idx]
        hist_sources = ["observed"] * N_HISTORY
    else:
        # Labelled inference-only one-frame start: repeat frame s five times.
        z_hist = z_seed_t[0:1].expand(N_HISTORY, -1, -1, -1, -1).contiguous().unsqueeze(0)
        a_hist = norm_act_t[0:1].expand(N_HISTORY, -1).contiguous().unsqueeze(0)
        hist_frames = [int(seed_idx[0])] * N_HISTORY
        hist_sources = ["observed_repeated"] * N_HISTORY

    noise = torch.full((1, N_HISTORY), INFER_HIST_NOISE, device=dev, dtype=torch.float32)
    anchor_frame = int(seed_idx[0])
    first_target_frame = int(ctrl_idx[n_seed])
    trace: list[ActionTraceRow] = []
    failed = False

    # Contract Update 6: reset a dedicated generator to run_seed immediately before step s+5
    # (or s+1 for one-frame start) without polluting global RNG state.
    fork_devices = [dev.index if dev.index is not None else 0] if dev.type == "cuda" else []
    if noise_recorder is not None:
        noise_recorder.reset(run_seed)

    with torch.random.fork_rng(devices=fork_devices), torch.no_grad():
        torch.manual_seed(int(run_seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed(int(run_seed))
        _rollout_gen = torch.Generator(device=dev)
        _rollout_gen.manual_seed(int(run_seed))

        for k in range(n_seed, U):
            target_frame = int(ctrl_idx[k])
            if target_frame >= eff_stop:
                raise ValueError(
                    f"Refused rollout step at frame {target_frame} >= exclusive stop_frame={eff_stop}."
                )
            action_src_frame = int(seed_idx[-1]) if control_rule == CONTROL_STATIONARY else target_frame
            step_idx = k - n_seed + 1
            trace.append(
                ActionTraceRow(
                    step_index=step_idx,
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
            if noise_recorder is not None:
                noise_recorder.record_infer(step_index=step_idx, ar_step=step_idx - 1)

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
            z_pred = z_pred.float()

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
                statuses.append(STATUS_PREDICTED)

            z_hist = torch.cat([z_hist[:, 1:], z_pred.unsqueeze(1)], dim=1)
            a_hist = torch.cat([a_hist[:, 1:], a_target], dim=1)
            hist_frames = hist_frames[1:] + [target_frame]
            hist_sources = hist_sources[1:] + ["predicted"]

    if start_rule == START_RULE_ONE_FRAME:
        method = METHOD_STATIONARY_ONE_FRAME if control_rule == CONTROL_STATIONARY else METHOD_OPEN_LOOP_ONE_FRAME
    else:
        method = METHOD_STATIONARY if control_rule == CONTROL_STATIONARY else METHOD_OPEN_LOOP
    return RolloutResult(
        frame_indices=ctrl_idx.copy(),
        latents=out_latents,
        statuses=tuple(statuses),
        trace=tuple(trace),
        control_rule=control_rule,
        method=method,
        start_rule=start_rule,
        end_frame=eff_end,
        stop_frame=eff_stop,
        run_seed=int(run_seed),
        generator_reset_before_frame=first_target_frame,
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
    stop_frame: int | None = None,
    end_frame: int | None = None,
    signed_rgb: bool = False,
    device: str | torch.device = "cpu",
    variant: int = 0,
) -> RolloutResult:
    """Hold the decoded object at state ``s+4`` still across all predicted endpoints ``[s+5, stop_frame)``."""
    seed_idx = np.asarray(seed_frame_indices, dtype=np.int64)
    ctrl_idx = np.asarray(controller_frame_indices, dtype=np.int64)
    if len(seed_idx) != N_HISTORY or not np.all(np.diff(seed_idx) == 1):
        raise ValueError(f"Persistence requires {N_HISTORY} consecutive seed frames.")
    if len(ctrl_idx) <= N_HISTORY or not np.all(np.diff(ctrl_idx) == 1) or not np.array_equal(
        ctrl_idx[:N_HISTORY], seed_idx
    ):
        raise ValueError("controller_frame_indices must start with the 5 seed frames and include >= 1 target.")
    eff_stop, eff_end = _enforce_exclusive_stop_frame(
        ctrl_idx, stop_frame=stop_frame, end_frame=end_frame, min_first_target=int(seed_idx[-1]) + 1
    )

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
    held_status = STATUS_PREDICTED if held_src.is_valid else held_src.status
    for k in range(N_HISTORY, U):
        target_frame = int(ctrl_idx[k])
        frames.append(
            PredictionFrame(
                index=target_frame,
                status=held_status,
                raw_count=held_src.raw_count,
                kept_count=held_src.kept_count,
                active_count=held_src.active_count,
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
        start_rule=START_RULE_FIVE_FRAME,
        end_frame=eff_end,
        stop_frame=eff_stop,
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
    stop_frame: int | None = None,
    end_frame: int | None = None,
    run_seed: int = 0,
    noise_recorder: HistoryNoiseRecorder | None = None,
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
    Refuses any request reaching exclusive ``stop_frame``.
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
    eff_stop, eff_end = _enforce_exclusive_stop_frame(
        ref_idx, stop_frame=stop_frame, end_frame=end_frame, min_first_target=int(ref_idx[N_HISTORY - 1]) + 1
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
        if int(ref_idx[pos]) >= eff_stop:
            raise ValueError(
                f"Refused reference latent read at frame {int(ref_idx[pos])} >= exclusive stop_frame={eff_stop}."
            )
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
    anchor = cached_real[0].unsqueeze(0).unsqueeze(0)
    anchor_action = norm_act_t[0:1].unsqueeze(0)
    noise = torch.full((1, N_HISTORY), INFER_HIST_NOISE, device=dev, dtype=torch.float32)
    anchor_frame = int(ref_idx[0])
    first_target_frame = int(ref_idx[N_HISTORY])

    trace: list[ActionTraceRow] = []
    fork_devices = [dev.index if dev.index is not None else 0] if dev.type == "cuda" else []
    if noise_recorder is not None:
        noise_recorder.reset(run_seed)

    with torch.random.fork_rng(devices=fork_devices), torch.no_grad():
        torch.manual_seed(int(run_seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed(int(run_seed))
        _rollout_gen = torch.Generator(device=dev)
        _rollout_gen.manual_seed(int(run_seed))

        for k in range(N_HISTORY, U):
            target_frame = int(ref_idx[k])
            hist_positions = list(range(k - N_HISTORY, k))
            newly_read: list[int] = []
            hist_tensors: list[torch.Tensor] = []
            for pos in hist_positions:
                if pos not in cached_real:
                    newly_read.append(int(ref_idx[pos]))
                hist_tensors.append(_fetch_real_latent(pos))

            z_hist = torch.stack(hist_tensors, dim=0).unsqueeze(0)
            actions_6 = norm_act_t[k - N_HISTORY : k + 1].unsqueeze(0)
            step_idx = k - N_HISTORY + 1
            trace.append(
                ActionTraceRow(
                    step_index=step_idx,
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
            if noise_recorder is not None:
                noise_recorder.record_infer(step_index=step_idx, ar_step=step_idx - 1)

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
                statuses.append(STATUS_PREDICTED)

    return RolloutResult(
        frame_indices=ref_idx.copy(),
        latents=out_latents,
        statuses=tuple(statuses),
        trace=tuple(trace),
        control_rule=CONTROL_TRUE_HISTORY,
        method=METHOD_TRUE_HISTORY,
        start_rule=START_RULE_FIVE_FRAME,
        end_frame=eff_end,
        stop_frame=eff_stop,
        run_seed=int(run_seed),
        generator_reset_before_frame=first_target_frame,
        frames=None if pred_frames is None else tuple(pred_frames),
    )


def load_seed_latent_file(
    seed_latent_path: Path | str,
    *,
    variant: int = 0,
    start_rule: str = START_RULE_FIVE_FRAME,
) -> dict:
    """Read a ``forecast_seed`` latent HDF5 file, rejecting other roles before reads."""
    if start_rule not in VALID_START_RULES:
        raise ValueError(f"Unsupported start_rule {start_rule!r}.")
    expected_len = N_HISTORY if start_rule == START_RULE_FIVE_FRAME else 1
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
                "use a forecast_seed input."
            )
        raw_frame = np.asarray(f["raw_frame"][:], dtype=np.int64)
        if start_rule == START_RULE_FIVE_FRAME:
            if len(raw_frame) != expected_len:
                raise ValueError(
                    f"Seed latent file {fp} must contain exactly {expected_len} observations, got {len(raw_frame)}."
                )
            z = _extract_latent_variant(f["z"][:], variant=variant)
        else:
            if len(raw_frame) < 1:
                raise ValueError(f"Seed latent file {fp} must contain at least 1 observation.")
            raw_frame = raw_frame[:1]
            z = _extract_latent_variant(f["z"][:1], variant=variant)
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
    stop_frame: int | None = None,
    run_seed: int = 0,
    noise_recorder: HistoryNoiseRecorder | None = None,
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
            stop_frame=stop_frame,
            run_seed=run_seed,
            noise_recorder=noise_recorder,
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
    """Select the lowest fixed-horizon validation loss among eligible final-stage checkpoints."""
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
    parser.add_argument("--seed-latents", default=None, help="Forecast seed latent HDF5 (normal rollout).")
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
    parser.add_argument(
        "--start-rule",
        choices=sorted(VALID_START_RULES),
        default=START_RULE_FIVE_FRAME,
        help="Inference start rule: 'five_real_seed' (default) or labelled inference-only 'one_frame_repeat_5'.",
    )
    parser.add_argument(
        "--stop-frame",
        type=int,
        default=None,
        help="Explicit exclusive stop frame (refuses any rollout frame >= stop-frame).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Rollout generator seed reset before the first target step.")
    parser.add_argument("--width", type=int, default=176)
    parser.add_argument("--workspace-min", type=float, nargs=3, default=None)
    parser.add_argument("--workspace-max", type=float, nargs=3, default=None)
    parser.add_argument(
        "--rebind-workspace",
        action="store_true",
        help="Explicitly allow rebinding the dynamics model to another workspace (e.g. from --true-history file attributes).",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--out-latents", required=True, help="Output HDF5 path for rolled-out latents.")
    parser.add_argument("--out-trace", default=None, help="Optional TSV path for per-step action trace.")
    parser.add_argument("--out-noise-log", default=None, help="Optional TSV path for recorded history-noise draws.")
    args = parser.parse_args(argv)

    if (args.workspace_min is None) != (args.workspace_max is None):
        raise ValueError("Both --workspace-min and --workspace-max must be provided together.")

    amean = astd = None
    if args.action_norm is not None:
        norm = np.load(args.action_norm)
        amean, astd = norm["action_mean"], norm["action_std"]

    recorder = HistoryNoiseRecorder(seed=args.seed, device=args.device) if args.out_noise_log else None

    if args.true_history is not None:
        if args.seed_latents is not None or args.seed_episode is not None:
            raise ValueError("--true-history cannot be combined with --seed-latents or --seed-episode.")
        if args.start_rule != START_RULE_FIVE_FRAME:
            raise ValueError("--true-history requires start_rule='five_real_seed'.")
        ws_min = args.workspace_min
        ws_max = args.workspace_max
        file_ws_min = file_ws_max = None
        with h5py.File(args.true_history, "r") as hf:
            if "workspace_min_m" in hf.attrs and "workspace_max_m" in hf.attrs:
                file_ws_min = np.asarray(hf.attrs["workspace_min_m"], dtype=np.float32)
                file_ws_max = np.asarray(hf.attrs["workspace_max_m"], dtype=np.float32)
        if ws_min is None and args.rebind_workspace:
            if file_ws_min is None or file_ws_max is None:
                raise ValueError(
                    f"--rebind-workspace requires workspace_min_m/workspace_max_m attributes in {args.true_history} "
                    "or explicit --workspace-min/--workspace-max."
                )
            ws_min, ws_max = file_ws_min, file_ws_max
        model, mean, std = load_frozen_dynamics(
            args.checkpoint,
            width=args.width,
            action_mean=amean,
            action_std=astd,
            workspace_min_m=ws_min,
            workspace_max_m=ws_max,
            device=args.device,
        )
        if ws_min is None and file_ws_min is not None and file_ws_max is not None:
            model_lo = model.lo.detach().cpu().numpy().astype(np.float32)
            model_hi = (model_lo + model.vs.detach().cpu().numpy().astype(np.float32) * float(GRID)).astype(np.float32)
            if not (np.allclose(model_lo, file_ws_min, atol=1e-5) and np.allclose(model_hi, file_ws_max, atol=1e-5)):
                raise ValueError(
                    f"Refusing --true-history {args.true_history}: file workspace ({file_ws_min.tolist()}, "
                    f"{file_ws_max.tolist()}) differs from model workspace ({model_lo.tolist()}, {model_hi.tolist()}). "
                    "Pass --rebind-workspace or explicit --workspace-min/--workspace-max to rebind."
                )
        result = run_true_history_from_file(
            args.true_history,
            model=model,
            action_mean=mean,
            action_std=std,
            stop_frame=args.stop_frame,
            run_seed=args.seed,
            noise_recorder=recorder,
            device=args.device,
            bf16=args.bf16,
        )
    else:
        if args.seed_latents is None or args.seed_episode is None:
            raise ValueError("Normal rollout requires --seed-latents and --seed-episode.")
        seed_lat = load_seed_latent_file(args.seed_latents, start_rule=args.start_rule)
        seed_ctrl = load_seed_controls_file(args.seed_episode)
        roster_end_frame = int(seed_ctrl["metadata"]["end_frame"])
        stop_frame = args.stop_frame if args.stop_frame is not None else roster_end_frame
        ws_min = args.workspace_min if args.workspace_min is not None else seed_ctrl["workspace_min_m"]
        ws_max = args.workspace_max if args.workspace_max is not None else seed_ctrl["workspace_max_m"]
        model, mean, std = load_frozen_dynamics(
            args.checkpoint,
            width=args.width,
            action_mean=amean,
            action_std=astd,
            workspace_min_m=ws_min,
            workspace_max_m=ws_max,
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
            start_rule=args.start_rule,
            stop_frame=stop_frame,
            end_frame=roster_end_frame,
            run_seed=args.seed,
            noise_recorder=recorder,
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
        h5.attrs["start_rule"] = result.start_rule
        h5.attrs["end_frame"] = int(result.end_frame) if result.end_frame is not None else -1
        h5.attrs["stop_frame"] = int(result.stop_frame) if result.stop_frame is not None else -1
        h5.attrs["run_seed"] = int(result.run_seed)
        h5.attrs["generator_reset_before_frame"] = (
            int(result.generator_reset_before_frame) if result.generator_reset_before_frame is not None else -1
        )
    if args.out_trace is not None:
        write_action_trace_tsv(args.out_trace, result.trace)
    if args.out_noise_log is not None and recorder is not None:
        recorder.write_tsv(args.out_noise_log)
    print(
        f"[rollout] method={result.method} start={result.start_rule} stop={result.stop_frame} "
        f"frames={len(result.frame_indices)} steps={len(result.trace)} -> {out_h5}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
