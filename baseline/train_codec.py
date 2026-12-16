"""Object-only autoencoder trainer, resumable checkpointing, and frozen diagnostic checks.

Follows the executable recipe in ``scripts/train_vae.py`` adapted to object-only
``wsim_episode_v1`` files under Contract Updates 1, 3, 4, and 6:
- Scene occupancy alone (no robot-class, tactile, scan background, wrist holdout,
  gripper weighting, or full-scene free-space carving).
- Three-phase schedule: 10 voxel epochs, 10 frozen-autoencoder epochs with
  particle weight 1.0, then joint training with particle weight 0.3.
- Render objective: ``4 * (L_RGB + 0.5 * L_SSIM + L_LPIPS) + 2 * L_depth``,
  retaining the released full-recipe object weighting in ``render_round_loss``
  (``obj_alpha=9.0``, ``obj_band_px=10``, ``band_outside_valid=False``).
- Head seeding follows ``scripts/train_vae.py`` lines 249-264: 50% ground-truth
  finest occupancy and 50% detached predicted finest occupancy during training
  (capped at 100,000 seeds), predicted occupancy only during validation and
  inference, with clean empty-head handling.
- Full-precision observation training, gradient clipping at 10, released epoch
  cosine scheduler, and ``up_finest`` feature hook.
- Verified local VGG16 perceptual weights only (never substitutes AlexNet or a
  synthetic loss and never downloads implicitly).
- Pre-step finite loss and gradient checks, preserved ``last_valid.pth``
  checkpoint, full RNG state restoration, and ``curve.tsv`` logging with
  wall-clock time per update for preemptible cluster queues.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import copy
import hashlib
import json
import os
import random
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline.codec import (
    DEFAULT_GRID,
    DEFAULT_MAX_CONSISTENCY_POINTS,
    DEFAULT_MAX_POINTS,
    DEFAULT_MAX_SEEDS,
    CodecConfig,
    ColorTransform,
    ObjectCodec,
    build_object_codec,
    rebind_codec_workspace,
    rgb_u8_to_signed,
    sample_consistency_indices,
    sample_point_indices,
)
from baseline.episode import (
    TRAINING_ROLES,
    EpisodeAccessError,
    EpisodeReader,
    FramePointCloud,
    RawRenderViewPayload,
    RenderView,
    WorkspaceBounds,
)
from baseline.view_support import (
    DEFAULT_MONITOR_EVERY_UPDATES,
    DEFAULT_MONITOR_MAX_RECORDINGS,
    DEFAULT_SUPPORT_COVERAGE_DILATE_PX,
    DEFAULT_SUPPORT_COVERAGE_MIN,
    DEFAULT_SUPPORT_INSIDE_MIN,
    DEFAULT_SUPPORT_MODE,
    DEFAULT_SUPPORT_UNKNOWN_CLOSE_PX,
    DEFAULT_SUPPORT_UNKNOWN_DILATE_PX,
    REMEDY_G_OBJ_ALPHA,
    REMEDY_G_OBJ_BAND_PX,
    REMEDY_G_SUPPORT_MODE,
    REMEDY_G_VIEW_SUPPORT_RULE,
    SUPERVISION_RECIPE_DEFAULT,
    SUPERVISION_RECIPE_REMEDY_G,
    VALID_SUPERVISION_RECIPES,
    VALID_SUPPORT_MODES,
    VALID_VIEW_SUPPORT_RULES,
    ObjectVisibilityMonitor,
    ViewSupportConfig,
    compute_frame_view_support_from_reader,
    compute_frame_view_support_from_views,
    compute_unknown_pixel_mask,
    filter_cloud_cells_3d,
    render_round_loss_area_balanced,
    render_round_loss_with_support,
    resolve_supervision_recipe_args,
    select_usable_view_positions,
)
from models.gsplat_render_loss import render_depth_loss, render_round_loss
from models.losses import (
    compute_occupancy_loss,
    compute_occupancy_targets,
    compute_rgb_target,
)
from models.seed_upsample import local_chamfer_loss

VGG16_CHECKPOINT_FILENAME = "vgg16-397923af.pth"
VGG16_SHA256_PREFIX = "397923af"

DEFAULT_PHASE_A = 10
DEFAULT_PHASE_B = 10
DEFAULT_N_EPOCHS = 500
DEFAULT_ITERS = 500
DEFAULT_LR = 2e-4
DEFAULT_MIN_LR = 1e-5
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_WARMUP = 2
DEFAULT_GRAD_CLIP = 10.0
DEFAULT_LATENT_NOISE_MAX = 0.03
DEFAULT_CONSISTENCY_WEIGHT = 100.0
DEFAULT_CHAMFER_RGB_WEIGHT = 0.1
DEFAULT_RENDER_RGB_WEIGHT = 4.0
DEFAULT_RENDER_SSIM_WEIGHT = 0.5
DEFAULT_RENDER_LPIPS_WEIGHT = 1.0
DEFAULT_RENDER_DEPTH_WEIGHT = 2.0
DEFAULT_RENDER_OBJ_ALPHA = 9.0
DEFAULT_RENDER_OBJ_BAND_PX = 10
DEFAULT_RENDER_BAND_OUTSIDE_VALID = False
DEFAULT_FAST_LOADER = False
DEFAULT_CACHE_MB = 4096.0
DEFAULT_PREFETCH_STEPS = 2
DEFAULT_PREFETCH_MAX_MB = 1024.0
DEFAULT_DECODE_WORKERS = 4
DEFAULT_MAX_OPEN_READERS = 64

PHASE_PLAN_DEFAULT = "default"
PHASE_PLAN_JOINT_ONLY = "joint_only"
PHASE_PLAN_FROZEN_ENCODER = "frozen_encoder"
VALID_PHASE_PLANS = frozenset({PHASE_PLAN_DEFAULT, PHASE_PLAN_JOINT_ONLY, PHASE_PLAN_FROZEN_ENCODER})

CURVE_COLUMNS = (
    "attempt_id",
    "global_step",
    "epoch",
    "epoch_step",
    "phase",
    "recording_id",
    "frame_index",
    "pass_index",
    "pass_pos",
    "lr",
    "total",
    "occ_bce_sum",
    "occ_rgb",
    "consistency_weighted",
    "chamfer_weighted",
    "render_l1",
    "render_dssim",
    "render_lpips",
    "render_rgb_weighted",
    "render_depth",
    "render_depth_weighted",
    "grad_norm",
    "loss_finite",
    "grad_finite",
    "stepped",
    "empty_head",
    "used_gt_seeds",
    "n_seeds",
    "n_usable_views",
    "n_render_views",
    "n_depth_views",
    "render_skipped_no_usable_views",
    "view_sampling_adaptation",
    "view_support_rule",
    "noise_std",
    "sample_seed",
    "consistency_seed",
    "view_draw_seed",
    "update_time_s",
)


@dataclass(frozen=True)
class PhaseState:
    """Resolved schedule flags for a training epoch."""

    epoch: int
    name: str
    seed_active: bool
    vae_frozen: bool
    particle_weight: float
    encoder_frozen: bool = False


def phase_schedule(
    epoch: int,
    *,
    phase_a: int = DEFAULT_PHASE_A,
    phase_b: int = DEFAULT_PHASE_B,
    phase_plan: str = PHASE_PLAN_DEFAULT,
) -> PhaseState:
    """Resolve the training phase schedule and freeze flags for ``epoch``.

    Supports:
    - ``default``: three-stage schedule (voxel -> frozen-VAE head -> joint).
    - ``joint_only``: joint phase from epoch 0 (all codec and head parameters trainable).
    - ``frozen_encoder``: joint objective with encoder (and its running buffers) frozen,
      training decoder and particle head only.
    """
    ep = int(epoch)
    if ep < 0:
        raise ValueError(f"epoch must be >= 0, got {ep}")
    if phase_plan not in VALID_PHASE_PLANS:
        raise ValueError(f"Unsupported phase_plan={phase_plan!r}; expected one of {sorted(VALID_PHASE_PLANS)}.")
    if phase_plan == PHASE_PLAN_JOINT_ONLY:
        return PhaseState(
            epoch=ep,
            name="phase_c_joint",
            seed_active=True,
            vae_frozen=False,
            particle_weight=0.3,
            encoder_frozen=False,
        )
    if phase_plan == PHASE_PLAN_FROZEN_ENCODER:
        return PhaseState(
            epoch=ep,
            name="phase_c_frozen_encoder",
            seed_active=True,
            vae_frozen=False,
            particle_weight=0.3,
            encoder_frozen=True,
        )
    if ep < phase_a:
        return PhaseState(
            epoch=ep,
            name="phase_a_voxel",
            seed_active=False,
            vae_frozen=False,
            particle_weight=0.0,
            encoder_frozen=False,
        )
    if ep < phase_a + phase_b:
        return PhaseState(
            epoch=ep,
            name="phase_b_frozen_vae",
            seed_active=True,
            vae_frozen=True,
            particle_weight=1.0,
            encoder_frozen=True,
        )
    return PhaseState(
        epoch=ep,
        name="phase_c_joint",
        seed_active=True,
        vae_frozen=False,
        particle_weight=0.3,
        encoder_frozen=False,
    )


def apply_phase_freeze(codec: ObjectCodec, phase: PhaseState, *, train: bool = True) -> None:
    """Apply exact ``requires_grad`` and ``train/eval`` flags for ``phase``."""
    if phase.vae_frozen:
        codec.vae.requires_grad_(False)
        codec.vae.eval()
    elif phase.encoder_frozen:
        codec.vae.requires_grad_(True)
        codec.vae.encoder.requires_grad_(False)
        if train:
            codec.vae.train()
            # Keep encoder and all encoder running buffers strictly frozen.
            codec.vae.encoder.eval()
        else:
            codec.vae.eval()
    else:
        codec.vae.requires_grad_(True)
        if train:
            codec.vae.train()
        else:
            codec.vae.eval()
    codec.head.requires_grad_(phase.seed_active)
    if train and phase.seed_active:
        codec.head.train()
    else:
        codec.head.eval()


def lr_multiplier(
    epoch: int,
    *,
    lr: float = DEFAULT_LR,
    min_lr: float = DEFAULT_MIN_LR,
    warmup: int = DEFAULT_WARMUP,
    n_epochs: int = DEFAULT_N_EPOCHS,
) -> float:
    """Warmup + cosine decay multiplier matching ``scripts/train_vae.py``."""
    if epoch < warmup:
        return float(epoch + 1) / float(max(1, warmup))
    cos = 0.5 * (1.0 + np.cos(np.pi * min(1.0, float(epoch - warmup) / float(max(1, n_epochs - warmup)))))
    return float((min_lr + (lr - min_lr) * cos) / lr)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_local_vgg16_weights(explicit_path: str | Path | None = None) -> Path | None:
    """Locate a verified local torchvision VGG16 weights file without downloading."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    torch_home = os.environ.get("TORCH_HOME")
    if torch_home:
        candidates.append(Path(torch_home) / "hub" / "checkpoints" / VGG16_CHECKPOINT_FILENAME)
    candidates.append(Path(torch.hub.get_dir()) / "checkpoints" / VGG16_CHECKPOINT_FILENAME)
    candidates.append(Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / VGG16_CHECKPOINT_FILENAME)
    for p in candidates:
        if p.is_file():
            return p
    return None


def load_local_vgg_lpips(
    device: str | torch.device = "cuda",
    *,
    vgg_weights_path: str | Path | None = None,
    verify_sha256: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load real VGG16 LPIPS strictly offline from verified local weights.

    Never downloads weights and never substitutes AlexNet or a synthetic loss.
    """
    weights_file = find_local_vgg16_weights(vgg_weights_path)
    if weights_file is None:
        raise FileNotFoundError(
            f"Verified local VGG16 backbone weights ({VGG16_CHECKPOINT_FILENAME}) were not found "
            "(check TORCH_HOME or pass --vgg-weights). Implicit downloads and synthetic substitutes are forbidden."
        )
    digest = _sha256_file(weights_file) if verify_sha256 else None
    if digest is not None and not digest.startswith(VGG16_SHA256_PREFIX):
        raise ValueError(
            f"VGG16 weights checksum mismatch at {weights_file}: got sha256={digest}, "
            f"expected prefix {VGG16_SHA256_PREFIX!r}."
        )

    # pnet_rand=True prevents torchvision from attempting any network download;
    # pretrained=True loads lpips's local bundled v0.1/vgg.pth linear calibration weights.
    fn = lpips.LPIPS(net="vgg", pretrained=True, pnet_rand=True, verbose=False)
    state = torch.load(weights_file, map_location="cpu", weights_only=True)
    slice_ranges = [
        (fn.net.slice1, 0, 4),
        (fn.net.slice2, 4, 9),
        (fn.net.slice3, 9, 16),
        (fn.net.slice4, 16, 23),
        (fn.net.slice5, 23, 30),
    ]
    loaded_tensors = 0
    for sl, start, end in slice_ranges:
        for idx in range(start, end):
            mod = sl._modules.get(str(idx))
            if mod is None:
                continue
            w_key = f"features.{idx}.weight"
            b_key = f"features.{idx}.bias"
            if w_key in state:
                mod.weight.data.copy_(state[w_key])
                loaded_tensors += 1
            if b_key in state:
                mod.bias.data.copy_(state[b_key])
                loaded_tensors += 1
    if loaded_tensors != 26:
        raise RuntimeError(f"Expected 26 VGG16 conv weight/bias tensors loaded, got {loaded_tensors}.")

    lpips_lin_params = sum(p.numel() for lin in fn.lins for p in lin.parameters())
    vgg_backbone_params = sum(p.numel() for p in fn.net.parameters())
    if lpips_lin_params == 0 or vgg_backbone_params == 0:
        raise RuntimeError("Loaded VGG LPIPS model has zero parameters.")
    for name, p in fn.named_parameters():
        if not bool(torch.isfinite(p).all()):
            raise RuntimeError(f"Non-finite weight in loaded VGG LPIPS parameter {name!r}.")

    fn = fn.to(device).eval()
    fn.requires_grad_(False)
    fn.to(memory_format=torch.channels_last)
    info = {
        "label": f"local_vgg_lpips:{weights_file}",
        "weights_path": str(weights_file),
        "sha256": digest,
        "loaded_vgg_tensors": loaded_tensors,
        "vgg_backbone_params": int(vgg_backbone_params),
        "lpips_linear_params": int(lpips_lin_params),
    }
    return fn, info


def load_frame_subset_tsv(path: str | Path) -> dict[str, list[int]]:
    """Load an explicit training frame subset TSV with columns ``recording_id`` and ``frame`` (Update 10)."""
    p = Path(path)
    lines = [
        ln.strip()
        for ln in p.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"{p}: frame subset TSV is empty.")
    header = lines[0].split("\t")
    if "recording_id" not in header or "frame" not in header:
        raise ValueError(f"{p}: expected TSV columns 'recording_id' and 'frame', got {header}.")
    rec_col = header.index("recording_id")
    frame_col = header.index("frame")
    subset: dict[str, list[int]] = {}
    seen: dict[str, set[int]] = {}
    for line_no, ln in enumerate(lines[1:], start=2):
        parts = ln.split("\t")
        if len(parts) <= max(rec_col, frame_col):
            raise ValueError(f"{p}:{line_no}: malformed row {ln!r}.")
        rec_id = parts[rec_col].strip()
        if not rec_id:
            raise ValueError(f"{p}:{line_no}: empty recording_id.")
        frame_idx = int(parts[frame_col].strip())
        if rec_id not in subset:
            subset[rec_id] = []
            seen[rec_id] = set()
        if frame_idx not in seen[rec_id]:
            seen[rec_id].add(frame_idx)
            subset[rec_id].append(frame_idx)
    if not subset:
        raise ValueError(f"{p}: frame subset TSV contains zero frame rows.")
    return subset


def write_frames_tsv(path: str | Path, rows: Sequence[tuple[str, int]]) -> Path:
    """Write consumed or admitted ``(recording_id, frame)`` pairs to a TSV file (Update 10)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("recording_id\tframe\n")
        for rec_id, frame_idx in rows:
            f.write(f"{rec_id}\t{int(frame_idx)}\n")
    os.replace(tmp, dst)
    return dst


class FramePassSampler:
    """Draw frames without replacement over all admitted frames, reshuffling each pass (Update 9).

    Every pass permutation is deterministically reproducible from ``(seed, pass_index)``
    and its ``state_dict`` uses plain Python integers compatible with ``weights_only=True``.
    """

    def __init__(self, num_items: int, seed: int = 1701) -> None:
        if int(num_items) <= 0:
            raise ValueError(f"num_items must be > 0, got {num_items}.")
        self.num_items = int(num_items)
        self.seed = int(seed)
        self.pass_index = 0
        self.cursor = 0
        self.order = self._make_order(0)

    def _make_order(self, pass_index: int) -> list[int]:
        ss = np.random.SeedSequence([self.seed, int(pass_index)])
        rng = np.random.default_rng(ss)
        return [int(i) for i in rng.permutation(self.num_items)]

    def next(self) -> tuple[int, int, int]:
        """Return ``(dataset_index, pass_index, position_in_pass)``."""
        if self.cursor >= self.num_items:
            self.pass_index += 1
            self.cursor = 0
            self.order = self._make_order(self.pass_index)
        pos = self.cursor
        item = self.order[pos]
        self.cursor += 1
        return item, self.pass_index, pos

    def state_dict(self) -> dict[str, int]:
        return {
            "num_items": int(self.num_items),
            "seed": int(self.seed),
            "pass_index": int(self.pass_index),
            "cursor": int(self.cursor),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["num_items"]) != self.num_items:
            raise ValueError(
                f"FramePassSampler num_items mismatch on resume: ckpt={state['num_items']} vs current={self.num_items}."
            )
        self.seed = int(state["seed"])
        self.pass_index = int(state["pass_index"])
        self.cursor = int(state["cursor"])
        self.order = self._make_order(self.pass_index)


MANIFEST_SPOT_CHECK_COUNT = 8
RESUME_FULL_VERIFY_MAX_FILES = 32


def _select_manifest_verify_indices(
    matched_indices: Sequence[int],
    *,
    full_verify: bool,
    sample_size: int = MANIFEST_SPOT_CHECK_COUNT,
) -> set[int]:
    n = len(matched_indices)
    if n == 0:
        return set()
    if full_verify or n <= sample_size:
        return set(matched_indices)
    if sample_size <= 1:
        return {matched_indices[0]}
    positions = {int(round(i * (n - 1) / (sample_size - 1))) for i in range(sample_size)}
    return {matched_indices[pos] for pos in positions}


def load_episode_manifest(path: str | Path) -> tuple[list[Path], dict[str, str], dict[str, int]]:
    """Load episode paths, resolved-path SHA-256 digests, and optional byte sizes from a list or TSV.

    Digests and sizes are keyed strictly by resolved full path (never basename). When a
    ``bytes`` or ``size_bytes`` column is present, each listed file's size is checked via ``stat()``.
    """
    p = Path(path)
    lines = [
        ln.strip()
        for ln in p.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"{p}: episode list file is empty.")
    header = lines[0].split("\t")
    paths: list[Path] = []
    digests: dict[str, str] = {}
    sizes: dict[str, int] = {}
    if "path" in header:
        col = header.index("path")
        sha_col = header.index("sha256") if "sha256" in header else None
        bytes_col = (
            header.index("bytes")
            if "bytes" in header
            else (header.index("size_bytes") if "size_bytes" in header else None)
        )
        for line_no, ln in enumerate(lines[1:], start=2):
            parts = ln.split("\t")
            if len(parts) <= col:
                continue
            item = Path(parts[col].strip())
            fp = item if item.is_absolute() else (p.parent / item)
            paths.append(fp)
            resolved_key = str(fp.resolve())
            if bytes_col is not None and len(parts) > bytes_col and parts[bytes_col].strip():
                expected_bytes = int(parts[bytes_col].strip())
                actual_bytes = fp.stat().st_size
                if actual_bytes != expected_bytes:
                    raise ValueError(
                        f"{p}:{line_no}: byte size mismatch for {fp}: got {actual_bytes}, expected {expected_bytes}."
                    )
                sizes[resolved_key] = expected_bytes
            if sha_col is not None and len(parts) > sha_col:
                sha = parts[sha_col].strip().lower()
                if not sha:
                    raise ValueError(f"{p}:{line_no}: empty sha256 digest for {fp}.")
                digests[resolved_key] = sha
    else:
        for ln in lines:
            item = Path(ln)
            paths.append(item if item.is_absolute() else (p.parent / item))
    if not paths:
        raise ValueError(f"{p}: episode list file resolved to zero paths.")
    return paths, digests, sizes


def load_episode_paths_and_digests(path: str | Path) -> tuple[list[Path], dict[str, str]]:
    """Load episode paths (and optional resolved-path manifest SHA-256 digests) from a list or TSV file."""
    paths, digests, _ = load_episode_manifest(path)
    return paths, digests


def load_episode_paths_file(path: str | Path) -> list[Path]:
    """Load episode paths from a newline-delimited list or a TSV file containing a ``path`` column."""
    paths, _ = load_episode_paths_and_digests(path)
    return paths


class BoundedEpisodeReaderPool:
    """Thread-safe lease-counted LRU pool capping open ``EpisodeReader`` HDF5 handles."""

    def __init__(self, open_fn: Callable[[int], EpisodeReader], *, max_open: int = DEFAULT_MAX_OPEN_READERS) -> None:
        if int(max_open) < 1:
            raise ValueError(f"max_open_readers must be >= 1, got {max_open}.")
        self._open_fn = open_fn
        self.max_open = int(max_open)
        self._lock = threading.Lock()
        self._pool: OrderedDict[int, EpisodeReader] = OrderedDict()
        self._leases: dict[int, int] = {}
        self.opens = 0
        self.hits = 0
        self.evictions = 0
        self.peak_open = 0

    def _evict_idle_locked(self, target_size: int) -> list[EpisodeReader]:
        to_close: list[EpisodeReader] = []
        if len(self._pool) <= target_size:
            return to_close
        for k in list(self._pool.keys()):
            if len(self._pool) <= target_size:
                break
            if self._leases.get(k, 0) == 0:
                to_close.append(self._pool.pop(k))
                self.evictions += 1
        return to_close

    def acquire(self, ei: int) -> EpisodeReader:
        key = int(ei)
        to_close: list[EpisodeReader] = []
        with self._lock:
            existing = self._pool.get(key)
            if existing is not None:
                self._pool.move_to_end(key)
                self._leases[key] = self._leases.get(key, 0) + 1
                self.hits += 1
                return existing
            # Evict down to max_open - 1 before opening so open count never exceeds max_open.
            to_close = self._evict_idle_locked(self.max_open - 1)
        for r in to_close:
            r.close()

        new_reader = self._open_fn(key)
        extra_close: list[EpisodeReader] = []
        with self._lock:
            raced = self._pool.get(key)
            if raced is not None:
                self._pool.move_to_end(key)
                self._leases[key] = self._leases.get(key, 0) + 1
                self.hits += 1
                extra_close.append(new_reader)
                result = raced
            else:
                extra_close.extend(self._evict_idle_locked(self.max_open - 1))
                self._pool[key] = new_reader
                self._leases[key] = 1
                self.opens += 1
                if len(self._pool) > self.peak_open:
                    self.peak_open = len(self._pool)
                result = new_reader
        for r in extra_close:
            r.close()
        return result

    def release(self, ei: int) -> None:
        key = int(ei)
        to_close: list[EpisodeReader] = []
        with self._lock:
            cnt = self._leases.get(key, 0)
            if cnt <= 1:
                self._leases.pop(key, None)
            else:
                self._leases[key] = cnt - 1
            if len(self._pool) > self.max_open:
                to_close = self._evict_idle_locked(self.max_open)
        for r in to_close:
            r.close()

    @contextmanager
    def lease(self, ei: int) -> Iterator[EpisodeReader]:
        reader = self.acquire(ei)
        try:
            yield reader
        finally:
            self.release(ei)

    def get_unleased(self, ei: int) -> EpisodeReader:
        reader = self.acquire(ei)
        self.release(ei)
        return reader

    def peek(self, ei: int) -> EpisodeReader | None:
        with self._lock:
            return self._pool.get(int(ei))

    def close_all(self) -> None:
        with self._lock:
            to_close = list(self._pool.values())
            self._pool.clear()
            self._leases.clear()
        for r in to_close:
            r.close()

    @property
    def open_count(self) -> int:
        with self._lock:
            return len(self._pool)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "max_open": self.max_open,
                "current_open": len(self._pool),
                "peak_open": self.peak_open,
                "opens": self.opens,
                "hits": self.hits,
                "evictions": self.evictions,
            }


class _LazyReaderView:
    """Sequence-compatible view exposing lazy pooled ``EpisodeReader`` lookup by episode index."""

    def __init__(self, dataset: "ObjectEpisodeDataset") -> None:
        self._ds = dataset

    def __len__(self) -> int:
        return len(self._ds.paths)

    def __getitem__(self, ei: int) -> EpisodeReader:
        idx = int(ei)
        if idx < 0:
            idx += len(self._ds.paths)
        if idx < 0 or idx >= len(self._ds.paths):
            raise IndexError(idx)
        return self._ds._reader_pool.get_unleased(idx)


class ObjectEpisodeDataset:
    """Training/validation collection of ``wsim_episode_v1`` episodes with lazy bounded reader pooling.

    Validates every episode's role, workspace, and frame index during initialization, keeps
    only compact per-episode metadata in memory, and opens HDF5 ``EpisodeReader`` handles
    lazily in a thread-safe LRU pool capped at ``max_open_readers`` (default 64).
    Rejects ``development_reference`` and ``forecast_seed`` before any array read.
    When ``frame_subset`` or ``frame_subset_tsv`` is provided (Update 10), only
    the explicitly listed absolute frames are indexed or read.
    """

    def __init__(
        self,
        episode_paths: Sequence[str | Path],
        *,
        workspace: WorkspaceBounds | None = None,
        allowed_roles: Sequence[str] = tuple(sorted(TRAINING_ROLES)),
        frame_subset: dict[str, Sequence[int]] | None = None,
        frame_subset_tsv: str | Path | None = None,
        manifest_digests: Mapping[str | Path, str | tuple[str, int] | Mapping[str, Any]] | None = None,
        manifest_sizes: Mapping[str | Path, int] | None = None,
        max_open_readers: int = DEFAULT_MAX_OPEN_READERS,
        context: str = "ObjectEpisodeDataset",
    ) -> None:
        if not episode_paths:
            raise ValueError(f"{context}: episode_paths must be non-empty.")
        if frame_subset is not None and frame_subset_tsv is not None:
            raise ValueError(f"{context}: specify at most one of frame_subset or frame_subset_tsv.")
        resolved_subset = (
            load_frame_subset_tsv(frame_subset_tsv)
            if frame_subset_tsv is not None
            else ({k: [int(v) for v in vs] for k, vs in frame_subset.items()} if frame_subset is not None else None)
        )
        self.paths = [Path(p) for p in episode_paths]
        self._manifest_digests: dict[str, str] = {}
        self._manifest_sizes: dict[str, int] = {}
        if manifest_digests is not None:
            for k, v in manifest_digests.items():
                rk = str(Path(k).resolve())
                if isinstance(v, Mapping):
                    sha_val = str(v["sha256"]).strip().lower()
                    if not sha_val:
                        raise ValueError(f"{context}: empty manifest sha256 for {k}.")
                    self._manifest_digests[rk] = sha_val
                    sz = v.get("bytes", v.get("size_bytes"))
                    if sz is not None:
                        self._manifest_sizes[rk] = int(sz)
                elif isinstance(v, tuple) and len(v) == 2:
                    sha_val = str(v[0]).strip().lower()
                    if not sha_val:
                        raise ValueError(f"{context}: empty manifest sha256 for {k}.")
                    self._manifest_digests[rk] = sha_val
                    if v[1] is not None:
                        self._manifest_sizes[rk] = int(v[1])
                else:
                    sha_val = str(v).strip().lower()
                    if not sha_val:
                        raise ValueError(f"{context}: empty manifest sha256 for {k}.")
                    self._manifest_digests[rk] = sha_val
        if manifest_sizes is not None:
            for k, sz in manifest_sizes.items():
                self._manifest_sizes[str(Path(k).resolve())] = int(sz)
        self._cached_dataset_identity: dict[str, Any] | None = None
        self._cached_dataset_identity_verified_all: bool = False
        self._allowed_roles = tuple(allowed_roles)
        self._context = str(context)
        self._recording_ids: list[str] = []
        self._uuids: list[str] = []
        self._frame_indices: list[np.ndarray] = []
        self.index: list[tuple[int, int]] = []
        self.last_norm_consumed_frames: list[tuple[str, int]] = []
        self._reader_pool = BoundedEpisodeReaderPool(self._open_episode_reader, max_open=max_open_readers)
        self.readers = _LazyReaderView(self)
        try:
            for ei, p in enumerate(self.paths):
                with EpisodeReader(
                    p,
                    allowed_roles=self._allowed_roles,
                    true_history=False,
                    workspace=workspace,
                    context=self._context,
                ) as r:
                    if workspace is None:
                        workspace = r.workspace
                    self._recording_ids.append(r.header.recording_id)
                    self._uuids.append(r.header.uuid)
                    self._frame_indices.append(r.frame_indices.copy())
                    if resolved_subset is None:
                        for slot in range(len(r)):
                            self.index.append((ei, slot))
                    else:
                        rec_key = (
                            r.header.recording_id
                            if r.header.recording_id in resolved_subset
                            else (r.header.uuid if r.header.uuid in resolved_subset else None)
                        )
                        if rec_key is None:
                            raise EpisodeAccessError(
                                f"{context}: recording_id={r.header.recording_id!r} (uuid={r.header.uuid!r}) "
                                f"is absent from the explicit frame subset TSV."
                            )
                        for abs_frame in resolved_subset[rec_key]:
                            slot = r.slot_for_frame(int(abs_frame))
                            self.index.append((ei, slot))
        except Exception:
            self.close()
            raise
        if not self.index:
            self.close()
            raise EpisodeAccessError(f"{context}: zero frames admitted after applying frame subset.")
        assert workspace is not None
        self.workspace = workspace

    def _open_episode_reader(self, ei: int) -> EpisodeReader:
        return EpisodeReader(
            self.paths[int(ei)],
            allowed_roles=self._allowed_roles,
            true_history=False,
            workspace=self.workspace,
            context=self._context,
        )

    def acquire_reader(self, ei: int):
        """Lease a pooled ``EpisodeReader`` for episode ``ei`` (guaranteed open until exit)."""
        return self._reader_pool.lease(int(ei))

    def peek_reader(self, ei: int) -> EpisodeReader | None:
        return self._reader_pool.peek(int(ei))

    def recording_id_for_episode(self, ei: int) -> str:
        return self._recording_ids[int(ei)]

    def reader_pool_stats(self) -> dict[str, int]:
        return self._reader_pool.stats()

    def dataset_identity(
        self,
        *,
        is_resume: bool = False,
        verify_all_manifest_digests: bool = False,
    ) -> dict[str, Any]:
        """Return a deterministic ``weights_only=True``-safe fingerprint of input files and admitted frames.

        Manifest digests are matched strictly by resolved full path (never basename). Every
        manifest-matched file has its size checked when supplied, a deterministic fixed sample
        (up to ``MANIFEST_SPOT_CHECK_COUNT``) has its real SHA-256 verified against the manifest,
        and on ``--resume`` of small/fine-tuning runs (``<= RESUME_FULL_VERIFY_MAX_FILES`` files)
        every file's real SHA-256 is verified. Unlisted files are hashed directly.
        """
        full_verify = bool(
            verify_all_manifest_digests or (is_resume and len(self.paths) <= RESUME_FULL_VERIFY_MAX_FILES)
        )
        if self._cached_dataset_identity is not None and (
            not full_verify or self._cached_dataset_identity_verified_all
        ):
            return copy.deepcopy(self._cached_dataset_identity)
        frame_h = hashlib.sha256()
        for ei, slot in self.index:
            frame_h.update(f"{self._recording_ids[ei]}\t{int(self._frame_indices[ei][slot])}\n".encode("utf-8"))
        rec_h = hashlib.sha256()
        files_h = hashlib.sha256()
        raw_records: list[dict[str, Any]] = []
        matched_indices: list[int] = []
        for ei, p in enumerate(self.paths):
            rec_id = self._recording_ids[ei]
            rec_h.update(f"{rec_id}\n".encode("utf-8"))
            resolved_key = str(p.resolve())
            actual_bytes = int(p.stat().st_size)
            expected_bytes = self._manifest_sizes.get(resolved_key)
            if expected_bytes is not None and actual_bytes != expected_bytes:
                raise ValueError(
                    f"Episode manifest byte size mismatch for {p}: got {actual_bytes}, expected {expected_bytes}."
                )
            digest = self._manifest_digests.get(resolved_key)
            if digest is not None:
                digest_source = "manifest"
                matched_indices.append(ei)
            else:
                digest = _sha256_file(p)
                digest_source = "file_sha256"
            raw_records.append(
                {
                    "fp": p,
                    "recording_id": rec_id,
                    "path": str(p),
                    "size_bytes": actual_bytes,
                    "sha256": digest,
                    "source": digest_source,
                }
            )

        verify_indices = _select_manifest_verify_indices(matched_indices, full_verify=full_verify)
        for ei in sorted(verify_indices):
            rec = raw_records[ei]
            actual_sha = _sha256_file(rec["fp"])
            if actual_sha != rec["sha256"]:
                raise ValueError(
                    f"Episode manifest SHA-256 mismatch for {rec['fp']}: "
                    f"manifest={rec['sha256'][:16]} vs actual={actual_sha[:16]}."
                )

        input_files: list[dict[str, Any]] = []
        for rec in raw_records:
            files_h.update(f"{rec['recording_id']}\t{rec['sha256']}\n".encode("utf-8"))
            input_files.append(
                {
                    "recording_id": rec["recording_id"],
                    "path": rec["path"],
                    "size_bytes": rec["size_bytes"],
                    "sha256": rec["sha256"],
                    "source": rec["source"],
                }
            )
        identity = {
            "num_frames": int(len(self.index)),
            "num_episodes": int(len(self.paths)),
            "frame_list_sha256": frame_h.hexdigest(),
            "recording_ids_sha256": rec_h.hexdigest(),
            "input_files_sha256": files_h.hexdigest(),
            "input_files": input_files,
        }
        self._cached_dataset_identity = identity
        self._cached_dataset_identity_verified_all = full_verify or not matched_indices
        return copy.deepcopy(identity)

    def allowed_frames(self) -> list[tuple[str, int]]:
        """Return every admitted ``(recording_id, absolute_frame)`` pair in index order."""
        return [
            (self._recording_ids[ei], int(self._frame_indices[ei][slot]))
            for ei, slot in self.index
        ]

    def close(self) -> None:
        self._reader_pool.close_all()

    def __enter__(self) -> "ObjectEpisodeDataset":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.index)

    def get_frame(self, i: int) -> tuple[FramePointCloud, list[RenderView], EpisodeReader]:
        ei, slot = self.index[int(i)]
        with self.acquire_reader(ei) as reader:
            pts = reader.read_frame_points(slot)
            views = reader.read_frame_render_views(slot)
        return pts, views, reader

    def compute_norm_params(
        self,
        *,
        n_sample: int = 200,
        max_pts_per_frame: int = 4000,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute simulator-frame ``(pos_mean, pos_std)`` from admitted training frames only,
        matching ``AlohaPackedPCDataset.compute_norm_params``, and record consumed frames."""
        if len(self.index) == 0:
            raise ValueError("Cannot compute normalization statistics from an empty dataset.")
        rng = np.random.default_rng(int(seed))
        k = min(int(n_sample), len(self.index))
        chosen = rng.choice(len(self.index), size=k, replace=False)
        acc: list[np.ndarray] = []
        consumed: list[tuple[str, int]] = []
        for idx in chosen:
            ei, slot = self.index[int(idx)]
            with self.acquire_reader(ei) as reader:
                frame_cloud = reader.read_frame_points(
                    slot,
                    include_aux=False,
                    compact_in_bounds=True,
                    need_rgb=False,
                    verify_digest=True,
                )
                rec_id = reader.header.recording_id
            consumed.append((rec_id, int(frame_cloud.frame_index)))
            pts = frame_cloud.xyz_model_in_bounds
            if len(pts) == 0:
                continue
            if len(pts) > max_pts_per_frame:
                sel = rng.choice(len(pts), size=max_pts_per_frame, replace=False)
                pts = pts[sel]
            acc.append(pts)
        self.last_norm_consumed_frames = consumed
        if not acc:
            raise ValueError("No in-bounds points found across sampled training frames for normalization.")
        merged = np.concatenate(acc, axis=0)
        mean = merged.mean(axis=0).astype(np.float32)
        std = (merged.std(axis=0) + 1e-6).astype(np.float32)
        return mean, std


def compute_norm_params_from_paths(
    episode_paths: Sequence[str | Path],
    *,
    workspace: WorkspaceBounds | None = None,
    frame_subset: dict[str, Sequence[int]] | None = None,
    frame_subset_tsv: str | Path | None = None,
    consumed_out_path: str | Path | None = None,
    n_sample: int = 200,
    max_pts_per_frame: int = 4000,
    seed: int = 0,
    max_open_readers: int = DEFAULT_MAX_OPEN_READERS,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience entry point enforcing ``TRAINING_ROLES`` and optional frame subset before normalization."""
    with ObjectEpisodeDataset(
        episode_paths,
        workspace=workspace,
        allowed_roles=tuple(sorted(TRAINING_ROLES)),
        frame_subset=frame_subset,
        frame_subset_tsv=frame_subset_tsv,
        max_open_readers=max_open_readers,
        context="compute_norm_params",
    ) as ds:
        mean, std = ds.compute_norm_params(n_sample=n_sample, max_pts_per_frame=max_pts_per_frame, seed=seed)
        if consumed_out_path is not None:
            write_frames_tsv(consumed_out_path, ds.last_norm_consumed_frames)
        return mean, std


def pool_valid_depth(gt_depth: torch.Tensor, valid_mask: torch.Tensor, *, gt_minpool: int = 1) -> torch.Tensor:
    """Apply the released minimum-pooling to valid positive depth, keeping excluded pixels strictly zero (m2)."""
    valid = valid_mask.bool()
    gt = torch.where(torch.isfinite(gt_depth) & (gt_depth > 0.0) & valid, gt_depth, torch.zeros_like(gt_depth))
    if gt_minpool > 0:
        k = 2 * int(gt_minpool) + 1
        gmin = gt.clone()
        gmin[gt <= 0.0] = float("inf")
        gmin = -F.max_pool2d((-gmin).unsqueeze(0).unsqueeze(0), k, 1, int(gt_minpool))[0, 0]
        gt = torch.where(torch.isfinite(gmin), gmin, torch.zeros_like(gmin))
        # Re-apply qualified exclusion mask after pooling so excluded pixels stay excluded.
        gt = torch.where(valid, gt, torch.zeros_like(gt))
    return gt


def _choose_view_positions(
    total: int,
    *,
    render_views_per_step: int | None,
    view_draw_seed: int | None,
    coupled_permutation: bool = False,
) -> tuple[list[int], bool]:
    if render_views_per_step is None or render_views_per_step <= 0 or render_views_per_step >= total:
        return list(range(total)), False
    rng = np.random.default_rng(view_draw_seed)
    if coupled_permutation:
        chosen = sorted(int(i) for i in rng.permutation(total)[: int(render_views_per_step)])
        return chosen, True
    chosen = sorted(int(i) for i in rng.choice(total, size=int(render_views_per_step), replace=False))
    return chosen, True


def _select_views(
    render_views: Sequence[RenderView],
    *,
    render_views_per_step: int | None,
    view_draw_seed: int | None,
    coupled_permutation: bool = False,
) -> tuple[list[RenderView], list[int], bool]:
    chosen, adapted = _choose_view_positions(
        len(render_views),
        render_views_per_step=render_views_per_step,
        view_draw_seed=view_draw_seed,
        coupled_permutation=coupled_permutation,
    )
    return [render_views[i] for i in chosen], chosen, adapted


@dataclass(frozen=True)
class PreparedPointInputs:
    """CPU-prepared point subsamples and normalized arrays for one step."""

    geometry_only: bool
    empty_support: bool
    n_sampled: int
    n_consistency: int
    pts1: np.ndarray | None
    xyz1_norm: np.ndarray | None
    rgb1_signed: np.ndarray | None
    xyz2_norm: np.ndarray | None
    rgb2_signed: np.ndarray | None


def prepare_point_inputs(
    frame_points: FramePointCloud,
    pos_mean: np.ndarray,
    pos_std: np.ndarray,
    *,
    max_points: int,
    max_consistency_points: int = DEFAULT_MAX_CONSISTENCY_POINTS,
    sample_seed: int | None = None,
    consistency_seed: int | None = None,
    color_transform: ColorTransform | None = None,
) -> PreparedPointInputs:
    """Sample, color-transform, and normalize point arrays on CPU (shared by slow and fast paths)."""
    pm = np.asarray(pos_mean, dtype=np.float32)
    ps = np.asarray(pos_std, dtype=np.float32)
    geometry_only = frame_points.rgb_u8 is None
    pts_in = frame_points.xyz_model_in_bounds
    rgb_in = frame_points.rgb_u8_in_bounds
    n_in = int(len(pts_in))
    if n_in == 0:
        return PreparedPointInputs(
            geometry_only=geometry_only,
            empty_support=True,
            n_sampled=0,
            n_consistency=0,
            pts1=None,
            xyz1_norm=None,
            rgb1_signed=None,
            xyz2_norm=None,
            rgb2_signed=None,
        )

    ct = ColorTransform.identity() if (color_transform is None or geometry_only) else color_transform
    sel1 = sample_point_indices(n_in, int(max_points), seed=sample_seed)
    pts1 = pts_in[sel1]
    sel2 = sample_consistency_indices(
        len(pts1),
        max_half_points=max_consistency_points,
        seed=consistency_seed,
    )
    pts2 = pts1[sel2]
    n_sampled = int(len(pts1))
    n_consistency = int(len(pts2))

    if geometry_only:
        rgb1_signed = np.zeros((n_sampled, 3), dtype=np.float32)
        rgb2_signed = np.zeros((n_consistency, 3), dtype=np.float32)
    else:
        assert rgb_in is not None
        rgb1_signed = rgb_u8_to_signed(rgb_in[sel1])
        if not ct.is_identity:
            rgb1_signed = ct.apply_rgb_signed_np(rgb1_signed)
        rgb2_signed = rgb1_signed[sel2]

    xyz1_norm = ((pts1 - pm) / ps).astype(np.float32)
    xyz2_norm = ((pts2 - pm) / ps).astype(np.float32)
    return PreparedPointInputs(
        geometry_only=geometry_only,
        empty_support=False,
        n_sampled=n_sampled,
        n_consistency=n_consistency,
        pts1=pts1,
        xyz1_norm=xyz1_norm,
        rgb1_signed=rgb1_signed,
        xyz2_norm=xyz2_norm,
        rgb2_signed=rgb2_signed,
    )


class ByteBudgetLRU:
    """Thread-safe LRU cache with a strict byte ceiling."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._items: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self.current_bytes = 0
        self.peak_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: Any) -> Any | None:
        if self.max_bytes <= 0:
            with self._lock:
                self.misses += 1
            return None
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return entry[0]

    def put(self, key: Any, value: Any, nbytes: int) -> bool:
        nb = max(0, int(nbytes))
        if self.max_bytes <= 0 or nb > self.max_bytes:
            return False
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self.current_bytes -= old[1]
            while self._items and (self.current_bytes + nb > self.max_bytes):
                _, (_, evicted_nb) = self._items.popitem(last=False)
                self.current_bytes -= evicted_nb
                self.evictions += 1
            self._items[key] = (value, nb)
            self.current_bytes += nb
            if self.current_bytes > self.peak_bytes:
                self.peak_bytes = self.current_bytes
            return True

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "max_bytes": self.max_bytes,
                "current_bytes": self.current_bytes,
                "peak_bytes": self.peak_bytes,
                "entries": len(self._items),
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
            }


@dataclass(frozen=True)
class StepSpec:
    """Deterministic per-step draw specification plus exact post-step RNG/sampler snapshots."""

    epoch_step: int
    ds_idx: int
    pass_index: int
    pass_pos: int
    sample_seed: int
    consistency_seed: int
    noise_seed: int
    view_draw_seed: int
    seed_choice_seed: int
    color_transform: ColorTransform | None
    post_step_rng_state: dict[str, Any]
    post_step_sampler_state: dict[str, int]


@dataclass(frozen=True)
class PreparedStep:
    """Fully prepared CPU inputs for one training or validation step."""

    spec: StepSpec
    recording_id: str
    frame_points: FramePointCloud
    prepared_points: PreparedPointInputs
    selected_views: list[RenderView]
    total_available_views: int
    sampled_view_indices: list[int]
    view_sampling_adaptation: bool
    n_usable_views: int | None = None

    @property
    def nbytes(self) -> int:
        """Resident numpy array byte footprint of this prepared step in memory."""
        total = 0
        fp = self.frame_points
        for arr in (fp.xyz_world, fp.xyz_model, fp.rgb_u8, fp.in_bounds_mask, fp.camera_index, fp.uv):
            if arr is not None:
                total += int(arr.nbytes)
        pp = self.prepared_points
        for arr in (pp.pts1, pp.xyz1_norm, pp.rgb1_signed, pp.xyz2_norm, pp.rgb2_signed):
            if arr is not None:
                total += int(arr.nbytes)
        for v in self.selected_views:
            for arr in (
                v.K_crop,
                v.K_full,
                v.viewmat_model,
                v.crop_xyxy,
                v.rgb01,
                v.depth_m,
                v.object_mask,
                v.valid_mask,
                v.ignore_mask,
            ):
                if arr is not None:
                    total += int(arr.nbytes)
        return total


def plan_step_spec(
    ep_step: int,
    frame_sampler: FramePassSampler,
    step_rng: np.random.Generator,
    *,
    color_aug: bool = False,
) -> StepSpec:
    """Advance ``frame_sampler`` and ``step_rng`` in exact training order and snapshot post-step states."""
    ds_idx, pass_index, pass_pos = frame_sampler.next()
    sample_seed = int(step_rng.integers(0, 2**31 - 1))
    consistency_seed = int(step_rng.integers(0, 2**31 - 1))
    noise_seed = int(step_rng.integers(0, 2**31 - 1))
    view_draw_seed = int(step_rng.integers(0, 2**31 - 1))
    seed_choice_seed = int(step_rng.integers(0, 2**31 - 1))
    ct = ColorTransform.from_seed(int(step_rng.integers(0, 2**31 - 1))) if color_aug else None
    return StepSpec(
        epoch_step=int(ep_step),
        ds_idx=int(ds_idx),
        pass_index=int(pass_index),
        pass_pos=int(pass_pos),
        sample_seed=sample_seed,
        consistency_seed=consistency_seed,
        noise_seed=noise_seed,
        view_draw_seed=view_draw_seed,
        seed_choice_seed=seed_choice_seed,
        color_transform=ct,
        post_step_rng_state=copy.deepcopy(_to_primitive(step_rng.bit_generator.state)),
        post_step_sampler_state=frame_sampler.state_dict(),
    )


class FastEpisodeLoader:
    """Opt-in bit-identical fast data loader with selected-view decoding, bounded LRU cache, and parallel PNG decode.

    Caches compact in-bounds points (~9.5 MB/frame) and compressed per-view PNG/depth payloads
    (~2.0 MB/frame across 36 views) under a strict byte budget, skips view reads/decodes in Phase A,
    decodes only drawn views in Phases B/C, and parallelizes PNG decoding across worker threads.
    """

    def __init__(
        self,
        dataset: ObjectEpisodeDataset,
        *,
        cache_mb: float = DEFAULT_CACHE_MB,
        decode_workers: int = DEFAULT_DECODE_WORKERS,
        cache: ByteBudgetLRU | None = None,
        cache_namespace: str = "train",
    ) -> None:
        self.dataset = dataset
        self.cache = (
            cache
            if cache is not None
            else ByteBudgetLRU(int(round(max(0.0, float(cache_mb)) * 1024.0 * 1024.0)))
        )
        self.cache_namespace = str(cache_namespace)
        self.decode_workers = max(1, int(decode_workers))
        self._decode_pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=self.decode_workers, thread_name_prefix="wsim_decode")
            if self.decode_workers > 1
            else None
        )

    def close(self) -> None:
        if self._decode_pool is not None:
            self._decode_pool.shutdown(wait=True, cancel_futures=True)
            self._decode_pool = None

    def __enter__(self) -> "FastEpisodeLoader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def get_frame_points(self, ds_idx: int) -> tuple[FramePointCloud, EpisodeReader | None]:
        ei, slot = self.dataset.index[int(ds_idx)]
        key = (self.cache_namespace, "pts", ei, slot)
        pts = self.cache.get(key)
        if pts is None:
            with self.dataset.acquire_reader(ei) as reader:
                pts = reader.read_frame_points(
                    slot,
                    include_aux=False,
                    compact_in_bounds=True,
                    decode_pool=self._decode_pool,
                )
            self.cache.put(key, pts, pts.compact_nbytes)
            return pts, reader
        return pts, self.dataset.peek_reader(ei)

    def get_selected_render_views(
        self,
        ds_idx: int,
        *,
        need_views: bool,
        render_views_per_step: int | None,
        view_draw_seed: int | None,
        frame_points: FramePointCloud | None = None,
        view_support: ViewSupportConfig | None = None,
    ) -> tuple[list[RenderView], int, list[int], bool]:
        views, total_avail, chosen_pos, adapted, _ = self.get_selected_render_views_with_support(
            ds_idx,
            need_views=need_views,
            render_views_per_step=render_views_per_step,
            view_draw_seed=view_draw_seed,
            frame_points=frame_points,
            view_support=view_support,
        )
        return views, total_avail, chosen_pos, adapted

    def get_selected_render_views_with_support(
        self,
        ds_idx: int,
        *,
        need_views: bool,
        render_views_per_step: int | None,
        view_draw_seed: int | None,
        frame_points: FramePointCloud | None = None,
        view_support: ViewSupportConfig | None = None,
    ) -> tuple[list[RenderView], int, list[int], bool, int]:
        ei, slot = self.dataset.index[int(ds_idx)]
        with self.dataset.acquire_reader(ei) as reader:
            avail_cams = reader.available_camera_indices(slot)
            total_avail = len(avail_cams)
            if not need_views or total_avail == 0:
                return [], total_avail, [], False, total_avail

            coupled = bool(view_support is not None and view_support.mode == "carbon")
            if view_support is not None and view_support.filter_views:
                sup_key = (self.cache_namespace, "view_support", ei, slot, view_support.cache_key())
                supports = self.cache.get(sup_key)
                if supports is None:
                    pts = frame_points if frame_points is not None else self.get_frame_points(ds_idx)[0]
                    supports = compute_frame_view_support_from_reader(
                        reader,
                        slot,
                        pts.xyz_model_in_bounds,
                        avail_cams,
                        view_support,
                        decode_pool=self._decode_pool,
                    )
                    self.cache.put(sup_key, supports, 64 * max(len(supports), 1))
                chosen_pos, n_usable, adapted = select_usable_view_positions(
                    supports,
                    render_views_per_step=render_views_per_step,
                    view_draw_seed=view_draw_seed,
                    coupled_permutation=coupled,
                )
            else:
                n_usable = total_avail
                chosen_pos, adapted = _choose_view_positions(
                    total_avail,
                    render_views_per_step=render_views_per_step,
                    view_draw_seed=view_draw_seed,
                    coupled_permutation=coupled,
                )
            if not chosen_pos:
                return [], total_avail, [], False, n_usable
            chosen_cams = [avail_cams[i] for i in chosen_pos]
            raws: list[RawRenderViewPayload] = []
            for cam_idx in chosen_cams:
                key = (self.cache_namespace, "view_raw", ei, slot, cam_idx)
                raw = self.cache.get(key)
                if raw is None:
                    raw = reader.read_raw_render_view(slot, cam_idx)
                    self.cache.put(key, raw, raw.nbytes)
                raws.append(raw)

            if self._decode_pool is not None and len(raws) > 1:
                views = list(self._decode_pool.map(reader.decode_raw_render_view, raws))
            else:
                views = [reader.decode_raw_render_view(raw) for raw in raws]
            return views, total_avail, chosen_pos, adapted, n_usable

    def prepare_step(
        self,
        spec: StepSpec,
        *,
        phase: PhaseState,
        train: bool,
        pos_mean: np.ndarray,
        pos_std: np.ndarray,
        max_points: int,
        max_consistency_points: int = DEFAULT_MAX_CONSISTENCY_POINTS,
        render_views_per_step: int | None = None,
        view_support: ViewSupportConfig | None = None,
    ) -> PreparedStep:
        ei, _ = self.dataset.index[int(spec.ds_idx)]
        pts, _ = self.get_frame_points(spec.ds_idx)
        prepared_pts = prepare_point_inputs(
            pts,
            pos_mean,
            pos_std,
            max_points=max_points,
            max_consistency_points=max_consistency_points,
            sample_seed=spec.sample_seed,
            consistency_seed=spec.consistency_seed,
            color_transform=spec.color_transform,
        )
        selected_views, total_avail, sampled_indices, adapted, n_usable = self.get_selected_render_views_with_support(
            spec.ds_idx,
            need_views=bool(phase.seed_active),
            render_views_per_step=(render_views_per_step if train else None),
            view_draw_seed=spec.view_draw_seed,
            frame_points=pts,
            view_support=view_support,
        )
        return PreparedStep(
            spec=spec,
            recording_id=self.dataset.recording_id_for_episode(ei),
            frame_points=pts,
            prepared_points=prepared_pts,
            selected_views=selected_views,
            total_available_views=total_avail,
            sampled_view_indices=sampled_indices,
            view_sampling_adaptation=adapted,
            n_usable_views=n_usable,
        )


def iter_epoch_prepared_steps(
    loader: FastEpisodeLoader,
    *,
    ep_start_step: int,
    iters: int,
    frame_sampler: FramePassSampler,
    step_rng: np.random.Generator,
    phase: PhaseState,
    pos_mean: np.ndarray,
    pos_std: np.ndarray,
    max_points: int,
    color_aug: bool,
    render_views_per_step: int | None,
    prefetch_steps: int = DEFAULT_PREFETCH_STEPS,
    prefetch_max_mb: float = DEFAULT_PREFETCH_MAX_MB,
    max_consistency_points: int = DEFAULT_MAX_CONSISTENCY_POINTS,
    view_support: ViewSupportConfig | None = None,
    prefetch_stats: dict[str, Any] | None = None,
) -> Iterator[PreparedStep]:
    """Yield ``PreparedStep`` objects for ``range(ep_start_step, iters)``, optionally prefetched on a background thread.

    Main thread deterministically advances ``frame_sampler`` and ``step_rng`` strictly within this epoch
    and snapshots exact post-step states on every ``StepSpec`` so checkpoint resume stays bit-identical.
    When ``prefetch_max_mb > 0``, the ready queue is strictly memory-bounded: an incoming prepared
    step is admitted only when ``ready_bytes + step.nbytes <= budget_bytes``, except that a single
    oversized step (``step.nbytes > budget_bytes``) is admitted when the ready queue is empty so it
    can never deadlock.
    """
    depth = max(0, int(prefetch_steps))
    budget_bytes = int(round(max(0.0, float(prefetch_max_mb)) * 1024.0 * 1024.0))
    if depth == 0:
        if prefetch_stats is not None:
            prefetch_stats["depth"] = 0
            prefetch_stats["budget_bytes"] = budget_bytes
            prefetch_stats["peak_ready_steps"] = 0
            prefetch_stats["peak_ready_bytes"] = 0
        for ep_step in range(ep_start_step, iters):
            spec = plan_step_spec(ep_step, frame_sampler, step_rng, color_aug=color_aug)
            yield loader.prepare_step(
                spec,
                phase=phase,
                train=True,
                pos_mean=pos_mean,
                pos_std=pos_std,
                max_points=max_points,
                max_consistency_points=max_consistency_points,
                render_views_per_step=render_views_per_step,
                view_support=view_support,
            )
        return

    cond = threading.Condition()
    spec_q: deque[StepSpec] = deque()
    ready_q: deque[tuple[PreparedStep, int]] = deque()
    ready_bytes = 0
    peak_ready_steps = 0
    peak_ready_bytes = 0
    producer_busy = False
    done_feeding = False
    stop = False
    producer_exc: BaseException | None = None
    next_plan = ep_start_step

    def _refill_specs_locked() -> None:
        nonlocal next_plan, done_feeding
        while next_plan < iters and (len(spec_q) + (1 if producer_busy else 0) + len(ready_q)) < depth:
            spec = plan_step_spec(next_plan, frame_sampler, step_rng, color_aug=color_aug)
            next_plan += 1
            spec_q.append(spec)
        if next_plan >= iters:
            done_feeding = True

    def _producer() -> None:
        nonlocal ready_bytes, peak_ready_steps, peak_ready_bytes, producer_busy, producer_exc
        try:
            while True:
                with cond:
                    while not stop and (
                        not spec_q
                        or (budget_bytes > 0 and len(ready_q) >= 1 and ready_bytes >= budget_bytes)
                    ):
                        if done_feeding and not spec_q:
                            return
                        cond.wait()
                    if stop:
                        return
                    spec = spec_q.popleft()
                    producer_busy = True
                step = loader.prepare_step(
                    spec,
                    phase=phase,
                    train=True,
                    pos_mean=pos_mean,
                    pos_std=pos_std,
                    max_points=max_points,
                    max_consistency_points=max_consistency_points,
                    render_views_per_step=render_views_per_step,
                    view_support=view_support,
                )
                step_bytes = step.nbytes
                with cond:
                    while (
                        not stop
                        and budget_bytes > 0
                        and len(ready_q) >= 1
                        and (ready_bytes + step_bytes) > budget_bytes
                    ):
                        cond.wait()
                    producer_busy = False
                    if stop:
                        return
                    ready_q.append((step, step_bytes))
                    ready_bytes += step_bytes
                    if len(ready_q) > peak_ready_steps:
                        peak_ready_steps = len(ready_q)
                    if ready_bytes > peak_ready_bytes:
                        peak_ready_bytes = ready_bytes
                    if prefetch_stats is not None:
                        prefetch_stats["peak_ready_steps"] = peak_ready_steps
                        prefetch_stats["peak_ready_bytes"] = peak_ready_bytes
                    cond.notify_all()
        except BaseException as exc:  # pragma: no cover - surfaced on consumer thread
            with cond:
                producer_busy = False
                producer_exc = exc
                cond.notify_all()

    worker = threading.Thread(target=_producer, name="wsim_prefetch", daemon=True)
    if prefetch_stats is not None:
        prefetch_stats["depth"] = depth
        prefetch_stats["budget_bytes"] = budget_bytes
        prefetch_stats["peak_ready_steps"] = 0
        prefetch_stats["peak_ready_bytes"] = 0
    try:
        with cond:
            _refill_specs_locked()
            cond.notify_all()
        worker.start()
        yielded = 0
        total_steps = max(0, iters - ep_start_step)
        while yielded < total_steps:
            with cond:
                while not ready_q and producer_exc is None:
                    cond.wait()
                if ready_q:
                    step, step_bytes = ready_q.popleft()
                    ready_bytes -= step_bytes
                    if prefetch_stats is not None:
                        prefetch_stats["peak_ready_steps"] = peak_ready_steps
                        prefetch_stats["peak_ready_bytes"] = peak_ready_bytes
                    _refill_specs_locked()
                    cond.notify_all()
                else:
                    assert producer_exc is not None
                    raise producer_exc
            yielded += 1
            yield step
    finally:
        with cond:
            stop = True
            spec_q.clear()
            ready_q.clear()
            ready_bytes = 0
            cond.notify_all()
        if worker.is_alive():
            worker.join()
        if prefetch_stats is not None:
            prefetch_stats["depth"] = depth
            prefetch_stats["budget_bytes"] = budget_bytes
            prefetch_stats["peak_ready_steps"] = peak_ready_steps
            prefetch_stats["peak_ready_bytes"] = peak_ready_bytes


def compute_step_loss(
    codec: ObjectCodec,
    frame_points: FramePointCloud,
    render_views: Sequence[RenderView],
    pos_mean: np.ndarray | torch.Tensor,
    pos_std: np.ndarray | torch.Tensor,
    phase: PhaseState,
    *,
    train: bool = True,
    lpips_fn: nn.Module | None = None,
    lpips_label: str = "none",
    color_transform: ColorTransform | None = None,
    sample_seed: int | None = None,
    consistency_seed: int | None = None,
    noise_seed: int | None = None,
    view_draw_seed: int | None = None,
    seed_choice_seed: int | None = None,
    gt_seed_prob: float = 0.5,
    use_gt_seeds_override: bool | None = None,
    override_seeds: torch.Tensor | None = None,
    render_views_per_step: int | None = None,
    render_obj_alpha: float = DEFAULT_RENDER_OBJ_ALPHA,
    render_obj_band_px: int = DEFAULT_RENDER_OBJ_BAND_PX,
    render_area_balance: bool = False,
    max_points: int | None = None,
    max_consistency_points: int = DEFAULT_MAX_CONSISTENCY_POINTS,
    max_seeds: int | None = None,
    latent_noise_max: float = DEFAULT_LATENT_NOISE_MAX,
    prepared_points: PreparedPointInputs | None = None,
    preselected_views: tuple[Sequence[RenderView], int, list[int], bool] | None = None,
    view_support: ViewSupportConfig | None = None,
    n_usable_views_override: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute one batch-size-1 full-precision object-only loss step.

    Does NOT call ``backward()`` or ``optimizer.step()``.
    """
    device = next(codec.parameters()).device
    pm = np.asarray(pos_mean.detach().cpu().numpy() if torch.is_tensor(pos_mean) else pos_mean, dtype=np.float32)
    ps = np.asarray(pos_std.detach().cpu().numpy() if torch.is_tensor(pos_std) else pos_std, dtype=np.float32)
    bmin, bmax = codec.bounds_min, codec.bounds_max
    nx_b, ny_b, nz_b = codec.cfg.grid
    nx_f, ny_f, nz_f = codec.grid_shapes[-1]
    vsize = codec.spacing_fine

    limit = codec.cfg.max_points if max_points is None else int(max_points)
    prep = (
        prepared_points
        if prepared_points is not None
        else prepare_point_inputs(
            frame_points,
            pm,
            ps,
            max_points=limit,
            max_consistency_points=max_consistency_points,
            sample_seed=sample_seed,
            consistency_seed=consistency_seed,
            color_transform=color_transform,
        )
    )
    geometry_only = prep.geometry_only
    empty_support = prep.empty_support
    ct = ColorTransform.identity() if (color_transform is None or geometry_only) else color_transform

    if empty_support:
        mean = torch.zeros((1, codec.cfg.latent_channels, nz_b, ny_b, nx_b), device=device, dtype=torch.float32)
        mean2 = torch.zeros_like(mean)
        occ_mask = torch.zeros((1, 1, nz_b, ny_b, nx_b), device=device, dtype=torch.bool)
        xyz1_model_t = torch.zeros((1, 0, 3), device=device, dtype=torch.float32)
        rgb1_signed_t = torch.zeros((1, 0, 3), device=device, dtype=torch.float32)
        n_sampled = 0
        n_consistency = 0
    else:
        assert (
            prep.pts1 is not None
            and prep.xyz1_norm is not None
            and prep.rgb1_signed is not None
            and prep.xyz2_norm is not None
            and prep.rgb2_signed is not None
        )
        n_sampled = prep.n_sampled
        n_consistency = prep.n_consistency

        xyz1_t = torch.from_numpy(prep.xyz1_norm[None]).to(device)
        rgb1_signed_t = torch.from_numpy(prep.rgb1_signed[None]).to(device)
        xyz2_t = torch.from_numpy(prep.xyz2_norm[None]).to(device)
        rgb2_signed_t = torch.from_numpy(prep.rgb2_signed[None]).to(device)
        xyz1_model_t = torch.from_numpy(prep.pts1[None]).to(device)

        if phase.vae_frozen or phase.encoder_frozen:
            with torch.no_grad():
                mean = codec.encode_normalized(xyz1_t, rgb1_signed_t, pos_mean=pm, pos_std=ps)
                mean2 = codec.encode_normalized(xyz2_t, rgb2_signed_t, pos_mean=pm, pos_std=ps)
                occ_mask = codec.vae.encoder._compute_bottleneck_occ_mask(xyz1_model_t.reshape(-1, 3), batch_size=1)
        else:
            mean = codec.encode_normalized(xyz1_t, rgb1_signed_t, pos_mean=pm, pos_std=ps)
            mean2 = codec.encode_normalized(xyz2_t, rgb2_signed_t, pos_mean=pm, pos_std=ps)
            with torch.no_grad():
                occ_mask = codec.vae.encoder._compute_bottleneck_occ_mask(xyz1_model_t.reshape(-1, 3), batch_size=1)

    if occ_mask.any():
        cons_loss = F.mse_loss(mean[occ_mask.expand_as(mean)], mean2[occ_mask.expand_as(mean2)])
        cons_fallback = False
    else:
        cons_loss = F.mse_loss(mean, mean2)
        cons_fallback = True

    if train and latent_noise_max > 0.0:
        gen = None
        if noise_seed is not None:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(noise_seed))
        noise_std = float(torch.rand(1, device=device, generator=gen).item() * latent_noise_max)
        noise = torch.randn(mean.shape, device=device, dtype=mean.dtype, generator=gen)
        z = mean + noise * noise_std
    else:
        noise_std = 0.0
        z = mean

    if phase.vae_frozen:
        with torch.no_grad():
            out = codec.decode_cells(z, occ_mask_0=occ_mask, use_gt_mask=True)
    else:
        out = codec.decode_cells(z, occ_mask_0=occ_mask, use_gt_mask=True)
    levels = len(codec.grid_shapes)
    occ_logits = [out[f"scene_occ_{i}"] for i in range(levels)]
    rgb_pred = out[f"rgb_{codec.finest_level}"]

    if empty_support:
        occ_targets = [
            torch.zeros((1, 1, s[2], s[1], s[0]), device=device, dtype=torch.float32)
            for s in codec.grid_shapes
        ]
        rgb_target = torch.zeros((1, 3, nz_f, ny_f, nx_f), device=device, dtype=torch.float32)
    else:
        occ_targets = compute_occupancy_targets(xyz1_model_t, bmin, bmax, codec.grid_shapes)
        if geometry_only:
            rgb_target = torch.zeros((1, 3, nz_f, ny_f, nx_f), device=device, dtype=torch.float32)
        else:
            rgb_target = compute_rgb_target(xyz1_model_t, rgb1_signed_t, bmin, bmax, nx_f, ny_f, nz_f)

    occ_rgb_loss, occ_dict = compute_occupancy_loss(
        occ_logits,
        occ_targets,
        rgb_pred,
        rgb_target,
        occ_targets[-1],
        level_weights=(1.0,) * levels,
        rgb_weight=0.0 if geometry_only else 1.0,
    )

    zero = torch.zeros((), device=device, dtype=torch.float32)
    cd_total = cd_fwd = cd_bwd = cd_rgb = zero
    render_l1 = render_dssim = render_lpips = render_depth = zero
    n_seeds = 0
    n_seeds_predicted = 0
    n_seeds_observed = 0
    n_seeds_union = 0
    n_gaussians = 0
    n_render_views = 0
    n_depth_views = 0
    total_avail_views = int(preselected_views[1]) if preselected_views is not None else len(render_views)
    n_usable_views = int(n_usable_views_override) if n_usable_views_override is not None else total_avail_views
    render_skipped_no_usable_views = False
    used_gt_seeds = False
    empty_head = False
    sampled_view_indices: list[int] = []
    sampled_view_names: list[str] = []
    view_sampling_adaptation = False
    vs_cfg = view_support if view_support is not None else ViewSupportConfig()

    if phase.seed_active:
        pred_mask = occ_logits[-1].detach() > 0.0
        obs_mask = occ_targets[-1] > 0.5
        union_mask = pred_mask | obs_mask
        n_seeds_predicted = int(pred_mask.sum().item())
        n_seeds_observed = int(obs_mask.sum().item())
        n_seeds_union = int(union_mask.sum().item())

        if override_seeds is not None:
            seeds = override_seeds.to(device=device, dtype=torch.long)
            used_gt_seeds = bool(use_gt_seeds_override) if use_gt_seeds_override is not None else False
        else:
            if not train:
                # Validation and inference strictly use predicted scene occupancy only.
                used_gt_seeds = False
            elif use_gt_seeds_override is not None:
                used_gt_seeds = bool(use_gt_seeds_override)
            else:
                seed_rng = np.random.default_rng(seed_choice_seed)
                used_gt_seeds = bool(seed_rng.random() < gt_seed_prob)
            # M1: on the observed-seed branch preserve the deduplicated union of observed
            # and detached predicted occupancy (matching class_seeds.py), then apply cap.
            seed_mask = union_mask if used_gt_seeds else pred_mask
            seeds = seed_mask[:, 0].nonzero(as_tuple=False).long()
            seed_cap = codec.cfg.max_seeds if max_seeds is None else int(max_seeds)
            if seeds.shape[0] > seed_cap:
                g_cap = None
                if seed_choice_seed is not None:
                    g_cap = torch.Generator(device=device)
                    g_cap.manual_seed(int(seed_choice_seed) + 1)
                seeds = seeds[torch.randperm(seeds.shape[0], device=device, generator=g_cap)[:seed_cap]]

        n_seeds = int(seeds.shape[0])
        if n_seeds == 0:
            empty_head = True
        else:
            # BigHeadRoundShim returns (r, r); evaluate this single emitted head ONCE.
            r, _ = codec.head(out["feat_finest"], seeds, bmin, vsize)
            n_gaussians = int(r["xyz"].shape[0] * r["xyz"].shape[1])

            if not empty_support:
                cd_total, cd_fwd, cd_bwd, cd_rgb = local_chamfer_loss(
                    seeds,
                    r["xyz"],
                    r["rgb"],
                    xyz1_model_t,
                    rgb1_signed_t,
                    bmin,
                    vsize,
                    fine_shape=(nz_f, ny_f, nx_f),
                    rgb_weight=0.0 if geometry_only else DEFAULT_CHAMFER_RGB_WEIGHT,
                    kernel=3,
                    seed_weights=None,
                    bwd_weight=1.0,
                    return_components=True,
                )

            # Signed r["rgb"] is passed directly because render_round_loss and render_depth_loss
            # convert (rgb.clamp(-1, 1) + 1) * 0.5 internally.
            fg = {
                "xyz": r["xyz"].reshape(-1, 3),
                "scale": r["scale"].reshape(-1, 3),
                "opacity": r["opacity"].reshape(-1),
                "rgb": r["rgb"].reshape(-1, 3),
                "quat": r["quat"].reshape(-1, 4),
            }

            coupled = bool(vs_cfg.mode == "carbon")
            if preselected_views is not None:
                selected_views = list(preselected_views[0])
                sampled_view_indices = list(preselected_views[2])
                view_sampling_adaptation = bool(preselected_views[3])
            elif vs_cfg.filter_views:
                supports = compute_frame_view_support_from_views(
                    render_views, frame_points.xyz_model_in_bounds, vs_cfg
                )
                chosen_pos, n_usable_views, view_sampling_adaptation = select_usable_view_positions(
                    supports,
                    render_views_per_step=render_views_per_step if train else None,
                    view_draw_seed=view_draw_seed,
                    coupled_permutation=coupled,
                )
                selected_views = [render_views[i] for i in chosen_pos]
                sampled_view_indices = chosen_pos
            else:
                selected_views, sampled_view_indices, view_sampling_adaptation = _select_views(
                    render_views,
                    render_views_per_step=render_views_per_step if train else None,
                    view_draw_seed=view_draw_seed,
                    coupled_permutation=coupled,
                )
            sampled_view_names = [v.name for v in selected_views]
            render_skipped_no_usable_views = bool(vs_cfg.filter_views and total_avail_views > 0 and n_usable_views == 0)

            precomputed_centers = (
                filter_cloud_cells_3d(
                    frame_points.xyz_model_in_bounds,
                    cell_m=vs_cfg.voxel_cell_m,
                    min_nbr_points=vs_cfg.min_nbr_points,
                )
                if (vs_cfg.mask_pixels and vs_cfg.mode == "carbon" and selected_views)
                else None
            )

            rcams: list[dict[str, Any]] = []
            dcams: list[dict[str, Any]] = []
            for v in selected_views:
                K_t = torch.from_numpy(v.K_crop).to(device)
                vm_t = torch.from_numpy(v.viewmat_model).to(device)
                if vs_cfg.mask_pixels:
                    unknown_mask = compute_unknown_pixel_mask(
                        v,
                        frame_points.xyz_model_in_bounds,
                        vs_cfg,
                        precomputed_cell_centers=precomputed_centers,
                    )
                    valid_np = ~unknown_mask
                else:
                    valid_np = v.valid_mask
                valid_t = torch.from_numpy(valid_np).to(device)
                if not geometry_only and v.rgb01 is not None:
                    rgb_v = torch.from_numpy(v.rgb01).to(device)
                    if not ct.is_identity:
                        rgb_v = ct.apply_rgb01_torch(rgb_v)
                    rcams.append(
                        dict(
                            K=K_t,
                            viewmat=vm_t,
                            rgb=rgb_v,
                            valid=valid_t,
                            obj=torch.from_numpy(v.object_mask).to(device) if v.object_mask is not None else None,
                            gripper=None,
                            H=v.height,
                            W=v.width,
                            cid=v.cam_index,
                        )
                    )
                if v.depth_m is not None:
                    gt_d = pool_valid_depth(torch.from_numpy(v.depth_m).to(device), valid_t, gt_minpool=1)
                    if bool((gt_d > 0.0).any()):
                        dcams.append(dict(K=K_t, viewmat=vm_t, gt=gt_d))

            n_render_views = len(rcams)
            n_depth_views = len(dcams)

            if rcams:
                if lpips_fn is None:
                    raise RuntimeError(
                        "Real VGG16 lpips_fn is required for RGB rendering supervision (Update 4); got None."
                    )
                if vs_cfg.mask_pixels:
                    render_l1, render_lpips, render_dssim, _, _ = render_round_loss_with_support(
                        fg,
                        rcams,
                        lpips_fn=lpips_fn,
                        obj_alpha=float(render_obj_alpha),
                        obj_band_px=int(render_obj_band_px),
                        area_balance=bool(render_area_balance),
                        use_ssim=True,
                        bg=None,
                        gripper_weight=1.0,
                        gripper_lpips_weight=0.0,
                        keep_grad=False,
                    )
                elif render_area_balance:
                    render_l1, render_lpips, render_dssim, _, _ = render_round_loss_area_balanced(
                        fg,
                        rcams,
                        lpips_fn=lpips_fn,
                        use_ssim=True,
                        bg=None,
                        gripper_weight=1.0,
                        gripper_lpips_weight=0.0,
                        keep_grad=False,
                    )
                else:
                    render_l1, render_lpips, render_dssim, _, _ = render_round_loss(
                        fg,
                        rcams,
                        lpips_fn=lpips_fn,
                        obj_alpha=float(render_obj_alpha),
                        obj_band_px=int(render_obj_band_px),
                        band_outside_valid=DEFAULT_RENDER_BAND_OUTSIDE_VALID,
                        use_ssim=True,
                        bg=None,
                        gripper_weight=1.0,
                        gripper_lpips_weight=0.0,
                        keep_grad=False,
                    )
            if dcams:
                # Pooling with post-pool exclusion masking already applied via pool_valid_depth (m2).
                render_depth, _ = render_depth_loss(
                    fg,
                    dcams,
                    bg=None,
                    gt_minpool=0,
                    min_alpha=0.05,
                )

    cons_weighted = DEFAULT_CONSISTENCY_WEIGHT * cons_loss
    chamfer_weighted = float(phase.particle_weight) * cd_total
    render_rgb_combined = (
        render_l1 + DEFAULT_RENDER_SSIM_WEIGHT * render_dssim + DEFAULT_RENDER_LPIPS_WEIGHT * render_lpips
    )
    render_rgb_weighted = DEFAULT_RENDER_RGB_WEIGHT * render_rgb_combined
    render_depth_weighted = DEFAULT_RENDER_DEPTH_WEIGHT * render_depth

    total_loss = occ_rgb_loss + cons_weighted + chamfer_weighted + render_rgb_weighted + render_depth_weighted

    components: dict[str, Any] = {
        "phase": phase.name,
        "epoch": phase.epoch,
        "seed_active": phase.seed_active,
        "vae_frozen": phase.vae_frozen,
        "encoder_frozen": phase.encoder_frozen,
        "particle_weight": phase.particle_weight,
        "geometry_only": geometry_only,
        "empty_support": empty_support,
        "empty_head": empty_head,
        "used_gt_seeds": used_gt_seeds,
        "n_points_total": frame_points.n_total,
        "n_points_in_bounds": frame_points.n_in_bounds,
        "n_points_out_of_bounds": frame_points.n_out_of_bounds,
        "n_points_sampled": n_sampled,
        "n_points_consistency": n_consistency,
        "n_seeds": n_seeds,
        "n_seeds_predicted": n_seeds_predicted,
        "n_seeds_observed": n_seeds_observed,
        "n_seeds_union": n_seeds_union,
        "n_gaussians": n_gaussians,
        "total_available_views": total_avail_views,
        "n_usable_views": int(n_usable_views),
        "n_render_views": n_render_views,
        "n_depth_views": n_depth_views,
        "render_skipped_no_usable_views": render_skipped_no_usable_views,
        "view_sampling_adaptation": view_sampling_adaptation,
        "view_support_rule": vs_cfg.rule,
        "sampled_view_indices": sampled_view_indices,
        "sampled_view_names": sampled_view_names,
        "render_obj_alpha": float(render_obj_alpha),
        "render_obj_band_px": int(render_obj_band_px),
        "render_band_outside_valid": False if vs_cfg.mask_pixels else DEFAULT_RENDER_BAND_OUTSIDE_VALID,
        "noise_std": float(noise_std),
        "consistency_empty_fallback": cons_fallback,
        "lpips_label": lpips_label if (phase.seed_active and n_render_views > 0) else "inactive",
        "sample_seed": sample_seed,
        "consistency_seed": consistency_seed,
        "view_draw_seed": view_draw_seed,
        "seed_choice_seed": seed_choice_seed,
        "occ_bce_levels": [float(occ_dict[f"occ_bce_{i}"]) for i in range(levels)],
        "occ_bce_sum": float(sum(occ_dict[f"occ_bce_{i}"] for i in range(levels))),
        "occ_rgb": 0.0 if geometry_only else float(occ_dict["rgb"]),
        "occ_rgb_empty": 0.0 if geometry_only else float(occ_dict["rgb_empty"]),
        "occ_rgb_total": float(occ_rgb_loss.detach().item()),
        "consistency_mse": float(cons_loss.detach().item()),
        "consistency_weighted": float(cons_weighted.detach().item()),
        "chamfer_total": float(cd_total.detach().item()),
        "chamfer_fwd": float(cd_fwd.detach().item()),
        "chamfer_bwd": float(cd_bwd.detach().item()),
        "chamfer_rgb": 0.0 if geometry_only else float(cd_rgb.detach().item()),
        "chamfer_weighted": float(chamfer_weighted.detach().item()),
        "render_l1": float(render_l1.detach().item()),
        "render_dssim": float(render_dssim.detach().item()),
        "render_lpips": float(render_lpips.detach().item()),
        "render_rgb_weighted": float(render_rgb_weighted.detach().item()),
        "render_depth": float(render_depth.detach().item()),
        "render_depth_weighted": float(render_depth_weighted.detach().item()),
        "total": float(total_loss.detach().item()),
    }
    return total_loss, components


@dataclass(frozen=True)
class TrainConfig:
    """Reference object-codec training hyperparameters (Contract Updates 3, 4, 6)."""

    n_epochs: int = DEFAULT_N_EPOCHS
    iters: int = DEFAULT_ITERS
    val_iters: int = 20
    val_interval: int = 10
    save_interval: int = 10
    checkpoint_every_updates: int = 100
    phase_a: int = DEFAULT_PHASE_A
    phase_b: int = DEFAULT_PHASE_B
    lr: float = DEFAULT_LR
    min_lr: float = DEFAULT_MIN_LR
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    warmup: int = DEFAULT_WARMUP
    grad_clip: float = DEFAULT_GRAD_CLIP
    latent_noise_max: float = DEFAULT_LATENT_NOISE_MAX
    render_views_per_step: int | None = None
    render_obj_alpha: float = DEFAULT_RENDER_OBJ_ALPHA
    render_obj_band_px: int = DEFAULT_RENDER_OBJ_BAND_PX
    max_nonfinite_steps: int = 1
    color_aug: bool = False
    seed: int = 1701
    fast_loader: bool = DEFAULT_FAST_LOADER
    cache_mb: float = DEFAULT_CACHE_MB
    prefetch_steps: int = DEFAULT_PREFETCH_STEPS
    prefetch_max_mb: float = DEFAULT_PREFETCH_MAX_MB
    decode_workers: int = DEFAULT_DECODE_WORKERS
    max_open_readers: int = DEFAULT_MAX_OPEN_READERS
    phase_plan: str = PHASE_PLAN_DEFAULT
    encoder_lr: float | None = None
    decoder_lr: float | None = None
    head_lr: float | None = None
    supervision_recipe: str = SUPERVISION_RECIPE_DEFAULT
    view_support_rule: str = "none"
    support_mode: str = DEFAULT_SUPPORT_MODE
    support_inside_min: float = DEFAULT_SUPPORT_INSIDE_MIN
    support_coverage_min: float = DEFAULT_SUPPORT_COVERAGE_MIN
    support_coverage_dilate_px: int = DEFAULT_SUPPORT_COVERAGE_DILATE_PX
    support_unknown_dilate_px: int = DEFAULT_SUPPORT_UNKNOWN_DILATE_PX
    support_unknown_close_px: int = DEFAULT_SUPPORT_UNKNOWN_CLOSE_PX
    render_area_balance: bool = False
    monitor_every_updates: int = DEFAULT_MONITOR_EVERY_UPDATES
    monitor_max_recordings: int = DEFAULT_MONITOR_MAX_RECORDINGS

    def __post_init__(self) -> None:
        if self.supervision_recipe not in VALID_SUPERVISION_RECIPES:
            raise ValueError(
                f"Unsupported supervision_recipe={self.supervision_recipe!r}; "
                f"expected one of {sorted(VALID_SUPERVISION_RECIPES)}."
            )
        if self.supervision_recipe == SUPERVISION_RECIPE_REMEDY_G:
            if self.render_area_balance:
                raise ValueError(
                    "supervision_recipe='remedy_g' disables area-balanced weighting; "
                    "do not set render_area_balance=True."
                )
            if int(self.monitor_every_updates) < 0:
                raise ValueError(
                    "supervision_recipe='remedy_g' requires the visibility monitor to stay enabled "
                    f"(monitor_every_updates >= 0), got {self.monitor_every_updates}."
                )
            object.__setattr__(self, "support_mode", REMEDY_G_SUPPORT_MODE)
            object.__setattr__(self, "view_support_rule", REMEDY_G_VIEW_SUPPORT_RULE)
            object.__setattr__(self, "render_obj_band_px", REMEDY_G_OBJ_BAND_PX)
            object.__setattr__(self, "render_obj_alpha", REMEDY_G_OBJ_ALPHA)

    def view_support_config(self) -> ViewSupportConfig:
        return ViewSupportConfig(
            rule=self.view_support_rule,
            mode=self.support_mode,
            inside_min=self.support_inside_min,
            coverage_min=self.support_coverage_min,
            coverage_dilate_px=self.support_coverage_dilate_px,
            unknown_dilate_px=self.support_unknown_dilate_px,
            unknown_close_px=self.support_unknown_close_px,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_primitive(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_primitive(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_primitive(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def capture_rng_state(
    step_rng: np.random.Generator | None = None,
    frame_sampler: FramePassSampler | None = None,
    *,
    step_rng_state_override: dict[str, Any] | None = None,
    frame_sampler_state_override: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Capture RNG and frame-pass sampler states as primitives compatible with ``weights_only=True``."""
    py_ver, py_inner, py_gauss = random.getstate()
    state: dict[str, Any] = {
        "python": [int(py_ver), list(py_inner), None if py_gauss is None else float(py_gauss)],
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state()
    if step_rng_state_override is not None:
        state["numpy_step_rng"] = copy.deepcopy(step_rng_state_override)
    elif step_rng is not None:
        state["numpy_step_rng"] = _to_primitive(step_rng.bit_generator.state)
    if frame_sampler_state_override is not None:
        state["frame_sampler"] = dict(frame_sampler_state_override)
    elif frame_sampler is not None:
        state["frame_sampler"] = frame_sampler.state_dict()
    return state


def restore_rng_state(
    state: dict[str, Any] | None,
    step_rng: np.random.Generator | None = None,
    frame_sampler: FramePassSampler | None = None,
) -> None:
    if not state:
        return
    if "python" in state:
        py_ver, py_inner, py_gauss = state["python"]
        random.setstate((int(py_ver), tuple(py_inner), py_gauss))
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["torch_cuda"].cpu())
    if step_rng is not None and "numpy_step_rng" in state:
        step_rng.bit_generator.state = state["numpy_step_rng"]
    if frame_sampler is not None and "frame_sampler" in state:
        frame_sampler.load_state_dict(state["frame_sampler"])


def parameters_are_finite(codec: ObjectCodec) -> bool:
    for p in codec.parameters():
        if not bool(torch.isfinite(p.detach()).all()):
            return False
    return True


def check_step_finite(
    loss: torch.Tensor,
    components: dict[str, Any],
    active_params: Sequence[torch.nn.Parameter],
    grad_clip: float,
) -> tuple[bool, bool, float]:
    """Check finite loss/components and clip+check finite gradients before ``optimizer.step()``."""
    scalar_keys = (
        "total",
        "occ_bce_sum",
        "occ_rgb_total",
        "consistency_weighted",
        "chamfer_weighted",
        "render_rgb_weighted",
        "render_depth_weighted",
    )
    loss_finite = bool(torch.isfinite(loss.detach()).all()) and all(
        np.isfinite(float(components[k])) for k in scalar_keys
    )
    if not active_params:
        return loss_finite, True, 0.0
    for p in active_params:
        if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
            return loss_finite, False, float("nan")
    grad_norm_t = torch.nn.utils.clip_grad_norm_(list(active_params), float(grad_clip))
    grad_norm = float(grad_norm_t.detach().item()) if torch.is_tensor(grad_norm_t) else float(grad_norm_t)
    grad_finite = bool(np.isfinite(grad_norm))
    return loss_finite, grad_finite, grad_norm


def append_curve_row(curve_path: Path, row: dict[str, Any]) -> None:
    """Append one update row to tab-separated ``curve.tsv`` (creating header if absent)."""
    write_header = (not curve_path.exists()) or curve_path.stat().st_size == 0
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    with open(curve_path, "a", encoding="utf-8") as cf:
        if write_header:
            cf.write("\t".join(CURVE_COLUMNS) + "\n")
        vals = []
        for col in CURVE_COLUMNS:
            v = row.get(col, "")
            if isinstance(v, bool):
                vals.append("1" if v else "0")
            elif isinstance(v, float):
                vals.append(f"{v:.8g}")
            elif v is None:
                vals.append("")
            else:
                vals.append(str(v))
        cf.write("\t".join(vals) + "\n")
        cf.flush()


def save_checkpoint(
    path: str | Path,
    codec: ObjectCodec,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    epoch: int,
    epoch_step: int,
    global_step: int,
    best_val_loss: float,
    pos_mean: np.ndarray,
    pos_std: np.ndarray,
    train_cfg: TrainConfig,
    completed_epoch: bool = True,
    step_rng: np.random.Generator | None = None,
    frame_sampler: FramePassSampler | None = None,
    step_rng_state_override: dict[str, Any] | None = None,
    frame_sampler_state_override: dict[str, int] | None = None,
    dataset_identity: dict[str, Any] | None = None,
    init_from: str | None = None,
    require_finite: bool = True,
) -> Path:
    """Atomically write a resumable, ``weights_only=True``-compatible checkpoint."""
    if require_finite and not parameters_are_finite(codec):
        raise RuntimeError(f"Refusing to overwrite {path}: codec contains non-finite parameters.")
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    payload = {
        "format": "wsim_object_codec_ckpt_v1",
        "codec_config": codec.cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "model_state_dict": codec.vae.state_dict(),
        "seed_head_state_dict": codec.head.state_dict(),
        "new_head": codec.head.export_spec(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "epoch_step": int(epoch_step),
        "global_step": int(global_step),
        "completed_epoch": bool(completed_epoch),
        "best_val_loss": float(best_val_loss),
        "pos_mean": [float(v) for v in np.asarray(pos_mean, dtype=np.float32).reshape(3)],
        "pos_std": [float(v) for v in np.asarray(pos_std, dtype=np.float32).reshape(3)],
        "dataset_identity": dict(dataset_identity) if dataset_identity is not None else None,
        "init_from": str(init_from) if init_from is not None else None,
        "rng_state": capture_rng_state(
            step_rng,
            frame_sampler=frame_sampler,
            step_rng_state_override=step_rng_state_override,
            frame_sampler_state_override=frame_sampler_state_override,
        ),
    }
    torch.save(payload, tmp)
    os.replace(tmp, dst)
    return dst


def _check_codec_dataset_identity_match(
    ckpt_identity: Any,
    expected_identity: dict[str, Any],
    *,
    ckpt_path: str | Path,
) -> None:
    if not isinstance(ckpt_identity, dict):
        return
    ckpt_files = ckpt_identity.get("input_files")
    curr_files = expected_identity.get("input_files")
    if isinstance(ckpt_files, list) and isinstance(curr_files, list):
        common_n = min(len(ckpt_files), len(curr_files))
        for i in range(common_n):
            cf = ckpt_files[i]
            nf = curr_files[i]
            if (
                str(cf.get("sha256", "")).lower() != str(nf.get("sha256", "")).lower()
                or str(cf.get("recording_id", "")) != str(nf.get("recording_id", ""))
                or (
                    "size_bytes" in cf
                    and "size_bytes" in nf
                    and int(cf["size_bytes"]) != int(nf["size_bytes"])
                )
            ):
                raise ValueError(
                    f"Refusing --resume from {ckpt_path}: input file #{i} differs "
                    f"(ckpt={cf.get('path')!r} sha256={str(cf.get('sha256', ''))[:16]} vs "
                    f"current={nf.get('path')!r} sha256={str(nf.get('sha256', ''))[:16]}). "
                    "Use --init-from to start a new run from existing weights on another dataset."
                )
        if len(ckpt_files) != len(curr_files):
            extra = ckpt_files[common_n] if len(ckpt_files) > common_n else curr_files[common_n]
            side = "checkpoint" if len(ckpt_files) > common_n else "current"
            raise ValueError(
                f"Refusing --resume from {ckpt_path}: input file count differs "
                f"(ckpt={len(ckpt_files)} vs current={len(curr_files)}); first differing entry #{common_n} "
                f"({side}={extra.get('path')!r}). "
                "Use --init-from to start a new run from existing weights on another dataset."
            )
    if (
        int(ckpt_identity.get("num_frames", -1)) != int(expected_identity["num_frames"])
        or str(ckpt_identity.get("frame_list_sha256", "")) != str(expected_identity["frame_list_sha256"])
    ):
        first_file = (
            curr_files[0].get("path")
            if isinstance(curr_files, list) and curr_files
            else "<unknown>"
        )
        raise ValueError(
            f"Refusing --resume from {ckpt_path}: checkpoint belongs to a different training dataset "
            f"(first file={first_file!r}, ckpt num_frames={ckpt_identity.get('num_frames')}, "
            f"frame_list_sha256={str(ckpt_identity.get('frame_list_sha256', ''))[:16]} vs "
            f"current num_frames={expected_identity['num_frames']}, "
            f"frame_list_sha256={str(expected_identity['frame_list_sha256'])[:16]}). "
            "Use --init-from to start a new run from existing weights on another dataset."
        )


def load_training_checkpoint(
    path: str | Path,
    codec: ObjectCodec,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    device: str | torch.device = "cuda",
    step_rng: np.random.Generator | None = None,
    frame_sampler: FramePassSampler | None = None,
    expected_dataset_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Restore model, head, optimizer, scheduler, counters, and RNG/sampler state using ``weights_only=True``.

    Refuses to resume on a different dataset when ``expected_dataset_identity`` disagrees with
    the checkpoint's saved ``dataset_identity`` (file digests or frame list) or ``FramePassSampler`` item count.
    """
    ck = torch.load(Path(path), map_location="cpu", weights_only=True)
    ckpt_identity = ck.get("dataset_identity")
    if expected_dataset_identity is not None:
        _check_codec_dataset_identity_match(ckpt_identity, expected_dataset_identity, ckpt_path=path)
    if frame_sampler is not None:
        fs_state = (ck.get("rng_state") or {}).get("frame_sampler")
        if isinstance(fs_state, dict) and int(fs_state.get("num_items", -1)) != frame_sampler.num_items:
            raise ValueError(
                f"Refusing --resume from {path}: dataset frame count mismatch "
                f"(ckpt num_items={fs_state.get('num_items')} vs current={frame_sampler.num_items}). "
                "Use --init-from to start a new run from existing weights on another dataset."
            )

    codec.vae.load_state_dict(ck["model_state_dict"])
    codec.head.load_state_dict(ck["seed_head_state_dict"])
    codec.to(device)
    optimizer.load_state_dict(ck["optimizer_state_dict"])
    for st in optimizer.state.values():
        for k, v in list(st.items()):
            if torch.is_tensor(v):
                st[k] = v.to(device)
    scheduler.load_state_dict(ck["scheduler_state_dict"])
    restore_rng_state(ck.get("rng_state"), step_rng=step_rng, frame_sampler=frame_sampler)
    return {
        "epoch": int(ck["epoch"]),
        "epoch_step": int(ck["epoch_step"]),
        "global_step": int(ck["global_step"]),
        "completed_epoch": bool(ck.get("completed_epoch", True)),
        "best_val_loss": float(ck["best_val_loss"]),
        "pos_mean": np.asarray(ck["pos_mean"], dtype=np.float32),
        "pos_std": np.asarray(ck["pos_std"], dtype=np.float32),
        "dataset_identity": ckpt_identity,
    }


def load_init_weights_checkpoint(
    path: str | Path,
    codec: ObjectCodec,
    *,
    device: str | torch.device = "cuda",
    rebind_workspace: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Initialize codec weights and parent position statistics from a checkpoint using ``weights_only=True``.

    Leaves optimizer, scheduler, sampler, and step counters untouched so adaptation starts fresh
    at epoch 0, step 0. Refuses workspace mismatches unless ``rebind_workspace=True`` is explicitly
    requested, in which case encoder and decoder workspace buffers are bound to ``codec.cfg``
    after loading parent weights while parent ``pos_mean`` and ``pos_std`` are preserved.
    """
    ck = torch.load(Path(path), map_location="cpu", weights_only=True)
    if "codec_config" not in ck or "model_state_dict" not in ck or "seed_head_state_dict" not in ck:
        raise ValueError(f"{path}: invalid object-codec checkpoint (missing weights or codec_config).")
    if "pos_mean" not in ck or "pos_std" not in ck:
        raise ValueError(f"{path}: parent checkpoint is missing pos_mean/pos_std statistics.")

    parent_cfg = CodecConfig.from_dict(ck["codec_config"])
    arch_fields = (
        "grid",
        "decoder_levels",
        "in_channels",
        "encoder_channels",
        "latent_channels",
        "latent_split",
        "grid_feat_dim",
        "conv_decoder_mid",
        "head_feat_dim",
        "head_children",
        "head_hidden",
        "head_shape",
    )
    for field in arch_fields:
        if getattr(parent_cfg, field) != getattr(codec.cfg, field):
            raise ValueError(
                f"--init-from architecture mismatch on {field!r}: "
                f"parent={getattr(parent_cfg, field)!r} vs target={getattr(codec.cfg, field)!r}."
            )

    target_lo = codec.cfg.bounds_min_np.copy()
    target_hi = codec.cfg.bounds_max_np.copy()
    same_workspace = bool(
        np.allclose(parent_cfg.bounds_min_np, target_lo, atol=1e-5)
        and np.allclose(parent_cfg.bounds_max_np, target_hi, atol=1e-5)
    )
    if not same_workspace and not rebind_workspace:
        raise ValueError(
            f"Refusing --init-from {path}: parent workspace ({parent_cfg.bounds_min_np.tolist()}, "
            f"{parent_cfg.bounds_max_np.tolist()}) disagrees with target workspace ({target_lo.tolist()}, "
            f"{target_hi.tolist()}). Pass --rebind-workspace explicitly to bind the loaded codec to the new box."
        )

    codec.vae.load_state_dict(ck["model_state_dict"])
    codec.head.load_state_dict(ck["seed_head_state_dict"])
    if not same_workspace:
        rebind_codec_workspace(codec, target_lo, target_hi)
    codec.to(device)

    pos_mean = np.asarray(ck["pos_mean"], dtype=np.float32).reshape(3)
    pos_std = np.asarray(ck["pos_std"], dtype=np.float32).reshape(3)
    if not (np.isfinite(pos_mean).all() and np.isfinite(pos_std).all() and bool(np.all(pos_std > 0.0))):
        raise ValueError(f"{path}: invalid parent pos_mean/pos_std: mean={pos_mean}, std={pos_std}.")
    return pos_mean, pos_std, {
        "parent_checkpoint": str(path),
        "parent_epoch": int(ck.get("epoch", -1)),
        "parent_global_step": int(ck.get("global_step", -1)),
        "parent_workspace_min_m": parent_cfg.bounds_min_np.tolist(),
        "parent_workspace_max_m": parent_cfg.bounds_max_np.tolist(),
        "workspace_rebound": not same_workspace,
    }


def allocate_attempt_id(out_dir: str | Path, explicit_attempt_id: str | None = None) -> str:
    """Return an explicit or monotonically increasing attempt identifier for log disambiguation (m1)."""
    out = Path(out_dir)
    attempts_file = out / "attempts.jsonl"
    if explicit_attempt_id:
        return str(explicit_attempt_id)
    count = 0
    if attempts_file.is_file():
        count = sum(1 for ln in attempts_file.read_text(encoding="utf-8").splitlines() if ln.strip())
    return f"attempt_{count + 1:04d}"


def save_epoch_checkpoints(
    ckpt_dir: str | Path,
    codec: ObjectCodec,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    epoch: int,
    epoch_step: int,
    global_step: int,
    val_loss: float,
    best_val_loss: float,
    save_interval: int,
    pos_mean: np.ndarray,
    pos_std: np.ndarray,
    train_cfg: TrainConfig,
    step_rng: np.random.Generator | None = None,
    frame_sampler: FramePassSampler | None = None,
    dataset_identity: dict[str, Any] | None = None,
    init_from: str | None = None,
) -> tuple[float, bool]:
    """Resolve ``val_loss < best_val_loss`` FIRST, then write all epoch checkpoints with the updated best (M4)."""
    cdir = Path(ckpt_dir)
    improved = bool(np.isfinite(val_loss) and val_loss < best_val_loss)
    updated_best = float(val_loss) if improved else float(best_val_loss)
    if not parameters_are_finite(codec):
        return updated_best, False
    common = dict(
        epoch=epoch,
        epoch_step=epoch_step,
        global_step=global_step,
        best_val_loss=updated_best,
        pos_mean=pos_mean,
        pos_std=pos_std,
        train_cfg=train_cfg,
        completed_epoch=True,
        step_rng=step_rng,
        frame_sampler=frame_sampler,
        dataset_identity=dataset_identity,
        init_from=init_from,
    )
    save_checkpoint(cdir / "last_valid.pth", codec, optimizer, scheduler, **common)
    save_checkpoint(cdir / "latest.pth", codec, optimizer, scheduler, **common)
    if improved:
        save_checkpoint(cdir / "best.pth", codec, optimizer, scheduler, **common)
    if save_interval > 0 and (epoch + 1) % save_interval == 0:
        save_checkpoint(cdir / f"model_{epoch}.pth", codec, optimizer, scheduler, **common)
    return updated_best, improved


def make_optimizer_and_scheduler(
    codec: ObjectCodec,
    cfg: TrainConfig,
) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR]:
    all_params = list(codec.vae.parameters()) + list(codec.head.parameters())
    if cfg.encoder_lr is None and cfg.decoder_lr is None and cfg.head_lr is None:
        optimizer = torch.optim.AdamW(all_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        enc_params = list(codec.vae.encoder.parameters())
        dec_params = list(codec.vae.conv_decoder.parameters()) + list(codec.vae.decoder.parameters())
        head_params = list(codec.head.parameters())
        seen_ids = {id(p) for p in enc_params} | {id(p) for p in dec_params} | {id(p) for p in head_params}
        if len(enc_params) + len(dec_params) + len(head_params) != len(all_params) or len(seen_ids) != len(all_params):
            raise RuntimeError("Parameter partition across encoder, decoder, and head did not cover ObjectCodec cleanly.")
        groups = [
            {
                "name": "encoder",
                "params": enc_params,
                "lr": float(cfg.lr if cfg.encoder_lr is None else cfg.encoder_lr),
            },
            {
                "name": "decoder",
                "params": dec_params,
                "lr": float(cfg.lr if cfg.decoder_lr is None else cfg.decoder_lr),
            },
            {
                "name": "head",
                "params": head_params,
                "lr": float(cfg.lr if cfg.head_lr is None else cfg.head_lr),
            },
        ]
        optimizer = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda ep: lr_multiplier(ep, lr=cfg.lr, min_lr=cfg.min_lr, warmup=cfg.warmup, n_epochs=cfg.n_epochs),
    )
    return optimizer, scheduler


def _group_lrs(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    out: dict[str, float] = {}
    for idx, g in enumerate(optimizer.param_groups):
        name = str(g.get("name", f"group_{idx}"))
        out[name] = float(g["lr"])
    return out


def _primary_lr(optimizer: torch.optim.Optimizer, phase: PhaseState) -> float:
    if len(optimizer.param_groups) == 1:
        return float(optimizer.param_groups[0]["lr"])
    if phase.vae_frozen:
        for g in optimizer.param_groups:
            if g.get("name") == "head":
                return float(g["lr"])
    if phase.encoder_frozen:
        for g in optimizer.param_groups:
            if g.get("name") == "decoder":
                return float(g["lr"])
    for g in optimizer.param_groups:
        if g.get("name") == "decoder":
            return float(g["lr"])
    return float(optimizer.param_groups[0]["lr"])


def run_frozen_gradient_check(
    codec: ObjectCodec,
    frame_points: FramePointCloud,
    render_views: Sequence[RenderView],
    pos_mean: np.ndarray,
    pos_std: np.ndarray,
    *,
    epochs: Sequence[int] = (0, 10, 20),
    lpips_fn: nn.Module | None = None,
    lpips_label: str = "none",
    override_seeds: torch.Tensor | None = None,
    use_gt_seeds_override: bool | None = True,
    color_transform: ColorTransform | None = None,
    render_views_per_step: int | None = None,
    render_obj_alpha: float = DEFAULT_RENDER_OBJ_ALPHA,
    render_obj_band_px: int = DEFAULT_RENDER_OBJ_BAND_PX,
    render_area_balance: bool = False,
    view_support: ViewSupportConfig | None = None,
    phase_a: int = DEFAULT_PHASE_A,
    phase_b: int = DEFAULT_PHASE_B,
) -> list[dict[str, Any]]:
    """Run forward + backward gradient checks across phases WITHOUT updating any weights."""
    before = {k: v.detach().clone() for k, v in codec.named_parameters()}
    results: list[dict[str, Any]] = []
    for ep in epochs:
        phase = phase_schedule(ep, phase_a=phase_a, phase_b=phase_b)
        apply_phase_freeze(codec, phase, train=True)
        codec.zero_grad(set_to_none=True)

        t0 = time.perf_counter()
        loss, comp = compute_step_loss(
            codec,
            frame_points,
            render_views,
            pos_mean,
            pos_std,
            phase,
            train=True,
            lpips_fn=lpips_fn,
            lpips_label=lpips_label,
            color_transform=color_transform,
            sample_seed=100 + ep,
            consistency_seed=200 + ep,
            noise_seed=300 + ep,
            view_draw_seed=400 + ep,
            seed_choice_seed=500 + ep,
            use_gt_seeds_override=use_gt_seeds_override,
            override_seeds=override_seeds,
            render_views_per_step=render_views_per_step,
            render_obj_alpha=render_obj_alpha,
            render_obj_band_px=render_obj_band_px,
            render_area_balance=render_area_balance,
            view_support=view_support,
        )
        vae_grad_norm = 0.0
        head_grad_norm = 0.0
        n_vae_grads = 0
        n_head_grads = 0
        loss_finite = bool(torch.isfinite(loss.detach()).all())
        grad_finite = True
        if loss.requires_grad:
            loss.backward()
            vae_norms = [
                float(p.grad.detach().norm().item())
                for p in codec.vae.parameters()
                if p.grad is not None
            ]
            head_norms = [
                float(p.grad.detach().norm().item())
                for p in codec.head.parameters()
                if p.grad is not None
            ]
            n_vae_grads = len(vae_norms)
            n_head_grads = len(head_norms)
            vae_grad_norm = float(np.sqrt(sum(g * g for g in vae_norms))) if vae_norms else 0.0
            head_grad_norm = float(np.sqrt(sum(g * g for g in head_norms))) if head_norms else 0.0
            grad_finite = bool(np.isfinite(vae_grad_norm) and np.isfinite(head_grad_norm))
        if torch.cuda.is_available() and next(codec.parameters()).is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        codec.zero_grad(set_to_none=True)

        # Verify zero weight update.
        max_param_diff = max(
            float((p.detach() - before[k]).abs().max().item()) for k, p in codec.named_parameters()
        )
        if max_param_diff != 0.0:
            raise RuntimeError(f"Frozen gradient check mutated parameters (max diff={max_param_diff}).")

        results.append(
            {
                **comp,
                "loss_finite": loss_finite,
                "grad_finite": grad_finite,
                "vae_any_requires_grad": any(p.requires_grad for p in codec.vae.parameters()),
                "head_any_requires_grad": any(p.requires_grad for p in codec.head.parameters()),
                "vae_grad_tensors": n_vae_grads,
                "head_grad_tensors": n_head_grads,
                "vae_grad_norm": vae_grad_norm,
                "head_grad_norm": head_grad_norm,
                "step_time_s": float(dt),
                "weights_unchanged": True,
            }
        )
    return results


def train_loop(
    train_paths: Sequence[str | Path],
    val_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    codec_cfg: CodecConfig,
    train_cfg: TrainConfig,
    device: str | torch.device = "cuda",
    norm_params_path: str | Path | None = None,
    resume_path: str | Path | None = None,
    init_from_path: str | Path | None = None,
    rebind_workspace: bool = False,
    vgg_weights_path: str | Path | None = None,
    train_frames_tsv: str | Path | None = None,
    train_manifest_digests: Mapping[str | Path, str | tuple[str, int] | Mapping[str, Any]] | None = None,
    train_manifest_sizes: Mapping[str | Path, int] | None = None,
    attempt_id: str | None = None,
    on_update_hook: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    """Complete monitored, resumable training loop (invoked only after training authorization)."""
    if train_cfg.phase_plan not in VALID_PHASE_PLANS:
        raise ValueError(
            f"Unsupported phase_plan={train_cfg.phase_plan!r}; expected one of {sorted(VALID_PHASE_PLANS)}."
        )
    if init_from_path is not None and resume_path is not None and str(resume_path) != "auto":
        raise ValueError("--init-from and explicit --resume are mutually exclusive.")
    if rebind_workspace and init_from_path is None:
        raise ValueError("--rebind-workspace is only valid together with --init-from.")

    random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed)

    out = Path(out_dir)
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    curve_path = out / "curve.tsv"
    ws = WorkspaceBounds.from_ranges(codec_cfg.x_range, codec_cfg.y_range, codec_cfg.z_range)

    actual_resume_file: Path | None = None
    if resume_path is not None:
        if str(resume_path) == "auto":
            cand = ckpt_dir / "last_valid.pth"
            if not cand.is_file():
                cand = ckpt_dir / "latest.pth"
            if cand.is_file():
                actual_resume_file = cand
        else:
            r_path = Path(resume_path)
            if not r_path.is_file():
                raise FileNotFoundError(f"Resume checkpoint not found: {r_path}")
            actual_resume_file = r_path

    val_same_as_train = (not val_paths) or ([Path(p) for p in val_paths] == [Path(p) for p in train_paths])
    with ObjectEpisodeDataset(
        train_paths,
        workspace=ws,
        frame_subset_tsv=train_frames_tsv,
        manifest_digests=train_manifest_digests,
        manifest_sizes=train_manifest_sizes,
        max_open_readers=train_cfg.max_open_readers,
        context="train_codec:train",
    ) as train_ds, (
        nullcontext(train_ds)
        if val_same_as_train
        else ObjectEpisodeDataset(
            val_paths,
            workspace=ws,
            frame_subset_tsv=None,
            max_open_readers=train_cfg.max_open_readers,
            context="train_codec:val",
        )
    ) as val_ds:
        write_frames_tsv(out / "training_frames.tsv", train_ds.allowed_frames())
        ds_identity = train_ds.dataset_identity(is_resume=(actual_resume_file is not None))

        codec = build_object_codec(codec_cfg, device=device)
        optimizer, scheduler = make_optimizer_and_scheduler(codec, train_cfg)
        lpips_fn, lpips_info = load_local_vgg_lpips(device, vgg_weights_path=vgg_weights_path)
        lpips_label = str(lpips_info["label"])

        step_rng = np.random.default_rng(train_cfg.seed)
        frame_sampler = FramePassSampler(len(train_ds), seed=train_cfg.seed)
        start_epoch = 0
        start_epoch_step = 0
        global_step = 0
        best_val = float("inf")
        resumed_from: str | None = None
        init_meta: dict[str, Any] | None = None
        norm_file = Path(norm_params_path) if norm_params_path else out / "norm_params.npz"

        if actual_resume_file is not None:
            restored = load_training_checkpoint(
                actual_resume_file,
                codec,
                optimizer,
                scheduler,
                device=device,
                step_rng=step_rng,
                frame_sampler=frame_sampler,
                expected_dataset_identity=ds_identity,
            )
            resumed_from = str(actual_resume_file)
            pos_mean, pos_std = restored["pos_mean"], restored["pos_std"]
            if not norm_file.is_file():
                np.savez(norm_file, pos_mean=pos_mean, pos_std=pos_std)
            global_step = restored["global_step"]
            best_val = restored["best_val_loss"]
            if restored["completed_epoch"]:
                start_epoch = restored["epoch"] + 1
                start_epoch_step = 0
            else:
                start_epoch = restored["epoch"]
                start_epoch_step = restored["epoch_step"] + 1
        elif init_from_path is not None:
            if norm_params_path is not None:
                raise ValueError(
                    "--init-from preserves parent position statistics; do not pass --norm-params alongside --init-from."
                )
            pos_mean, pos_std, init_meta = load_init_weights_checkpoint(
                init_from_path,
                codec,
                device=device,
                rebind_workspace=rebind_workspace,
            )
            tmp_norm = norm_file.with_name(f".{norm_file.name}.tmp.{os.getpid()}.npz")
            np.savez(tmp_norm, pos_mean=pos_mean, pos_std=pos_std)
            os.replace(tmp_norm, norm_file)
        else:
            if norm_file.is_file():
                d = np.load(norm_file)
                pos_mean, pos_std = d["pos_mean"].astype(np.float32), d["pos_std"].astype(np.float32)
            else:
                pos_mean, pos_std = train_ds.compute_norm_params(seed=0)
                np.savez(norm_file, pos_mean=pos_mean, pos_std=pos_std)
                write_frames_tsv(out / "norm_frames.tsv", train_ds.last_norm_consumed_frames)

        (out / "run_config.json").write_text(
            json.dumps(
                {
                    "codec_config": codec.cfg.to_dict(),
                    "train_config": train_cfg.to_dict(),
                    "lpips_info": lpips_info,
                    "train_episodes": [str(p) for p in train_paths],
                    "val_episodes": [str(p) for p in (val_paths or train_paths)],
                    "train_frames_tsv": str(train_frames_tsv) if train_frames_tsv is not None else None,
                    "admitted_train_frame_count": len(train_ds),
                    "dataset_identity": ds_identity,
                    "init_from": init_meta,
                    "resumed_from": resumed_from,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        resolved_attempt_id = allocate_attempt_id(out, explicit_attempt_id=attempt_id)
        with open(out / "attempts.jsonl", "a", encoding="utf-8") as af:
            af.write(
                json.dumps(
                    {
                        "attempt_id": resolved_attempt_id,
                        "resumed_from": resumed_from,
                        "init_from": str(init_from_path) if init_from_path is not None else None,
                        "start_epoch": start_epoch,
                        "start_epoch_step": start_epoch_step,
                        "start_global_step": global_step,
                        "best_val_loss": best_val,
                        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                )
                + "\n"
            )

        val_loss = float("inf")
        consecutive_nonfinite = 0

        train_loader: FastEpisodeLoader | None = None
        val_loader: FastEpisodeLoader | None = None
        view_support_cfg = train_cfg.view_support_config()
        if train_cfg.fast_loader:
            train_loader = FastEpisodeLoader(
                train_ds,
                cache_mb=train_cfg.cache_mb,
                decode_workers=train_cfg.decode_workers,
            )
            val_loader = (
                train_loader
                if val_same_as_train
                else FastEpisodeLoader(
                    val_ds,
                    cache_mb=train_cfg.cache_mb,
                    decode_workers=train_cfg.decode_workers,
                    cache=train_loader.cache,
                    cache_namespace="val",
                )
            )
        visibility_monitor = (
            ObjectVisibilityMonitor(
                val_ds,
                pos_mean=pos_mean,
                pos_std=pos_std,
                support_cfg=view_support_cfg,
                out_dir=out,
                val_loader=val_loader,
                max_recordings=train_cfg.monitor_max_recordings,
            )
            if int(train_cfg.monitor_every_updates) >= 0
            else None
        )

        try:
            for epoch in range(start_epoch, train_cfg.n_epochs):
                phase = phase_schedule(
                    epoch,
                    phase_a=train_cfg.phase_a,
                    phase_b=train_cfg.phase_b,
                    phase_plan=train_cfg.phase_plan,
                )
                apply_phase_freeze(codec, phase, train=True)
                ep_start_step = start_epoch_step if epoch == start_epoch else 0
                start_epoch_step = 0

                ep_t0 = time.perf_counter()
                update_times: list[float] = []
                train_losses: list[float] = []

                if train_loader is not None:
                    step_iter = iter_epoch_prepared_steps(
                        train_loader,
                        ep_start_step=ep_start_step,
                        iters=train_cfg.iters,
                        frame_sampler=frame_sampler,
                        step_rng=step_rng,
                        phase=phase,
                        pos_mean=pos_mean,
                        pos_std=pos_std,
                        max_points=codec.cfg.max_points,
                        color_aug=train_cfg.color_aug,
                        render_views_per_step=train_cfg.render_views_per_step,
                        prefetch_steps=train_cfg.prefetch_steps,
                        prefetch_max_mb=train_cfg.prefetch_max_mb,
                        view_support=view_support_cfg,
                    )
                else:
                    step_iter = None

                try:
                    for ep_step in range(ep_start_step, train_cfg.iters):
                        t0 = time.perf_counter()
                        post_rng_override: dict[str, Any] | None = None
                        post_sampler_override: dict[str, int] | None = None
                        if step_iter is not None:
                            prepared = next(step_iter)
                            spec = prepared.spec
                            ds_idx = spec.ds_idx
                            pass_index = spec.pass_index
                            pass_pos = spec.pass_pos
                            sample_seed = spec.sample_seed
                            consistency_seed = spec.consistency_seed
                            noise_seed = spec.noise_seed
                            view_draw_seed = spec.view_draw_seed
                            seed_choice_seed = spec.seed_choice_seed
                            ct = spec.color_transform
                            pts = prepared.frame_points
                            views = prepared.selected_views
                            recording_id_step = prepared.recording_id
                            post_rng_override = spec.post_step_rng_state
                            post_sampler_override = spec.post_step_sampler_state
                            loss, comp = compute_step_loss(
                                codec,
                                pts,
                                views,
                                pos_mean,
                                pos_std,
                                phase,
                                train=True,
                                lpips_fn=lpips_fn,
                                lpips_label=lpips_label,
                                color_transform=ct,
                                sample_seed=sample_seed,
                                consistency_seed=consistency_seed,
                                noise_seed=noise_seed,
                                view_draw_seed=view_draw_seed,
                                seed_choice_seed=seed_choice_seed,
                                render_views_per_step=train_cfg.render_views_per_step,
                                render_obj_alpha=train_cfg.render_obj_alpha,
                                render_obj_band_px=train_cfg.render_obj_band_px,
                                render_area_balance=train_cfg.render_area_balance,
                                latent_noise_max=train_cfg.latent_noise_max,
                                prepared_points=prepared.prepared_points,
                                preselected_views=(
                                    prepared.selected_views,
                                    prepared.total_available_views,
                                    prepared.sampled_view_indices,
                                    prepared.view_sampling_adaptation,
                                ),
                                view_support=view_support_cfg,
                                n_usable_views_override=prepared.n_usable_views,
                            )
                        else:
                            ds_idx, pass_index, pass_pos = frame_sampler.next()
                            sample_seed = int(step_rng.integers(0, 2**31 - 1))
                            consistency_seed = int(step_rng.integers(0, 2**31 - 1))
                            noise_seed = int(step_rng.integers(0, 2**31 - 1))
                            view_draw_seed = int(step_rng.integers(0, 2**31 - 1))
                            seed_choice_seed = int(step_rng.integers(0, 2**31 - 1))

                            pts, views, reader_step = train_ds.get_frame(ds_idx)
                            recording_id_step = reader_step.header.recording_id
                            ct = (
                                ColorTransform.from_seed(int(step_rng.integers(0, 2**31 - 1)))
                                if train_cfg.color_aug
                                else None
                            )

                            loss, comp = compute_step_loss(
                                codec,
                                pts,
                                views,
                                pos_mean,
                                pos_std,
                                phase,
                                train=True,
                                lpips_fn=lpips_fn,
                                lpips_label=lpips_label,
                                color_transform=ct,
                                sample_seed=sample_seed,
                                consistency_seed=consistency_seed,
                                noise_seed=noise_seed,
                                view_draw_seed=view_draw_seed,
                                seed_choice_seed=seed_choice_seed,
                                render_views_per_step=train_cfg.render_views_per_step,
                                render_obj_alpha=train_cfg.render_obj_alpha,
                                render_obj_band_px=train_cfg.render_obj_band_px,
                                render_area_balance=train_cfg.render_area_balance,
                                latent_noise_max=train_cfg.latent_noise_max,
                                view_support=view_support_cfg,
                            )

                        stepped = False
                        loss_finite = bool(torch.isfinite(loss.detach()).all())
                        grad_finite = True
                        grad_norm = 0.0

                        if loss.requires_grad:
                            if loss_finite:
                                optimizer.zero_grad(set_to_none=True)
                                loss.backward()
                                active_params = [
                                    p
                                    for g in optimizer.param_groups
                                    for p in g["params"]
                                    if p.requires_grad and p.grad is not None
                                ]
                                loss_finite, grad_finite, grad_norm = check_step_finite(
                                    loss, comp, active_params, train_cfg.grad_clip
                                )
                                if loss_finite and grad_finite:
                                    optimizer.step()
                                    stepped = True
                                    consecutive_nonfinite = 0
                                else:
                                    optimizer.zero_grad(set_to_none=True)
                                    consecutive_nonfinite += 1
                            else:
                                optimizer.zero_grad(set_to_none=True)
                                grad_finite = False
                                consecutive_nonfinite += 1
                        else:
                            # Empty head during Phase B (frozen VAE): no trainable loss terms on this step.
                            if not loss_finite:
                                consecutive_nonfinite += 1

                        if torch.cuda.is_available() and str(device).startswith("cuda"):
                            torch.cuda.synchronize()
                        dt = time.perf_counter() - t0
                        update_times.append(dt)
                        train_losses.append(float(comp["total"]))
                        global_step += 1

                        step_record = {
                            **comp,
                            "attempt_id": resolved_attempt_id,
                            "epoch": epoch,
                            "epoch_step": ep_step,
                            "global_step": global_step,
                            "ds_idx": ds_idx,
                            "recording_id": recording_id_step,
                            "frame_index": int(pts.frame_index),
                            "pass_index": int(pass_index),
                            "pass_pos": int(pass_pos),
                            "lr": _primary_lr(optimizer, phase),
                            "group_lrs": _group_lrs(optimizer),
                            "grad_norm": float(grad_norm),
                            "loss_finite": loss_finite,
                            "grad_finite": grad_finite,
                            "stepped": stepped,
                            "update_time_s": float(dt),
                        }
                        append_curve_row(curve_path, step_record)
                        if on_update_hook is not None:
                            on_update_hook(step_record)
                        with open(out / "updates.jsonl", "a", encoding="utf-8") as uf:
                            uf.write(json.dumps(step_record) + "\n")

                        if consecutive_nonfinite >= train_cfg.max_nonfinite_steps:
                            raise RuntimeError(
                                f"Stopping training at global_step={global_step} (epoch={epoch}, ep_step={ep_step}): "
                                f"non-finite loss/grad detected (loss_finite={loss_finite}, grad_finite={grad_finite}, "
                                f"grad_norm={grad_norm}). Last valid checkpoint preserved at {ckpt_dir / 'last_valid.pth'}."
                            )

                        if (
                            visibility_monitor is not None
                            and int(train_cfg.monitor_every_updates) > 0
                            and global_step % int(train_cfg.monitor_every_updates) == 0
                        ):
                            visibility_monitor.evaluate(
                                codec,
                                global_step=global_step,
                                epoch=epoch,
                                phase_name=phase.name,
                                trigger="periodic",
                                seed_active=phase.seed_active,
                                device=device,
                            )

                        if train_cfg.checkpoint_every_updates > 0 and (
                            global_step % train_cfg.checkpoint_every_updates == 0
                        ):
                            if parameters_are_finite(codec):
                                save_checkpoint(
                                    ckpt_dir / "last_valid.pth",
                                    codec,
                                    optimizer,
                                    scheduler,
                                    epoch=epoch,
                                    epoch_step=ep_step,
                                    global_step=global_step,
                                    best_val_loss=best_val,
                                    pos_mean=pos_mean,
                                    pos_std=pos_std,
                                    train_cfg=train_cfg,
                                    completed_epoch=False,
                                    step_rng=step_rng,
                                    frame_sampler=frame_sampler,
                                    step_rng_state_override=post_rng_override,
                                    frame_sampler_state_override=post_sampler_override,
                                    dataset_identity=ds_identity,
                                    init_from=str(init_from_path) if init_from_path is not None else None,
                                )
                                save_checkpoint(
                                    ckpt_dir / "latest.pth",
                                    codec,
                                    optimizer,
                                    scheduler,
                                    epoch=epoch,
                                    epoch_step=ep_step,
                                    global_step=global_step,
                                    best_val_loss=best_val,
                                    pos_mean=pos_mean,
                                    pos_std=pos_std,
                                    train_cfg=train_cfg,
                                    completed_epoch=False,
                                    step_rng=step_rng,
                                    frame_sampler=frame_sampler,
                                    step_rng_state_override=post_rng_override,
                                    frame_sampler_state_override=post_sampler_override,
                                    dataset_identity=ds_identity,
                                    init_from=str(init_from_path) if init_from_path is not None else None,
                                )
                finally:
                    if step_iter is not None:
                        step_iter.close()

                scheduler.step()
                ep_time = time.perf_counter() - ep_t0

                if epoch == start_epoch or epoch % train_cfg.val_interval == 0 or epoch == train_cfg.n_epochs - 1:
                    val_phase = PhaseState(
                        epoch=epoch,
                        name=phase.name,
                        seed_active=True,
                        vae_frozen=True,
                        particle_weight=phase.particle_weight if phase.seed_active else 1.0,
                        encoder_frozen=True,
                    )
                    apply_phase_freeze(codec, val_phase, train=False)
                    val_losses: list[float] = []
                    with torch.no_grad():
                        n_val = min(train_cfg.val_iters, len(val_ds))
                        for vi in range(n_val):
                            if val_loader is not None:
                                vpts, _ = val_loader.get_frame_points(vi)
                                vviews, v_total_avail, v_sampled_idx, v_adapted, v_n_usable = val_loader.get_selected_render_views_with_support(
                                    vi,
                                    need_views=True,
                                    render_views_per_step=None,
                                    view_draw_seed=None,
                                    frame_points=vpts,
                                    view_support=view_support_cfg,
                                )
                                vprep = prepare_point_inputs(
                                    vpts,
                                    pos_mean,
                                    pos_std,
                                    max_points=codec.cfg.max_points,
                                    sample_seed=vi,
                                    consistency_seed=10_000 + vi,
                                )
                                _, vcomp = compute_step_loss(
                                    codec,
                                    vpts,
                                    vviews,
                                    pos_mean,
                                    pos_std,
                                    val_phase,
                                    train=False,
                                    lpips_fn=lpips_fn,
                                    lpips_label=lpips_label,
                                    sample_seed=vi,
                                    consistency_seed=10_000 + vi,
                                    render_obj_alpha=train_cfg.render_obj_alpha,
                                    render_obj_band_px=train_cfg.render_obj_band_px,
                                    render_area_balance=train_cfg.render_area_balance,
                                    prepared_points=vprep,
                                    preselected_views=(vviews, v_total_avail, v_sampled_idx, v_adapted),
                                    view_support=view_support_cfg,
                                    n_usable_views_override=v_n_usable,
                                )
                            else:
                                vpts, vviews, _ = val_ds.get_frame(vi)
                                _, vcomp = compute_step_loss(
                                    codec,
                                    vpts,
                                    vviews,
                                    pos_mean,
                                    pos_std,
                                    val_phase,
                                    train=False,
                                    lpips_fn=lpips_fn,
                                    lpips_label=lpips_label,
                                    sample_seed=vi,
                                    consistency_seed=10_000 + vi,
                                    render_obj_alpha=train_cfg.render_obj_alpha,
                                    render_obj_band_px=train_cfg.render_obj_band_px,
                                    render_area_balance=train_cfg.render_area_balance,
                                    view_support=view_support_cfg,
                                )
                            val_losses.append(float(vcomp["total"]))
                    val_loss = float(np.mean(val_losses)) if val_losses else float("inf")
                    if visibility_monitor is not None:
                        visibility_monitor.evaluate(
                            codec,
                            global_step=global_step,
                            epoch=epoch,
                            phase_name=phase.name,
                            trigger="validation",
                            seed_active=phase.seed_active,
                            device=device,
                        )

                mean_train = float(np.mean(train_losses)) if train_losses else float("nan")
                mean_dt = float(np.mean(update_times)) if update_times else float("nan")
                med_dt = float(np.median(update_times)) if update_times else float("nan")
                summary = {
                    "attempt_id": resolved_attempt_id,
                    "epoch": epoch,
                    "global_step": global_step,
                    "phase": phase.name,
                    "train": mean_train,
                    "val": val_loss,
                    "lr": _primary_lr(optimizer, phase),
                    "group_lrs": _group_lrs(optimizer),
                    "mean_update_time_s": mean_dt,
                    "median_update_time_s": med_dt,
                    "epoch_time_s": float(ep_time),
                    "lpips_label": lpips_label,
                    "reader_pool": train_ds.reader_pool_stats(),
                }
                if train_loader is not None:
                    summary["fast_loader_cache"] = train_loader.cache.stats()
                print(
                    f"[{resolved_attempt_id} ep {epoch}] phase={phase.name} train={mean_train:.4f} val={val_loss:.4f} "
                    f"lr={summary['lr']:.2e} dt={mean_dt:.3f}s/upd",
                    flush=True,
                )
                with open(out / "metrics.jsonl", "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(summary) + "\n")

                best_val, _ = save_epoch_checkpoints(
                    ckpt_dir,
                    codec,
                    optimizer,
                    scheduler,
                    epoch=epoch,
                    epoch_step=train_cfg.iters - 1,
                    global_step=global_step,
                    val_loss=val_loss,
                    best_val_loss=best_val,
                    save_interval=train_cfg.save_interval,
                    pos_mean=pos_mean,
                    pos_std=pos_std,
                    train_cfg=train_cfg,
                    step_rng=step_rng,
                    frame_sampler=frame_sampler,
                    dataset_identity=ds_identity,
                    init_from=str(init_from_path) if init_from_path is not None else None,
                )
        finally:
            if val_loader is not None and val_loader is not train_loader:
                val_loader.close()
            if train_loader is not None:
                train_loader.close()

    return ckpt_dir / "last_valid.pth"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Object-only autoencoder trainer and frozen gradient checker.")
    p.add_argument("--train-episodes", nargs="*", default=None, help="wsim_episode_v1 HDF5 training files")
    p.add_argument(
        "--train-episodes-file",
        default=None,
        help="Newline-delimited file or TSV with 'path' column listing training wsim_episode_v1 HDF5 files.",
    )
    p.add_argument(
        "--train-frames-tsv",
        default=None,
        help="Optional TSV (recording_id, frame) restricting training and position statistics strictly to listed absolute frames (Update 10).",
    )
    p.add_argument("--val-episodes", nargs="*", default=None, help="Optional validation wsim_episode_v1 HDF5 files")
    p.add_argument(
        "--val-episodes-file",
        default=None,
        help="Optional newline-delimited file or TSV with 'path' column listing validation wsim_episode_v1 HDF5 files.",
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--decoder-levels", type=int, choices=(2, 3), default=2)
    p.add_argument("--grid", type=int, nargs=3, default=list(DEFAULT_GRID))
    p.add_argument("--workspace-min", type=float, nargs=3, default=None)
    p.add_argument("--workspace-max", type=float, nargs=3, default=None)
    p.add_argument("--n-epochs", type=int, default=DEFAULT_N_EPOCHS)
    p.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    p.add_argument("--val-iters", type=int, default=20)
    p.add_argument("--val-interval", type=int, default=10)
    p.add_argument("--save-interval", type=int, default=10)
    p.add_argument("--checkpoint-every-updates", type=int, default=100)
    p.add_argument("--phase-a", type=int, default=DEFAULT_PHASE_A)
    p.add_argument("--phase-b", type=int, default=DEFAULT_PHASE_B)
    p.add_argument(
        "--phase-plan",
        choices=sorted(VALID_PHASE_PLANS),
        default=PHASE_PLAN_DEFAULT,
        help="Phase schedule: 'default' (3-phase), 'joint_only' (joint objective from epoch 0), or 'frozen_encoder' (encoder+buffers frozen, decoder+head trained).",
    )
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    p.add_argument("--encoder-lr", type=float, default=None, help="Optional learning rate override for encoder parameters.")
    p.add_argument("--decoder-lr", type=float, default=None, help="Optional learning rate override for decoder parameters.")
    p.add_argument("--head-lr", type=float, default=None, help="Optional learning rate override for Gaussian head parameters.")
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    p.add_argument("--render-views-per-step", type=int, default=None)
    p.add_argument("--render-obj-alpha", type=float, default=None)
    p.add_argument("--render-obj-band-px", type=int, default=None)
    p.add_argument("--max-nonfinite-steps", type=int, default=1)
    p.add_argument("--color-aug", action="store_true")
    p.add_argument("--norm-params", default=None)
    p.add_argument("--resume", default=None)
    p.add_argument(
        "--init-from",
        default=None,
        help="Initialize weights and position statistics from a parent checkpoint (weights_only=True) with fresh optimizer, schedule, and sampler at step 0.",
    )
    p.add_argument(
        "--rebind-workspace",
        action="store_true",
        help="Explicitly bind --init-from weights to the target episodes' workspace box while keeping parent position statistics.",
    )
    p.add_argument(
        "--max-open-readers",
        type=int,
        default=DEFAULT_MAX_OPEN_READERS,
        help="Maximum concurrently open EpisodeReader HDF5 handles in the lazy LRU pool (default 64).",
    )
    p.add_argument("--attempt-id", default=None, help="Optional attempt label recorded in curve.tsv/updates.jsonl (auto-incremented if omitted).")
    p.add_argument("--vgg-weights", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1701)
    p.add_argument(
        "--fast-loader",
        action="store_true",
        help=(
            "Opt-in bit-identical fast data loader: decodes only drawn views (0 in Phase A), "
            "caches compact points and compressed PNG payloads under --cache-mb, and prefetches "
            "next updates on a background thread. Off by default."
        ),
    )
    p.add_argument(
        "--cache-mb",
        type=float,
        default=DEFAULT_CACHE_MB,
        help="Bounded LRU cache budget in MiB when --fast-loader is enabled (0 disables caching).",
    )
    p.add_argument(
        "--prefetch-steps",
        type=int,
        default=DEFAULT_PREFETCH_STEPS,
        help="Background step prefetch depth when --fast-loader is enabled (0 disables background prefetch; e.g. 8 to absorb isolated bulky frames).",
    )
    p.add_argument(
        "--prefetch-max-mb",
        type=float,
        default=DEFAULT_PREFETCH_MAX_MB,
        help="Maximum resident memory in MiB for the background prefetch queue when --fast-loader is enabled (0 disables byte cap).",
    )
    p.add_argument(
        "--decode-workers",
        type=int,
        default=DEFAULT_DECODE_WORKERS,
        help="Worker threads for parallel PNG decoding when --fast-loader is enabled.",
    )
    p.add_argument(
        "--supervision-recipe",
        choices=sorted(VALID_SUPERVISION_RECIPES),
        default=SUPERVISION_RECIPE_DEFAULT,
        help=(
            "Named supervision preset: 'default' preserves legacy behavior; "
            "'remedy_g' sets exact committee Variant G (support_mode=carbon, view_support_rule=both, "
            "render_obj_band_px=0, render_obj_alpha=9.0 [object weight 10, rim weight 1], "
            "area balance off, visibility monitor on)."
        ),
    )
    p.add_argument(
        "--view-support-rule",
        choices=sorted(VALID_VIEW_SUPPORT_RULES),
        default=None,
        help="Missing/partial mask handling rule: none (default, bit-identical), views (Rule A), pixels (Rule B), or both.",
    )
    p.add_argument(
        "--support-mode",
        choices=sorted(VALID_SUPPORT_MODES),
        default=None,
        help="Support geometry mode: legacy (raw cloud projections) or carbon (5mm cells, 15mm >=5 pts, 16px/5%/5x5 gate, 7x7 unknown).",
    )
    p.add_argument(
        "--render-area-balance",
        action="store_true",
        help="Balance foreground and valid background total pixel weight 50/50 per view (no rim dilation; off by default).",
    )
    p.add_argument(
        "--support-inside-min",
        type=float,
        default=DEFAULT_SUPPORT_INSIDE_MIN,
        help="Rule A: minimum share of fused object cloud projecting inside a crop to require mask coverage (default 0.02).",
    )
    p.add_argument(
        "--support-coverage-min",
        type=float,
        default=DEFAULT_SUPPORT_COVERAGE_MIN,
        help="Rule A: minimum share of unoccluded projected cloud points on dilated object mask for a view to be usable (default 0.02).",
    )
    p.add_argument(
        "--support-coverage-dilate-px",
        type=int,
        default=DEFAULT_SUPPORT_COVERAGE_DILATE_PX,
        help="Dilation radius in pixels applied to object_mask when computing mask_coverage (default 5).",
    )
    p.add_argument(
        "--support-unknown-dilate-px",
        type=int,
        default=DEFAULT_SUPPORT_UNKNOWN_DILATE_PX,
        help="Rule B: dilation radius in pixels applied to projected cloud silhouette for unknown pixel mask (default 4).",
    )
    p.add_argument(
        "--support-unknown-close-px",
        type=int,
        default=DEFAULT_SUPPORT_UNKNOWN_CLOSE_PX,
        help="Rule B: morphological closing radius in pixels to fill surface pinholes in unknown pixel mask (default 4).",
    )
    p.add_argument(
        "--monitor-every-updates",
        type=int,
        default=None,
        help="Evaluate fixed-frame per-object/per-recording visibility monitor every N updates (default 250; 0 runs at validation only).",
    )
    p.add_argument(
        "--monitor-max-recordings",
        type=int,
        default=DEFAULT_MONITOR_MAX_RECORDINGS,
        help="Maximum recordings sampled by the visibility monitor (always includes at least one per unique object; default 64).",
    )
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Run forward and backward gradient checks at epochs 0, 10, 20 WITHOUT updating any parameters.",
    )
    args = p.parse_args(argv)

    train_episodes: list[str | Path] = []
    train_manifest_digests: dict[str, str] = {}
    train_manifest_sizes: dict[str, int] = {}
    if args.train_episodes:
        train_episodes.extend(args.train_episodes)
    if args.train_episodes_file is not None:
        ep_from_file, digests_from_file, sizes_from_file = load_episode_manifest(args.train_episodes_file)
        train_episodes.extend(ep_from_file)
        train_manifest_digests.update(digests_from_file)
        train_manifest_sizes.update(sizes_from_file)
    if not train_episodes:
        raise ValueError("Specify --train-episodes and/or --train-episodes-file with at least one episode path.")

    val_episodes: list[str | Path] = []
    if args.val_episodes:
        val_episodes.extend(args.val_episodes)
    if args.val_episodes_file is not None:
        val_episodes.extend(load_episode_paths_file(args.val_episodes_file))

    if (args.workspace_min is None) != (args.workspace_max is None):
        raise ValueError("Both --workspace-min and --workspace-max must be provided together.")

    ws = None
    if args.workspace_min is not None and args.workspace_max is not None:
        ws = WorkspaceBounds(np.asarray(args.workspace_min, np.float32), np.asarray(args.workspace_max, np.float32))
    else:
        with EpisodeReader(train_episodes[0], allowed_roles=TRAINING_ROLES, context="train_codec:init") as r0:
            ws = r0.workspace

    codec_cfg = CodecConfig.from_workspace(
        ws.min_m,
        ws.max_m,
        decoder_levels=args.decoder_levels,
        grid=tuple(args.grid),
    )
    sup_resolved = resolve_supervision_recipe_args(
        supervision_recipe=args.supervision_recipe,
        view_support_rule=args.view_support_rule,
        support_mode=args.support_mode,
        render_obj_band_px=args.render_obj_band_px,
        render_obj_alpha=args.render_obj_alpha,
        render_area_balance=bool(args.render_area_balance),
        monitor_every_updates=args.monitor_every_updates,
        default_obj_band_px=DEFAULT_RENDER_OBJ_BAND_PX,
        default_obj_alpha=DEFAULT_RENDER_OBJ_ALPHA,
    )
    train_cfg = TrainConfig(
        n_epochs=args.n_epochs,
        iters=args.iters,
        val_iters=args.val_iters,
        val_interval=args.val_interval,
        save_interval=args.save_interval,
        checkpoint_every_updates=args.checkpoint_every_updates,
        phase_a=args.phase_a,
        phase_b=args.phase_b,
        phase_plan=args.phase_plan,
        lr=args.lr,
        min_lr=args.min_lr,
        encoder_lr=args.encoder_lr,
        decoder_lr=args.decoder_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        warmup=args.warmup,
        render_views_per_step=args.render_views_per_step,
        render_obj_alpha=sup_resolved["render_obj_alpha"],
        render_obj_band_px=sup_resolved["render_obj_band_px"],
        max_nonfinite_steps=args.max_nonfinite_steps,
        color_aug=args.color_aug,
        seed=args.seed,
        fast_loader=args.fast_loader,
        cache_mb=args.cache_mb,
        prefetch_steps=args.prefetch_steps,
        prefetch_max_mb=args.prefetch_max_mb,
        decode_workers=args.decode_workers,
        max_open_readers=args.max_open_readers,
        supervision_recipe=sup_resolved["supervision_recipe"],
        view_support_rule=sup_resolved["view_support_rule"],
        support_mode=sup_resolved["support_mode"],
        support_inside_min=args.support_inside_min,
        support_coverage_min=args.support_coverage_min,
        support_coverage_dilate_px=args.support_coverage_dilate_px,
        support_unknown_dilate_px=args.support_unknown_dilate_px,
        support_unknown_close_px=args.support_unknown_close_px,
        render_area_balance=sup_resolved["render_area_balance"],
        monitor_every_updates=sup_resolved["monitor_every_updates"],
        monitor_max_recordings=args.monitor_max_recordings,
    )

    if args.check_only:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with ObjectEpisodeDataset(
            train_episodes,
            workspace=ws,
            frame_subset_tsv=args.train_frames_tsv,
            max_open_readers=args.max_open_readers,
            context="train_codec:check_only",
        ) as ds:
            write_frames_tsv(out / "training_frames.tsv", ds.allowed_frames())
            pos_mean, pos_std = ds.compute_norm_params(seed=0)
            write_frames_tsv(out / "norm_frames.tsv", ds.last_norm_consumed_frames)
            pts, views, _ = ds.get_frame(0)
        codec = build_object_codec(codec_cfg, device=args.device)
        lpips_fn, lpips_info = load_local_vgg_lpips(args.device, vgg_weights_path=args.vgg_weights)
        res = run_frozen_gradient_check(
            codec,
            pts,
            views,
            pos_mean,
            pos_std,
            epochs=(0, args.phase_a, args.phase_a + args.phase_b),
            lpips_fn=lpips_fn,
            lpips_label=str(lpips_info["label"]),
            render_views_per_step=args.render_views_per_step,
            render_obj_alpha=train_cfg.render_obj_alpha,
            render_obj_band_px=train_cfg.render_obj_band_px,
            render_area_balance=train_cfg.render_area_balance,
            view_support=train_cfg.view_support_config(),
            phase_a=args.phase_a,
            phase_b=args.phase_b,
        )
        (out / "check_only.json").write_text(
            json.dumps({"lpips_info": lpips_info, "train_config": train_cfg.to_dict(), "phases": res}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"lpips_info": lpips_info, "phases": res}, indent=2), flush=True)
        return 0

    train_loop(
        train_episodes,
        val_episodes or train_episodes,
        args.out_dir,
        codec_cfg=codec_cfg,
        train_cfg=train_cfg,
        device=args.device,
        norm_params_path=args.norm_params,
        resume_path=args.resume,
        init_from_path=args.init_from,
        rebind_workspace=args.rebind_workspace,
        vgg_weights_path=args.vgg_weights,
        train_frames_tsv=args.train_frames_tsv,
        train_manifest_digests=train_manifest_digests or None,
        train_manifest_sizes=train_manifest_sizes or None,
        attempt_id=args.attempt_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
