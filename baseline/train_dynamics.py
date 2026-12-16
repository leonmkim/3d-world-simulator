"""Monitored, seeded, resumable dynamics trainer wrapper around unchanged ``deform360/train.py``.

Leaves every released file under ``deform360/`` byte-identical while adding:
1. Bounded lazy HDF5 handle pooling (``--max-open-handles``, default 64) in
   ``MonitoredSegmentDataset`` and explicit-close action normalization for 1,500+ segments.
2. Deterministic seeded window sampling across loader wraps (``DeterministicWrapBatchSampler``)
   and complete per-step logging (``draws.tsv``, ``noise_draws.tsv``, ``rng_states.tsv``,
   ``updates.tsv``, ``curve.tsv``) matching the sprint's monitored dynamics wrapper.
3. Pre-step finite loss and gradient checks preserving ``last_valid.pth`` and atomic
   checkpoint + ``weights_only=True``-safe ``.restart_state.pt`` sidecars.
4. Restricted-load ``--init-from`` adaptation: loads parent weights and parent action
   statistics (written to ``out_dir/action_norm_params.npz``, never recomputed from a
   single clip), starts a fresh optimizer and schedule at epoch 0 / update 0, supports a
   fixed number of feedback steps (``--fixed-ar``), optional workspace rebinding
   (``--rebind-workspace`` with ``--workspace-min`` / ``--workspace-max``), and saves
   immutable checkpoints at requested update counts (``--checkpoint-updates``).
5. Strict ``--resume`` semantics: continues the same run with restricted loading and
   refuses a different segment dataset with a clear message.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Iterator, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader

from baseline.rollout import (
    _numpy_safe_globals_for_trainer_checkpoint,
    _validate_action_norm,
    bind_workspace,
    restricted_load_dynamics_checkpoint,
)
from baseline.segments import DEFAULT_MAX_OPEN_HANDLES, TRAINING_ROLES, _verify_segment_directory_roles
from deform360 import train as upstream_train
from deform360.data import MAX_STRIDE, SegmentDataset, with_stride
from deform360.model import GRID, N_HISTORY, SpatialCoarse

EPOCH_LINE_RE = re.compile(
    r"^\[ep\s+(?P<epoch>\d+)\]\s+ar\s+(?P<ar>\d+)\s+train\s+(?P<train>\S+)\s+val\s+(?P<val>\S+)\s+lr\s+(?P<lr>\S+)"
)

DEFAULT_WIDTH = 176
DEFAULT_LR = 6e-5
DEFAULT_MIN_LR = 1e-5
DEFAULT_BATCH_SIZE = 8
DEFAULT_ITERS = 500
DEFAULT_VAL_ITERS = 20
DEFAULT_NUM_WORKERS = 4
DEFAULT_SAVE_INTERVAL = 10
DEFAULT_AR_SCHEDULE = (1, 2, 3, 4, 5)
DEFAULT_AR_SCHEDULE_EPOCHS = (20, 40, 60, 80, 240)

_ORIG_TORCH_SAVE = torch.save
_ORIG_TORCH_LOAD = torch.load


def _worker_init_single_thread(_worker_id: int) -> None:
    torch.set_num_threads(1)


def _atomic_torch_save(obj: Any, path: Path | str, *, save_fn=_ORIG_TORCH_SAVE) -> Path:
    """Atomically write via unbound original ``torch.save`` so patched saves never recurse."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    save_fn(obj, tmp)
    os.replace(tmp, dst)
    return dst


def _capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch CPU/CUDA RNG state as ``weights_only=True`` primitives."""
    py_ver, py_inner, py_gauss = random.getstate()
    np_kind, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    state: dict[str, Any] = {
        "python": [int(py_ver), list(py_inner), None if py_gauss is None else float(py_gauss)],
        "numpy": [
            str(np_kind),
            [int(v) for v in np_keys.tolist()],
            int(np_pos),
            int(np_has_gauss),
            float(np_cached),
        ],
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        py_ver, py_inner, py_gauss = state["python"]
        random.setstate((int(py_ver), tuple(py_inner), py_gauss))
    if "numpy" in state:
        np_val = state["numpy"]
        if isinstance(np_val, (list, tuple)) and len(np_val) == 5:
            kind, keys, pos, has_g, cached = np_val
            np.random.set_state((str(kind), np.asarray(keys, dtype=np.uint32), int(pos), int(has_g), float(cached)))
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in state["torch_cuda"]])


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _load_segment_manifest_digests(
    segment_dir: Path,
    manifest_tsv: Path | str | None = None,
) -> dict[str, tuple[str, int | None]]:
    """Load precomputed segment SHA-256 digests keyed strictly by resolved full path.

    Never matches by file basename: a manifest naming files in another directory will not
    match files in ``segment_dir``.
    """
    candidates: list[Path] = []
    if manifest_tsv is not None:
        mp = Path(manifest_tsv)
        if not mp.is_file():
            raise FileNotFoundError(f"Segment manifest TSV not found: {mp}")
        candidates.append(mp)
    else:
        for name in ("outputs.tsv", "inputs.tsv"):
            cand = segment_dir / name
            if cand.is_file():
                candidates.append(cand)
                break

    entries: dict[str, tuple[str, int | None]] = {}
    for mp in candidates:
        lines = [
            ln.strip()
            for ln in mp.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        if not lines:
            continue
        header = lines[0].split("\t")
        if "path" not in header or "sha256" not in header:
            if manifest_tsv is not None:
                raise ValueError(f"{mp}: manifest TSV must contain 'path' and 'sha256' columns, got {header}.")
            continue
        p_col = header.index("path")
        sha_col = header.index("sha256")
        bytes_col = (
            header.index("bytes")
            if "bytes" in header
            else (header.index("size_bytes") if "size_bytes" in header else None)
        )
        for line_no, ln in enumerate(lines[1:], start=2):
            parts = ln.split("\t")
            if len(parts) <= max(p_col, sha_col):
                continue
            raw_p = Path(parts[p_col].strip())
            fp = raw_p if raw_p.is_absolute() else (mp.parent / raw_p)
            sha = parts[sha_col].strip().lower()
            if not sha:
                raise ValueError(f"{mp}:{line_no}: empty sha256 digest for {fp}.")
            expected_bytes: int | None = None
            if bytes_col is not None and len(parts) > bytes_col and parts[bytes_col].strip():
                expected_bytes = int(parts[bytes_col].strip())
            resolved_key = str(fp.resolve())
            entries[resolved_key] = (sha, expected_bytes)
    return entries


def compute_segment_dataset_identity(
    segment_dir: Path | str,
    *,
    seq_len: int,
    manifest_tsv: Path | str | None = None,
    is_resume: bool = False,
    verify_all_manifest_digests: bool = False,
) -> dict[str, Any]:
    """Compute a deterministic ``weights_only=True``-safe fingerprint binding segment files and contents.

    Manifest digests (from ``manifest_tsv`` or sibling ``outputs.tsv``/``inputs.tsv``) are matched
    strictly by resolved full path (never basename). Every manifest-matched file has its byte size
    checked when recorded, a deterministic fixed sample (up to ``MANIFEST_SPOT_CHECK_COUNT``) has
    its real SHA-256 verified against the manifest, and on ``--resume`` of small/fine-tuning runs
    (``<= RESUME_FULL_VERIFY_MAX_FILES`` files) every file's real SHA-256 is verified. Any file not
    named in the manifest is hashed directly.
    """
    folder = Path(segment_dir)
    files = _verify_segment_directory_roles(folder, context="dynamics dataset identity")
    manifest_entries = _load_segment_manifest_digests(folder, manifest_tsv=manifest_tsv)
    h = hashlib.sha256()
    files_h = hashlib.sha256()
    num_starts = 0
    total_frames = 0
    raw_records: list[dict[str, Any]] = []
    matched_indices: list[int] = []
    for idx, fp in enumerate(files):
        resolved_fp = str(fp.resolve())
        actual_bytes = int(fp.stat().st_size)
        with h5py.File(fp, "r") as f:
            n_frames = int(len(f["z"]))
            uuid = f.attrs.get("uuid", fp.name)
            if isinstance(uuid, bytes):
                uuid = uuid.decode("utf-8")
            elif isinstance(uuid, np.bytes_):
                uuid = bytes(uuid).decode("utf-8")
            uuid_str = str(uuid)
            starts = max(0, n_frames - int(seq_len) + 1)
            num_starts += starts
            total_frames += n_frames
            h.update(f"{fp.name}\t{uuid_str}\t{n_frames}\n".encode("utf-8"))
        m_entry = manifest_entries.get(resolved_fp)
        if m_entry is not None:
            digest, expected_bytes = m_entry
            if expected_bytes is not None and actual_bytes != expected_bytes:
                raise ValueError(
                    f"Segment manifest byte size mismatch for {fp}: got {actual_bytes}, expected {expected_bytes}."
                )
            digest_source = "manifest"
            matched_indices.append(idx)
        else:
            digest = _sha256_file(fp)
            digest_source = "file_sha256"
        raw_records.append(
            {
                "fp": fp,
                "name": fp.name,
                "path": str(fp),
                "uuid": uuid_str,
                "num_frames": int(n_frames),
                "size_bytes": actual_bytes,
                "sha256": digest,
                "source": digest_source,
            }
        )

    full_verify = bool(verify_all_manifest_digests or (is_resume and len(files) <= RESUME_FULL_VERIFY_MAX_FILES))
    verify_indices = _select_manifest_verify_indices(matched_indices, full_verify=full_verify)
    for idx in sorted(verify_indices):
        rec = raw_records[idx]
        actual_sha = _sha256_file(rec["fp"])
        if actual_sha != rec["sha256"]:
            raise ValueError(
                f"Segment manifest SHA-256 mismatch for {rec['fp']}: "
                f"manifest={rec['sha256'][:16]} vs actual={actual_sha[:16]}."
            )

    input_files: list[dict[str, Any]] = []
    for rec in raw_records:
        files_h.update(f"{rec['name']}\t{rec['uuid']}\t{rec['num_frames']}\t{rec['sha256']}\n".encode("utf-8"))
        input_files.append(
            {
                "name": rec["name"],
                "path": rec["path"],
                "uuid": rec["uuid"],
                "num_frames": rec["num_frames"],
                "size_bytes": rec["size_bytes"],
                "sha256": rec["sha256"],
                "source": rec["source"],
            }
        )
    return {
        "num_files": int(len(files)),
        "num_frames": int(total_frames),
        "num_starts": int(num_starts),
        "seq_len": int(seq_len),
        "manifest_sha256": h.hexdigest(),
        "input_files_sha256": files_h.hexdigest(),
        "input_files": input_files,
    }


def _check_dataset_identity_match(
    ckpt_identity: Any,
    expected_identity: dict[str, Any],
    *,
    ckpt_path: Path | str,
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
                or int(cf.get("num_frames", -1)) != int(nf.get("num_frames", -2))
                or str(cf.get("uuid", "")) != str(nf.get("uuid", ""))
                or (
                    "size_bytes" in cf
                    and "size_bytes" in nf
                    and int(cf["size_bytes"]) != int(nf["size_bytes"])
                )
            ):
                raise ValueError(
                    f"Refusing --resume from {ckpt_path}: input segment file #{i} differs "
                    f"(ckpt={cf.get('path', cf.get('name'))!r} sha256={str(cf.get('sha256', ''))[:16]} vs "
                    f"current={nf.get('path', nf.get('name'))!r} sha256={str(nf.get('sha256', ''))[:16]}). "
                    "Use --init-from to start a new run from existing dynamics weights on another dataset."
                )
        if len(ckpt_files) != len(curr_files):
            extra = ckpt_files[common_n] if len(ckpt_files) > common_n else curr_files[common_n]
            side = "checkpoint" if len(ckpt_files) > common_n else "current"
            raise ValueError(
                f"Refusing --resume from {ckpt_path}: input segment count differs "
                f"(ckpt={len(ckpt_files)} vs current={len(curr_files)}); first differing file #{common_n} "
                f"({side}={extra.get('path', extra.get('name'))!r}). "
                "Use --init-from to start a new run from existing dynamics weights on another dataset."
            )
    if (
        int(ckpt_identity.get("num_files", -1)) != int(expected_identity["num_files"])
        or int(ckpt_identity.get("num_starts", -1)) != int(expected_identity["num_starts"])
        or str(ckpt_identity.get("manifest_sha256", "")) != str(expected_identity["manifest_sha256"])
    ):
        first_file = (
            curr_files[0].get("path", curr_files[0].get("name"))
            if isinstance(curr_files, list) and curr_files
            else "<unknown>"
        )
        raise ValueError(
            f"Refusing --resume from {ckpt_path}: checkpoint belongs to a different segment dataset "
            f"(first file={first_file!r}, ckpt files={ckpt_identity.get('num_files')}, "
            f"starts={ckpt_identity.get('num_starts')}, "
            f"sha={str(ckpt_identity.get('manifest_sha256', ''))[:16]} vs "
            f"current files={expected_identity['num_files']}, starts={expected_identity['num_starts']}, "
            f"sha={str(expected_identity['manifest_sha256'])[:16]}). "
            "Use --init-from to start a new run from existing dynamics weights on another dataset."
        )


def _extract_and_validate_restart_state(
    ck: dict[str, Any],
    ckpt_path: Path | str,
    *,
    load_fn=_ORIG_TORCH_LOAD,
    allow_legacy_missing_restart_state: bool = False,
) -> dict[str, Any] | None:
    """Return validated restart state matching ``ck['epoch']``.

    Refuses both mismatched legacy sidecars and legacy checkpoints missing their sidecar unless
    ``allow_legacy_missing_restart_state=True`` is passed explicitly.
    """
    ck_epoch = int(ck["epoch"])
    embedded = ck.get("restart_state")
    if isinstance(embedded, dict):
        if int(embedded.get("epoch", -1)) != ck_epoch:
            raise ValueError(
                f"Refusing --resume from {ckpt_path}: embedded restart_state epoch={embedded.get('epoch')} "
                f"disagrees with checkpoint epoch={ck_epoch}."
            )
        return embedded
    sidecar = Path(str(ckpt_path)).with_suffix(".restart_state.pt")
    if sidecar.is_file():
        sc = load_fn(sidecar, map_location="cpu", weights_only=True)
        if not isinstance(sc, dict) or int(sc.get("epoch", -1)) != ck_epoch:
            sc_ep = sc.get("epoch") if isinstance(sc, dict) else None
            raise ValueError(
                f"Refusing --resume from {ckpt_path}: checkpoint epoch={ck_epoch} disagrees with "
                f"sidecar {sidecar} epoch={sc_ep} (incomplete/mismatched checkpoint pair)."
            )
        return sc
    if allow_legacy_missing_restart_state:
        return None
    raise ValueError(
        f"Refusing --resume from legacy checkpoint {ckpt_path}: checkpoint has no embedded restart_state "
        f"and sidecar {sidecar} is missing. Pass --allow-legacy-missing-restart-state "
        "(or allow_legacy_missing_restart_state=True) to resume without saved RNG state."
    )


def _extract_and_validate_checkpoint_action_norm(
    ck: dict[str, Any],
    ckpt_path: Path | str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract checkpoint action statistics and refuse internal top-level vs model-buffer conflicts."""
    top_mean = ck.get("action_mean")
    top_std = ck.get("action_std")
    sd = ck.get("model_state_dict") if isinstance(ck.get("model_state_dict"), dict) else {}
    buf_mean = sd.get("action_mean") if isinstance(sd, dict) else None
    buf_std = sd.get("action_std") if isinstance(sd, dict) else None

    top_pair = (
        _validate_action_norm(np.asarray(top_mean, dtype=np.float32), np.asarray(top_std, dtype=np.float32))
        if (top_mean is not None and top_std is not None)
        else None
    )
    buf_pair = (
        _validate_action_norm(
            buf_mean.detach().cpu().numpy().astype(np.float32),
            buf_std.detach().cpu().numpy().astype(np.float32),
        )
        if (torch.is_tensor(buf_mean) and torch.is_tensor(buf_std))
        else None
    )
    if top_pair is not None and buf_pair is not None:
        if not (
            np.allclose(top_pair[0], buf_pair[0], atol=1e-6)
            and np.allclose(top_pair[1], buf_pair[1], atol=1e-6)
        ):
            raise ValueError(
                f"Refusing --resume from {ckpt_path}: conflicting action statistics inside checkpoint "
                "(top-level action_mean/action_std disagrees with model_state_dict buffers)."
            )
        return top_pair
    if top_pair is not None:
        return top_pair
    if buf_pair is not None:
        return buf_pair
    raise ValueError(f"Refusing --resume from {ckpt_path}: checkpoint is missing action_mean/action_std.")


class DeterministicWrapBatchSampler(BatchSampler):
    """Yields batches of ``(ds_idx, epoch, batch_idx, sample_pos)`` across loader wraps.

    Every wrap draws a deterministic permutation from ``SeedSequence([seed, epoch, wrap_idx, 9973])``
    so repeated visits to the same window within an epoch receive independent, reproducible RNG
    streams independent of ``DataLoader`` worker scheduling (matches ``dyn_worker.py``).
    """

    def __init__(self, n_samples: int, batch_size: int, *, seed: int, drop_last: bool = True) -> None:
        self.n_samples = int(n_samples)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.wrap_idx = 0
        self.batch_idx_in_epoch = 0

    def begin_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.wrap_idx = 0
        self.batch_idx_in_epoch = 0

    def __len__(self) -> int:
        if self.drop_last:
            return self.n_samples // self.batch_size
        return (self.n_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[tuple[int, int, int, int]]]:
        wrap = self.wrap_idx
        self.wrap_idx += 1
        perm_rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, wrap, 9973]))
        perm = perm_rng.permutation(self.n_samples).tolist()
        n_full = (len(perm) // self.batch_size) * self.batch_size if self.drop_last else len(perm)
        for off in range(0, n_full, self.batch_size):
            chunk = perm[off : off + self.batch_size]
            if self.drop_last and len(chunk) < self.batch_size:
                break
            b_idx = self.batch_idx_in_epoch
            self.batch_idx_in_epoch += 1
            yield [(int(ds_i), int(self.epoch), int(b_idx), int(pos)) for pos, ds_i in enumerate(chunk)]


class MonitoredSegmentDataset(SegmentDataset):
    """Wraps upstream ``SegmentDataset`` with role gating, seeded draws, and bounded LRU HDF5 handles."""

    def __init__(
        self,
        folder: str | Path,
        seq_len: int,
        action_mean: np.ndarray | None = None,
        action_std: np.ndarray | None = None,
        train: bool = True,
        *,
        seed: int = 1701,
        max_open_handles: int = DEFAULT_MAX_OPEN_HANDLES,
    ) -> None:
        if int(max_open_handles) < 1:
            raise ValueError(f"max_open_handles must be >= 1, got {max_open_handles}.")
        _verify_segment_directory_roles(folder, context="MonitoredSegmentDataset")
        super().__init__(folder, seq_len, action_mean=action_mean, action_std=action_std, train=train)
        self.seed = int(seed)
        self.max_open_handles = int(max_open_handles)
        self.handles: OrderedDict[int, h5py.File] = OrderedDict()
        self.handle_opens = 0
        self.handle_evictions = 0
        self.peak_open_handles = 0

    def compute_action_norm_params(self) -> tuple[np.ndarray, np.ndarray]:
        """Bit-identical to ``SegmentDataset.compute_action_norm_params`` while closing each file immediately."""
        chunks: list[np.ndarray] = []
        for fp in self.files:
            with h5py.File(fp, "r") as f:
                chunks.append(f["action"][:].astype(np.float32))
        a = np.concatenate(chunks, 0)
        std = a.std(0)
        std[std < 0.02] = 1.0
        return np.r_[a.mean(0), 0].astype(np.float32), np.r_[std, 1].astype(np.float32)

    def _get_handle(self, ei: int) -> h5py.File:
        key = int(ei)
        f = self.handles.get(key)
        if f is not None:
            self.handles.move_to_end(key)
            return f
        while len(self.handles) >= self.max_open_handles:
            _, old = self.handles.popitem(last=False)
            old.close()
            self.handle_evictions += 1
        f = h5py.File(self.files[key], "r")
        self.handles[key] = f
        self.handle_opens += 1
        if len(self.handles) > self.peak_open_handles:
            self.peak_open_handles = len(self.handles)
        return f

    def close(self) -> None:
        for h in self.handles.values():
            h.close()
        self.handles.clear()

    def __getitem__(self, key):
        if isinstance(key, tuple):
            i, epoch, batch_idx, sample_pos = (int(key[0]), int(key[1]), int(key[2]), int(key[3]))
        else:
            i, epoch, batch_idx, sample_pos = (int(key), 0, 0, 0)

        ei, base = self.index[i]
        f = self._get_handle(ei)
        T = len(f["z"])
        if self.train:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, batch_idx, sample_pos]))
        else:
            rng = np.random.default_rng(1200 + i)
        d = int(rng.integers(1, min(MAX_STRIDE, (T - 1) // (self.seq_len - 1)) + 1)) if self.train else 1
        s = int(rng.integers(0, T - (self.seq_len - 1) * d)) if self.train else base
        ix = s + np.arange(self.seq_len) * d
        ref = int(rng.integers(0, s + 4 * d + 1))
        enc = int(rng.integers(f["z"].shape[1])) if self.train else 0
        raw = f["action"][:]
        act, anchor_act = with_stride(raw[ix], d), with_stride(raw[[ref]], 1)
        if self.action_mean is not None:
            act = (act - self.action_mean) / self.action_std
            anchor_act = (anchor_act - self.action_mean) / self.action_std
        return dict(
            z_seq=torch.from_numpy(np.stack([f["z"][t, enc] for t in ix]).astype(np.float32)),
            actions=torch.from_numpy(act),
            anchor=torch.from_numpy(f["z"][ref, enc].astype(np.float32)[None]),
            anchor_action=torch.from_numpy(anchor_act),
            obj_occ=torch.from_numpy(f["obj_occ"][ix].astype(np.float32)),
            _draw_meta=torch.tensor([i, epoch, batch_idx, sample_pos, ei, base, d, s, ref, enc], dtype=torch.int64),
        )


def load_parent_dynamics_init(
    checkpoint_path: Path | str,
    *,
    expected_width: int | None = None,
    workspace_min_m: Sequence[float] | None = None,
    workspace_max_m: Sequence[float] | None = None,
    rebind_workspace: bool = False,
) -> dict[str, Any]:
    """Load parent dynamics weights and action statistics using restricted ``weights_only=True`` loading."""
    if (workspace_min_m is None) != (workspace_max_m is None):
        raise ValueError("Both workspace_min_m and workspace_max_m must be provided together.")
    ck = restricted_load_dynamics_checkpoint(checkpoint_path)
    if not isinstance(ck, dict):
        raise ValueError(f"{checkpoint_path}: expected a checkpoint dict, got {type(ck).__name__}.")
    raw_sd = ck["model_state_dict"] if "model_state_dict" in ck else ck
    clean_sd = {k.replace("_orig_mod.", ""): v for k, v in raw_sd.items()}
    if "enc0.0.weight" not in clean_sd and "out.weight" not in clean_sd:
        raise ValueError(f"{checkpoint_path}: checkpoint does not look like a SpatialCoarse state_dict.")

    inferred_width = int(clean_sd["out.weight"].shape[1]) if "out.weight" in clean_sd else None
    if expected_width is not None and inferred_width is not None and int(expected_width) != inferred_width:
        raise ValueError(
            f"--init-from width mismatch for {checkpoint_path}: parent width={inferred_width} vs requested width={expected_width}."
        )

    amean = ck.get("action_mean")
    astd = ck.get("action_std")
    if amean is None and "action_mean" in clean_sd:
        amean = clean_sd["action_mean"].detach().cpu().numpy()
    if astd is None and "action_std" in clean_sd:
        astd = clean_sd["action_std"].detach().cpu().numpy()
    if amean is None or astd is None:
        raise ValueError(f"{checkpoint_path}: parent checkpoint is missing action_mean/action_std statistics.")
    parent_mean, parent_std = _validate_action_norm(np.asarray(amean, dtype=np.float32), np.asarray(astd, dtype=np.float32))

    parent_lo = clean_sd["lo"].detach().cpu().numpy().astype(np.float32) if "lo" in clean_sd else None
    parent_vs = clean_sd["vs"].detach().cpu().numpy().astype(np.float32) if "vs" in clean_sd else None
    parent_hi = (parent_lo + parent_vs * float(GRID)) if (parent_lo is not None and parent_vs is not None) else None

    target_lo = np.asarray(workspace_min_m, dtype=np.float32).reshape(3) if workspace_min_m is not None else parent_lo
    target_hi = np.asarray(workspace_max_m, dtype=np.float32).reshape(3) if workspace_max_m is not None else parent_hi
    workspace_rebound = False
    if target_lo is not None and target_hi is not None and parent_lo is not None and parent_hi is not None:
        same_ws = bool(np.allclose(target_lo, parent_lo, atol=1e-5) and np.allclose(target_hi, parent_hi, atol=1e-5))
        if not same_ws:
            if not rebind_workspace:
                raise ValueError(
                    f"Refusing --init-from {checkpoint_path}: target workspace ({target_lo.tolist()}, {target_hi.tolist()}) "
                    f"differs from parent workspace ({parent_lo.tolist()}, {parent_hi.tolist()}). "
                    "Pass --rebind-workspace explicitly to bind SpatialCoarse to the new box."
                )
            workspace_rebound = True

    return {
        "checkpoint_path": str(checkpoint_path),
        "state_dict": clean_sd,
        "action_mean": parent_mean,
        "action_std": parent_std,
        "width": inferred_width,
        "parent_epoch": int(ck.get("epoch", -1)),
        "parent_workspace_min_m": parent_lo.tolist() if parent_lo is not None else None,
        "parent_workspace_max_m": parent_hi.tolist() if parent_hi is not None else None,
        "target_workspace_min_m": target_lo.tolist() if target_lo is not None else None,
        "target_workspace_max_m": target_hi.tolist() if target_hi is not None else None,
        "workspace_rebound": workspace_rebound,
    }


def _find_auto_resume_checkpoint(
    ckpt_dir: Path,
    *,
    allow_legacy_missing_restart_state: bool = False,
) -> Path | None:
    """Return the newest consistent resumable checkpoint in ``ckpt_dir``, refusing torn or missing-sidecar legacy pairs."""
    candidates: list[Path] = []
    for name in ("last_valid.pth", "latest.pth"):
        cand = ckpt_dir / name
        if cand.is_file():
            candidates.append(cand)
    if ckpt_dir.is_dir():
        numbered = sorted(
            ckpt_dir.glob("model_*.pth"),
            key=lambda p: int(p.stem.split("_")[1]) if p.stem.split("_")[1].isdigit() else -1,
            reverse=True,
        )
        for p in numbered:
            if p not in candidates:
                candidates.append(p)
    if not candidates:
        return None
    last_err: Exception | None = None
    for cand in candidates:
        try:
            ck = restricted_load_dynamics_checkpoint(cand)
            if isinstance(ck, dict) and "epoch" in ck and "optimizer_state_dict" in ck:
                _extract_and_validate_restart_state(
                    ck,
                    cand,
                    allow_legacy_missing_restart_state=allow_legacy_missing_restart_state,
                )
                return cand
        except Exception as exc:
            last_err = exc
            continue
    raise ValueError(
        f"Refusing --resume auto in {ckpt_dir}: found checkpoint file(s) but none has a consistent "
        f"model/restart_state pair (last error: {last_err})."
    )


def _write_action_norm_atomic(norm_path: Path, mean: np.ndarray, std: np.ndarray) -> None:
    norm_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = norm_path.with_name(f".{norm_path.name}.tmp.{os.getpid()}.npz")
    np.savez(tmp, action_mean=np.asarray(mean, dtype=np.float32), action_std=np.asarray(std, dtype=np.float32))
    os.replace(tmp, norm_path)


def run_monitored_dynamics_training(
    *,
    latent_dir: Path | str,
    val_latent_dir: Path | str | None,
    out_dir: Path | str,
    width: int = DEFAULT_WIDTH,
    lr: float = DEFAULT_LR,
    min_lr: float = DEFAULT_MIN_LR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    iters: int = DEFAULT_ITERS,
    val_iters: int = DEFAULT_VAL_ITERS,
    num_workers: int = DEFAULT_NUM_WORKERS,
    save_interval: int = DEFAULT_SAVE_INTERVAL,
    ar_schedule: Sequence[int] = DEFAULT_AR_SCHEDULE,
    ar_schedule_epochs: Sequence[int] = DEFAULT_AR_SCHEDULE_EPOCHS,
    fixed_ar: int | None = None,
    n_epochs: int | None = None,
    seed: int = 1701,
    init_from: Path | str | None = None,
    resume: Path | str | None = None,
    workspace_min_m: Sequence[float] | None = None,
    workspace_max_m: Sequence[float] | None = None,
    rebind_workspace: bool = False,
    checkpoint_updates: Sequence[int] | None = None,
    max_open_handles: int = DEFAULT_MAX_OPEN_HANDLES,
    manifest_tsv: Path | str | None = None,
    allow_legacy_missing_restart_state: bool = False,
    inject_nonfinite_step: int | None = None,
) -> dict[str, Any]:
    """Run unchanged ``deform360.train.main()`` with monitoring, seeded draws, ``--init-from``, and update checkpoints."""
    if (workspace_min_m is None) != (workspace_max_m is None):
        raise ValueError("Both workspace_min_m and workspace_max_m must be provided together.")
    if rebind_workspace and workspace_min_m is None:
        raise ValueError("--rebind-workspace requires both --workspace-min and --workspace-max.")
    if init_from is not None and resume is not None and str(resume) != "auto":
        raise ValueError("--init-from and explicit --resume are mutually exclusive.")

    if fixed_ar is not None:
        if int(fixed_ar) < 0:
            raise ValueError(f"fixed_ar must be >= 0, got {fixed_ar}.")
        eff_epochs = int(n_epochs) if n_epochs is not None else int(ar_schedule_epochs[-1])
        if eff_epochs <= 0:
            raise ValueError(f"n_epochs must be positive, got {eff_epochs}.")
        resolved_ar_schedule = [int(fixed_ar)]
        resolved_ar_epochs = [eff_epochs]
    else:
        resolved_ar_schedule = [int(x) for x in ar_schedule]
        resolved_ar_epochs = [int(x) for x in ar_schedule_epochs]
        if n_epochs is not None:
            if len(resolved_ar_epochs) == 1:
                resolved_ar_epochs = [int(n_epochs)]
            elif int(n_epochs) != resolved_ar_epochs[-1]:
                raise ValueError(
                    f"n_epochs ({n_epochs}) disagrees with ar_schedule_epochs[-1] ({resolved_ar_epochs[-1]})."
                )
    if not resolved_ar_schedule or len(resolved_ar_schedule) != len(resolved_ar_epochs):
        raise ValueError(
            f"ar_schedule ({resolved_ar_schedule}) and ar_schedule_epochs ({resolved_ar_epochs}) must have equal non-zero length."
        )

    seq_len = N_HISTORY + 1 + max(resolved_ar_schedule)
    train_dir = Path(latent_dir).resolve()
    val_dir = Path(val_latent_dir).resolve() if val_latent_dir is not None else train_dir
    out = Path(out_dir).resolve()
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Verify roles first, resolve resume target, then compute dataset fingerprint binding actual segment files.
    _verify_segment_directory_roles(train_dir, context="dynamics training directory")
    if val_dir != train_dir:
        _verify_segment_directory_roles(val_dir, context="dynamics validation directory")

    actual_resume_file: Path | None = None
    if resume is not None:
        if str(resume) == "auto":
            actual_resume_file = _find_auto_resume_checkpoint(
                ckpt_dir,
                allow_legacy_missing_restart_state=allow_legacy_missing_restart_state,
            )
        else:
            cand = Path(resume)
            if not cand.is_file():
                raise FileNotFoundError(f"Resume checkpoint not found: {cand}")
            actual_resume_file = cand

    ds_identity = compute_segment_dataset_identity(
        train_dir,
        seq_len=seq_len,
        manifest_tsv=manifest_tsv,
        is_resume=(actual_resume_file is not None),
    )

    parent_init: dict[str, Any] | None = None
    norm_path = out / "action_norm_params.npz"
    if actual_resume_file is not None:
        # Validate dataset identity, restart-state pair consistency, and action statistics BEFORE
        # upstream deform360/train.py builds datasets or writes action_norm_params.npz (M1, M2, M3).
        resume_ck = restricted_load_dynamics_checkpoint(actual_resume_file)
        if not isinstance(resume_ck, dict) or "epoch" not in resume_ck or "optimizer_state_dict" not in resume_ck:
            raise ValueError(f"Invalid resume checkpoint: {actual_resume_file}")
        resume_rs = _extract_and_validate_restart_state(
            resume_ck,
            actual_resume_file,
            allow_legacy_missing_restart_state=allow_legacy_missing_restart_state,
        )
        ckpt_id = resume_ck.get("dataset_identity")
        if ckpt_id is None and isinstance(resume_rs, dict):
            ckpt_id = resume_rs.get("dataset_identity")
        _check_dataset_identity_match(ckpt_id, ds_identity, ckpt_path=actual_resume_file)
        ckpt_mean, ckpt_std = _extract_and_validate_checkpoint_action_norm(resume_ck, actual_resume_file)
        if norm_path.is_file():
            d_existing = np.load(norm_path)
            if not (
                np.allclose(d_existing["action_mean"], ckpt_mean, atol=1e-6)
                and np.allclose(d_existing["action_std"], ckpt_std, atol=1e-6)
            ):
                raise ValueError(
                    f"Refusing --resume from {actual_resume_file}: existing {norm_path} disagrees "
                    "with the checkpoint's action statistics."
                )
        else:
            _write_action_norm_atomic(norm_path, ckpt_mean, ckpt_std)
    elif init_from is not None:
        parent_init = load_parent_dynamics_init(
            init_from,
            expected_width=width,
            workspace_min_m=workspace_min_m,
            workspace_max_m=workspace_max_m,
            rebind_workspace=rebind_workspace,
        )
        # Preserve parent action statistics strictly; never recompute from the single adaptation clip.
        if norm_path.is_file():
            d_existing = np.load(norm_path)
            if not (
                np.allclose(d_existing["action_mean"], parent_init["action_mean"], atol=1e-6)
                and np.allclose(d_existing["action_std"], parent_init["action_std"], atol=1e-6)
            ):
                raise ValueError(
                    f"Existing {norm_path} disagrees with parent checkpoint {init_from} action statistics."
                )
        else:
            _write_action_norm_atomic(norm_path, parent_init["action_mean"], parent_init["action_std"])

    target_ws_min = (
        np.asarray(workspace_min_m, dtype=np.float32).reshape(3) if workspace_min_m is not None else None
    )
    target_ws_max = (
        np.asarray(workspace_max_m, dtype=np.float32).reshape(3) if workspace_max_m is not None else None
    )
    ckpt_update_set = sorted({int(u) for u in (checkpoint_updates or ()) if int(u) > 0})

    draws_path = out / "draws.tsv"
    noise_path = out / "noise_draws.tsv"
    rng_states_path = out / "rng_states.tsv"
    updates_path = out / "updates.tsv"
    curve_path = out / "curve.tsv"

    if not draws_path.exists():
        draws_path.write_text(
            "global_step\tepoch\tep_step\tbatch_idx\tsample_pos\tds_idx\tfile_index\tbase_start\tstride\tstart\tref\tenc\n",
            encoding="utf-8",
        )
    if not noise_path.exists():
        noise_path.write_text(
            "global_step\tepoch\tep_step\tar_step\tmode\tbatch_size\tnoise_min\tnoise_max\tnoise_mean\tall_samples_json\tar0_hist_perturb_json\n",
            encoding="utf-8",
        )
    if not rng_states_path.exists():
        rng_states_path.write_text(
            "global_step\tepoch\tep_step\tmax_ar\tbatch_size\tz_dtype\tcuda_rng_hex\tcpu_rng_sha256\n",
            encoding="utf-8",
        )
    if not updates_path.exists():
        updates_path.write_text(
            "global_step\tepoch\tep_step\tmax_ar\ttrain_loss\tgrad_norm\tloss_finite\tgrad_finite\tstepped\tlr\tupdate_time_s\tpeak_mem_mib\n",
            encoding="utf-8",
        )
    if not curve_path.exists():
        curve_path.write_text(
            "epoch\tmax_ar\ttrain_loss\tval_loss\tlr\tmean_update_time_s\tmedian_update_time_s\tpeak_mem_mib\n",
            encoding="utf-8",
        )

    upstream_args = [
        "--latent-dir", str(train_dir),
        "--val-latent-dir", str(val_dir),
        "--out-dir", str(out),
        "--width", str(int(width)),
        "--lr", str(float(lr)),
        "--min-lr", str(float(min_lr)),
        "--batch-size", str(int(batch_size)),
        "--iters", str(int(iters)),
        "--val-iters", str(int(val_iters)),
        "--num-workers", str(int(num_workers)),
        "--save-interval", str(int(save_interval)),
        "--seed", str(int(seed)),
        "--ar-schedule", *[str(x) for x in resolved_ar_schedule],
        "--ar-schedule-epochs", *[str(x) for x in resolved_ar_epochs],
    ]
    if actual_resume_file is not None:
        upstream_args.extend(["--resume", str(actual_resume_file)])

    run_config = {
        "latent_dir": str(train_dir),
        "val_latent_dir": str(val_dir),
        "out_dir": str(out),
        "width": int(width),
        "lr": float(lr),
        "min_lr": float(min_lr),
        "batch_size": int(batch_size),
        "iters": int(iters),
        "val_iters": int(val_iters),
        "num_workers": int(num_workers),
        "save_interval": int(save_interval),
        "ar_schedule": resolved_ar_schedule,
        "ar_schedule_epochs": resolved_ar_epochs,
        "fixed_ar": int(fixed_ar) if fixed_ar is not None else None,
        "total_updates": int(resolved_ar_epochs[-1]) * int(iters),
        "seed": int(seed),
        "max_open_handles": int(max_open_handles),
        "checkpoint_updates": ckpt_update_set,
        "dataset_identity": ds_identity,
        "init_from": (
            {
                "checkpoint_path": parent_init["checkpoint_path"],
                "parent_epoch": parent_init["parent_epoch"],
                "parent_workspace_min_m": parent_init["parent_workspace_min_m"],
                "parent_workspace_max_m": parent_init["parent_workspace_max_m"],
                "target_workspace_min_m": parent_init["target_workspace_min_m"],
                "target_workspace_max_m": parent_init["target_workspace_max_m"],
                "workspace_rebound": parent_init["workspace_rebound"],
            }
            if parent_init is not None
            else None
        ),
        "resumed_from": str(actual_resume_file) if actual_resume_file is not None else None,
        "workspace_min_m": target_ws_min.tolist() if target_ws_min is not None else None,
        "workspace_max_m": target_ws_max.tolist() if target_ws_max is not None else None,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")

    state: dict[str, Any] = {
        "seed": int(seed),
        "iters": int(iters),
        "current_epoch": 0,
        "ep_step": 0,
        "global_step": 0,
        "last_max_ar": int(resolved_ar_schedule[0]),
        "last_loss": float("nan"),
        "last_loss_finite": True,
        "last_grad_finite": True,
        "last_grad_norm": float("nan"),
        "step_t0": None,
        "epoch_dts": [],
        "stage_stats": [],
        "train_sampler": None,
        "pending_restore_rng": None,
        "model_ref": None,
        "opt_ref": None,
        "sched_ref": None,
        "best_val": float("inf"),
        "update_checkpoints": [],
        "datasets": [],
    }

    orig_seg_ds = upstream_train.SegmentDataset
    orig_dl = upstream_train.DataLoader
    orig_spatial_coarse = upstream_train.SpatialCoarse
    orig_rollout_loss = upstream_train.rollout_loss
    orig_step_fn = upstream_train.step
    orig_clip = torch.nn.utils.clip_grad_norm_
    orig_adamw = torch.optim.AdamW
    orig_cosine = torch.optim.lr_scheduler.CosineAnnealingLR
    orig_torch_load = torch.load
    orig_torch_save = torch.save
    orig_dl_iter = DataLoader.__iter__
    orig_stdout = sys.stdout

    def patched_segment_dataset(folder, seq_len_arg, action_mean=None, action_std=None, train=True):
        ds = MonitoredSegmentDataset(
            folder,
            seq_len_arg,
            action_mean=action_mean,
            action_std=action_std,
            train=train,
            seed=state["seed"],
            max_open_handles=max_open_handles,
        )
        state["datasets"].append(ds)
        return ds

    def patched_dataloader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False, drop_last=False, **kw):
        if getattr(dataset, "train", False) and shuffle:
            sampler = DeterministicWrapBatchSampler(len(dataset), batch_size, seed=state["seed"], drop_last=drop_last)
            state["train_sampler"] = sampler
            dl_kw = dict(batch_sampler=sampler, num_workers=num_workers, pin_memory=pin_memory, **kw)
            if num_workers > 0:
                dl_kw.setdefault("worker_init_fn", _worker_init_single_thread)
            return orig_dl(dataset, **dl_kw)
        dl_kw = dict(
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            **kw,
        )
        if num_workers > 0:
            dl_kw.setdefault("worker_init_fn", _worker_init_single_thread)
        return orig_dl(dataset, **dl_kw)

    def patched_spatial_coarse(w=DEFAULT_WIDTH):
        model = orig_spatial_coarse(w)
        if parent_init is not None:
            model.load_state_dict(parent_init["state_dict"])
            model.set_action_norm(parent_init["action_mean"], parent_init["action_std"])
        if target_ws_min is not None and target_ws_max is not None:
            bind_workspace(model, target_ws_min, target_ws_max)
        state["model_ref"] = model
        return model

    def patched_torch_load(f, *args, **kwargs):
        with torch.serialization.safe_globals(_numpy_safe_globals_for_trainer_checkpoint()):
            ck = orig_torch_load(f, map_location="cpu", weights_only=True)
        if isinstance(ck, dict) and "epoch" in ck and "optimizer_state_dict" in ck:
            restart_data = _extract_and_validate_restart_state(
                ck,
                f,
                load_fn=orig_torch_load,
                allow_legacy_missing_restart_state=allow_legacy_missing_restart_state,
            )
            ckpt_id = ck.get("dataset_identity")
            if ckpt_id is None and isinstance(restart_data, dict):
                ckpt_id = restart_data.get("dataset_identity")
            _check_dataset_identity_match(ckpt_id, ds_identity, ckpt_path=f)
            resume_epoch = int(ck["epoch"]) + 1
            state["current_epoch"] = resume_epoch
            state["global_step"] = resume_epoch * state["iters"]
            if "best_val" in ck:
                state["best_val"] = float(ck["best_val"])
            if isinstance(restart_data, dict):
                state["pending_restore_rng"] = restart_data.get("rng_state")
                state["global_step"] = int(restart_data.get("global_step", state["global_step"]))
        return ck

    def patched_step(model, z_hist, actions, anchor, anchor_action, noise):
        mode = "train" if model.training else "val"
        if mode == "train":
            n_cpu = noise.detach().float().cpu()
            ar_idx = state.get("_ar_counter", 0)
            state["_ar_counter"] = ar_idx + 1
            all_samples = [[float(f"{v:.9g}") for v in row] for row in n_cpu.tolist()]
            probe_str = ""
            if ar_idx == 0 and state.get("_cur_z_init") is not None:
                delta = (z_hist.detach().float() - state["_cur_z_init"].float())[:, :, 0, 16, 16, 16].cpu().tolist()
                probe_vals = [[float(f"{v:.9g}") for v in row] for row in delta]
                probe_str = json.dumps(probe_vals, separators=(",", ":"))
            with noise_path.open("a", encoding="utf-8") as nf:
                nf.write(
                    f"{state['global_step'] + 1}\t{state['current_epoch']}\t{state['ep_step']}\t"
                    f"{ar_idx}\t{mode}\t{int(n_cpu.shape[0])}\t{float(n_cpu.min()):.9g}\t{float(n_cpu.max()):.9g}\t"
                    f"{float(n_cpu.mean()):.9g}\t{json.dumps(all_samples, separators=(',', ':'))}\t{probe_str}\n"
                )
        return orig_step_fn(model, z_hist, actions, anchor, anchor_action, noise)

    def patched_rollout_loss(model, batch, max_ar, device, train):
        state["model_ref"] = model
        if train:
            if state["ep_step"] == 0 and state["pending_restore_rng"] is not None:
                _restore_rng_state(state["pending_restore_rng"])
                state["pending_restore_rng"] = None
            state["last_max_ar"] = int(max_ar)
            state["_ar_counter"] = 0
            state["_cur_z_init"] = batch["z_seq"][:, :N_HISTORY].to(device, non_blocking=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            state["step_t0"] = time.perf_counter()

            cuda_hex = (
                torch.cuda.get_rng_state().cpu().numpy().tobytes().hex()
                if torch.cuda.is_available()
                else ""
            )
            cpu_sha = hashlib.sha256(torch.get_rng_state().cpu().numpy().tobytes()).hexdigest()[:16]
            bsz = int(batch["z_seq"].shape[0])
            z_dtype = str(batch["z_seq"].dtype).replace("torch.", "")
            with rng_states_path.open("a", encoding="utf-8") as rf:
                rf.write(
                    f"{state['global_step'] + 1}\t{state['current_epoch']}\t{state['ep_step']}\t"
                    f"{int(max_ar)}\t{bsz}\t{z_dtype}\t{cuda_hex}\t{cpu_sha}\n"
                )

            if "_draw_meta" in batch:
                with draws_path.open("a", encoding="utf-8") as df:
                    for r in batch["_draw_meta"].tolist():
                        ds_i, ep, b_idx, pos, ei, base, d, s, ref, enc = r
                        df.write(
                            f"{state['global_step'] + 1}\t{state['current_epoch']}\t{state['ep_step']}\t"
                            f"{b_idx}\t{pos}\t{ds_i}\t{ei}\t{base}\t{d}\t{s}\t{ref}\t{enc}\n"
                        )
        total = orig_rollout_loss(model, batch, max_ar, device, train)
        if train:
            if inject_nonfinite_step is not None and (state["global_step"] + 1) == int(inject_nonfinite_step):
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.data.fill_(float("nan"))
                        break
            loss_fin = bool(math.isfinite(float(total)))
            grad_fin = True
            for p in model.parameters():
                if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                    grad_fin = False
                    break
            state["last_loss"] = float(total)
            state["last_loss_finite"] = loss_fin
            state["last_grad_finite"] = grad_fin
        return total

    def patched_clip_grad_norm_(parameters, max_norm, *args, **kwargs):
        norm = orig_clip(parameters, max_norm, *args, **kwargs)
        val = float(norm.item()) if torch.is_tensor(norm) else float(norm)
        state["last_grad_norm"] = val
        if not math.isfinite(val):
            state["last_grad_finite"] = False
        return norm

    def _enrich_checkpoint_payload(obj: dict[str, Any], *, include_restart_state: bool = True) -> dict[str, Any]:
        enriched = dict(obj)
        enriched["global_step"] = int(state["global_step"])
        enriched["dataset_identity"] = ds_identity
        enriched["init_from"] = str(init_from) if init_from is not None else None
        if include_restart_state and "epoch" in obj:
            enriched["restart_state"] = {
                "epoch": int(obj["epoch"]),
                "global_step": int(state["global_step"]),
                "dataset_identity": ds_identity,
                "rng_state": _capture_rng_state(),
            }
        model = state["model_ref"]
        if model is not None:
            lo_np = model.lo.detach().cpu().numpy().astype(np.float32)
            hi_np = (lo_np + model.vs.detach().cpu().numpy().astype(np.float32) * float(GRID)).astype(np.float32)
            enriched["workspace_min_m"] = lo_np.tolist()
            enriched["workspace_max_m"] = hi_np.tolist()
        return enriched

    def _save_update_checkpoint(step_num: int) -> Path:
        model = state["model_ref"]
        opt = state["opt_ref"]
        sched = state["sched_ref"]
        assert model is not None and opt is not None and sched is not None
        amean = model.action_mean.detach().cpu().numpy().astype(np.float32)
        astd = model.action_std.detach().cpu().numpy().astype(np.float32)
        payload = _enrich_checkpoint_payload(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(),
                "epoch": int(state["current_epoch"]),
                "ep_step": int(state["ep_step"] - 1),
                "best_val": float(state["best_val"]),
                "action_mean": amean,
                "action_std": astd,
                "args": dict(run_config),
            },
            include_restart_state=True,
        )
        payload["restart_state"]["ep_step"] = int(state["ep_step"] - 1)
        dst = ckpt_dir / f"update_{step_num:06d}.pth"
        _atomic_torch_save(payload, dst, save_fn=orig_torch_save)
        state["update_checkpoints"].append(str(dst))
        return dst

    class MonitoredAdamW(orig_adamw):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            state["opt_ref"] = self

        def step(self, closure=None):
            loss_fin = bool(state["last_loss_finite"])
            grad_fin = bool(state["last_grad_finite"])
            stepped = False
            lr_val = float(self.param_groups[0]["lr"])
            if loss_fin and grad_fin:
                res = super().step(closure=closure)
                stepped = True
            else:
                self.zero_grad(set_to_none=True)
                res = None
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            else:
                peak_mib = 0.0
            dt_s = time.perf_counter() - state["step_t0"] if state["step_t0"] is not None else 0.0
            state["global_step"] += 1
            state["epoch_dts"].append(dt_s)
            with updates_path.open("a", encoding="utf-8") as uf:
                uf.write(
                    f"{state['global_step']}\t{state['current_epoch']}\t{state['ep_step']}\t"
                    f"{state['last_max_ar']}\t{state['last_loss']:.6f}\t{state['last_grad_norm']:.6f}\t"
                    f"{loss_fin}\t{grad_fin}\t{stepped}\t{lr_val:.6e}\t{dt_s:.6f}\t{peak_mib:.2f}\n"
                )
            if not stepped:
                raise RuntimeError(
                    f"Aborted BEFORE optimizer.step() at global_step={state['global_step']} "
                    f"(epoch={state['current_epoch']}, ep_step={state['ep_step']}): "
                    f"loss_finite={loss_fin}, grad_finite={grad_fin}, grad_norm={state['last_grad_norm']}. "
                    "Last valid checkpoint preserved."
                )
            state["ep_step"] += 1
            return res

    class MonitoredCosineAnnealingLR(orig_cosine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            state["sched_ref"] = self

        def step(self, epoch=None):
            res = super().step(epoch)
            # Save requested update-count checkpoints right after BOTH opt.step() and sched.step() finish.
            if state["global_step"] > 0 and state["global_step"] in ckpt_update_set:
                _save_update_checkpoint(int(state["global_step"]))
            return res

    def patched_torch_save(obj, f, *args, **kwargs):
        fp = Path(str(f))
        if isinstance(obj, dict) and "epoch" in obj:
            # M3: Embed restart_state directly in the single atomic checkpoint so model weights,
            # optimizer, scheduler, dataset identity, and RNG state commit in one os.replace().
            enriched = _enrich_checkpoint_payload(obj, include_restart_state=True)
            if "best_val" in obj:
                state["best_val"] = float(obj["best_val"])
            _atomic_torch_save(enriched, fp, save_fn=orig_torch_save)
            if fp.name == "latest.pth":
                _atomic_torch_save(enriched, fp.parent / "last_valid.pth", save_fn=orig_torch_save)
            return
        _atomic_torch_save(obj, fp, save_fn=orig_torch_save)

    class _EpochTee(io.TextIOBase):
        def __init__(self, wrapped):
            self._w = wrapped
            self._buf = ""

        def write(self, s):
            self._w.write(s)
            self._buf += s
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                self._handle_line(line.strip())
            return len(s)

        def flush(self):
            self._w.flush()

        def _handle_line(self, line: str):
            m = EPOCH_LINE_RE.match(line)
            if not m:
                return
            ep = int(m.group("epoch"))
            ar = int(m.group("ar"))
            dts = state["epoch_dts"]
            mean_dt = float(np.mean(dts)) if dts else float("nan")
            med_dt = float(np.median(dts)) if dts else float("nan")
            peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
            with curve_path.open("a", encoding="utf-8") as cf:
                cf.write(
                    f"{ep}\t{ar}\t{m.group('train')}\t{m.group('val')}\t{m.group('lr')}\t"
                    f"{mean_dt:.6f}\t{med_dt:.6f}\t{peak_mib:.2f}\n"
                )
            state["stage_stats"].append(
                {
                    "epoch": ep,
                    "max_ar": ar,
                    "updates": len(dts),
                    "mean_s": mean_dt,
                    "median_s": med_dt,
                    "peak_mib": peak_mib,
                    "train_loss": m.group("train"),
                    "val_loss": m.group("val"),
                }
            )
            state["epoch_dts"] = []
            state["ep_step"] = 0
            state["current_epoch"] = ep + 1
            if state["train_sampler"] is not None:
                state["train_sampler"].begin_epoch(ep + 1)

    orig_begin_hook_done = {"v": False}

    def patched_dl_iter(self):
        if isinstance(self.batch_sampler, DeterministicWrapBatchSampler):
            if not orig_begin_hook_done["v"]:
                self.batch_sampler.begin_epoch(state["current_epoch"])
                orig_begin_hook_done["v"] = True
        return orig_dl_iter(self)

    upstream_train.SegmentDataset = patched_segment_dataset
    upstream_train.DataLoader = patched_dataloader
    upstream_train.SpatialCoarse = patched_spatial_coarse
    upstream_train.rollout_loss = patched_rollout_loss
    upstream_train.step = patched_step
    torch.nn.utils.clip_grad_norm_ = patched_clip_grad_norm_
    torch.optim.AdamW = MonitoredAdamW
    torch.optim.lr_scheduler.CosineAnnealingLR = MonitoredCosineAnnealingLR
    torch.load = patched_torch_load
    torch.save = patched_torch_save
    DataLoader.__iter__ = patched_dl_iter
    sys.stdout = _EpochTee(orig_stdout)
    old_argv = sys.argv
    sys.argv = ["deform360.train", *upstream_args]
    try:
        upstream_train.main()
    finally:
        sys.argv = old_argv
        sys.stdout = orig_stdout
        upstream_train.SegmentDataset = orig_seg_ds
        upstream_train.DataLoader = orig_dl
        upstream_train.SpatialCoarse = orig_spatial_coarse
        upstream_train.rollout_loss = orig_rollout_loss
        upstream_train.step = orig_step_fn
        torch.nn.utils.clip_grad_norm_ = orig_clip
        torch.optim.AdamW = orig_adamw
        torch.optim.lr_scheduler.CosineAnnealingLR = orig_cosine
        torch.load = orig_torch_load
        torch.save = orig_torch_save
        DataLoader.__iter__ = orig_dl_iter
        for ds in state["datasets"]:
            ds.close()

    return {
        "global_step": int(state["global_step"]),
        "stages": state["stage_stats"],
        "update_checkpoints": state["update_checkpoints"],
        "last_valid": str(ckpt_dir / "last_valid.pth"),
        "action_norm_params": str(norm_path),
        "dataset_identity": ds_identity,
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latent-dir", required=True, help="Directory of training segment *.h5 files.")
    p.add_argument("--val-latent-dir", default=None, help="Optional validation segment directory (defaults to --latent-dir).")
    p.add_argument("--out-dir", required=True, help="Output directory for checkpoints, logs, and action_norm_params.npz.")
    p.add_argument("--ar-schedule", type=int, nargs="+", default=list(DEFAULT_AR_SCHEDULE))
    p.add_argument("--ar-schedule-epochs", type=int, nargs="+", default=list(DEFAULT_AR_SCHEDULE_EPOCHS))
    p.add_argument(
        "--fixed-ar",
        type=int,
        default=None,
        help="Optional fixed number of feedback steps across all epochs (overrides --ar-schedule; e.g. 5 for adaptation).",
    )
    p.add_argument("--n-epochs", type=int, default=None, help="Total epochs when using --fixed-ar or a single-stage schedule.")
    p.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    p.add_argument("--val-iters", type=int, default=DEFAULT_VAL_ITERS)
    p.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    p.add_argument("--save-interval", type=int, default=DEFAULT_SAVE_INTERVAL)
    p.add_argument("--seed", type=int, default=1701)
    p.add_argument(
        "--init-from",
        default=None,
        help="Parent dynamics checkpoint (.pth) loaded with weights_only=True; preserves parent weights and action statistics with a fresh optimizer/schedule at update 0.",
    )
    p.add_argument(
        "--resume",
        default=None,
        help="Continue an existing run from a checkpoint path (or 'auto' for out-dir/checkpoints/last_valid.pth). Refuses another dataset.",
    )
    p.add_argument("--workspace-min", type=float, nargs=3, default=None)
    p.add_argument("--workspace-max", type=float, nargs=3, default=None)
    p.add_argument(
        "--rebind-workspace",
        action="store_true",
        help="Explicitly bind --init-from SpatialCoarse weights to --workspace-min/--workspace-max while keeping parent action statistics.",
    )
    p.add_argument(
        "--checkpoint-updates",
        type=int,
        nargs="*",
        default=None,
        help="Explicit update counts at which to save immutable checkpoints/update_NNNNNN.pth (e.g. 250 500 1000 2000).",
    )
    p.add_argument(
        "--max-open-handles",
        type=int,
        default=DEFAULT_MAX_OPEN_HANDLES,
        help="Maximum concurrently open segment HDF5 handles per dataset worker (default 64).",
    )
    p.add_argument(
        "--manifest-tsv",
        default=None,
        help="Optional segment manifest TSV (path, sha256[, bytes]) matched by resolved full path to bind continuation digests without re-hashing every segment file.",
    )
    p.add_argument(
        "--allow-legacy-missing-restart-state",
        action="store_true",
        help="Explicitly allow resuming a legacy dynamics checkpoint that has neither embedded restart_state nor a .restart_state.pt sidecar.",
    )
    args = p.parse_args(argv)

    run_monitored_dynamics_training(
        latent_dir=args.latent_dir,
        val_latent_dir=args.val_latent_dir,
        out_dir=args.out_dir,
        width=args.width,
        lr=args.lr,
        min_lr=args.min_lr,
        batch_size=args.batch_size,
        iters=args.iters,
        val_iters=args.val_iters,
        num_workers=args.num_workers,
        save_interval=args.save_interval,
        ar_schedule=args.ar_schedule,
        ar_schedule_epochs=args.ar_schedule_epochs,
        fixed_ar=args.fixed_ar,
        n_epochs=args.n_epochs,
        seed=args.seed,
        init_from=args.init_from,
        resume=args.resume,
        workspace_min_m=args.workspace_min,
        workspace_max_m=args.workspace_max,
        rebind_workspace=args.rebind_workspace,
        checkpoint_updates=args.checkpoint_updates,
        max_open_handles=args.max_open_handles,
        manifest_tsv=args.manifest_tsv,
        allow_legacy_missing_restart_state=args.allow_legacy_missing_restart_state,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
