"""Export normalized object latents and bottleneck occupancy in Section 4.7 format.

Writes one HDF5 file per recording for Task 9 (``segments.py`` / ``rollout.py``):
- ``z``: ``float16 [T, M, 8, nz, ny, nx]`` (no latent noise; variant 0 unaugmented)
- ``obj_occ``: ``uint8 [T, nz, ny, nx]`` (``z,y,x`` spatial order)
- ``raw_frame``: ``int64 [T]``
- ``gripper``: ``float32 [T, A, 5, 3]`` at ``raw_frame`` (when controller exists)
- ``full_gripper``: ``float32 [L, A, 5, 3]`` (optional, Deform360 full timeline)
- attributes: ``uuid``, ``pose_kind``, ``role``, ``source``, normalization stats,
  workspace bounds, and out-of-bounds point accounting.

Ordinary export refuses ``development_reference`` before any array read.
Flagged ``--true-history`` export accepts ONLY ``development_reference`` with
existing frozen training statistics and never unlocks evaluation files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch

from baseline.codec import (
    DEFAULT_GRID,
    CodecConfig,
    ColorTransform,
    ObjectCodec,
    build_object_codec,
    encode_object,
    load_object_codec_checkpoint,
)
from baseline.episode import (
    ORDINARY_EXPORT_ROLES,
    TRUE_HISTORY_ROLES,
    EpisodeAccessError,
    EpisodeReader,
    WorkspaceBounds,
)


def _variant_seed(base_seed: int, uuid: str, variant_idx: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{uuid}:{variant_idx}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def _load_norm_params(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(Path(path))
    return d["pos_mean"].astype(np.float32), d["pos_std"].astype(np.float32)


@torch.no_grad()
def export_episode_latents(
    episode_path: str | Path,
    out_path: str | Path,
    codec: ObjectCodec,
    pos_mean: np.ndarray,
    pos_std: np.ndarray,
    *,
    num_variants: int = 1,
    true_history: bool = False,
    seed: int = 0,
    max_points: int | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Encode all admitted frames of one ``wsim_episode_v1`` file into Section 4.7 HDF5 format."""
    if num_variants < 1:
        raise ValueError(f"num_variants (M) must be >= 1, got {num_variants}.")
    pm = np.asarray(pos_mean, dtype=np.float32).reshape(3)
    ps = np.asarray(pos_std, dtype=np.float32).reshape(3)
    if not (np.isfinite(pm).all() and np.isfinite(ps).all() and np.all(ps > 0.0)):
        raise ValueError("Frozen pos_mean/pos_std must be finite with strictly positive pos_std.")

    allowed = TRUE_HISTORY_ROLES if true_history else ORDINARY_EXPORT_ROLES
    ws = WorkspaceBounds.from_ranges(codec.cfg.x_range, codec.cfg.y_range, codec.cfg.z_range)
    codec.eval()

    with EpisodeReader(
        episode_path,
        allowed_roles=allowed,
        true_history=true_history,
        workspace=ws,
        context="export_latents",
    ) as reader:
        h = reader.header
        T = len(reader)
        nx, ny, nz = codec.cfg.grid
        M = int(num_variants)

        # Variant 0 is always unaugmented; variants >= 1 are temporally consistent across the episode.
        transforms = [ColorTransform.identity()]
        for m in range(1, M):
            transforms.append(ColorTransform.from_seed(_variant_seed(seed, h.uuid, m)))

        z_out = np.zeros((T, M, codec.cfg.latent_channels, nz, ny, nx), dtype=np.float16)
        occ_out = np.zeros((T, nz, ny, nx), dtype=np.uint8)
        n_total_arr = np.zeros((T,), dtype=np.int64)
        n_in_arr = np.zeros((T,), dtype=np.int64)
        n_oob_arr = np.zeros((T,), dtype=np.int64)
        empty_arr = np.zeros((T,), dtype=np.uint8)

        for slot in range(T):
            frame_pts = reader.read_frame_points(slot)
            frame_idx = frame_pts.frame_index
            n_total_arr[slot] = frame_pts.n_total
            n_in_arr[slot] = frame_pts.n_in_bounds
            n_oob_arr[slot] = frame_pts.n_out_of_bounds
            sample_seed = _variant_seed(seed, f"{h.uuid}:frame:{frame_idx}", 0)

            for m, ct in enumerate(transforms):
                enc = encode_object(
                    codec,
                    frame_pts.xyz_model,
                    frame_pts.rgb_u8,
                    pm,
                    ps,
                    max_points=max_points,
                    seed=sample_seed,
                    color_transform=ct,
                    device=device,
                )
                z_out[slot, m] = enc["z"][0].to(torch.float16).cpu().numpy()
                if m == 0:
                    occ_out[slot] = enc["obj_occ"]
                    empty_arr[slot] = 1 if enc["empty_support"] else 0

        raw_frame = reader.frame_indices.astype(np.int64)
        gripper_aligned, ctrl = reader.gripper_at_admitted_frames()

        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        with h5py.File(tmp, "w") as g:
            g.create_dataset(
                "z",
                data=z_out,
                dtype=np.float16,
                chunks=(1, 1, codec.cfg.latent_channels, nz, ny, nx) if T > 0 else None,
            )
            g.create_dataset("obj_occ", data=occ_out, dtype=np.uint8, compression="lzf")
            g.create_dataset("raw_frame", data=raw_frame, dtype=np.int64)
            if gripper_aligned is not None and ctrl is not None:
                g.create_dataset("gripper", data=gripper_aligned, dtype=np.float32)
                g.create_dataset("controller_frame_index", data=ctrl.frame_index, dtype=np.int64)
                g.create_dataset("controller_gripper", data=ctrl.gripper, dtype=np.float32)
                if ctrl.full_gripper is not None:
                    g.create_dataset("full_gripper", data=ctrl.full_gripper, dtype=np.float32)
                g.attrs["pose_kind"] = ctrl.pose_kind
                g.attrs["arm_id"] = np.asarray(ctrl.arm_id, dtype=h5py.string_dtype("utf-8"))
                g.attrs["has_controller"] = True
            else:
                g.attrs["pose_kind"] = ""
                g.attrs["has_controller"] = False

            stats_grp = g.create_group("stats")
            stats_grp.create_dataset("n_points_total", data=n_total_arr, dtype=np.int64)
            stats_grp.create_dataset("n_points_in_bounds", data=n_in_arr, dtype=np.int64)
            stats_grp.create_dataset("n_points_out_of_bounds", data=n_oob_arr, dtype=np.int64)
            stats_grp.create_dataset("empty_support", data=empty_arr, dtype=np.uint8)

            g.attrs["format_version"] = "wsim_object_latents_v1"
            g.attrs["uuid"] = h.uuid
            g.attrs["source"] = h.source
            g.attrs["recording_id"] = h.recording_id
            g.attrs["case_id"] = h.case_id
            g.attrs["role"] = h.role
            g.attrs["first_frame"] = int(h.first_frame)
            g.attrs["split_frame"] = int(h.split_frame)
            g.attrs["end_frame"] = int(h.end_frame)
            g.attrs["source_start"] = int(h.source_start)
            g.attrs["observation_stop"] = int(h.observation_stop)
            g.attrs["color_available"] = bool(h.color_available)
            g.attrs["true_history_diagnostic"] = bool(true_history)
            g.attrs["num_variants"] = int(M)
            g.attrs["grid"] = np.asarray(codec.cfg.grid, dtype=np.int32)
            g.attrs["decoder_levels"] = int(codec.cfg.decoder_levels)
            g.attrs["workspace_min_m"] = codec.cfg.bounds_min_np
            g.attrs["workspace_max_m"] = codec.cfg.bounds_max_np
            g.attrs["pos_mean"] = pm
            g.attrs["pos_std"] = ps
            g.attrs["total_points"] = int(n_total_arr.sum())
            g.attrs["total_out_of_bounds_points"] = int(n_oob_arr.sum())
        os.replace(tmp, dst)

        return {
            "episode_path": str(episode_path),
            "out_path": str(dst),
            "uuid": h.uuid,
            "role": h.role,
            "source": h.source,
            "true_history_diagnostic": bool(true_history),
            "num_frames": int(T),
            "num_variants": int(M),
            "z_shape": list(z_out.shape),
            "obj_occ_shape": list(occ_out.shape),
            "raw_frame_first": int(raw_frame[0]) if T > 0 else None,
            "raw_frame_last": int(raw_frame[-1]) if T > 0 else None,
            "has_controller": gripper_aligned is not None,
            "pose_kind": ctrl.pose_kind if ctrl is not None else "",
            "total_points": int(n_total_arr.sum()),
            "total_in_bounds_points": int(n_in_arr.sum()),
            "total_out_of_bounds_points": int(n_oob_arr.sum()),
            "empty_frames": int(empty_arr.sum()),
            "pos_mean": pm.tolist(),
            "pos_std": ps.tolist(),
        }


def default_latent_filename(uuid: str, role: str) -> str:
    safe = uuid.replace("/", "__")
    suffix = "_true_history_latents.h5" if role == "development_reference" else "_latents.h5"
    return f"{safe}{suffix}"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export object-only latents in Section 4.7 HDF5 format.")
    p.add_argument("--episodes", nargs="+", required=True, help="Input wsim_episode_v1 HDF5 files")
    p.add_argument("--out-dir", required=True, help="Output directory (must be isolated for --true-history)")
    p.add_argument("--ckpt", default=None, help="Trained object codec checkpoint (loaded with weights_only=True)")
    p.add_argument(
        "--frozen-init",
        action="store_true",
        help="Use freshly initialized frozen weights (preparation interface check only; requires --norm-params).",
    )
    p.add_argument("--norm-params", default=None, help="Frozen training norm_params.npz (pos_mean, pos_std)")
    p.add_argument("--decoder-levels", type=int, choices=(2, 3), default=2)
    p.add_argument("--grid", type=int, nargs=3, default=list(DEFAULT_GRID))
    p.add_argument("--num-variants", type=int, default=1)
    p.add_argument("--max-points", type=int, default=None)
    p.add_argument(
        "--true-history",
        action="store_true",
        help="Diagnostic export restricted strictly to development_reference using existing frozen statistics.",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    if args.ckpt is None and not args.frozen_init:
        raise ValueError("Specify --ckpt <path> or --frozen-init.")
    if args.ckpt is not None and args.frozen_init:
        raise ValueError("--ckpt and --frozen-init are mutually exclusive.")

    if args.ckpt is not None:
        codec, pos_mean, pos_std, _ = load_object_codec_checkpoint(args.ckpt, device=args.device)
        if args.norm_params is not None:
            pos_mean, pos_std = _load_norm_params(args.norm_params)
    else:
        if args.norm_params is None:
            raise ValueError("--frozen-init requires explicit frozen --norm-params (never fit stats during export).")
        pos_mean, pos_std = _load_norm_params(args.norm_params)
        # Validate first episode's role BEFORE reading workspace or arrays.
        allowed = TRUE_HISTORY_ROLES if args.true_history else ORDINARY_EXPORT_ROLES
        with EpisodeReader(
            args.episodes[0],
            allowed_roles=allowed,
            true_history=args.true_history,
            context="export_latents:init",
        ) as r0:
            ws = r0.workspace
        torch.manual_seed(args.seed)
        cfg = CodecConfig.from_workspace(
            ws.min_m,
            ws.max_m,
            decoder_levels=args.decoder_levels,
            grid=tuple(args.grid),
        )
        codec = build_object_codec(cfg, device=args.device).eval()

    out_dir = Path(args.out_dir)
    if args.true_history:
        # Keep development_reference diagnostic latents isolated from SegmentDataset input directories.
        out_dir = out_dir / "true_history_diagnostic"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    for ep in args.episodes:
        allowed = TRUE_HISTORY_ROLES if args.true_history else ORDINARY_EXPORT_ROLES
        with EpisodeReader(ep, allowed_roles=allowed, true_history=args.true_history, context="export_latents") as r:
            fname = default_latent_filename(r.header.uuid, r.header.role)
        summary = export_episode_latents(
            ep,
            out_dir / fname,
            codec,
            pos_mean,
            pos_std,
            num_variants=args.num_variants,
            true_history=args.true_history,
            seed=args.seed,
            max_points=args.max_points,
            device=args.device,
        )
        summaries.append(summary)
        print(
            f"{Path(summary['out_path']).name}: T={summary['num_frames']} M={summary['num_variants']} "
            f"oob={summary['total_out_of_bounds_points']}/{summary['total_points']}",
            flush=True,
        )

    (out_dir / "export_summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
