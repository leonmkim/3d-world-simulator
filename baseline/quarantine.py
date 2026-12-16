"""Corrupted-cloud quarantine detector and CLI for ``wsim_episode_v1`` training manifests.

Implements the committee's Dec 16, 2026 quarantine rule (Carbon's detector in ``DECISION.md``
Second decision, item 3) across both legacy stored-point episodes and ``reconstruct_v1`` /
``tight_crop_v1`` episodes without stored points:

- Samples 5 evenly spaced admitted frames per recording.
- For each sampled frame:
  - ``in_bounds_frac = n_points_in_bounds / max(n_points_total, 1)`` (using recorded pre-filter
    totals on ``reconstruct_v1`` files so out-of-workspace corruption is preserved identically).
  - Projects Carbon 5 mm filtered cloud cells (``>= 5`` points in 15 mm 3×3×3 neighborhood,
    ``z > 0.05`` m) into every available camera with a non-empty object mask and ``>= 16`` hit
    pixels whose ``5×5``-dilated object mask covers at least ``5%`` of hit pixels.
  - Computes ``proj_outside_mask_ign = 1 - |P_v & dilate_{5×5}(O_v | I_v)| / |P_v|`` so valid
    robot occlusion (``I_v``) is never misclassified as cloud corruption.
- Marks a recording corrupted when:
  ``median(proj_outside_mask_ign) > 0.60`` AND ``median(in_bounds_frac) < 0.70``.
- Excludes (``status="quarantined"``) ONLY ``development_train`` recordings. Benchmark and
  evaluation roles (``evaluation_fit``, ``forecast_seed``, ``development_reconstruction``) are
  never excluded, only flagged (``status="flagged_non_train"``).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from baseline.episode import (
    ORDINARY_EXPORT_ROLES,
    EpisodeReader,
    _decode_png_mask,
)
from baseline.points_reconstruct import decode_tight_crop_arrays
from baseline.view_support import (
    CARBON_COVERAGE_DILATE_K,
    CARBON_COVERAGE_MIN,
    CARBON_MIN_HIT_PIXELS,
    CARBON_MIN_NBR_POINTS,
    CARBON_NEAR_PLANE_M,
    CARBON_VOXEL_CELL_M,
    _square_kernel,
    filter_cloud_cells_3d,
    project_cloud_to_view,
)

DEFAULT_QUARANTINE_SAMPLE_FRAMES = 5
DEFAULT_QUARANTINE_MAX_PROJ_OUTSIDE_MASK_IGN = 0.60
DEFAULT_QUARANTINE_MIN_IN_BOUNDS_FRAC = 0.70
QUARANTINE_EXCLUSION_ROLES = frozenset({"development_train"})

QUARANTINE_TSV_COLUMNS = (
    "path",
    "recording_id",
    "role",
    "status",
    "excluded",
    "points_layout",
    "image_layout",
    "n_admitted",
    "n_sampled_frames",
    "n_evaluated_views",
    "in_bounds_frac_med",
    "proj_outside_mask_ign_med",
    "reason",
)


@dataclass(frozen=True)
class QuarantineRecord:
    """Per-recording corruption scan outcome."""

    manifest_path: str
    resolved_path: str
    recording_id: str
    role: str
    status: str  # "ok", "quarantined", or "flagged_non_train"
    excluded: bool
    points_layout: str
    image_layout: str
    n_admitted: int
    n_sampled_frames: int
    n_evaluated_views: int
    in_bounds_frac_med: float
    proj_outside_mask_ign_med: float | None
    reason: str


@dataclass(frozen=True)
class QuarantineScanResult:
    """Full manifest scan output preserving input manifest rows for clean-manifest filtering."""

    manifest_file: Path
    header: list[str] | None
    raw_rows: list[list[str]]
    records: list[QuarantineRecord]


def _read_manifest_entries(
    manifest_path: str | Path,
    *,
    input_root: str | Path | None = None,
) -> tuple[list[str] | None, list[list[str]], list[tuple[str, Path]]]:
    mp = Path(manifest_path)
    root = Path(input_root) if input_root is not None else mp.parent
    lines = [
        ln.rstrip("\r\n")
        for ln in mp.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"{mp}: manifest is empty.")

    first_parts = lines[0].split("\t")
    if "path" in first_parts:
        p_col = first_parts.index("path")
        raw_rows: list[list[str]] = []
        entries: list[tuple[str, Path]] = []
        for ln in lines[1:]:
            parts = ln.split("\t")
            if len(parts) <= p_col:
                continue
            raw_str = parts[p_col].strip()
            if not raw_str:
                continue
            item = Path(raw_str)
            resolved = item if item.is_absolute() else (root / item)
            raw_rows.append(parts)
            entries.append((raw_str, resolved))
        if not entries:
            raise ValueError(f"{mp}: manifest resolved to zero episode paths.")
        return first_parts, raw_rows, entries

    raw_rows = []
    entries = []
    for ln in lines:
        raw_str = ln.strip()
        item = Path(raw_str)
        resolved = item if item.is_absolute() else (root / item)
        raw_rows.append([raw_str])
        entries.append((raw_str, resolved))
    return None, raw_rows, entries


def evaluate_recording_quarantine(
    episode_path: str | Path,
    *,
    manifest_path_str: str | None = None,
    num_sample_frames: int = DEFAULT_QUARANTINE_SAMPLE_FRAMES,
    max_proj_outside_mask_ign: float = DEFAULT_QUARANTINE_MAX_PROJ_OUTSIDE_MASK_IGN,
    min_in_bounds_frac: float = DEFAULT_QUARANTINE_MIN_IN_BOUNDS_FRAC,
    decode_pool: ThreadPoolExecutor | None = None,
) -> QuarantineRecord:
    """Evaluate one ``wsim_episode_v1`` file (stored-points or ``reconstruct_v1``) under the quarantine rule."""
    ep = Path(episode_path)
    sq5 = _square_kernel(CARBON_COVERAGE_DILATE_K)

    with EpisodeReader(
        ep,
        allowed_roles=tuple(sorted(ORDINARY_EXPORT_ROLES)),
        true_history=False,
        context="quarantine_scan",
    ) as reader:
        n_admitted = int(len(reader.frame_indices))
        role = str(reader.header.role)
        rec_id = str(reader.header.recording_id)
        points_layout = str(getattr(reader, "points_layout", "stored_v1"))
        image_layout = str(getattr(reader, "image_layout", "crop_v1"))

        if n_admitted == 0:
            sample_slots: list[int] = []
        else:
            k = min(max(1, int(num_sample_frames)), n_admitted)
            idxs = np.linspace(0, n_admitted - 1, k).round().astype(int)
            sample_slots = [int(i) for i in idxs]

        in_bounds_fracs: list[float] = []
        proj_outside_shares: list[float] = []

        for sl in sample_slots:
            fp = reader.read_frame_points(
                sl,
                include_aux=False,
                compact_in_bounds=False,
                need_rgb=False,
                verify_digest=True,
                decode_pool=decode_pool,
            )
            in_bounds_fracs.append(float(fp.n_in_bounds) / float(max(fp.n_total, 1)))
            if fp.n_in_bounds == 0 or not reader.has_images:
                continue

            xyz_in = fp.xyz_model_in_bounds
            centers = filter_cloud_cells_3d(
                xyz_in,
                cell_m=CARBON_VOXEL_CELL_M,
                min_nbr_points=CARBON_MIN_NBR_POINTS,
            )
            if len(centers) == 0:
                continue

            avail_cams = reader.available_camera_indices(sl)
            if not avail_cams:
                continue

            assert reader.crop_xyxy is not None and reader._k_crops is not None
            raw_masks: list[tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None]] = []
            with reader._io_lock:
                obj_ds = reader._file["images/object_png"] if reader._has_obj_png else None
                ign_ds = reader._file["images/ignore_png"] if reader._has_ignore_png else None
                tight_ds = (
                    reader._file["images/tight_crop_xyxy"] if getattr(reader, "_has_tight_crop", False) else None
                )
                for ci in avail_cams:
                    vi = int(ci)
                    tight_xyxy = np.asarray(tight_ds[sl, vi], dtype=np.int32) if tight_ds is not None else None
                    obj_raw = np.asarray(obj_ds[sl, vi], dtype=np.uint8) if obj_ds is not None else None
                    ign_raw = np.asarray(ign_ds[sl, vi], dtype=np.uint8) if ign_ds is not None else None
                    raw_masks.append((vi, obj_raw, ign_raw, tight_xyxy))

            def _eval_view(item: tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None]) -> float | None:
                vi, obj_raw, ign_raw, tight_xyxy = item
                if obj_raw is None:
                    return None
                crop = reader.crop_xyxy[vi]
                x0, y0, x1, y1 = (int(c) for c in crop)
                full_h, full_w = int(reader.image_size_hw[vi, 0]), int(reader.image_size_hw[vi, 1])
                K_crop, wc, hc = reader._k_crops[vi]

                if tight_xyxy is not None:
                    _, _, obj_mask = decode_tight_crop_arrays(
                        crop_hw=(hc, wc),
                        tight_xyxy=tight_xyxy,
                        depth_png=None,
                        obj_png=obj_raw,
                        rgb_png=None,
                    )
                else:
                    obj_mask = _decode_png_mask(obj_raw, (hc, wc))

                if obj_mask is None or not bool(obj_mask.any()):
                    return None

                u_in, v_in, _ = project_cloud_to_view(
                    centers,
                    reader.camera_T_model[vi],
                    K_crop,
                    hc,
                    wc,
                    near_plane=CARBON_NEAR_PLANE_M,
                    max_points=None,
                )
                if len(u_in) == 0:
                    return None
                P_v = np.zeros((hc, wc), dtype=bool)
                P_v[v_in, u_in] = True
                n_hit = int(P_v.sum())
                if n_hit < CARBON_MIN_HIT_PIXELS:
                    return None

                om_dil = cv2.dilate(obj_mask.astype(np.uint8), sq5) > 0
                cov_obj = float((P_v & om_dil).sum()) / float(n_hit)
                if cov_obj < CARBON_COVERAGE_MIN:
                    return None

                ignore_crop: np.ndarray | None = None
                if ign_raw is not None and ign_raw.size > 0:
                    ign_full = _decode_png_mask(ign_raw, (full_h, full_w))
                    ignore_crop = np.ascontiguousarray(ign_full[y0:y1, x0:x1])

                if ignore_crop is not None and bool(ignore_crop.any()):
                    oi_dil = cv2.dilate((obj_mask | ignore_crop).astype(np.uint8), sq5) > 0
                    cov_oi = float((P_v & oi_dil).sum()) / float(n_hit)
                else:
                    cov_oi = cov_obj
                return 1.0 - cov_oi

            if decode_pool is not None and len(raw_masks) > 1:
                view_vals = list(decode_pool.map(_eval_view, raw_masks))
            else:
                view_vals = [_eval_view(it) for it in raw_masks]
            for val in view_vals:
                if val is not None:
                    proj_outside_shares.append(float(val))

    in_bounds_med = float(np.median(in_bounds_fracs)) if in_bounds_fracs else 0.0
    proj_out_med = float(np.median(proj_outside_shares)) if proj_outside_shares else None

    corrupted = bool(
        proj_out_med is not None
        and proj_out_med > float(max_proj_outside_mask_ign)
        and in_bounds_med < float(min_in_bounds_frac)
    )
    if corrupted:
        if role in QUARANTINE_EXCLUSION_ROLES:
            status = "quarantined"
            excluded = True
            reason = (
                f"proj_outside_mask_ign_med={proj_out_med:.4f}>{max_proj_outside_mask_ign:.2f} "
                f"and in_bounds_frac_med={in_bounds_med:.4f}<{min_in_bounds_frac:.2f}"
            )
        else:
            status = "flagged_non_train"
            excluded = False
            reason = (
                f"flagged_only(role={role}): proj_outside_mask_ign_med={proj_out_med:.4f}>{max_proj_outside_mask_ign:.2f} "
                f"and in_bounds_frac_med={in_bounds_med:.4f}<{min_in_bounds_frac:.2f}"
            )
    else:
        status = "ok"
        excluded = False
        reason = ""

    return QuarantineRecord(
        manifest_path=str(manifest_path_str if manifest_path_str is not None else ep),
        resolved_path=str(ep.resolve()),
        recording_id=rec_id,
        role=role,
        status=status,
        excluded=excluded,
        points_layout=points_layout,
        image_layout=image_layout,
        n_admitted=n_admitted,
        n_sampled_frames=len(sample_slots),
        n_evaluated_views=len(proj_outside_shares),
        in_bounds_frac_med=in_bounds_med,
        proj_outside_mask_ign_med=proj_out_med,
        reason=reason,
    )


def scan_manifest_quarantine(
    manifest_path: str | Path,
    *,
    input_root: str | Path | None = None,
    num_sample_frames: int = DEFAULT_QUARANTINE_SAMPLE_FRAMES,
    max_proj_outside_mask_ign: float = DEFAULT_QUARANTINE_MAX_PROJ_OUTSIDE_MASK_IGN,
    min_in_bounds_frac: float = DEFAULT_QUARANTINE_MIN_IN_BOUNDS_FRAC,
    decode_workers: int = 4,
) -> QuarantineScanResult:
    """Scan every recording listed in ``manifest_path`` under the committee quarantine rule."""
    header, raw_rows, entries = _read_manifest_entries(manifest_path, input_root=input_root)
    workers = max(1, int(decode_workers))
    records: list[QuarantineRecord] = []
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="wsim_quarantine") as pool:
            for raw_str, resolved_ep in entries:
                records.append(
                    evaluate_recording_quarantine(
                        resolved_ep,
                        manifest_path_str=raw_str,
                        num_sample_frames=num_sample_frames,
                        max_proj_outside_mask_ign=max_proj_outside_mask_ign,
                        min_in_bounds_frac=min_in_bounds_frac,
                        decode_pool=pool,
                    )
                )
    else:
        for raw_str, resolved_ep in entries:
            records.append(
                evaluate_recording_quarantine(
                    resolved_ep,
                    manifest_path_str=raw_str,
                    num_sample_frames=num_sample_frames,
                    max_proj_outside_mask_ign=max_proj_outside_mask_ign,
                    min_in_bounds_frac=min_in_bounds_frac,
                    decode_pool=None,
                )
            )
    return QuarantineScanResult(
        manifest_file=Path(manifest_path),
        header=header,
        raw_rows=raw_rows,
        records=records,
    )


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def write_quarantined_tsv(
    records: Sequence[QuarantineRecord],
    out_path: str | Path,
    *,
    include_ok: bool = False,
) -> Path:
    """Atomically write ``quarantined.tsv`` (or all scan rows when ``include_ok=True``)."""
    lines = ["\t".join(QUARANTINE_TSV_COLUMNS)]
    for rec in records:
        if not include_ok and rec.status == "ok":
            continue
        proj_str = "" if rec.proj_outside_mask_ign_med is None else f"{rec.proj_outside_mask_ign_med:.6f}"
        lines.append(
            "\t".join(
                [
                    rec.manifest_path,
                    rec.recording_id,
                    rec.role,
                    rec.status,
                    "true" if rec.excluded else "false",
                    rec.points_layout,
                    rec.image_layout,
                    str(rec.n_admitted),
                    str(rec.n_sampled_frames),
                    str(rec.n_evaluated_views),
                    f"{rec.in_bounds_frac_med:.6f}",
                    proj_str,
                    rec.reason,
                ]
            )
        )
    return _atomic_write_text(Path(out_path), "\n".join(lines) + "\n")


def write_clean_manifest_tsv(scan_result: QuarantineScanResult, out_path: str | Path) -> Path:
    """Atomically write a filtered manifest excluding only ``excluded=True`` (``development_train``) rows."""
    lines: list[str] = []
    if scan_result.header is not None:
        lines.append("\t".join(scan_result.header))
    for row, rec in zip(scan_result.raw_rows, scan_result.records):
        if rec.excluded:
            continue
        lines.append("\t".join(row))
    return _atomic_write_text(Path(out_path), "\n".join(lines) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Scan an episode manifest and write quarantined.tsv under the committee corrupted-cloud rule."
    )
    p.add_argument("--manifest", required=True, help="Input episode manifest TSV (with 'path' column) or newline path list.")
    p.add_argument("--out", required=True, help="Output path for quarantined.tsv (lists quarantined and flagged recordings).")
    p.add_argument(
        "--input-root",
        default=None,
        help="Optional root directory for resolving relative paths in --manifest (defaults to manifest parent directory).",
    )
    p.add_argument(
        "--all-out",
        default=None,
        help="Optional TSV path to record metrics for every scanned recording (including ok recordings).",
    )
    p.add_argument(
        "--clean-manifest-out",
        default=None,
        help="Optional path to write a filtered copy of --manifest excluding only quarantined development_train rows.",
    )
    p.add_argument("--sample-frames", type=int, default=DEFAULT_QUARANTINE_SAMPLE_FRAMES)
    p.add_argument("--max-proj-outside", type=float, default=DEFAULT_QUARANTINE_MAX_PROJ_OUTSIDE_MASK_IGN)
    p.add_argument("--min-in-bounds", type=float, default=DEFAULT_QUARANTINE_MIN_IN_BOUNDS_FRAC)
    p.add_argument("--decode-workers", type=int, default=4)
    args = p.parse_args(argv)

    result = scan_manifest_quarantine(
        args.manifest,
        input_root=args.input_root,
        num_sample_frames=args.sample_frames,
        max_proj_outside_mask_ign=args.max_proj_outside,
        min_in_bounds_frac=args.min_in_bounds,
        decode_workers=args.decode_workers,
    )
    out_p = write_quarantined_tsv(result.records, args.out, include_ok=False)
    if args.all_out is not None:
        write_quarantined_tsv(result.records, args.all_out, include_ok=True)
    if args.clean_manifest_out is not None:
        write_clean_manifest_tsv(result, args.clean_manifest_out)

    n_quar = sum(1 for r in result.records if r.status == "quarantined")
    n_flag = sum(1 for r in result.records if r.status == "flagged_non_train")
    print(
        f"[quarantine] scanned={len(result.records)} quarantined={n_quar} flagged_non_train={n_flag} out={out_p}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
