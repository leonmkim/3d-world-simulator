"""Tests for large-scale pretraining and per-interaction adaptation support.

Covers all four deliverables without altering any released upstream file:
1. Bounded lazy HDF5 reader/handle pools (default 64) for ObjectEpisodeDataset,
   compute_norm_params, SeededSegmentDataset, and MonitoredSegmentDataset with
   bit-identical draws and thread safety under eviction.
2. Codec --init-from (weights_only=True), parent weights & position stats, fresh
   optimizer/schedule/sampler at step 0, adaptation phase plans (joint_only and
   frozen_encoder), per-component learning rates, and strict --resume dataset refusal.
3. Monitored dynamics wrapper baseline/train_dynamics.py around unchanged
   deform360/train.py: --init-from with parent action stats kept, fresh optimizer,
   fixed feedback steps, seeded draws & logs, update-count checkpoints, and --resume
   dataset refusal.
4. Cross-workspace transfer (Deform360 box -> Lab box): post-load rebinding of
   encoder, decoder, and SpatialCoarse while keeping parent position and action
   statistics; explicit opt-in vs refusal in export_latents; synthetic same-cell
   object verification across both boxes.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest
import torch

from baseline.codec import (
    CodecConfig,
    build_object_codec,
    decode_object,
    encode_object,
    load_object_codec_checkpoint,
    rasterize_bottleneck_occ,
    rebind_codec_workspace,
)
from baseline.episode import EpisodeAccessError, WorkspaceBounds
from baseline.export_latents import export_episode_latents, main as export_latents_main
from baseline.rollout import (
    LabWorkspaceSpec,
    bind_workspace,
    load_frozen_dynamics,
    main as rollout_main,
    restricted_load_dynamics_checkpoint,
    verify_lab_workspace_binding,
)
from baseline.segments import (
    SeededSegmentDataset,
    compute_action_norm_from_segments,
)
from baseline.train_codec import (
    DEFAULT_MAX_OPEN_READERS,
    PHASE_PLAN_DEFAULT,
    PHASE_PLAN_FROZEN_ENCODER,
    PHASE_PLAN_JOINT_ONLY,
    FastEpisodeLoader,
    FramePassSampler,
    ObjectEpisodeDataset,
    TrainConfig,
    apply_phase_freeze,
    compute_norm_params_from_paths,
    iter_epoch_prepared_steps,
    load_episode_paths_and_digests,
    load_episode_paths_file,
    load_init_weights_checkpoint,
    load_training_checkpoint,
    make_optimizer_and_scheduler,
    phase_schedule,
    save_checkpoint,
    train_loop,
)
from baseline.train_dynamics import (
    DeterministicWrapBatchSampler,
    MonitoredSegmentDataset,
    _check_dataset_identity_match,
    _extract_and_validate_restart_state,
    compute_segment_dataset_identity,
    load_parent_dynamics_init,
    run_monitored_dynamics_training,
)
from deform360.data import SegmentDataset
from deform360.model import ACTION_DIM, BOUNDS as DEFORM360_BOUNDS, GRID, SpatialCoarse

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAB_LO = np.array([-0.45, -0.35, -0.05], dtype=np.float32)
LAB_HI = np.array([0.35, 0.45, 0.55], dtype=np.float32)
DEFORM_LO = np.array(DEFORM360_BOUNDS[0], dtype=np.float32)
DEFORM_HI = np.array(DEFORM360_BOUNDS[1], dtype=np.float32)


def _encode_png(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = arr[..., ::-1]
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.reshape(-1).astype(np.uint8)


def _write_synthetic_episode(
    path: Path,
    *,
    recording_id: str,
    role: str = "development_train",
    source: str = "deform360",
    num_frames: int = 4,
    num_cameras: int = 4,
    workspace_min: np.ndarray = DEFORM_LO,
    workspace_max: np.ndarray = DEFORM_HI,
    seed: int = 0,
    fractional_points: np.ndarray | None = None,
) -> Path:
    rng = np.random.default_rng(seed)
    lo = np.asarray(workspace_min, dtype=np.float32)
    hi = np.asarray(workspace_max, dtype=np.float32)
    ext = hi - lo

    h_full, w_full = 48, 64
    crop = np.array([8, 6, 40, 38], dtype=np.int32)
    hc, wc = int(crop[3] - crop[1]), int(crop[2] - crop[0])

    pts_list: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    offsets = [0]
    for t in range(num_frames):
        if fractional_points is not None:
            u = fractional_points.astype(np.float32)
            pts = lo + u * ext
        else:
            u = rng.uniform(0.2, 0.8, size=(120, 3)).astype(np.float32)
            pts = lo + u * ext
        rgb = rng.integers(30, 230, size=(len(pts), 3), dtype=np.uint8)
        pts_list.append(pts.astype(np.float32))
        rgb_list.append(rgb)
        offsets.append(offsets[-1] + len(pts))

    xyz_all = np.concatenate(pts_list, axis=0)
    rgb_all = np.concatenate(rgb_list, axis=0)

    K = np.zeros((num_cameras, 3, 3), dtype=np.float64)
    cam_T_w = np.zeros((num_cameras, 4, 4), dtype=np.float64)
    crops = np.repeat(crop[None], num_cameras, axis=0)
    img_hw = np.repeat(np.array([[h_full, w_full]], dtype=np.int32), num_cameras, axis=0)
    center = (lo + hi) * 0.5
    for v in range(num_cameras):
        K[v] = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = np.array([-center[0], -center[1], 1.2 - center[2]], dtype=np.float64)
        cam_T_w[v] = T

    vlen_u8 = h5py.vlen_dtype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["format_version"] = "wsim_episode_v1"
        f.attrs["source"] = source
        f.attrs["recording_id"] = recording_id
        f.attrs["case_id"] = ""
        f.attrs["role"] = role
        f.attrs["first_frame"] = 0
        f.attrs["split_frame"] = num_frames
        f.attrs["end_frame"] = num_frames
        f.attrs["source_start"] = 0
        f.attrs["observation_stop"] = num_frames
        f.attrs["fps"] = 30.0
        f.attrs["color_available"] = True
        f.attrs["mask_status"] = "ok"
        f.attrs["exporter_commit"] = "test"
        f.attrs["workspace_min_m"] = lo
        f.attrs["workspace_max_m"] = hi

        f.create_dataset("model_T_world", data=np.eye(4, dtype=np.float64))
        f.create_dataset("frames/index", data=np.arange(num_frames, dtype=np.int64))
        f.create_dataset("frames/time_s", data=np.arange(num_frames, dtype=np.float64) / 30.0)
        f.create_dataset("frames/source_index", data=np.arange(num_frames, dtype=np.int64))
        f.create_dataset(
            "cameras/name",
            data=np.asarray([f"cam_{v}" for v in range(num_cameras)], dtype=h5py.string_dtype("utf-8")),
        )
        f.create_dataset("cameras/K", data=K)
        f.create_dataset("cameras/camera_T_world", data=cam_T_w)
        f.create_dataset("cameras/image_size_hw", data=img_hw)
        f.create_dataset("exposures/available", data=np.ones((num_frames, num_cameras), dtype=np.uint8))
        f.create_dataset("points/offsets", data=np.asarray(offsets, dtype=np.int64))
        f.create_dataset("points/xyz", data=xyz_all)
        f.create_dataset("points/rgb", data=rgb_all)

        f.create_dataset("images/crop_xyxy", data=crops)
        rgb_ds = f.create_dataset("images/rgb_png", shape=(num_frames, num_cameras), dtype=vlen_u8)
        obj_ds = f.create_dataset("images/object_png", shape=(num_frames, num_cameras), dtype=vlen_u8)
        dep_ds = f.create_dataset("images/depth_png", shape=(num_frames, num_cameras), dtype=vlen_u8)
        dep_ds.attrs["depth_unit_m"] = 0.001

        mask_img = np.zeros((hc, wc), dtype=np.uint8)
        mask_img[8:24, 8:24] = 255
        mask_png = _encode_png(mask_img)
        dep_img = np.zeros((hc, wc), dtype=np.uint16)
        dep_img[8:24, 8:24] = 1200
        dep_png = _encode_png(dep_img)
        for t in range(num_frames):
            for v in range(num_cameras):
                img = np.zeros((hc, wc, 3), dtype=np.uint8)
                img[8:24, 8:24] = rng.integers(40, 220, size=(1, 1, 3), dtype=np.uint8)
                rgb_ds[t, v] = _encode_png(img)
                obj_ds[t, v] = mask_png
                dep_ds[t, v] = dep_png
    return path


def _write_synthetic_segment(
    path: Path,
    *,
    num_frames: int = 24,
    uuid: str = "001-rope/episode_0",
    role: str = "development_train",
    action_offset: float = 0.0,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((num_frames, 1, 8, GRID, GRID, GRID)).astype(np.float16) * np.float16(0.1)
    act = np.zeros((num_frames, 22), dtype=np.float32)
    act[:, 0:3] = DEFORM_LO + np.array([0.2, 0.2, 0.15], dtype=np.float32) + float(action_offset)
    act[:, 0:3] += rng.uniform(-0.02, 0.02, size=(num_frames, 3)).astype(np.float32)
    act[:, 3:9] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    act[:, 9] = 0.015 + rng.uniform(0.0, 0.05, size=(num_frames,)).astype(np.float32)
    act[:, 20] = 1.0
    occ = np.zeros((num_frames, GRID, GRID, GRID), dtype=np.uint8)
    occ[:, 10:18, 10:18, 10:18] = 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("z", data=z, dtype=np.float16)
        f.create_dataset("action", data=act, dtype=np.float32)
        f.create_dataset("obj_occ", data=occ, dtype=np.uint8)
        f.create_dataset("raw_frame", data=np.arange(num_frames, dtype=np.int64))
        f.attrs["uuid"] = uuid
        f.attrs["role"] = role
    return path


# ---------------------------------------------------------------------------
# 1. Bounded lazy reader pool & segment handle pool
# ---------------------------------------------------------------------------


def test_lazy_reader_pool_bound_eviction_and_bit_identical_draws(tmp_path: Path) -> None:
    eps = [
        _write_synthetic_episode(tmp_path / f"ep_{i:02d}.h5", recording_id=f"rec_{i:02d}", num_frames=3, seed=100 + i)
        for i in range(12)
    ]

    with ObjectEpisodeDataset(eps, max_open_readers=4) as ds_small, ObjectEpisodeDataset(
        eps, max_open_readers=DEFAULT_MAX_OPEN_READERS
    ) as ds_ref:
        # 0 open handles right after __init__
        assert ds_small.reader_pool_stats()["current_open"] == 0
        assert ds_ref.reader_pool_stats()["current_open"] == 0

        # Position statistics bit-identical and bounded
        pm_s, ps_s = ds_small.compute_norm_params(n_sample=24, max_pts_per_frame=80, seed=0)
        pm_r, ps_r = ds_ref.compute_norm_params(n_sample=24, max_pts_per_frame=80, seed=0)
        assert np.array_equal(pm_s, pm_r)
        assert np.array_equal(ps_s, ps_r)
        assert ds_small.last_norm_consumed_frames == ds_ref.last_norm_consumed_frames
        stats = ds_small.reader_pool_stats()
        assert stats["peak_open"] <= 4
        assert stats["current_open"] <= 4
        assert stats["evictions"] > 0

        # Random access via FastEpisodeLoader with cache_mb=0 is bit-identical across pool bounds
        phase = phase_schedule(20)
        s_small = FramePassSampler(len(ds_small), seed=1701)
        s_ref = FramePassSampler(len(ds_ref), seed=1701)
        rng_small = np.random.default_rng(1701)
        rng_ref = np.random.default_rng(1701)
        with FastEpisodeLoader(ds_small, cache_mb=0.0, decode_workers=2) as l_small, FastEpisodeLoader(
            ds_ref, cache_mb=0.0, decode_workers=2
        ) as l_ref:
            steps_s = list(
                iter_epoch_prepared_steps(
                    l_small,
                    ep_start_step=0,
                    iters=20,
                    frame_sampler=s_small,
                    step_rng=rng_small,
                    phase=phase,
                    pos_mean=pm_s,
                    pos_std=ps_s,
                    max_points=100,
                    color_aug=False,
                    render_views_per_step=2,
                    prefetch_steps=2,
                )
            )
            steps_r = list(
                iter_epoch_prepared_steps(
                    l_ref,
                    ep_start_step=0,
                    iters=20,
                    frame_sampler=s_ref,
                    step_rng=rng_ref,
                    phase=phase,
                    pos_mean=pm_r,
                    pos_std=ps_r,
                    max_points=100,
                    color_aug=False,
                    render_views_per_step=2,
                    prefetch_steps=0,
                )
            )
        assert len(steps_s) == len(steps_r) == 20
        for a, b in zip(steps_s, steps_r):
            assert a.recording_id == b.recording_id
            assert a.spec.ds_idx == b.spec.ds_idx
            assert a.sampled_view_indices == b.sampled_view_indices
            assert np.array_equal(a.prepared_points.xyz1_norm, b.prepared_points.xyz1_norm)
            assert np.array_equal(a.prepared_points.rgb1_signed, b.prepared_points.rgb1_signed)
            for va, vb in zip(a.selected_views, b.selected_views):
                assert np.array_equal(va.rgb01, vb.rgb01)
                assert np.array_equal(va.depth_m, vb.depth_m)
        assert ds_small.reader_pool_stats()["peak_open"] <= 4

    assert ds_small.reader_pool_stats()["current_open"] == 0

    # Concurrent threads under tight pool bound (max_open_readers=2) stay race-free
    with ObjectEpisodeDataset(eps[:8], max_open_readers=2) as ds_conc:
        ref_pts = [ds_conc.get_frame(i * 3)[0].xyz_model for i in range(8)]

        def _worker(idx: int) -> None:
            for step in range(16):
                ei = (idx + step) % 8
                pts, _, _ = ds_conc.get_frame(ei * 3)
                assert np.array_equal(pts.xyz_model, ref_pts[ei])

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_worker, range(4)))
        assert ds_conc.reader_pool_stats()["current_open"] <= 2

    # Episode list file parsing (plain list and TSV)
    plain = tmp_path / "list.txt"
    plain.write_text("\n".join(str(p) for p in eps[:3]) + "\n", encoding="utf-8")
    assert load_episode_paths_file(plain) == eps[:3]
    tsv = tmp_path / "list.tsv"
    tsv.write_text("recording_id\tpath\n" + "\n".join(f"rec_{i}\t{p.name}" for i, p in enumerate(eps[:3])) + "\n", encoding="utf-8")
    assert load_episode_paths_file(tsv) == eps[:3]


def test_segment_bounded_handle_pool_and_action_norm(tmp_path: Path) -> None:
    seg_dir = tmp_path / "segs"
    for i in range(10):
        _write_synthetic_segment(seg_dir / f"segment_{i:05d}.h5", num_frames=20, uuid=f"obj/ep_{i}", seed=50 + i)

    raw_ds = SegmentDataset(seg_dir, seq_len=11, train=False)
    ref_mean, ref_std = raw_ds.compute_action_norm_params()
    got_mean, got_std = compute_action_norm_from_segments(seg_dir, seq_len=11)
    assert np.array_equal(ref_mean, got_mean)
    assert np.array_equal(ref_std, got_std)

    with SeededSegmentDataset(seg_dir, seq_len=11, action_mean=got_mean, action_std=got_std, train=True, seed=1701, max_open_handles=3) as ds_s, \
         SeededSegmentDataset(seg_dir, seq_len=11, action_mean=got_mean, action_std=got_std, train=True, seed=1701, max_open_handles=64) as ds_r:
        for b in range(25):
            idx = (b * 11) % len(ds_s)
            key = (idx, 0, b, 0)
            a = ds_s[key]
            c = ds_r[key]
            assert torch.equal(a["z_seq"], c["z_seq"])
            assert torch.equal(a["actions"], c["actions"])
            assert a["draw_meta"] == c["draw_meta"]
        assert ds_s.peak_open_handles <= 3
        assert ds_s.handle_evictions > 0

    mon_s = MonitoredSegmentDataset(seg_dir, seq_len=11, action_mean=got_mean, action_std=got_std, train=True, seed=1701, max_open_handles=3)
    mon_r = MonitoredSegmentDataset(seg_dir, seq_len=11, action_mean=got_mean, action_std=got_std, train=True, seed=1701, max_open_handles=64)
    try:
        for b in range(25):
            idx = (b * 11) % len(mon_s)
            key = (idx, 0, b, 0)
            a = mon_s[key]
            c = mon_r[key]
            assert torch.equal(a["z_seq"], c["z_seq"])
            assert torch.equal(a["actions"], c["actions"])
            assert torch.equal(a["_draw_meta"], c["_draw_meta"])
        assert mon_s.peak_open_handles <= 3
        assert mon_s.handle_evictions > 0
        m_mean, m_std = mon_s.compute_action_norm_params()
        assert np.array_equal(m_mean, ref_mean)
        assert np.array_equal(m_std, ref_std)
    finally:
        mon_s.close()
        mon_r.close()


# ---------------------------------------------------------------------------
# 2. Codec --init-from, phase plans, learning rates, and --resume refusal
# ---------------------------------------------------------------------------


def test_codec_phase_plans_lrs_init_from_and_resume_refusal(tmp_path: Path) -> None:
    # Phase schedule semantics
    p_def = phase_schedule(0, phase_plan=PHASE_PLAN_DEFAULT)
    assert p_def.name == "phase_a_voxel" and not p_def.seed_active and not p_def.encoder_frozen
    p_joint = phase_schedule(0, phase_plan=PHASE_PLAN_JOINT_ONLY)
    assert p_joint.name == "phase_c_joint" and p_joint.seed_active and not p_joint.vae_frozen and not p_joint.encoder_frozen
    assert p_joint.particle_weight == pytest.approx(0.3)
    p_fenc = phase_schedule(0, phase_plan=PHASE_PLAN_FROZEN_ENCODER)
    assert p_fenc.name == "phase_c_frozen_encoder" and p_fenc.seed_active and not p_fenc.vae_frozen and p_fenc.encoder_frozen
    assert p_fenc.particle_weight == pytest.approx(0.3)

    cfg = CodecConfig.from_workspace(DEFORM_LO, DEFORM_HI, decoder_levels=2, grid=(8, 8, 8))
    codec = build_object_codec(cfg, device="cpu")

    # apply_phase_freeze under frozen_encoder freezes encoder + sets eval(), keeps decoder & head trainable
    apply_phase_freeze(codec, p_fenc, train=True)
    assert all(not p.requires_grad for p in codec.vae.encoder.parameters())
    assert not codec.vae.encoder.training
    assert all(p.requires_grad for p in codec.vae.conv_decoder.parameters())
    assert all(p.requires_grad for p in codec.vae.decoder.parameters())
    assert all(p.requires_grad for p in codec.head.parameters())
    assert codec.vae.conv_decoder.training and codec.vae.decoder.training and codec.head.training

    # Optimizer param groups: default 1 group vs separate encoder/decoder/head LRs
    tcfg_default = TrainConfig()
    opt_def, sched_def = make_optimizer_and_scheduler(codec, tcfg_default)
    assert len(opt_def.param_groups) == 1
    assert opt_def.param_groups[0]["initial_lr"] == pytest.approx(2e-4)
    assert opt_def.param_groups[0]["lr"] == pytest.approx(1e-4)  # epoch 0 warmup=2 -> 0.5x
    sched_def.step()
    assert opt_def.param_groups[0]["lr"] == pytest.approx(2e-4)  # epoch 1 warmup=2 -> 1.0x

    tcfg_split = TrainConfig(lr=5e-5, min_lr=5e-5, warmup=0, encoder_lr=1e-5, decoder_lr=5e-5, head_lr=4e-5)
    opt_split, sched_split = make_optimizer_and_scheduler(codec, tcfg_split)
    assert len(opt_split.param_groups) == 3
    by_name = {g["name"]: g["lr"] for g in opt_split.param_groups}
    assert by_name == {"encoder": pytest.approx(1e-5), "decoder": pytest.approx(5e-5), "head": pytest.approx(4e-5)}
    sched_split.step()
    by_name_after = {g["name"]: g["lr"] for g in opt_split.param_groups}
    assert by_name_after == by_name  # constant LR with warmup=0 and min_lr==lr

    # Save parent checkpoint on Dataset A (4 frames)
    ep_a = _write_synthetic_episode(tmp_path / "ep_a.h5", recording_id="rec_a", num_frames=4, seed=1)
    ep_b_same_len = _write_synthetic_episode(tmp_path / "ep_b.h5", recording_id="rec_b", num_frames=4, seed=2)
    ep_c_diff_len = _write_synthetic_episode(tmp_path / "ep_c.h5", recording_id="rec_c", num_frames=6, seed=3)

    with ObjectEpisodeDataset([ep_a]) as ds_a, ObjectEpisodeDataset([ep_b_same_len]) as ds_b, ObjectEpisodeDataset([ep_c_diff_len]) as ds_c:
        parent_mean = np.array([0.21, -0.14, 0.08], dtype=np.float32)
        parent_std = np.array([0.11, 0.12, 0.09], dtype=np.float32)
        sampler_a = FramePassSampler(len(ds_a), seed=1701)
        sampler_a.next()
        ckpt_path = save_checkpoint(
            tmp_path / "parent.pth",
            codec,
            opt_def,
            make_optimizer_and_scheduler(codec, tcfg_default)[1],
            epoch=9,
            epoch_step=49,
            global_step=500,
            best_val_loss=1.23,
            pos_mean=parent_mean,
            pos_std=parent_std,
            train_cfg=tcfg_default,
            frame_sampler=sampler_a,
            dataset_identity=ds_a.dataset_identity(),
        )

        # --resume on same dataset succeeds
        c_res = build_object_codec(cfg, device="cpu")
        o_res, s_res = make_optimizer_and_scheduler(c_res, tcfg_default)
        fs_ok = FramePassSampler(len(ds_a), seed=1701)
        restored = load_training_checkpoint(
            ckpt_path, c_res, o_res, s_res, device="cpu", frame_sampler=fs_ok, expected_dataset_identity=ds_a.dataset_identity()
        )
        assert restored["global_step"] == 500
        assert fs_ok.cursor == 1

        # --resume on different dataset with SAME frame count MUST refuse clearly naming the differing file
        with pytest.raises(ValueError, match="ep_b.h5"):
            load_training_checkpoint(
                ckpt_path,
                c_res,
                o_res,
                s_res,
                device="cpu",
                frame_sampler=FramePassSampler(len(ds_b), seed=1701),
                expected_dataset_identity=ds_b.dataset_identity(),
            )

        # --resume on different dataset with DIFFERENT frame count MUST refuse clearly naming the differing file
        with pytest.raises(ValueError, match="ep_c.h5"):
            load_training_checkpoint(
                ckpt_path,
                c_res,
                o_res,
                s_res,
                device="cpu",
                frame_sampler=FramePassSampler(len(ds_c), seed=1701),
                expected_dataset_identity=ds_c.dataset_identity(),
            )

        # --init-from loads parent weights & stats with weights_only=True, fresh state
        c_init = build_object_codec(cfg, device="cpu")
        pm_got, ps_got, meta = load_init_weights_checkpoint(ckpt_path, c_init, device="cpu", rebind_workspace=False)
        assert np.array_equal(pm_got, parent_mean)
        assert np.array_equal(ps_got, parent_std)
        assert meta["workspace_rebound"] is False
        for k, v in codec.vae.state_dict().items():
            assert torch.equal(c_init.vae.state_dict()[k], v)

        # --init-from refuses different workspace unless rebind_workspace=True
        lab_cfg = CodecConfig.from_workspace(LAB_LO, LAB_HI, decoder_levels=2, grid=(8, 8, 8))
        c_lab = build_object_codec(lab_cfg, device="cpu")
        with pytest.raises(ValueError, match="--rebind-workspace"):
            load_init_weights_checkpoint(ckpt_path, c_lab, device="cpu", rebind_workspace=False)
        pm_lab, ps_lab, meta_lab = load_init_weights_checkpoint(ckpt_path, c_lab, device="cpu", rebind_workspace=True)
        assert meta_lab["workspace_rebound"] is True
        assert np.array_equal(pm_lab, parent_mean)
        assert np.array_equal(ps_lab, parent_std)
        assert np.allclose(c_lab.bounds_min.numpy(), LAB_LO, atol=1e-6)
        assert np.allclose(c_lab.bounds_max.numpy(), LAB_HI, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Cross-workspace transfer: same-cell synthetic object in Deform360 & Lab boxes
# ---------------------------------------------------------------------------


def test_cross_workspace_rebind_same_cell_synthetic_object(tmp_path: Path) -> None:
    # Build a synthetic object placed at exact fractional cell coordinates inside both boxes.
    # Choose fractional positions landing squarely inside known bottleneck/fine cells.
    cell_xyz = np.array(
        [
            [6.5, 10.5, 14.5],
            [7.5, 10.5, 14.5],
            [6.5, 11.5, 14.5],
            [7.5, 11.5, 15.5],
            [12.5, 18.5, 20.5],
        ],
        dtype=np.float32,
    )
    frac_u = cell_xyz / float(GRID)  # in (0, 1)^3

    ep_deform = _write_synthetic_episode(
        tmp_path / "deform_obj.h5",
        recording_id="deform_obj",
        source="deform360",
        num_frames=2,
        workspace_min=DEFORM_LO,
        workspace_max=DEFORM_HI,
        fractional_points=frac_u,
        seed=7,
    )
    ep_lab = _write_synthetic_episode(
        tmp_path / "lab_obj.h5",
        recording_id="lab_obj",
        source="inlab_robot",
        num_frames=2,
        workspace_min=LAB_LO,
        workspace_max=LAB_HI,
        fractional_points=frac_u,
        seed=7,
    )

    # Save parent codec checkpoint in Deform360 box with non-trivial parent pos_mean/pos_std.
    torch.manual_seed(42)
    parent_cfg = CodecConfig.from_workspace(DEFORM_LO, DEFORM_HI, decoder_levels=2, grid=(GRID, GRID, GRID))
    codec_deform = build_object_codec(parent_cfg, device="cpu").eval()
    parent_mean = np.array([0.23, -0.15, 0.09], dtype=np.float32)
    parent_std = np.array([0.13, 0.14, 0.10], dtype=np.float32)
    opt, sched = make_optimizer_and_scheduler(codec_deform, TrainConfig())
    ckpt_path = save_checkpoint(
        tmp_path / "deform_parent.pth",
        codec_deform,
        opt,
        sched,
        epoch=5,
        epoch_step=0,
        global_step=50,
        best_val_loss=0.5,
        pos_mean=parent_mean,
        pos_std=parent_std,
        train_cfg=TrainConfig(),
    )

    # 1. Rebind codec buffers and verify exact match to freshly built Lab-box codec buffers
    codec_lab, pm_lab, ps_lab, _ = load_object_codec_checkpoint(
        ckpt_path, device="cpu", workspace_min_m=LAB_LO, workspace_max_m=LAB_HI
    )
    assert np.array_equal(pm_lab, parent_mean)
    assert np.array_equal(ps_lab, parent_std)

    ref_lab = build_object_codec(
        CodecConfig.from_workspace(LAB_LO, LAB_HI, decoder_levels=2, grid=(GRID, GRID, GRID)), device="cpu"
    )
    assert np.allclose(codec_lab.bounds_min.numpy(), ref_lab.bounds_min.numpy(), atol=1e-6)
    assert np.allclose(codec_lab.bounds_max.numpy(), ref_lab.bounds_max.numpy(), atol=1e-6)
    assert np.allclose(codec_lab.spacing_fine.numpy(), ref_lab.spacing_fine.numpy(), atol=1e-6)
    assert np.allclose(codec_lab.vae.encoder.bounds_min.numpy(), ref_lab.vae.encoder.bounds_min.numpy(), atol=1e-6)
    assert np.allclose(codec_lab.vae.encoder.bounds_max.numpy(), ref_lab.vae.encoder.bounds_max.numpy(), atol=1e-6)
    assert np.allclose(codec_lab.vae.encoder.voxel_sizes.numpy(), ref_lab.vae.encoder.voxel_sizes.numpy(), atol=1e-6)
    assert np.allclose(codec_lab.vae.voxel_grid.spacing.numpy(), ref_lab.vae.voxel_grid.spacing.numpy(), atol=1e-6)
    assert np.allclose(codec_lab.vae.voxel_grid.centers.numpy(), ref_lab.vae.voxel_grid.centers.numpy(), atol=1e-6)

    # 2. Same-cell object maps to identical voxel indices in encoder & identical bottleneck occupancy
    pts_deform = DEFORM_LO + frac_u * (DEFORM_HI - DEFORM_LO)
    pts_lab = LAB_LO + frac_u * (LAB_HI - LAB_LO)
    occ_deform = rasterize_bottleneck_occ(pts_deform, DEFORM_LO, DEFORM_HI, (GRID, GRID, GRID))
    occ_lab = rasterize_bottleneck_occ(pts_lab, LAB_LO, LAB_HI, (GRID, GRID, GRID))
    assert np.array_equal(occ_deform, occ_lab)
    assert int(occ_lab.sum()) == len(cell_xyz)

    feats = torch.zeros((len(frac_u), 6), dtype=torch.float32)
    sp_d = codec_deform.vae.encoder.voxelize(torch.from_numpy(pts_deform), feats, batch_size=1)
    sp_l = codec_lab.vae.encoder.voxelize(torch.from_numpy(pts_lab), feats, batch_size=1)
    assert torch.equal(sp_d.indices, sp_l.indices)
    mask_d = codec_deform.vae.encoder._compute_bottleneck_occ_mask(torch.from_numpy(pts_deform), batch_size=1)
    mask_l = codec_lab.vae.encoder._compute_bottleneck_occ_mask(torch.from_numpy(pts_lab), batch_size=1)
    assert torch.equal(mask_d, mask_l)

    # 3. Decoding the same latent & fine seeds maps Gaussians to the exact same cell-space coordinates in both boxes
    z_fixed = torch.randn((1, 8, GRID, GRID, GRID), dtype=torch.float32)
    seeds = torch.tensor([[0, 28, 20, 12], [0, 30, 22, 14]], dtype=torch.long)
    dec_d = decode_object(codec_deform, z_fixed, seed_indices=seeds, apply_filter=False, device="cpu")
    dec_l = decode_object(codec_lab, z_fixed, seed_indices=seeds, apply_filter=False, device="cpu")
    cell_coords_d = (dec_d["xyz"] - codec_deform.bounds_min) / codec_deform.spacing_fine
    cell_coords_l = (dec_l["xyz"] - codec_lab.bounds_min) / codec_lab.spacing_fine
    assert torch.allclose(cell_coords_d, cell_coords_l, atol=1e-5)
    occ_cell_d = (dec_d["occupied_xyz"] - codec_deform.bounds_min) / codec_deform.spacing_fine
    occ_cell_l = (dec_l["occupied_xyz"] - codec_lab.bounds_min) / codec_lab.spacing_fine
    assert torch.allclose(occ_cell_d, occ_cell_l, atol=1e-5)

    # 4. export_latents refuses Lab episode by default (checked before any spconv/GPU call)
    codec_unrebound, pm_p, ps_p, _ = load_object_codec_checkpoint(ckpt_path, device="cpu")
    with pytest.raises(EpisodeAccessError, match="disagrees with file workspace"):
        export_episode_latents(
            ep_lab, tmp_path / "refused.h5", codec_unrebound, pm_p, ps_p, device="cpu", rebind_workspace=False
        )
    with pytest.raises(EpisodeAccessError, match="disagrees with file workspace"):
        export_latents_main(["--episodes", str(ep_lab), "--ckpt", str(ckpt_path), "--out-dir", str(tmp_path / "cli_refused"), "--device", "cpu"])

    # 5. Motion model (SpatialCoarse): bind to Lab box while keeping parent action_mean/action_std
    dyn_deform = SpatialCoarse(width=16)
    p_amean = np.linspace(-0.2, 0.2, ACTION_DIM, dtype=np.float32)
    p_astd = np.linspace(0.5, 1.5, ACTION_DIM, dtype=np.float32)
    p_amean[-1], p_astd[-1] = 0.0, 1.0
    dyn_deform.set_action_norm(p_amean, p_astd)
    dyn_ckpt = tmp_path / "dyn_parent.pth"
    torch.save(
        {
            "model_state_dict": dyn_deform.state_dict(),
            "action_mean": p_amean,
            "action_std": p_astd,
            "epoch": 10,
            "args": {"width": 16},
        },
        dyn_ckpt,
    )

    dyn_lab, am_lab, as_lab = load_frozen_dynamics(
        dyn_ckpt, workspace_min_m=LAB_LO, workspace_max_m=LAB_HI, device="cpu"
    )
    assert np.array_equal(am_lab, p_amean)
    assert np.array_equal(as_lab, p_astd)
    spec = LabWorkspaceSpec(tuple(LAB_LO.tolist()), tuple(LAB_HI.tolist()))
    verify_lab_workspace_binding(dyn_lab, spec, encoder_bounds=(LAB_LO, LAB_HI), test_cell_xyz=(6, 10, 14))

    # Same cell (6, 10, 14) in Box 1 and Box 2 produces identical spatial_action heatmaps & gripper_region
    cx, cy, cz = 6, 10, 14
    p_cell_d = DEFORM_LO + (np.array([cx, cy, cz], dtype=np.float32) + 0.5) * ((DEFORM_HI - DEFORM_LO) / float(GRID))
    p_cell_l = LAB_LO + (np.array([cx, cy, cz], dtype=np.float32) + 0.5) * ((LAB_HI - LAB_LO) / float(GRID))
    raw_d = np.zeros((1, ACTION_DIM), dtype=np.float32)
    raw_l = np.zeros((1, ACTION_DIM), dtype=np.float32)
    raw_d[0, 0:3], raw_d[0, 9], raw_d[0, 20], raw_d[0, 22] = p_cell_d, 0.05, 1.0, 1.0
    raw_l[0, 0:3], raw_l[0, 9], raw_l[0, 20], raw_l[0, 22] = p_cell_l, 0.05, 1.0, 1.0
    na_d = torch.from_numpy((raw_d - p_amean) / p_astd)
    na_l = torch.from_numpy((raw_l - p_amean) / p_astd)
    assert torch.allclose(dyn_deform.spatial_action(na_d), dyn_lab.spatial_action(na_l), atol=1e-5)
    assert torch.equal(dyn_deform.gripper_region(na_d), dyn_lab.gripper_region(na_l))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for spconv latent export")
def test_cross_workspace_export_latents_gpu(tmp_path: Path) -> None:
    cell_xyz = np.array(
        [[6.5, 10.5, 14.5], [7.5, 10.5, 14.5], [6.5, 11.5, 14.5], [7.5, 11.5, 15.5], [12.5, 18.5, 20.5]],
        dtype=np.float32,
    )
    frac_u = cell_xyz / float(GRID)
    ep_deform = _write_synthetic_episode(
        tmp_path / "deform_obj.h5",
        recording_id="deform_obj",
        source="deform360",
        num_frames=2,
        workspace_min=DEFORM_LO,
        workspace_max=DEFORM_HI,
        fractional_points=frac_u,
        seed=7,
    )
    ep_lab = _write_synthetic_episode(
        tmp_path / "lab_obj.h5",
        recording_id="lab_obj",
        source="inlab_robot",
        num_frames=2,
        workspace_min=LAB_LO,
        workspace_max=LAB_HI,
        fractional_points=frac_u,
        seed=7,
    )
    torch.manual_seed(42)
    parent_cfg = CodecConfig.from_workspace(DEFORM_LO, DEFORM_HI, decoder_levels=2, grid=(GRID, GRID, GRID))
    codec_deform = build_object_codec(parent_cfg, device="cuda").eval()
    parent_mean = np.array([0.23, -0.15, 0.09], dtype=np.float32)
    parent_std = np.array([0.13, 0.14, 0.10], dtype=np.float32)
    opt, sched = make_optimizer_and_scheduler(codec_deform, TrainConfig())
    ckpt_path = save_checkpoint(
        tmp_path / "deform_parent.pth",
        codec_deform,
        opt,
        sched,
        epoch=5,
        epoch_step=0,
        global_step=50,
        best_val_loss=0.5,
        pos_mean=parent_mean,
        pos_std=parent_std,
        train_cfg=TrainConfig(),
    )

    codec_unrebound, pm_p, ps_p, _ = load_object_codec_checkpoint(ckpt_path, device="cuda")
    out_deform_lat = tmp_path / "deform_lat.h5"
    out_lab_lat = tmp_path / "lab_lat.h5"
    export_episode_latents(ep_deform, out_deform_lat, codec_deform, pm_p, ps_p, device="cuda", rebind_workspace=False)
    res_lab = export_episode_latents(ep_lab, out_lab_lat, codec_unrebound, pm_p, ps_p, device="cuda", rebind_workspace=True)
    assert res_lab["workspace_rebound"] is True
    assert np.allclose(res_lab["pos_mean"], parent_mean)
    assert np.allclose(res_lab["pos_std"], parent_std)
    with h5py.File(out_deform_lat, "r") as fd, h5py.File(out_lab_lat, "r") as fl:
        assert np.array_equal(fd["obj_occ"][:], fl["obj_occ"][:])
        assert bool(fl.attrs["workspace_rebound"]) is True
        assert np.allclose(fl.attrs["workspace_min_m"], LAB_LO)
        assert np.allclose(fl.attrs["workspace_max_m"], LAB_HI)
        assert np.allclose(fl.attrs["pos_mean"], parent_mean)
        assert np.allclose(fl.attrs["pos_std"], parent_std)

    rc = export_latents_main(
        ["--episodes", str(ep_lab), "--ckpt", str(ckpt_path), "--out-dir", str(tmp_path / "cli_rebound"), "--rebind-workspace", "--device", "cuda"]
    )
    assert rc == 0


# ---------------------------------------------------------------------------
# 3. Dynamics wrapper unit checks (CPU) + GPU integration checks (codec & dynamics)
# ---------------------------------------------------------------------------


def test_dynamics_init_and_dataset_identity_refusal_cpu(tmp_path: Path) -> None:
    seg_a = tmp_path / "seg_a"
    seg_b = tmp_path / "seg_b"
    _write_synthetic_segment(seg_a / "segment_00000.h5", num_frames=20, uuid="obj_a/ep_0", seed=1)
    _write_synthetic_segment(seg_b / "segment_00000.h5", num_frames=20, uuid="obj_b/ep_0", seed=2)

    id_a = compute_segment_dataset_identity(seg_a, seq_len=11)
    id_b = compute_segment_dataset_identity(seg_b, seq_len=11)
    assert id_a["num_starts"] == id_b["num_starts"]
    assert id_a["manifest_sha256"] != id_b["manifest_sha256"]

    # load_parent_dynamics_init checks width & workspace rebind requirement
    model = SpatialCoarse(width=16)
    amean = np.full(ACTION_DIM, 0.1, dtype=np.float32)
    astd = np.full(ACTION_DIM, 0.5, dtype=np.float32)
    amean[-1], astd[-1] = 0.0, 1.0
    model.set_action_norm(amean, astd)
    ckpt = tmp_path / "p_dyn.pth"
    torch.save({"model_state_dict": model.state_dict(), "action_mean": amean, "action_std": astd, "epoch": 3}, ckpt)

    with pytest.raises(ValueError, match="width mismatch"):
        load_parent_dynamics_init(ckpt, expected_width=32)
    with pytest.raises(ValueError, match="--rebind-workspace"):
        load_parent_dynamics_init(ckpt, expected_width=16, workspace_min_m=LAB_LO, workspace_max_m=LAB_HI, rebind_workspace=False)
    info = load_parent_dynamics_init(ckpt, expected_width=16, workspace_min_m=LAB_LO, workspace_max_m=LAB_HI, rebind_workspace=True)
    assert info["workspace_rebound"] is True
    assert np.array_equal(info["action_mean"], amean)
    assert np.array_equal(info["action_std"], astd)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for codec & dynamics GPU integration test")
def test_codec_init_from_frozen_encoder_and_joint_only_gpu(tmp_path: Path) -> None:
    ep_parent = _write_synthetic_episode(tmp_path / "ep_parent.h5", recording_id="parent_rec", num_frames=4, seed=10)
    ep_adapt = _write_synthetic_episode(tmp_path / "ep_adapt.h5", recording_id="adapt_rec", num_frames=4, seed=20)
    cfg = CodecConfig.from_workspace(DEFORM_LO, DEFORM_HI, decoder_levels=2, grid=(8, 8, 8))

    # Build and save a parent checkpoint with distinct parent position stats
    torch.manual_seed(1701)
    parent_codec = build_object_codec(cfg, device="cuda")
    parent_mean = np.array([0.25, -0.10, 0.05], dtype=np.float32)
    parent_std = np.array([0.12, 0.13, 0.08], dtype=np.float32)
    p_opt, p_sched = make_optimizer_and_scheduler(parent_codec, TrainConfig())
    with ObjectEpisodeDataset([ep_parent]) as ds_p:
        parent_ckpt = save_checkpoint(
            tmp_path / "parent_codec.pth",
            parent_codec,
            p_opt,
            p_sched,
            epoch=19,
            epoch_step=499,
            global_step=10000,
            best_val_loss=0.8,
            pos_mean=parent_mean,
            pos_std=parent_std,
            train_cfg=TrainConfig(),
            dataset_identity=ds_p.dataset_identity(),
        )
    enc_params_before = {k: v.detach().cpu().clone() for k, v in parent_codec.vae.encoder.named_parameters()}
    enc_buffers_before = {k: v.detach().cpu().clone() for k, v in parent_codec.vae.encoder.named_buffers()}
    dec_params_before = {k: v.detach().cpu().clone() for k, v in parent_codec.vae.decoder.named_parameters()}
    head_params_before = {k: v.detach().cpu().clone() for k, v in parent_codec.head.named_parameters()}

    # 1. --resume on different episode MUST fail naming the differing file
    with pytest.raises(ValueError, match="ep_adapt.h5"):
        train_loop(
            [ep_adapt],
            [ep_adapt],
            tmp_path / "bad_resume",
            codec_cfg=cfg,
            train_cfg=TrainConfig(n_epochs=21, iters=2, val_iters=1, val_interval=10),
            device="cuda",
            resume_path=parent_ckpt,
        )

    # 2. Recipe A: --init-from with frozen_encoder, constant LR 5e-5, no warmup
    out_a = tmp_path / "adapt_a"
    ckpt_a = train_loop(
        [ep_adapt],
        [ep_adapt],
        out_a,
        codec_cfg=cfg,
        train_cfg=TrainConfig(
            n_epochs=1,
            iters=3,
            val_iters=1,
            val_interval=1,
            save_interval=1,
            checkpoint_every_updates=10,
            phase_plan=PHASE_PLAN_FROZEN_ENCODER,
            lr=5e-5,
            min_lr=5e-5,
            warmup=0,
            render_views_per_step=2,
            seed=1701,
        ),
        device="cuda",
        init_from_path=parent_ckpt,
    )
    norm_a = np.load(out_a / "norm_params.npz")
    assert np.array_equal(norm_a["pos_mean"], parent_mean)
    assert np.array_equal(norm_a["pos_std"], parent_std)
    codec_a, pm_a, ps_a, raw_a = load_object_codec_checkpoint(ckpt_a, device="cpu")
    assert raw_a["epoch"] == 0 and raw_a["global_step"] == 3
    assert np.array_equal(pm_a, parent_mean) and np.array_equal(ps_a, parent_std)
    # Encoder parameters and buffers MUST stay bit-identical
    for k, v in codec_a.vae.encoder.named_parameters():
        assert torch.equal(v, enc_params_before[k]), f"frozen_encoder mutated encoder param {k}"
    for k, v in codec_a.vae.encoder.named_buffers():
        assert torch.equal(v, enc_buffers_before[k]), f"frozen_encoder mutated encoder buffer {k}"
    # Decoder & head MUST have updated
    assert any(not torch.equal(v, dec_params_before[k]) for k, v in codec_a.vae.decoder.named_parameters())
    assert any(not torch.equal(v, head_params_before[k]) for k, v in codec_a.head.named_parameters())

    # 3. Recipe B: --init-from with joint_only and separate encoder_lr=1e-5, lr=5e-5
    out_b = tmp_path / "adapt_b"
    ckpt_b = train_loop(
        [ep_adapt],
        [ep_adapt],
        out_b,
        codec_cfg=cfg,
        train_cfg=TrainConfig(
            n_epochs=1,
            iters=3,
            val_iters=1,
            val_interval=1,
            save_interval=1,
            checkpoint_every_updates=10,
            phase_plan=PHASE_PLAN_JOINT_ONLY,
            lr=5e-5,
            min_lr=5e-5,
            encoder_lr=1e-5,
            warmup=0,
            render_views_per_step=2,
            seed=1701,
        ),
        device="cuda",
        init_from_path=parent_ckpt,
    )
    codec_b, pm_b, ps_b, raw_b = load_object_codec_checkpoint(ckpt_b, device="cpu")
    assert raw_b["epoch"] == 0 and raw_b["global_step"] == 3
    assert np.array_equal(pm_b, parent_mean) and np.array_equal(ps_b, parent_std)
    assert any(not torch.equal(v, enc_params_before[k]) for k, v in codec_b.vae.encoder.named_parameters())
    first_upd = json.loads((out_b / "updates.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first_upd["group_lrs"]["encoder"] == pytest.approx(1e-5)
    assert first_upd["group_lrs"]["decoder"] == pytest.approx(5e-5)
    assert first_upd["group_lrs"]["head"] == pytest.approx(5e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for dynamics wrapper GPU integration test")
def test_dynamics_wrapper_init_from_checkpoints_rebind_and_resume_gpu(tmp_path: Path) -> None:
    seg_parent = tmp_path / "seg_parent"
    seg_clip = tmp_path / "seg_clip"
    _write_synthetic_segment(seg_parent / "segment_00000.h5", num_frames=24, uuid="parent/ep_0", action_offset=0.0, seed=11)
    _write_synthetic_segment(seg_clip / "segment_00000.h5", num_frames=24, uuid="clip/ep_0", action_offset=0.08, seed=22)

    # 1. Train tiny parent model (2 epochs x 3 iters)
    out_parent = tmp_path / "dyn_parent"
    res_p = run_monitored_dynamics_training(
        latent_dir=seg_parent,
        val_latent_dir=seg_parent,
        out_dir=out_parent,
        width=16,
        lr=6e-5,
        min_lr=1e-5,
        batch_size=2,
        iters=3,
        val_iters=1,
        num_workers=0,
        save_interval=1,
        ar_schedule=[1, 2],
        ar_schedule_epochs=[1, 2],
        seed=1701,
    )
    assert res_p["global_step"] == 6
    p_norm = np.load(out_parent / "action_norm_params.npz")
    p_mean, p_std = p_norm["action_mean"], p_norm["action_std"]
    clip_mean, clip_std = compute_action_norm_from_segments(seg_clip, seq_len=11)
    assert not np.allclose(p_mean[:3], clip_mean[:3], atol=1e-3)

    # 2. --resume on different segment dir MUST refuse naming the differing file
    with pytest.raises(ValueError, match="segment_00000.h5"):
        run_monitored_dynamics_training(
            latent_dir=seg_clip,
            val_latent_dir=seg_clip,
            out_dir=tmp_path / "dyn_bad_resume",
            width=16,
            batch_size=2,
            iters=3,
            val_iters=1,
            num_workers=0,
            ar_schedule=[1, 2],
            ar_schedule_epochs=[1, 3],
            resume=out_parent / "checkpoints" / "last_valid.pth",
            seed=1701,
        )

    # 3. --init-from adaptation on single clip: fixed_ar=5, parent stats kept, update checkpoints at 2, 5, 8, rebound to Lab box
    out_adapt = tmp_path / "dyn_adapt"
    res_a = run_monitored_dynamics_training(
        latent_dir=seg_clip,
        val_latent_dir=seg_clip,
        out_dir=out_adapt,
        width=16,
        lr=1e-5,
        min_lr=1e-6,
        batch_size=2,
        iters=4,
        val_iters=1,
        num_workers=0,
        save_interval=2,
        fixed_ar=5,
        n_epochs=2,
        seed=1701,
        init_from=out_parent / "checkpoints" / "last_valid.pth",
        workspace_min_m=LAB_LO,
        workspace_max_m=LAB_HI,
        rebind_workspace=True,
        checkpoint_updates=[2, 5, 8],
    )
    assert res_a["global_step"] == 8
    # Parent action stats preserved strictly (never recomputed from clip)
    a_norm = np.load(out_adapt / "action_norm_params.npz")
    assert np.array_equal(a_norm["action_mean"], p_mean)
    assert np.array_equal(a_norm["action_std"], p_std)

    # Update-count checkpoints (including mid-epoch 2 and 5) exist as single atomic files & load with weights_only=True
    for upd in (2, 5, 8):
        u_path = out_adapt / "checkpoints" / f"update_{upd:06d}.pth"
        assert u_path.is_file()
        assert not u_path.with_suffix(".restart_state.pt").exists()
        ck = restricted_load_dynamics_checkpoint(u_path)
        assert ck["global_step"] == upd
        assert ck["restart_state"]["global_step"] == upd
        assert np.array_equal(ck["action_mean"], p_mean)
        assert np.array_equal(ck["action_std"], p_std)
        assert np.allclose(ck["model_state_dict"]["lo"].numpy(), LAB_LO, atol=1e-5)
        assert np.allclose(ck["model_state_dict"]["vs"].numpy(), (LAB_HI - LAB_LO) / float(GRID), atol=1e-5)

    # Draw, noise, rng, updates, curve logs recorded with max_ar=5 and fresh lr=1e-5 at step 1
    upd_lines = (out_adapt / "updates.tsv").read_text(encoding="utf-8").splitlines()
    assert len(upd_lines) == 1 + 8
    first_cols = upd_lines[1].split("\t")
    assert int(first_cols[0]) == 1 and int(first_cols[3]) == 5 and float(first_cols[9]) == pytest.approx(1e-5, rel=1e-5)
    draw_lines = (out_adapt / "draws.tsv").read_text(encoding="utf-8").splitlines()
    assert len(draw_lines) == 1 + 8 * 2
    noise_lines = (out_adapt / "noise_draws.tsv").read_text(encoding="utf-8").splitlines()
    assert len(noise_lines) == 1 + 8 * 6  # 1 + max_ar = 6 per update
    curve_lines = (out_adapt / "curve.tsv").read_text(encoding="utf-8").splitlines()
    assert len(curve_lines) == 1 + 2

    # 4. --resume on the SAME segment dir continues cleanly for 1 more epoch
    res_cont = run_monitored_dynamics_training(
        latent_dir=seg_clip,
        val_latent_dir=seg_clip,
        out_dir=out_adapt,
        width=16,
        lr=1e-5,
        min_lr=1e-6,
        batch_size=2,
        iters=4,
        val_iters=1,
        num_workers=0,
        save_interval=1,
        fixed_ar=5,
        n_epochs=3,
        seed=1701,
        resume="auto",
        workspace_min_m=LAB_LO,
        workspace_max_m=LAB_HI,
    )
    assert res_cont["global_step"] == 12


# ---------------------------------------------------------------------------
# 5. Audit R1 reproductions (M1, M2, M3, and true-history workspace guard)
# ---------------------------------------------------------------------------


def test_audit_m1_same_labels_different_files_refused_and_manifest_fast_path(tmp_path: Path) -> None:
    # Codec M1 reproduction: two episodes with IDENTICAL recording_id and frame indices,
    # differing only in actual HDF5 file contents (like WAFT vs ZED depth products for 185424).
    ep_waft = _write_synthetic_episode(tmp_path / "waft" / "episode.h5", recording_id="185424", num_frames=4, seed=101)
    ep_zed = _write_synthetic_episode(tmp_path / "zed" / "episode.h5", recording_id="185424", num_frames=4, seed=202)
    with ObjectEpisodeDataset([ep_waft]) as ds_w, ObjectEpisodeDataset([ep_zed]) as ds_z:
        id_w = ds_w.dataset_identity()
        id_z = ds_z.dataset_identity()
        assert id_w["frame_list_sha256"] == id_z["frame_list_sha256"]
        assert id_w["input_files_sha256"] != id_z["input_files_sha256"]
        assert id_w["input_files"][0]["source"] == "file_sha256"

    cfg = CodecConfig.from_workspace(DEFORM_LO, DEFORM_HI, decoder_levels=2, grid=(4, 4, 4))
    codec = build_object_codec(cfg, device="cpu")
    tcfg = TrainConfig(n_epochs=10, iters=2)
    opt, sched = make_optimizer_and_scheduler(codec, tcfg)
    ckpt = save_checkpoint(
        tmp_path / "waft.pth",
        codec,
        opt,
        sched,
        epoch=1,
        epoch_step=1,
        global_step=4,
        best_val_loss=0.5,
        pos_mean=np.array([0.2, -0.1, 0.05], dtype=np.float32),
        pos_std=np.array([0.1, 0.1, 0.1], dtype=np.float32),
        train_cfg=tcfg,
        dataset_identity=id_w,
    )
    with pytest.raises(ValueError, match="zed/episode.h5"):
        load_training_checkpoint(ckpt, codec, opt, sched, device="cpu", expected_dataset_identity=id_z)

    # Manifest fast path: uses precomputed TSV sha256 bound strictly to resolved full path,
    # checks byte size, spot-checks real SHA-256, and refuses tampered or wrong-folder manifests.
    import hashlib
    from unittest.mock import patch
    from baseline import train_codec as tc_mod, train_dynamics as td_mod

    real_waft_sha = hashlib.sha256(ep_waft.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.tsv"
    manifest.write_text(
        f"path\tbytes\tsha256\n{ep_waft}\t{ep_waft.stat().st_size}\t{real_waft_sha}\n",
        encoding="utf-8",
    )
    paths_m, digests_m = load_episode_paths_and_digests(manifest)
    with ObjectEpisodeDataset(paths_m, manifest_digests=digests_m) as ds_m:
        id_m = ds_m.dataset_identity()
        assert id_m["input_files"][0]["source"] == "manifest"
        assert id_m["input_files"][0]["sha256"] == real_waft_sha

    # Wrong-folder manifest (waft manifest supplied for zed episode with identical basename):
    # MUST NOT match by basename; zed is hashed directly and refused against waft checkpoint.
    with ObjectEpisodeDataset([ep_zed], manifest_digests=digests_m) as ds_wrong_m:
        id_wrong_m = ds_wrong_m.dataset_identity()
        assert id_wrong_m["input_files"][0]["source"] == "file_sha256"
        assert id_wrong_m["input_files"][0]["sha256"] != real_waft_sha

    # Tampered manifest digest on matching path + size MUST be refused by real-digest check.
    tampered_manifest = tmp_path / "tampered_manifest.tsv"
    tampered_manifest.write_text(
        f"path\tbytes\tsha256\n{ep_waft}\t{ep_waft.stat().st_size}\t{'a' * 64}\n",
        encoding="utf-8",
    )
    paths_t, digests_t = load_episode_paths_and_digests(tampered_manifest)
    with ObjectEpisodeDataset(paths_t, manifest_digests=digests_t) as ds_t:
        with pytest.raises(ValueError, match="manifest SHA-256 mismatch"):
            ds_t.dataset_identity()

    bad_manifest = tmp_path / "bad_manifest.tsv"
    bad_manifest.write_text(
        f"path\tbytes\tsha256\n{ep_waft}\t{ep_waft.stat().st_size + 1}\t{real_waft_sha}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="byte size mismatch"):
        load_episode_paths_and_digests(bad_manifest)

    # Spot-check vs fine-tuning full-verify count test (20 episodes): fresh start hashes only 8,
    # while fine-tuning --resume (<= 32 files) verifies all 20.
    many_ep_dir = tmp_path / "many_eps"
    many_ep_dir.mkdir()
    many_ep_paths: list[Path] = []
    many_ep_digests: dict[Path, str] = {}
    many_ep_sizes: dict[Path, int] = {}
    for i in range(20):
        lp = many_ep_dir / f"ep_{i:02d}.h5"
        lp.symlink_to(ep_waft)
        many_ep_paths.append(lp)
        many_ep_digests[lp] = real_waft_sha
        many_ep_sizes[lp] = ep_waft.stat().st_size
    orig_codec_sha = tc_mod._sha256_file
    codec_hash_calls: list[Path] = []

    def spy_codec_sha(p: Path) -> str:
        codec_hash_calls.append(Path(p))
        return orig_codec_sha(p)

    with patch.object(tc_mod, "_sha256_file", spy_codec_sha):
        with ObjectEpisodeDataset(many_ep_paths, manifest_digests=many_ep_digests, manifest_sizes=many_ep_sizes) as ds20:
            id_fresh = ds20.dataset_identity(is_resume=False)
            assert len(codec_hash_calls) == tc_mod.MANIFEST_SPOT_CHECK_COUNT
            assert all(r["source"] == "manifest" for r in id_fresh["input_files"])
            codec_hash_calls.clear()
            id_res = ds20.dataset_identity(is_resume=True)
            assert len(codec_hash_calls) == 20
            assert id_res["input_files_sha256"] == id_fresh["input_files_sha256"]

    # Verify train_loop exposes train_manifest_digests & train_manifest_sizes for direct callers (GRASP worker).
    import inspect
    tl_params = inspect.signature(train_loop).parameters
    assert "train_manifest_digests" in tl_params
    assert "train_manifest_sizes" in tl_params

    # Motion M1 reproduction: two segment directories with IDENTICAL filename, uuid, num_frames,
    # and byte count, but different latents (two different encoders for the same interaction).
    seg_enc1 = tmp_path / "seg_enc1"
    seg_enc2 = tmp_path / "seg_enc2"
    _write_synthetic_segment(seg_enc1 / "segment_00000.h5", num_frames=24, uuid="001-rope/episode_3", seed=1)
    _write_synthetic_segment(seg_enc2 / "segment_00000.h5", num_frames=24, uuid="001-rope/episode_3", seed=2)
    id_s1 = compute_segment_dataset_identity(seg_enc1, seq_len=11)
    id_s2 = compute_segment_dataset_identity(seg_enc2, seq_len=11)
    assert id_s1["manifest_sha256"] == id_s2["manifest_sha256"]
    assert id_s1["input_files_sha256"] != id_s2["input_files_sha256"]
    with pytest.raises(ValueError, match="segment_00000.h5"):
        _check_dataset_identity_match(id_s1, id_s2, ckpt_path=tmp_path / "parent.pth")

    # Segment manifest fast path via outputs.tsv uses real manifest digest bound strictly to resolved full path
    s_file = seg_enc1 / "segment_00000.h5"
    real_s1_sha = hashlib.sha256(s_file.read_bytes()).hexdigest()
    (seg_enc1 / "outputs.tsv").write_text(
        f"path\trole\trecording_id\tbytes\tsha256\nsegment_00000.h5\tdevelopment_train\t001-rope/episode_3\t{s_file.stat().st_size}\t{real_s1_sha}\n",
        encoding="utf-8",
    )
    id_s1_m = compute_segment_dataset_identity(seg_enc1, seq_len=11)
    assert id_s1_m["input_files"][0]["source"] == "manifest"
    assert id_s1_m["input_files"][0]["sha256"] == real_s1_sha

    # Audit Round 2 M1 reproduction: passing seg_enc1's manifest (relative OR absolute path) for seg_enc2
    # MUST NOT match by basename; seg_enc2 is hashed directly and refused against id_s1_m!
    id_s2_with_wrong_rel_manifest = compute_segment_dataset_identity(
        seg_enc2, seq_len=11, manifest_tsv=seg_enc1 / "outputs.tsv", is_resume=True
    )
    assert id_s2_with_wrong_rel_manifest["input_files"][0]["source"] == "file_sha256"
    with pytest.raises(ValueError, match="seg_enc2/segment_00000.h5"):
        _check_dataset_identity_match(id_s1_m, id_s2_with_wrong_rel_manifest, ckpt_path=tmp_path / "parent.pth")

    abs_manifest = tmp_path / "seg_enc1_abs.tsv"
    abs_manifest.write_text(
        f"path\tbytes\tsha256\n{s_file.resolve()}\t{s_file.stat().st_size}\t{real_s1_sha}\n",
        encoding="utf-8",
    )
    id_s2_with_wrong_abs_manifest = compute_segment_dataset_identity(
        seg_enc2, seq_len=11, manifest_tsv=abs_manifest, is_resume=True
    )
    assert id_s2_with_wrong_abs_manifest["input_files"][0]["source"] == "file_sha256"
    with pytest.raises(ValueError, match="seg_enc2/segment_00000.h5"):
        _check_dataset_identity_match(id_s1_m, id_s2_with_wrong_abs_manifest, ckpt_path=tmp_path / "parent.pth")

    # Tampered manifest on matching segment path MUST be refused
    bad_seg_manifest = tmp_path / "bad_seg.tsv"
    bad_seg_manifest.write_text(
        f"path\tbytes\tsha256\n{s_file.resolve()}\t{s_file.stat().st_size}\t{'b' * 64}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="manifest SHA-256 mismatch"):
        compute_segment_dataset_identity(seg_enc1, seq_len=11, manifest_tsv=bad_seg_manifest)

    # Motion spot-check vs fine-tuning full-verify count test (20 segments)
    many_seg_dir = tmp_path / "many_segs"
    many_seg_dir.mkdir()
    seg_lines = ["path\tbytes\tsha256"]
    for i in range(20):
        sp = many_seg_dir / f"segment_{i:05d}.h5"
        sp.symlink_to(s_file)
        seg_lines.append(f"{sp.resolve()}\t{s_file.stat().st_size}\t{real_s1_sha}")
    (many_seg_dir / "outputs.tsv").write_text("\n".join(seg_lines) + "\n", encoding="utf-8")
    orig_dyn_sha = td_mod._sha256_file
    dyn_hash_calls: list[Path] = []

    def spy_dyn_sha(p: Path) -> str:
        dyn_hash_calls.append(Path(p))
        return orig_dyn_sha(p)

    with patch.object(td_mod, "_sha256_file", spy_dyn_sha):
        id_dyn_fresh = compute_segment_dataset_identity(many_seg_dir, seq_len=11, is_resume=False)
        assert len(dyn_hash_calls) == td_mod.MANIFEST_SPOT_CHECK_COUNT
        assert all(r["source"] == "manifest" for r in id_dyn_fresh["input_files"])
        dyn_hash_calls.clear()
        id_dyn_res = compute_segment_dataset_identity(many_seg_dir, seq_len=11, is_resume=True)
        assert len(dyn_hash_calls) == 20
        assert id_dyn_res["input_files_sha256"] == id_dyn_fresh["input_files_sha256"]


def test_audit_m2_and_m3_dynamics_resume_fresh_dir_and_atomic_pair_cpu(tmp_path: Path) -> None:
    """Reproduce auditor M2 (fresh-dir resume action stats) and M3 (torn rolling pair) on CPU."""
    import csv
    import inspect
    from unittest.mock import patch
    from deform360 import train as upstream

    seg_dir = tmp_path / "segs"
    _write_synthetic_segment(seg_dir / "segment_00000.h5", num_frames=24, uuid="001-rope/episode_3", action_offset=0.05, seed=7)

    parent = tmp_path / "parent.pth"
    amean = np.linspace(-0.40, 0.70, ACTION_DIM).astype(np.float32)
    astd = np.linspace(0.30, 1.30, ACTION_DIM).astype(np.float32)
    amean[-1], astd[-1] = 0.0, 1.0
    m = SpatialCoarse(8)
    m.set_action_norm(amean, astd)
    torch.save({"model_state_dict": m.state_dict(), "action_mean": amean, "action_std": astd, "epoch": 10}, parent)

    def light_forward(self, z, act, noise, anchor, anchor_act):
        return z[:, 4] * 0.98 + anchor[:, 0] * 0.02 + self.out.weight.mean() + noise[:, :5].mean() * 0.01

    import types
    orig_main = upstream.main
    src = inspect.getsource(orig_main)
    assert 'device, out = "cuda",' in src
    ns = dict(upstream.__dict__)
    exec(compile(src.replace('device, out = "cuda",', 'device, out = "cpu",'), upstream.__file__, "exec"), ns)
    cpu_main = types.FunctionType(ns["main"].__code__, upstream.__dict__, "main")

    common = dict(
        latent_dir=seg_dir,
        val_latent_dir=seg_dir,
        width=8,
        lr=1e-5,
        min_lr=1e-5,
        batch_size=2,
        iters=2,
        val_iters=1,
        num_workers=0,
        save_interval=1,
        seed=1701,
    )
    adapt_out = tmp_path / "adapt"
    resume_fresh_out = tmp_path / "resume_fresh"
    conflict_out = tmp_path / "resume_conflict"

    with patch.object(upstream, "main", cpu_main), patch.object(SpatialCoarse, "forward", light_forward):
        # 1. Fresh adaptation from parent (1 epoch, 2 updates)
        run_monitored_dynamics_training(
            out_dir=adapt_out, init_from=parent, fixed_ar=5, n_epochs=1, checkpoint_updates=[1, 2], **common
        )
        # Verify single atomic checkpoint (embedded restart_state, no separate rolling sidecar)
        assert not (adapt_out / "checkpoints" / "last_valid.restart_state.pt").exists()
        ck_adapt = restricted_load_dynamics_checkpoint(adapt_out / "checkpoints" / "last_valid.pth")
        assert ck_adapt["restart_state"]["epoch"] == 0 and ck_adapt["restart_state"]["global_step"] == 2

        # 2. M2: Resume into a FRESH output directory must preserve parent action stats in datasets & new checkpoints
        run_monitored_dynamics_training(
            out_dir=resume_fresh_out,
            resume=adapt_out / "checkpoints" / "last_valid.pth",
            fixed_ar=5,
            n_epochs=2,
            **common,
        )
        ck_final = restricted_load_dynamics_checkpoint(resume_fresh_out / "checkpoints" / "latest.pth")
        assert np.array_equal(ck_final["action_mean"], amean)
        assert np.array_equal(ck_final["action_std"], astd)
        assert np.array_equal(ck_final["model_state_dict"]["action_mean"].numpy(), amean)
        assert np.array_equal(ck_final["model_state_dict"]["action_std"].numpy(), astd)
        fresh_norm = np.load(resume_fresh_out / "action_norm_params.npz")
        assert np.array_equal(fresh_norm["action_mean"], amean)
        assert np.array_equal(fresh_norm["action_std"], astd)

        # 3. M2: Conflicting action_norm_params.npz in target output directory MUST be refused
        conflict_out.mkdir(parents=True, exist_ok=True)
        np.savez(conflict_out / "action_norm_params.npz", action_mean=amean + 0.5, action_std=astd)
        with pytest.raises(ValueError, match="disagrees with the checkpoint's action statistics"):
            run_monitored_dynamics_training(
                out_dir=conflict_out,
                resume=adapt_out / "checkpoints" / "last_valid.pth",
                fixed_ar=5,
                n_epochs=2,
                **common,
            )

        # 4. M3: Torn legacy pair (epoch 1 model without embedded restart_state + epoch 0 sidecar) MUST be refused
        torn_out = tmp_path / "torn_legacy"
        torn_ck = torn_out / "checkpoints"
        torn_ck.mkdir(parents=True, exist_ok=True)
        legacy_model_ck = dict(ck_final)
        legacy_model_ck.pop("restart_state", None)
        torch.save(legacy_model_ck, torn_ck / "last_valid.pth")
        torch.save(ck_adapt["restart_state"], torn_ck / "last_valid.restart_state.pt")
        with pytest.raises(ValueError, match="disagrees with sidecar"):
            _extract_and_validate_restart_state(legacy_model_ck, torn_ck / "last_valid.pth")
        with pytest.raises(ValueError, match="consistent model/restart_state pair"):
            run_monitored_dynamics_training(out_dir=torn_out, resume="auto", fixed_ar=5, n_epochs=3, **common)

        # 4b. Legacy checkpoint with MISSING sidecar MUST be refused by default and accepted only with explicit opt-in
        missing_sc_out = tmp_path / "missing_sidecar_legacy"
        missing_sc_ck = missing_sc_out / "checkpoints"
        missing_sc_ck.mkdir(parents=True, exist_ok=True)
        missing_sc_path = missing_sc_ck / "last_valid.pth"
        torch.save(legacy_model_ck, missing_sc_path)
        with pytest.raises(ValueError, match="allow-legacy-missing-restart-state"):
            run_monitored_dynamics_training(
                out_dir=tmp_path / "missing_sc_refused",
                resume=missing_sc_path,
                fixed_ar=5,
                n_epochs=3,
                **common,
            )
        with pytest.raises(ValueError, match="consistent model/restart_state pair"):
            run_monitored_dynamics_training(out_dir=missing_sc_out, resume="auto", fixed_ar=5, n_epochs=3, **common)
        # Explicit opt-in succeeds cleanly
        run_monitored_dynamics_training(
            out_dir=tmp_path / "missing_sc_allowed",
            resume=missing_sc_path,
            fixed_ar=5,
            n_epochs=3,
            allow_legacy_missing_restart_state=True,
            **common,
        )

        # 4c. Audit Round 2 M1 CLI reproduction: --resume with alternate segment directory (same basename,
        # uuid, num_frames, and byte count) + original directory's --manifest-tsv MUST be refused before trainer runs.
        import hashlib

        orig_seg_file = seg_dir / "segment_00000.h5"
        orig_manifest = tmp_path / "orig_segs_manifest.tsv"
        orig_manifest.write_text(
            f"path\tbytes\tsha256\n{orig_seg_file.resolve()}\t{orig_seg_file.stat().st_size}\t"
            f"{hashlib.sha256(orig_seg_file.read_bytes()).hexdigest()}\n",
            encoding="utf-8",
        )
        alt_seg_dir = tmp_path / "segs_alt_encoder"
        _write_synthetic_segment(
            alt_seg_dir / "segment_00000.h5", num_frames=24, uuid="001-rope/episode_3", action_offset=0.05, seed=99
        )
        assert (alt_seg_dir / "segment_00000.h5").stat().st_size == orig_seg_file.stat().st_size
        alt_common = dict(common)
        alt_common["latent_dir"] = alt_seg_dir
        alt_common["val_latent_dir"] = alt_seg_dir
        with pytest.raises(ValueError, match="segs_alt_encoder/segment_00000.h5"):
            run_monitored_dynamics_training(
                out_dir=tmp_path / "m1_alt_refused",
                resume=adapt_out / "checkpoints" / "last_valid.pth",
                manifest_tsv=orig_manifest,
                fixed_ar=5,
                n_epochs=2,
                **alt_common,
            )

        # 5. M3: Atomic single-file checkpoint continues at exact epoch 2 / step 5 even if a stale sidecar is dropped next to it
        atomic_out = tmp_path / "atomic_continue"
        atomic_ck = atomic_out / "checkpoints"
        atomic_ck.mkdir(parents=True, exist_ok=True)
        torch.save(ck_final, atomic_ck / "last_valid.pth")
        torch.save(ck_adapt["restart_state"], atomic_ck / "last_valid.restart_state.pt")  # stale external file ignored
        run_monitored_dynamics_training(out_dir=atomic_out, resume="auto", fixed_ar=5, n_epochs=3, **common)
        with (atomic_out / "draws.tsv").open("r", encoding="utf-8") as fh:
            first_row = next(csv.DictReader(fh, delimiter="\t"))
        assert (int(first_row["global_step"]), int(first_row["epoch"])) == (5, 2)


def test_audit_true_history_rollout_refuses_implicit_workspace_rebind(tmp_path: Path) -> None:
    # Save a Deform360 dynamics checkpoint and a development_reference latent file with Lab workspace attrs.
    dyn = SpatialCoarse(width=8)
    amean = np.zeros(ACTION_DIM, dtype=np.float32)
    astd = np.ones(ACTION_DIM, dtype=np.float32)
    dyn.set_action_norm(amean, astd)
    ckpt = tmp_path / "deform_dyn.pth"
    torch.save({"model_state_dict": dyn.state_dict(), "action_mean": amean, "action_std": astd, "epoch": 0, "args": {"width": 8}}, ckpt)

    ref_h5 = tmp_path / "lab_dev_ref_latents.h5"
    T = 7
    with h5py.File(ref_h5, "w") as f:
        f.create_dataset("z", data=np.zeros((T, 1, 8, GRID, GRID, GRID), dtype=np.float16))
        f.create_dataset("raw_frame", data=np.arange(T, dtype=np.int64))
        grip = np.zeros((T, 1, 5, 3), dtype=np.float32)
        grip[:, 0, 1:4] = np.eye(3, dtype=np.float32)
        f.create_dataset("gripper", data=grip)
        f.create_dataset("model_T_world", data=np.eye(4, dtype=np.float64))
        f.attrs["role"] = "development_reference"
        f.attrs["case_id"] = ""
        f.attrs["pose_kind"] = "lab_pad"
        f.attrs["workspace_min_m"] = LAB_LO
        f.attrs["workspace_max_m"] = LAB_HI

    # Without explicit --rebind-workspace or --workspace-min/--workspace-max: MUST refuse
    with pytest.raises(ValueError, match="Pass --rebind-workspace"):
        rollout_main([
            "--checkpoint", str(ckpt),
            "--true-history", str(ref_h5),
            "--out-latents", str(tmp_path / "refused_out.h5"),
            "--device", "cpu",
        ])

    # With explicit --rebind-workspace: succeeds cleanly
    rc = rollout_main([
        "--checkpoint", str(ckpt),
        "--true-history", str(ref_h5),
        "--rebind-workspace",
        "--out-latents", str(tmp_path / "rebound_out.h5"),
        "--device", "cpu",
    ])
    assert rc == 0
    assert (tmp_path / "rebound_out.h5").is_file()
