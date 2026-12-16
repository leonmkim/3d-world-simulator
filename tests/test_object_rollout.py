"""Comprehensive unit and interface tests for Task 9 (object-only segments, rollout, predictions)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import pickle

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from baseline.prediction import (
    ACTIVE_GAUSSIAN_OPACITY,
    MAX_GAUSSIAN_SCALE_M,
    MIN_GAUSSIAN_OPACITY,
    PREDICTION_FORMAT_VERSION,
    PredictionMetadata,
    STATUS_EMPTY_RETAINED,
    STATUS_INVALID_SCALE,
    STATUS_NONFINITE_RAW,
    STATUS_OBSERVED_HISTORY,
    STATUS_PREDICTED,
    count_active_gaussians,
    filter_and_transform_gaussians,
    quat_wxyz_to_rotmat,
    read_prediction,
    transform_gaussians_rigid,
    write_prediction,
)
from baseline.rollout import (
    CONTROL_PERSISTENCE,
    CONTROL_RECORDED,
    CONTROL_STATIONARY,
    CONTROL_TRUE_HISTORY,
    CheckpointScore,
    HistoryNoiseRecorder,
    LabWorkspaceSpec,
    METHOD_OPEN_LOOP_ONE_FRAME,
    START_RULE_FIVE_FRAME,
    START_RULE_ONE_FRAME,
    bind_workspace,
    build_lab_dynamics_adapter,
    check_finite_loss_and_grads,
    load_frozen_dynamics,
    load_seed_controls_file,
    load_seed_latent_file,
    parse_trainer_log,
    reload_lab_dynamics_weights,
    restricted_load_dynamics_checkpoint,
    run_decoded_persistence,
    run_open_loop_rollout,
    run_true_history_from_file,
    run_true_history_rollout,
    select_final_stage_checkpoint,
    verify_lab_workspace_binding,
    write_action_trace_tsv,
    write_training_curve_tsv,
)
from baseline.segments import (
    EROSION_ORDER_FULL_STREAM,
    EROSION_ORDER_RELEASED,
    POSE_KIND_DEFORM360,
    POSE_KIND_LAB,
    SeededDynamicsBatchSampler,
    SeededSegmentDataset,
    build_seeded_dynamics_loader,
    compute_action_norm_from_segments,
    deform360_actions,
    gripper_to_actions,
    lab_pad_actions,
    select_closed_segments,
    verify_segment_batches,
    write_segments_from_latents,
)
from deform360.data import SegmentDataset
from deform360.model import BOUNDS, GRID, SIGMA, SpatialCoarse
from deform360.prepare import Y_UP_TO_Z_UP, gripper_actions, robot_actions

DEFORM360_PROCESSED = Path("/mnt/data2/magna/datasets/deform360/processed")
ROSTER_DIR = Path("/mnt/data0/magna/belt_perception/belt_perception/data/rosters")


def _make_synthetic_deform360_gripper(
    num_frames: int,
    *,
    num_arms: int = 2,
    closed_slice: slice = slice(10, 60),
    seed: int = 0,
) -> np.ndarray:
    """Create valid (T, A, 5, 3) Deform360 gripper poses with clear open/closed levels."""
    rng = np.random.default_rng(seed)
    g = np.zeros((num_frames, num_arms, 5, 3), dtype=np.float32)
    t = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
    for arm in range(num_arms):
        g[:, arm, 0, 0] = 0.10 + 0.15 * t + 0.05 * arm
        g[:, arm, 0, 1] = 0.08 + 0.02 * np.sin(6.0 * t)
        g[:, arm, 0, 2] = 0.15 - 0.10 * t + 0.04 * arm
        for i in range(num_frames):
            ang = 0.25 * t[i] + 0.3 * arm
            c, s = float(np.cos(ang)), float(np.sin(ang))
            g[i, arm, 1:4] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        g[:, arm, 4, 0] = 0.075 + rng.uniform(-0.001, 0.001, size=num_frames).astype(np.float32)
        g[closed_slice, arm, 4, 0] = (
            0.012 + rng.uniform(-0.0005, 0.0005, size=len(range(*closed_slice.indices(num_frames)))).astype(np.float32)
        )
    return g


def _write_synthetic_latent_file(
    path: Path,
    *,
    raw_frame: np.ndarray,
    gripper: np.ndarray,
    role: str = "development_train",
    pose_kind: str = POSE_KIND_DEFORM360,
    uuid: str = "001-rope/episode_3",
    case_id: str = "",
    full_gripper: np.ndarray | None = None,
    num_variants: int = 1,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    T = len(raw_frame)
    z = rng.standard_normal((T, num_variants, 8, GRID, GRID, GRID)).astype(np.float16)
    occ = np.zeros((T, GRID, GRID, GRID), dtype=np.uint8)
    occ[:, 14:18, 14:18, 14:18] = 1
    with h5py.File(path, "w") as f:
        f.create_dataset("z", data=z, dtype=np.float16)
        f.create_dataset("obj_occ", data=occ, dtype=np.uint8)
        f.create_dataset("raw_frame", data=np.asarray(raw_frame, dtype=np.int64), dtype=np.int64)
        f.create_dataset("gripper", data=np.asarray(gripper, dtype=np.float32), dtype=np.float32)
        if full_gripper is not None:
            f.create_dataset("full_gripper", data=np.asarray(full_gripper, dtype=np.float32), dtype=np.float32)
        f.attrs["role"] = role
        f.attrs["pose_kind"] = pose_kind
        f.attrs["uuid"] = uuid
        f.attrs["case_id"] = case_id
    return path


class _DeterministicTrackingDynamics(nn.Module):
    """Lightweight deterministic module with the exact SpatialCoarse forward signature."""

    def __init__(self):
        super().__init__()
        self.register_buffer("action_mean", torch.zeros(23))
        self.register_buffer("action_std", torch.ones(23))
        self.dummy = nn.Parameter(torch.zeros(1))
        self.calls: list[dict] = []

    def set_action_norm(self, mean, std):
        self.action_mean.copy_(torch.as_tensor(mean, device=self.action_mean.device))
        self.action_std.copy_(torch.as_tensor(std, device=self.action_std.device))

    def forward(self, z_seq, actions, noise_std, anchor, anchor_action):
        self.calls.append(
            {
                "actions": actions.detach().cpu().numpy().copy(),
                "noise_std": noise_std.detach().cpu().numpy().copy(),
                "anchor_action": anchor_action.detach().cpu().numpy().copy(),
                "slot5_sample": float(z_seq[0, 5, 0, 0, 0, 0].item()),
            }
        )
        weights = torch.tensor([0.11, 0.17, 0.23, 0.29, 0.37], device=z_seq.device, dtype=z_seq.dtype)
        hist_mix = (z_seq[:, :5] * weights[None, :, None, None, None, None]).sum(dim=1)
        target_act = actions[:, 5].sum(dim=-1, keepdim=True)[:, :, None, None, None] * 0.05
        return hist_mix + 0.13 * anchor[:, 0] + target_act


class _HostileUnpickledType:
    """Custom class that restricted weights_only=True loading must reject."""

    def __init__(self, x=1):
        self.x = x


# ---------------------------------------------------------------------------
# 1. Gripper action conversions
# ---------------------------------------------------------------------------


def test_deform360_single_and_two_arm_match_upstream_and_identity_offset():
    g_id = np.zeros((1, 1, 5, 3), dtype=np.float32)
    g_id[0, 0, 1:4] = np.eye(3, dtype=np.float32)
    g_id[0, 0, 4, 0] = 0.025
    act_id = deform360_actions(g_id)
    assert act_id.shape == (1, 22)
    np.testing.assert_allclose(act_id[0, 0:3], [0.0, 0.0, 0.17], atol=1e-6)
    np.testing.assert_allclose(act_id[0, 3:9], Y_UP_TO_Z_UP[:2].reshape(6), atol=1e-6)
    np.testing.assert_allclose(act_id[0, 9], 0.025, atol=1e-6)
    np.testing.assert_allclose(act_id[0, 10:20], 0.0, atol=1e-6)
    np.testing.assert_allclose(act_id[0, 20:22], [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(act_id, gripper_actions(g_id), atol=1e-7)

    for n_arms in (1, 2):
        g = _make_synthetic_deform360_gripper(25, num_arms=n_arms, seed=10 + n_arms)
        ours = gripper_to_actions(g, pose_kind=POSE_KIND_DEFORM360)
        ref = gripper_actions(g)
        np.testing.assert_allclose(ours, ref, atol=1e-7)
        assert ours.dtype == np.float32 and ours.shape == (25, 22)
        if n_arms == 1:
            np.testing.assert_allclose(ours[:, 10:20], 0.0)
            np.testing.assert_allclose(ours[:, 20:22], np.tile([1.0, 0.0], (25, 1)))
        else:
            np.testing.assert_allclose(ours[:, 20:22], np.ones((25, 2), dtype=np.float32))


def test_lab_pad_actions_no_deform360_offset_and_transforms_once():
    g = np.zeros((3, 2, 5, 3), dtype=np.float32)
    g[:, 0, 0] = [0.20, -0.10, 0.05]
    g[:, 0, 1:4] = np.eye(3, dtype=np.float32)
    g[:, 0, 4, 0] = 0.042
    g[:, 1, 0] = [-0.15, 0.25, 0.12]
    g[:, 1, 1:4] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    g[:, 1, 4, 0] = 0.0

    act_id = lab_pad_actions(g)
    np.testing.assert_allclose(act_id[0, 0:3], [0.20, -0.10, 0.05], atol=1e-6)
    np.testing.assert_allclose(act_id[0, 3:9], [1, 0, 0, 0, 1, 0], atol=1e-6)
    np.testing.assert_allclose(act_id[0, 9], 0.042, atol=1e-6)
    np.testing.assert_allclose(act_id[0, 10:13], [-0.15, 0.25, 0.12], atol=1e-6)
    np.testing.assert_allclose(act_id[0, 20:22], [1.0, 1.0], atol=1e-6)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T[:3, 3] = [0.5, -0.2, 0.1]
    act_t = lab_pad_actions(g, model_T_world=T)
    expected_p0 = T[:3, :3] @ np.array([0.20, -0.10, 0.05]) + T[:3, 3]
    np.testing.assert_allclose(act_t[0, 0:3], expected_p0, atol=1e-6)

    g_neg = g.copy()
    g_neg[0, 1, 4, 0] = -0.0054
    with pytest.raises(ValueError, match="non-negative"):
        lab_pad_actions(g_neg)


# ---------------------------------------------------------------------------
# 2. Segmentation (Update 2), SeededSegmentDataset (Update 6), batch & role guards
# ---------------------------------------------------------------------------


def test_40_state_segment_preserves_preclip_and_update9_loader_wrap_workers_restart(tmp_path: Path):
    full_g = _make_synthetic_deform360_gripper(90, num_arms=2, closed_slice=slice(10, 70), seed=1)
    raw_frame = np.arange(15, 55, dtype=np.int64)  # 40 admitted states inside [13, 67)
    lat_path = _write_synthetic_latent_file(
        tmp_path / "ep0.h5",
        raw_frame=raw_frame,
        gripper=full_g[raw_frame],
        full_gripper=full_g,
        role="development_train",
        num_variants=2,
    )

    # Audit C2: default write_segments_from_latents on a development_train clip MUST NOT erode
    # the already-selected clip a second time -> keeps all 40 states and 30 starts!
    seg_dir = tmp_path / "segments_dev_clip"
    summary = write_segments_from_latents([lat_path], seg_dir)
    assert summary["segments"] == 1 and summary["frames"] == 40 and summary["starts"] == 30

    # Evaluation prefix on the same slice uses released slice-erosion by default -> 34 states, 24 starts.
    eval_lat = _write_synthetic_latent_file(
        tmp_path / "eval_ep.h5",
        raw_frame=raw_frame,
        gripper=full_g[raw_frame],
        full_gripper=full_g,
        role="evaluation_fit",
        num_variants=2,
    )
    seg_eval_dir = tmp_path / "segments_eval"
    summary_eval = write_segments_from_latents([eval_lat], seg_eval_dir)
    assert summary_eval["erosion_order"] == EROSION_ORDER_RELEASED
    assert summary_eval["segments"] == 1 and summary_eval["frames"] == 34 and summary_eval["starts"] == 24

    seg_file = seg_dir / "segment_00000.h5"
    with h5py.File(seg_file, "r") as f:
        assert f["action"].shape == (40, 22) and f["action"].dtype == np.float32
        assert f["z"].shape == (40, 2, 8, GRID, GRID, GRID) and f["z"].dtype == np.float16
        assert f["obj_occ"].shape == (40, GRID, GRID, GRID) and f["obj_occ"].dtype == np.uint8

    mean, std = compute_action_norm_from_segments(seg_dir, seq_len=11)
    assert mean.shape == (23,) and std.shape == (23,)
    assert mean[-1] == 0.0 and std[-1] == 1.0
    assert np.all(std >= 0.02)

    val_ds = SegmentDataset(seg_dir, seq_len=11, action_mean=mean, action_std=std, train=False)
    assert len(val_ds) == 30
    sample = val_ds[0]
    assert sample["actions"].shape == (11, 23)
    np.testing.assert_allclose(sample["actions"][:, 22].numpy(), 1.0, atol=1e-6)
    for h in val_ds.handles.values():
        h.close()
    val_ds.handles.clear()

    # Contract Update 9: loader wrap inside one epoch gives repeated visits to the same window
    # independent draws of (stride, start, ref, variant, noise), identical across num_workers=0 vs 2,
    # and identical after a restart from (epoch=0, start_batch=4).
    ds0, samp0, loader0 = build_seeded_dynamics_loader(
        seg_dir,
        seq_len=11,
        batch_size=8,
        action_mean=mean,
        action_std=std,
        train=True,
        seed=42,
        epoch=0,
        iters_per_epoch=10,  # 80 samples over 30 starts -> wraps twice within epoch 0!
        num_workers=0,
    )
    ds2, samp2, loader2 = build_seeded_dynamics_loader(
        seg_dir,
        seq_len=11,
        batch_size=8,
        action_mean=mean,
        action_std=std,
        train=True,
        seed=42,
        epoch=0,
        iters_per_epoch=10,
        num_workers=2,
    )
    ds_r, samp_r, loader_r = build_seeded_dynamics_loader(
        seg_dir,
        seq_len=11,
        batch_size=8,
        action_mean=mean,
        action_std=std,
        train=True,
        seed=42,
        epoch=0,
        start_batch=4,
        iters_per_epoch=10,
        num_workers=0,
    )
    try:
        batches0 = list(loader0)
        batches2 = list(loader2)
        batches_r = list(loader_r)
        assert len(batches0) == 10 and len(batches2) == 10 and len(batches_r) == 6

        # 1) Worker-order independence (num_workers=0 vs num_workers=2) + noise replay equality.
        rec0 = HistoryNoiseRecorder(seed=42, device="cpu")
        rec2 = HistoryNoiseRecorder(seed=42, device="cpu")
        rec_r = HistoryNoiseRecorder(seed=42, device="cpu")
        visits_by_sample: dict[int, list[tuple]] = {}
        for b_idx, (b0, b2) in enumerate(zip(batches0, batches2)):
            torch.testing.assert_close(b0["z_seq"], b2["z_seq"])
            torch.testing.assert_close(b0["actions"], b2["actions"])
            torch.testing.assert_close(b0["anchor"], b2["anchor"])
            torch.testing.assert_close(b0["hist_noise_std"], b2["hist_noise_std"])
            torch.testing.assert_close(b0["noise_seed"], b2["noise_seed"])
            n0, ns0 = rec0.sample_train_from_batch(
                b0["z_seq"][:, :5], hist_noise_std=b0["hist_noise_std"], noise_seed=b0["noise_seed"], ar_step=0, epoch=0, batch_idx=b_idx
            )
            n2, ns2 = rec2.sample_train_from_batch(
                b2["z_seq"][:, :5], hist_noise_std=b2["hist_noise_std"], noise_seed=b2["noise_seed"], ar_step=0, epoch=0, batch_idx=b_idx
            )
            torch.testing.assert_close(n0, n2)
            torch.testing.assert_close(ns0, ns2)

            dm = b0["draw_meta"]
            for pos in range(8):
                s_idx = int(dm["sample_index"][pos])
                d_val = int(dm["stride"][pos])
                st_val = int(dm["start"][pos])
                rf_val = int(dm["ref"][pos])
                enc_val = int(dm["enc"][pos])
                assert rf_val <= st_val + 4 * d_val
                visits_by_sample.setdefault(s_idx, []).append(
                    (d_val, st_val, rf_val, enc_val, int(b0["noise_seed"][pos]))
                )

            if b_idx >= 4:
                br = batches_r[b_idx - 4]
                torch.testing.assert_close(b0["z_seq"], br["z_seq"])
                torch.testing.assert_close(b0["actions"], br["actions"])
                torch.testing.assert_close(b0["hist_noise_std"], br["hist_noise_std"])
                torch.testing.assert_close(b0["noise_seed"], br["noise_seed"])
                nr, _ = rec_r.sample_train_from_batch(
                    br["z_seq"][:, :5], hist_noise_std=br["hist_noise_std"], noise_seed=br["noise_seed"], ar_step=0, epoch=0, batch_idx=b_idx
                )
                torch.testing.assert_close(n0, nr)

        # 2) Repeated visits to the same window inside one epoch get independent draws!
        repeated = [v for v in visits_by_sample.values() if len(v) >= 2]
        assert len(repeated) >= 10
        distinct_repeated = sum(1 for v in repeated if len(set(v)) == len(v))
        assert distinct_repeated == len(repeated)
        draw_tsv = ds0.write_draw_log_tsv(tmp_path / "draws.tsv")
        assert len(draw_tsv.read_text(encoding="utf-8").strip().splitlines()) == 81
    finally:
        ds0.close()
        ds2.close()
        ds_r.close()

    info = verify_segment_batches(seg_dir, seg_dir, seq_len=11, batch_size=8)
    assert info["train_starts"] == 30 and info["val_starts"] == 30
    with pytest.raises(ValueError, match="fewer than batch_size=32"):
        verify_segment_batches(seg_dir, seq_len=11, batch_size=32)


def test_missing_full_gripper_for_deform360_fails_closed():
    g = _make_synthetic_deform360_gripper(40, num_arms=1, closed_slice=slice(0, 40))
    raw = np.arange(50, 90, dtype=np.int64)
    with pytest.raises(ValueError, match="full_gripper"):
        select_closed_segments(raw, pose_kind=POSE_KIND_DEFORM360, full_gripper=None, admitted_gripper=g)


def test_lab_sustained_grasp_update11_erodes_both_ends_no_uneroded_fallback():
    # Uninterrupted 500-state lab window [171..670] -> eroded 3 states at both ends ->
    # [174..667] = 494 states and 484 eleven-state starts.
    g500 = np.zeros((500, 2, 5, 3), dtype=np.float32)
    g500[:, :, 1:4] = np.eye(3, dtype=np.float32)
    g500[:, :, 4, 0] = 0.01
    raw500 = np.arange(171, 671, dtype=np.int64)
    res500 = select_closed_segments(raw500, pose_kind=POSE_KIND_LAB, admitted_gripper=g500)
    assert not res500.opening_detector_defined
    assert res500.strict_frames == 0
    assert res500.effective_frames == 494
    assert res500.effective_starts == 484
    assert len(res500.effective_segments) == 1
    assert (res500.effective_segments[0].raw_start, res500.effective_segments[0].raw_stop) == (174, 668)
    assert res500.exception_applied == "lab_sustained_grasp_eroded"

    # Short 35-state sustained grasp erodes to 29 < 30 -> 0 states (no uneroded fallback!).
    g35 = g500[:35]
    raw35 = np.arange(100, 135, dtype=np.int64)
    res35 = select_closed_segments(raw35, pose_kind=POSE_KIND_LAB, admitted_gripper=g35)
    assert res35.effective_frames == 0
    assert res35.effective_starts == 0
    assert res35.exception_applied is None


def test_role_guards_reject_development_reference_before_array_reads(tmp_path: Path):
    bad_lat = tmp_path / "dev_ref_no_arrays.h5"
    with h5py.File(bad_lat, "w") as f:
        f.attrs["role"] = "development_reference"
        f.attrs["pose_kind"] = POSE_KIND_DEFORM360
        f.attrs["uuid"] = "001-rope/episode_1"

    with pytest.raises(ValueError, match="development_reference"):
        write_segments_from_latents([bad_lat], tmp_path / "out_seg")

    seg_dir_bad = tmp_path / "bad_segs"
    seg_dir_bad.mkdir()
    with h5py.File(seg_dir_bad / "segment_00000.h5", "w") as f:
        f.attrs["role"] = "development_reference"
    with pytest.raises(ValueError, match="development_reference"):
        compute_action_norm_from_segments(seg_dir_bad)
    with pytest.raises(ValueError, match="development_reference"):
        verify_segment_batches(seg_dir_bad)
    with pytest.raises(ValueError, match="development_reference"):
        SeededSegmentDataset(seg_dir_bad, seq_len=11)

    with pytest.raises(ValueError, match="development_reference"):
        load_seed_latent_file(bad_lat)

    bad_ep = tmp_path / "dev_ref_ep.h5"
    with h5py.File(bad_ep, "w") as f:
        f.attrs["role"] = "development_reference"
    with pytest.raises(ValueError, match="development_reference"):
        load_seed_controls_file(bad_ep)

    eval_lat = tmp_path / "eval_fit_no_arrays.h5"
    with h5py.File(eval_lat, "w") as f:
        f.attrs["role"] = "evaluation_fit"
        f.attrs["case_id"] = "c20-03"
    stub_model = _DeterministicTrackingDynamics()
    with pytest.raises(ValueError, match="evaluation_fit"):
        run_true_history_from_file(
            eval_lat,
            model=stub_model,
            action_mean=np.zeros(23, np.float32),
            action_std=np.ones(23, np.float32),
        )

    eval_disguised = tmp_path / "disguised_case_id.h5"
    with h5py.File(eval_disguised, "w") as f:
        f.attrs["role"] = "development_reference"
        f.attrs["case_id"] = "c20-03"
    with pytest.raises(ValueError, match="case_id"):
        run_true_history_from_file(
            eval_disguised,
            model=stub_model,
            action_mean=np.zeros(23, np.float32),
            action_std=np.ones(23, np.float32),
        )


# ---------------------------------------------------------------------------
# 3. Real Deform360 action-metadata verification (Update 2: released default vs full_stream option)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (DEFORM360_PROCESSED.is_dir() and ROSTER_DIR.is_dir()),
    reason="Local Deform360 processed dataset or rosters not available.",
)
def test_real_deform360_update2_released_default_and_full_stream_option():
    # Six rope training recordings: 764 states, 674 starts under default released order
    # (both on full timelines AND when already pre-clipped to accepted spans with role="development_train").
    rope_frames = rope_starts = 0
    rope_preclip_frames = rope_preclip_starts = 0
    for ep in (3, 4, 5, 7, 8, 9):
        full_g = robot_actions(DEFORM360_PROCESSED, f"001-rope/episode_{ep}")
        raw_all = np.arange(len(full_g), dtype=np.int64)
        res = select_closed_segments(
            raw_all, pose_kind=POSE_KIND_DEFORM360, full_gripper=full_g, role="development_train"
        )
        assert res.exception_applied is None
        rope_frames += res.strict_frames
        rope_starts += res.strict_starts
        # Pre-clipped accepted spans passed again with role="development_train" must NOT erode twice!
        accepted_raw = np.concatenate([np.arange(sp.raw_start, sp.raw_stop, dtype=np.int64) for sp in res.effective_segments])
        res_pre = select_closed_segments(
            accepted_raw, pose_kind=POSE_KIND_DEFORM360, full_gripper=full_g, role="development_train"
        )
        rope_preclip_frames += res_pre.effective_frames
        rope_preclip_starts += res_pre.effective_starts
    assert (rope_frames, rope_starts) == (764, 674)
    assert (rope_preclip_frames, rope_preclip_starts) == (764, 674)

    # First rope clip [69..108] with role="development_train" keeps all 40 frames and 30 starts!
    rope3_fg = robot_actions(DEFORM360_PROCESSED, "001-rope/episode_3")
    res_clip = select_closed_segments(
        np.arange(69, 109, dtype=np.int64),
        pose_kind=POSE_KIND_DEFORM360,
        full_gripper=rope3_fg,
        role="development_train",
    )
    assert (res_clip.effective_frames, res_clip.effective_starts) == (40, 30)
    assert (res_clip.effective_segments[0].raw_start, res_clip.effective_segments[0].raw_stop) == (69, 109)

    twenty = json.loads((ROSTER_DIR / "deform360_twenty.json").read_text())["deform360_twenty_entries"]
    adv5 = json.loads((ROSTER_DIR / "deform360_adversarial_five.json").read_text())["deform360_adv5_entries"]
    entries = twenty + adv5
    assert len(entries) == 25

    rel_cases = rel_frames = rel_starts = 0
    full_cases = full_frames = full_starts = 0
    by_case_rel = {}
    by_case_full = {}
    for entry in entries:
        sc = entry["scope"]
        cid = sc["case_id"]
        uuid = sc["episode_path"].removeprefix("processed/")
        s, b = int(sc["window_start"]), int(sc["window_boundary"])
        full_g = robot_actions(DEFORM360_PROCESSED, uuid)
        raw_fit = np.arange(s, b, dtype=np.int64)

        r_rel = select_closed_segments(raw_fit, pose_kind=POSE_KIND_DEFORM360, full_gripper=full_g, case_id=cid)
        assert r_rel.erosion_order == EROSION_ORDER_RELEASED and r_rel.exception_applied is None
        by_case_rel[cid] = r_rel
        if r_rel.effective_frames > 0:
            rel_cases += 1
        rel_frames += r_rel.effective_frames
        rel_starts += r_rel.effective_starts

        r_full = select_closed_segments(
            raw_fit,
            pose_kind=POSE_KIND_DEFORM360,
            full_gripper=full_g,
            case_id=cid,
            erosion_order=EROSION_ORDER_FULL_STREAM,
        )
        assert r_full.erosion_order == EROSION_ORDER_FULL_STREAM and r_full.exception_applied is None
        by_case_full[cid] = r_full
        if r_full.effective_frames > 0:
            full_cases += 1
        full_frames += r_full.effective_frames
        full_starts += r_full.effective_starts

    # Contract Update 2 default: 22 eligible windows, 1,932 states, 1,712 starts, no exceptions.
    assert (rel_cases, rel_frames, rel_starts) == (22, 1932, 1712)
    assert by_case_rel["c20-05"].effective_frames == 0
    assert by_case_rel["c20-07"].effective_frames == 0
    assert by_case_rel["c20-20"].effective_frames == 0

    # Labelled option (full_stream): 23 eligible windows, 2,067 states, 1,837 starts, no exceptions.
    assert (full_cases, full_frames, full_starts) == (23, 2067, 1837)
    assert by_case_full["c20-05"].effective_frames == 31
    assert by_case_full["c20-07"].effective_frames == 0
    assert by_case_full["c20-20"].effective_frames == 0


# ---------------------------------------------------------------------------
# 4. M2: Restricted checkpoint loading (deform360/train.py payload with NumPy arrays)
# ---------------------------------------------------------------------------


def test_restricted_checkpoint_loader_restores_released_trainer_numpy_stats_and_blocks_hostile(tmp_path: Path):
    torch.manual_seed(7)
    src_model = SpatialCoarse(width=16)
    amean = np.linspace(-0.2, 0.3, 23, dtype=np.float32)
    astd = np.linspace(0.5, 1.5, 23, dtype=np.float32)
    amean[22], astd[22] = 0.0, 1.0
    src_model.set_action_norm(amean, astd)

    # Exact payload structure saved by deform360/train.py line 144.
    ck_path = tmp_path / "model_89.pth"
    ck_payload = dict(
        model_state_dict=src_model.state_dict(),
        optimizer_state_dict={},
        scheduler_state_dict={},
        epoch=89,
        best_val=0.042,
        action_mean=amean,
        action_std=astd,
        args=dict(width=16, lr=6e-5, ar_schedule=[1, 2, 3, 4, 5]),
    )
    torch.save(ck_payload, ck_path)

    loaded_model, loaded_mean, loaded_std = load_frozen_dynamics(ck_path, device="cpu")
    np.testing.assert_allclose(loaded_mean, amean, atol=1e-7)
    np.testing.assert_allclose(loaded_std, astd, atol=1e-7)
    np.testing.assert_allclose(loaded_model.action_mean.numpy(), amean, atol=1e-7)
    np.testing.assert_allclose(loaded_model.action_std.numpy(), astd, atol=1e-7)
    assert not loaded_model.training
    assert all(not p.requires_grad for p in loaded_model.parameters())
    for k, v in src_model.state_dict().items():
        assert torch.equal(v, loaded_model.state_dict()[k])

    # Arbitrary non-allowlisted Python class must STILL be rejected by weights_only=True.
    hostile_path = tmp_path / "hostile.pth"
    torch.save({"bad": _HostileUnpickledType(42)}, hostile_path)
    with pytest.raises(pickle.UnpicklingError):
        restricted_load_dynamics_checkpoint(hostile_path)


# ---------------------------------------------------------------------------
# 5. Update 6: Trainer curve parsing, history-noise logging, finiteness check, checkpoint selector
# ---------------------------------------------------------------------------


def test_trainer_log_parser_history_noise_recorder_and_finiteness_guard(tmp_path: Path):
    sample_log = "\n".join(
        [
            "[model] 51.20 M parameters, 12 train and 4 val segments",
            "[ep 0] ar 1 train 0.12345 val 0.11111 lr 6.00e-05",
            "[ep 80] ar 5 train 0.04567 val 0.05200 lr 4.10e-05",
            "[ep 81] ar 5 train nan val inf lr 4.05e-05",
        ]
    )
    log_file = tmp_path / "train.log"
    log_file.write_text(sample_log + "\n", encoding="utf-8")
    rows = write_training_curve_tsv(log_file, tmp_path / "curve.tsv")
    assert len(rows) == 3
    assert rows[0].epoch == 0 and rows[0].eval_horizon == 2 and rows[0].train_finite and rows[0].val_finite
    assert rows[1].epoch == 80 and rows[1].eval_horizon == 6 and np.isclose(rows[1].val_loss, 0.052)
    assert rows[2].epoch == 81 and not rows[2].train_finite and not rows[2].val_finite
    assert len(parse_trainer_log(sample_log)) == 3
    assert len((tmp_path / "curve.tsv").read_text(encoding="utf-8").strip().splitlines()) == 4

    # HistoryNoiseRecorder determinism and TSV export.
    z_h = torch.zeros((2, 5, 8, 4, 4, 4), dtype=torch.float32)
    rec1 = HistoryNoiseRecorder(seed=17, device="cpu")
    rec2 = HistoryNoiseRecorder(seed=17, device="cpu")
    noisy1, n1 = rec1.sample_train(z_h, step_index=1, epoch=0, ar_step=0)
    noisy2, n2 = rec2.sample_train(z_h, step_index=1, epoch=0, ar_step=0)
    torch.testing.assert_close(noisy1, noisy2)
    torch.testing.assert_close(n1, n2)
    assert float(n1.min()) >= 0.0 and float(n1.max()) <= 0.04
    rec1.record_infer(step_index=1, ar_step=0)
    tsv_p = rec1.write_tsv(tmp_path / "noise.tsv")
    assert len(tsv_p.read_text(encoding="utf-8").strip().splitlines()) == 4  # header + 2 train + 1 infer

    # Finiteness check before optimizer step.
    tiny = nn.Linear(3, 1)
    loss_ok = tiny(torch.ones(1, 3)).sum()
    loss_ok.backward()
    assert check_finite_loss_and_grads(loss_ok, tiny) == (True, "ok")
    tiny.weight.grad.fill_(float("nan"))
    ok, reason = check_finite_loss_and_grads(loss_ok, tiny)
    assert not ok and reason.startswith("nonfinite_grad:")


def test_spatial_action_four_heatmaps_and_checkpoint_selector():
    model = SpatialCoarse(width=16).eval()
    lo = np.array(BOUNDS[0], dtype=np.float32)
    hi = np.array(BOUNDS[1], dtype=np.float32)
    vs = (hi - lo) / GRID

    act = np.zeros((1, 23), dtype=np.float32)
    act[0, 0:3] = lo + (np.array([10, 15, 20], dtype=np.float32) + 0.5) * vs
    act[0, 9] = 0.05
    act[0, 10:13] = lo + (np.array([22, 7, 11], dtype=np.float32) + 0.5) * vs
    act[0, 19] = 0.08
    act[0, 20:22] = [1.0, 1.0]
    act[0, 22] = 1.0

    amean = np.linspace(-0.02, 0.02, 23, dtype=np.float32)
    astd = np.linspace(0.5, 1.5, 23, dtype=np.float32)
    amean[22], astd[22] = 0.0, 1.0
    model.set_action_norm(amean, astd)
    maps = model.spatial_action(torch.from_numpy((act - amean) / astd))[0].numpy()
    assert np.isclose(maps[0, 20, 15, 10], 1.0, atol=1e-5)
    assert np.isclose(maps[0, 20, 15, 11], np.exp(-1.0 / (2.0 * SIGMA**2)), atol=1e-5)
    np.testing.assert_allclose(maps[1], maps[0] * 0.5, atol=1e-6)
    assert np.isclose(maps[2, 11, 7, 22], 1.0, atol=1e-5)
    np.testing.assert_allclose(maps[3], maps[2] * 0.8, atol=1e-6)

    candidates = [
        CheckpointScore(path="checkpoints/best.pth", epoch=120, eval_horizon=6, val_loss=0.001, val_batches=20),
        CheckpointScore(path="checkpoints/latest.pth", epoch=239, eval_horizon=6, val_loss=0.002, val_batches=20),
        CheckpointScore(path="checkpoints/model_19.pth", epoch=19, eval_horizon=2, val_loss=0.005, val_batches=20),
        CheckpointScore(path="checkpoints/model_79.pth", epoch=79, eval_horizon=6, val_loss=0.006, val_batches=20),
        CheckpointScore(path="checkpoints/model_109.pth", epoch=109, eval_horizon=6, val_loss=0.004, val_batches=0),
        CheckpointScore(path="checkpoints/model_159.pth", epoch=159, eval_horizon=6, val_loss=0.021, val_batches=20),
        CheckpointScore(path="checkpoints/model_199.pth", epoch=199, eval_horizon=6, val_loss=0.021, val_batches=20),
    ]
    res = select_final_stage_checkpoint(candidates)
    assert res.selected.path == "checkpoints/model_159.pth" and res.selected.epoch == 159


# ---------------------------------------------------------------------------
# 6. Rollout causality, Update 6 generator reset, Update 7 stop_frame, 1-frame start
# ---------------------------------------------------------------------------


def test_normal_rollout_causality_stop_frame_and_generator_reset():
    sig = inspect.signature(run_open_loop_rollout)
    for forbidden in ("reference", "ref_path", "reference_path", "reference_latents", "development_reference"):
        assert forbidden not in sig.parameters

    rng = np.random.default_rng(7)
    s = 69
    U = 15  # [69..83], exclusive stop_frame = 84
    ctrl_idx = np.arange(s, s + U, dtype=np.int64)
    grip = _make_synthetic_deform360_gripper(U, num_arms=2, closed_slice=slice(0, 10), seed=3)
    grip[10:, :, 4, 0] = 0.08
    ref_latents_a = rng.standard_normal((U, 8, GRID, GRID, GRID)).astype(np.float32)
    ref_latents_b = ref_latents_a.copy()
    ref_latents_b[5:] += 99.0

    amean = np.zeros(23, dtype=np.float32)
    astd = np.ones(23, dtype=np.float32)

    # Update 11: stopped rollout accepts action rows up to stop_frame=84 while keeping roster end_frame=109,
    # and refuses an extra action row at 84.
    with pytest.raises(ValueError, match="exclusive stop_frame=83"):
        run_open_loop_rollout(
            seed_latents=ref_latents_a[:5],
            seed_frame_indices=ctrl_idx[:5],
            controller_frame_indices=ctrl_idx,
            controller_gripper=grip,
            pose_kind=POSE_KIND_DEFORM360,
            model=_DeterministicTrackingDynamics(),
            action_mean=amean,
            action_std=astd,
            stop_frame=83,
            end_frame=109,
            device="cpu",
        )

    # Update 6: generator reset before step s+5 produces identical RNG draws across runs & conditions
    # and does not mutate global PyTorch RNG state.
    torch.manual_seed(999)
    global_before = torch.get_rng_state().clone()
    model_a = _DeterministicTrackingDynamics()
    res_a = run_open_loop_rollout(
        seed_latents=ref_latents_a[:5],
        seed_frame_indices=ctrl_idx[:5],
        controller_frame_indices=ctrl_idx,
        controller_gripper=grip,
        pose_kind=POSE_KIND_DEFORM360,
        model=model_a,
        action_mean=amean,
        action_std=astd,
        control_rule=CONTROL_RECORDED,
        stop_frame=84,
        end_frame=109,
        run_seed=1234,
        device="cpu",
    )
    assert torch.equal(global_before, torch.get_rng_state())
    assert res_a.generator_reset_before_frame == s + 5
    assert res_a.stop_frame == 84
    assert res_a.end_frame == 109

    # Advance global RNG arbitrarily, then run stationary condition with same run_seed=1234 ->
    # first step's internal randn_like sample in deform360.train.step must match identically!
    _ = torch.randn(500)
    model_stat = _DeterministicTrackingDynamics()
    res_stat = run_open_loop_rollout(
        seed_latents=ref_latents_b[:5],
        seed_frame_indices=ctrl_idx[:5],
        controller_frame_indices=ctrl_idx,
        controller_gripper=grip,
        pose_kind=POSE_KIND_DEFORM360,
        model=model_stat,
        action_mean=amean,
        action_std=astd,
        control_rule=CONTROL_STATIONARY,
        stop_frame=84,
        run_seed=1234,
        device="cpu",
    )
    assert model_a.calls[0]["slot5_sample"] == model_stat.calls[0]["slot5_sample"]
    assert res_a.statuses[:5] == (STATUS_OBSERVED_HISTORY,) * 5
    assert res_a.statuses[5:] == (STATUS_PREDICTED,) * 10
    assert not np.allclose(res_stat.latents[5:], res_a.latents[5:])


def test_one_frame_start_labelled_inference_option():
    rng = np.random.default_rng(31)
    s = 69
    U = 8  # frame 69 observed + 7 predicted targets [70..76]
    ctrl_idx = np.arange(s, s + U, dtype=np.int64)
    grip = _make_synthetic_deform360_gripper(U, num_arms=1, closed_slice=slice(0, U), seed=8)
    z0 = rng.standard_normal((1, 8, GRID, GRID, GRID)).astype(np.float32)

    model = _DeterministicTrackingDynamics()
    res = run_open_loop_rollout(
        seed_latents=z0,
        seed_frame_indices=ctrl_idx[:1],
        controller_frame_indices=ctrl_idx,
        controller_gripper=grip,
        pose_kind=POSE_KIND_DEFORM360,
        model=model,
        action_mean=np.zeros(23, np.float32),
        action_std=np.ones(23, np.float32),
        start_rule=START_RULE_ONE_FRAME,
        stop_frame=s + U,
        run_seed=5,
        device="cpu",
    )
    assert res.start_rule == START_RULE_ONE_FRAME
    assert res.method == METHOD_OPEN_LOOP_ONE_FRAME
    assert res.generator_reset_before_frame == s + 1
    assert res.statuses == (STATUS_OBSERVED_HISTORY,) + (STATUS_PREDICTED,) * (U - 1)
    assert len(res.trace) == U - 1
    assert res.trace[0].target_frame == s + 1
    assert res.trace[0].history_frames == (s, s, s, s, s)
    assert res.trace[0].history_sources == ("observed_repeated",) * 5
    assert res.trace[1].history_frames == (s, s, s, s, s + 1)
    # First 5 actions fed at step 1 are all frame s's action repeated 5 times.
    first_call_acts = model.calls[0]["actions"][0]  # (6, 23)
    for slot in range(1, 5):
        np.testing.assert_array_equal(first_call_acts[slot], first_call_acts[0])


def test_true_history_diagnostic_causal_read_timing_and_stop_frame():
    rng = np.random.default_rng(11)
    s = 40
    U = 12  # [40..51]
    ref_idx = np.arange(s, s + U, dtype=np.int64)
    grip = _make_synthetic_deform360_gripper(U, num_arms=1, closed_slice=slice(0, U), seed=4)
    z_base = rng.standard_normal((U, 8, GRID, GRID, GRID)).astype(np.float32)
    z_pert = z_base.copy()
    z_pert[6] += 5.0  # observation frame 46 (t+1)

    with pytest.raises(ValueError, match="exclusive stop_frame=51"):
        run_true_history_rollout(
            reference_frame_indices=ref_idx,
            read_reference_latent=lambda pos: z_base[pos],
            controller_gripper=grip,
            pose_kind=POSE_KIND_DEFORM360,
            model=_DeterministicTrackingDynamics(),
            action_mean=np.zeros(23, np.float32),
            action_std=np.ones(23, np.float32),
            role="development_reference",
            stop_frame=51,
            device="cpu",
        )

    reads_base: list[int] = []
    res_base = run_true_history_rollout(
        reference_frame_indices=ref_idx,
        read_reference_latent=lambda pos: (reads_base.append(int(ref_idx[pos])), z_base[pos])[1],
        controller_gripper=grip,
        pose_kind=POSE_KIND_DEFORM360,
        model=_DeterministicTrackingDynamics(),
        action_mean=np.zeros(23, np.float32),
        action_std=np.ones(23, np.float32),
        role="development_reference",
        stop_frame=52,
        device="cpu",
    )
    res_pert = run_true_history_rollout(
        reference_frame_indices=ref_idx,
        read_reference_latent=lambda pos: z_pert[pos],
        controller_gripper=grip,
        pose_kind=POSE_KIND_DEFORM360,
        model=_DeterministicTrackingDynamics(),
        action_mean=np.zeros(23, np.float32),
        action_std=np.ones(23, np.float32),
        role="development_reference",
        stop_frame=52,
        device="cpu",
    )
    assert res_base.control_rule == CONTROL_TRUE_HISTORY
    assert res_base.statuses[:5] == (STATUS_OBSERVED_HISTORY,) * 5
    assert res_base.statuses[5:] == (STATUS_PREDICTED,) * 7
    by_target = {row.target_frame: row for row in res_base.trace}
    assert by_target[46].read_observation_frames == (45,)
    assert by_target[47].read_observation_frames == (46,)
    assert 51 not in reads_base
    np.testing.assert_array_equal(res_base.latents[5], res_pert.latents[5])
    np.testing.assert_array_equal(res_base.latents[6], res_pert.latents[6])
    assert not np.allclose(res_base.latents[7], res_pert.latents[7])


def test_decoded_persistence_uses_predicted_status_and_respects_stop_frame():
    rng = np.random.default_rng(19)
    z_seed = rng.standard_normal((5, 8, GRID, GRID, GRID)).astype(np.float32)
    ctrl_idx = np.arange(10, 20, dtype=np.int64)

    def _stub_decode(z_t: torch.Tensor):
        return {
            "xyz": np.array([[0.1, -0.1, 0.05]], dtype=np.float32),
            "scale": np.array([[0.005, 0.008, 0.012]], dtype=np.float32),
            "quaternion_wxyz": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            "opacity": np.array([0.9], dtype=np.float32),
            "rgb": np.array([[0.0, 0.5, 1.0]], dtype=np.float32),
        }

    with pytest.raises(ValueError, match="exclusive stop_frame=19"):
        run_decoded_persistence(
            seed_latents=z_seed,
            seed_frame_indices=ctrl_idx[:5],
            controller_frame_indices=ctrl_idx,
            decode_fn=_stub_decode,
            pose_kind=POSE_KIND_DEFORM360,
            stop_frame=19,
        )

    res = run_decoded_persistence(
        seed_latents=z_seed,
        seed_frame_indices=ctrl_idx[:5],
        controller_frame_indices=ctrl_idx,
        decode_fn=_stub_decode,
        pose_kind=POSE_KIND_DEFORM360,
        stop_frame=20,
    )
    assert res.control_rule == CONTROL_PERSISTENCE
    assert res.frames is not None
    assert [f.status for f in res.frames[:5]] == [STATUS_OBSERVED_HISTORY] * 5
    assert [f.status for f in res.frames[5:]] == [STATUS_PREDICTED] * 5


# ---------------------------------------------------------------------------
# 7. M1 + Update 7: Shared status vocabulary, raw/retained/active counts, rigid round-trip
# ---------------------------------------------------------------------------


def test_asymmetric_rotated_gaussian_round_trip_and_raw_retained_active_counts(tmp_path: Path):
    from gsplat.cuda._torch_impl import _spherical_harmonics

    model_T_world = np.eye(4, dtype=np.float64)
    model_T_world[:3, :3] = Y_UP_TO_Z_UP.astype(np.float64)
    model_T_world[:3, 3] = [0.07, -0.13, 0.21]

    # 3 Gaussians:
    #   0: retained & active (opacity 0.85 >= 1/255)
    #   1: retained & INACTIVE (opacity 0.0035: > 0.003, < 1/255 ≈ 0.0039216)
    #   2: dropped (opacity == 0.003)
    xyz_native = np.array([[0.18, 0.09, -0.24], [0.10, 0.05, -0.20], [0.0, 0.0, 0.0]], dtype=np.float32)
    scale_native = np.array([[0.004, 0.011, 0.019], [0.005, 0.005, 0.02], [0.005, 0.005, 0.005]], dtype=np.float32)
    q_native = np.array(
        [[0.5, -0.3, 0.6, 0.54772256], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32
    )
    q_native /= np.linalg.norm(q_native, axis=-1, keepdims=True)
    opacity_native = np.array([0.85, 0.0035, MIN_GAUSSIAN_OPACITY], dtype=np.float32)
    rgb_native = np.tile([[0.0, 0.5, 1.0]], (3, 1)).astype(np.float32)
    sh1_native = np.tile(
        np.array([[[0.12, -0.05, 0.08], [-0.04, 0.15, -0.09], [0.07, 0.03, -0.11]]], dtype=np.float32),
        (3, 1, 1),
    )

    in_model = transform_gaussians_rigid(
        xyz=xyz_native,
        scale=scale_native,
        quaternion_wxyz=q_native,
        opacity=opacity_native,
        rgb=rgb_native,
        sh1=sh1_native,
        dst_T_src=model_T_world,
    )

    # Verify gsplat SH1 directional invariance.
    C0 = 0.28209479177387814
    rng = np.random.default_rng(42)
    dirs_w = rng.standard_normal((16, 3)).astype(np.float64)
    dirs_w /= np.linalg.norm(dirs_w, axis=-1, keepdims=True)
    dirs_m = dirs_w @ model_T_world[:3, :3].T
    sh0 = torch.from_numpy((rgb_native[:1] - 0.5) / C0).unsqueeze(1)
    cw = _spherical_harmonics(
        1, torch.from_numpy(dirs_w.astype(np.float32)), torch.cat([sh0, torch.from_numpy(sh1_native[:1])], 1).expand(16, -1, -1)
    )
    cm = _spherical_harmonics(
        1, torch.from_numpy(dirs_m.astype(np.float32)), torch.cat([sh0, torch.from_numpy(in_model["sh1"][:1])], 1).expand(16, -1, -1)
    )
    np.testing.assert_allclose(cw.numpy(), cm.numpy(), atol=1e-5)

    frame = filter_and_transform_gaussians(in_model, frame_index=74, model_T_world=model_T_world)
    assert frame.status == STATUS_PREDICTED
    assert frame.raw_count == 3
    assert frame.kept_count == 2  # retained: scale <= 0.02 and opacity > 0.003
    assert frame.active_count == 1  # active: opacity >= 1/255
    assert count_active_gaussians(np.array([ACTIVE_GAUSSIAN_OPACITY], dtype=np.float32)) == 1

    meta = PredictionMetadata(
        method="world_simulator_open_loop",
        trained_on="synthetic",
        recording_id="001-rope/episode_3",
        case_id="",
        source="deform360",
        start_rule=START_RULE_FIVE_FRAME,
        control_rule="recorded",
        first_frame=69,
        split_frame=109,
        end_frame=109,
        source_start=69,
        checkpoint="frozen_untrained_test",
        run_id="unit_test",
    )
    pred_path = write_prediction(tmp_path / "pred.h5", meta, [frame])
    rec = read_prediction(pred_path)
    assert rec.metadata.format_version == PREDICTION_FORMAT_VERSION
    fr = rec.frames[0]
    assert fr.status == "predicted"
    assert (fr.raw_count, fr.kept_count, fr.active_count) == (3, 2, 1)
    np.testing.assert_allclose(fr.xyz[0], xyz_native[0], atol=1e-5)
    np.testing.assert_allclose(fr.rgb[0], [0.0, 0.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(quat_wxyz_to_rotmat(fr.quaternion_wxyz[0]), quat_wxyz_to_rotmat(q_native[0]), atol=1e-5)
    assert fr.sh1 is not None
    np.testing.assert_allclose(fr.sh1[0], sh1_native[0], atol=1e-5)


def test_decode_filter_failure_statuses_use_failed_prefix_and_guard_double_filter():
    T = np.eye(4, dtype=np.float64)
    raw = {
        "xyz": np.zeros((4, 3), dtype=np.float32),
        "scale": np.array(
            [
                [0.01, 0.01, MAX_GAUSSIAN_SCALE_M],
                [0.01, 0.01, MAX_GAUSSIAN_SCALE_M + 1e-4],
                [0.01, 0.01, 0.01],
                [0.01, 0.01, 0.01],
            ],
            dtype=np.float32,
        ),
        "quaternion_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)).astype(np.float32),
        "opacity": np.array([0.5, 0.5, MIN_GAUSSIAN_OPACITY, 0.0035], dtype=np.float32),
        "rgb": np.tile([0.0, 0.5, 1.0], (4, 1)).astype(np.float32),
    }
    fr = filter_and_transform_gaussians(raw, frame_index=5, model_T_world=T)
    assert fr.status == STATUS_PREDICTED
    assert (fr.raw_count, fr.kept_count, fr.active_count) == (4, 2, 1)

    raw_empty_ret = dict(raw, opacity=np.full((4,), MIN_GAUSSIAN_OPACITY, dtype=np.float32))
    fr_er = filter_and_transform_gaussians(raw_empty_ret, frame_index=6, model_T_world=T)
    assert fr_er.status == STATUS_EMPTY_RETAINED and fr_er.status.startswith("failed:")
    assert (fr_er.raw_count, fr_er.kept_count, fr_er.active_count) == (4, 0, 0)

    raw_nan = dict(raw, xyz=raw["xyz"].copy())
    raw_nan["xyz"][2, 0] = np.nan
    fr_nan = filter_and_transform_gaussians(raw_nan, frame_index=7, model_T_world=T)
    assert fr_nan.status == STATUS_NONFINITE_RAW and fr_nan.status.startswith("failed:")

    raw_zero_s = dict(raw, scale=raw["scale"].copy())
    raw_zero_s["scale"][1, 0] = 0.0
    fr_zs = filter_and_transform_gaussians(raw_zero_s, frame_index=8, model_T_world=T)
    assert fr_zs.status == STATUS_INVALID_SCALE and fr_zs.status.startswith("failed:")

    with pytest.raises(ValueError, match="twice"):
        filter_and_transform_gaussians(raw, frame_index=9, model_T_world=T, already_filtered=True)


# ---------------------------------------------------------------------------
# 8. Frozen SpatialCoarse 10-step rollout interface check (no optimization)
# ---------------------------------------------------------------------------


def test_frozen_spatial_coarse_ten_step_rollout_interface_no_optimization(tmp_path: Path):
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    width = 176 if device == "cuda" else 16
    model, mean, std = load_frozen_dynamics(width=width, device=device)
    param_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

    rng = np.random.default_rng(123)
    s = 69
    U = 15
    ctrl_idx = np.arange(s, s + U, dtype=np.int64)
    grip = _make_synthetic_deform360_gripper(U, num_arms=2, closed_slice=slice(0, U), seed=9)
    z_seed = (rng.standard_normal((5, 8, GRID, GRID, GRID)) * 0.1).astype(np.float32)

    rec = HistoryNoiseRecorder(seed=0, device=device)
    res = run_open_loop_rollout(
        seed_latents=z_seed,
        seed_frame_indices=ctrl_idx[:5],
        controller_frame_indices=ctrl_idx,
        controller_gripper=grip,
        pose_kind=POSE_KIND_DEFORM360,
        model=model,
        action_mean=mean,
        action_std=std,
        control_rule=CONTROL_RECORDED,
        stop_frame=s + U,
        run_seed=0,
        noise_recorder=rec,
        device=device,
        bf16=(device == "cuda"),
    )

    assert res.latents.shape == (15, 8, GRID, GRID, GRID) and np.isfinite(res.latents).all()
    assert res.statuses == (STATUS_OBSERVED_HISTORY,) * 5 + (STATUS_PREDICTED,) * 10
    assert len(rec.draws) == 10
    for k, v_before in param_snapshot.items():
        assert torch.equal(v_before, model.state_dict()[k])
    trace_path = write_action_trace_tsv(tmp_path / "trace.tsv", res.trace)
    assert len(trace_path.read_text(encoding="utf-8").strip().splitlines()) == 11


# ---------------------------------------------------------------------------
# 9. Update 5 (separate): Lab workspace binding adapter & pre-optimization verification
# ---------------------------------------------------------------------------


def test_update5_lab_workspace_adapter_binds_at_construction_and_after_reload(tmp_path: Path):
    # Bounds must be frozen without evaluation-object observations.
    with pytest.raises(ValueError, match="frozen without evaluation-object"):
        LabWorkspaceSpec(
            workspace_min_m=(-0.4, -0.3, 0.0),
            workspace_max_m=(0.4, 0.5, 0.48),
            frozen_without_eval_objects=False,
        )

    ws = LabWorkspaceSpec(
        workspace_min_m=(-0.40, -0.30, 0.00),
        workspace_max_m=(0.40, 0.50, 0.48),
        frozen_without_eval_objects=True,
        label="lab_fixed_50mm_margin",
    )

    # Save a Deform360 checkpoint whose buffers contain Deform360 BOUNDS.
    d360_model = SpatialCoarse(width=16)
    amean = np.linspace(-0.05, 0.05, 23, dtype=np.float32)
    astd = np.linspace(0.5, 1.5, 23, dtype=np.float32)
    amean[22], astd[22] = 0.0, 1.0
    d360_model.set_action_norm(amean, astd)
    ck_path = tmp_path / "deform360_init.pth"
    torch.save(
        dict(
            model_state_dict=d360_model.state_dict(),
            action_mean=amean,
            action_std=astd,
            args=dict(width=16),
        ),
        ck_path,
    )

    # 1. Construction binding + weight load MUST re-bind lo/vs to lab workspace (not Deform360 BOUNDS).
    lab_model, loaded_mean, loaded_std = build_lab_dynamics_adapter(
        ws, checkpoint_path=ck_path, device="cpu", freeze=True
    )
    np.testing.assert_allclose(loaded_mean, amean, atol=1e-7)
    np.testing.assert_allclose(loaded_std, astd, atol=1e-7)

    expected_center = np.array(ws.workspace_min_m) + (np.array([8, 19, 13]) + 0.5) * ws.spacing_m
    summary = verify_lab_workspace_binding(
        lab_model,
        ws,
        encoder_bounds=(ws.workspace_min_m, ws.workspace_max_m),
        test_cell_xyz=(8, 19, 13),
        decoded_cell_xyz_m=expected_center,
    )
    assert summary["contact_peak_zyx"] == [13, 19, 8]
    assert summary["gripper_region_voxels"] == 9 * 9 * 9

    # 2. Explicit reload also re-binds lab lo/vs even when checkpoint holds Deform360 BOUNDS.
    reload_lab_dynamics_weights(lab_model, ck_path, ws)
    verify_lab_workspace_binding(lab_model, ws, encoder_bounds=(ws.workspace_min_m, ws.workspace_max_m))

    # 3. Mismatched encoder bounds fail closed before optimization.
    with pytest.raises(ValueError, match="Encoder bounds"):
        verify_lab_workspace_binding(lab_model, ws, encoder_bounds=(BOUNDS[0], BOUNDS[1]))
