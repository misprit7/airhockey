"""Tests for CAPS policy smoothness, substep-accel/jerk/incoming-cap costs,
and outcome-verified mirrored self-imitation."""

import numpy as np
import torch

from airhockey.neural_player import NeuralPlayer
from airhockey.neural_smoothness import (
    incoming_cap_logit_loss,
    perturb_observation,
    propagate_episode_success,
    propagate_possession_success,
    spatial_smoothness_loss,
    temporal_smoothness_loss,
    temporal_smoothness_mask,
    temporal_smoothness_weights,
    verified_mirror_loss,
)
from airhockey.neural_training import MOTION_COLUMNS, NeuralTrainingEnv


def test_temporal_smoothness_mask_respects_dones_and_puck_jumps():
    obs = torch.zeros((5, 2, 45))
    dones = torch.zeros((5, 2), dtype=torch.bool)
    # Env 0 resets after t=1 -> t=2 must be masked out.
    dones[1, 0] = True
    # Env 1 has a 1.2 m/s puck velocity jump at t=3 (0.2 in /6 units) and holds it -> t=3 masked out, t=4 valid.
    obs[3:, 1, 2] = 0.2
    mask = temporal_smoothness_mask(obs, dones, puck_dv_gate=0.6)
    assert not mask[0].any()
    assert mask[1, 0] and mask[1, 1]
    assert not mask[2, 0] and mask[2, 1]
    assert mask[3, 0] and not mask[3, 1]
    assert mask[4, 0] and mask[4, 1]


def test_caps_temporal_and_spatial_losses_have_finite_gradients():
    torch.manual_seed(0)
    net = NeuralPlayer(width=32, history=2, shot_conditioned=True, history_deltas=True)
    obs = torch.randn(16, net.obs_dim)
    obs_prev = obs + 0.05 * torch.randn_like(obs)
    t_loss = temporal_smoothness_loss(net, obs, obs_prev)
    s_loss = spatial_smoothness_loss(net, obs, pos_noise_m=0.002, mallet_noise_m=0.002)
    assert t_loss.item() > 0 and s_loss.item() > 0
    (t_loss + s_loss).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.actor.parameters())


def test_perturb_observation_keeps_relative_features_consistent():
    torch.manual_seed(1)
    obs = torch.zeros((32, 45))
    obs[:, 0:2] = torch.tensor([0.5, 0.4])
    obs[:, 4:6] = torch.tensor([0.3, 0.2])
    obs[:, 8:10] = torch.tensor([0.6, 1.5])
    obs[:, 34:36] = obs[:, 0:2] - obs[:, 4:6]
    obs[:, 38:40] = obs[:, 8:10] - obs[:, 4:6]
    out = perturb_observation(obs, pos_noise_m=0.005, vel_noise_m_s=0.1, mallet_noise_m=0.005)
    assert torch.allclose(out[:, 34:36], out[:, 0:2] - out[:, 4:6], atol=1e-6)
    assert torch.allclose(out[:, 38:40], out[:, 8:10] - out[:, 4:6], atol=1e-6)
    assert torch.allclose(out[:, 36:38], out[:, 2:4] - out[:, 6:8], atol=1e-6)


def test_propagate_episode_success_never_leaks_across_resets():
    step_ok = torch.zeros((6, 2), dtype=torch.bool)
    dones = torch.zeros((6, 2), dtype=torch.bool)
    # Env 0: episode 1 (t=0,1) fails and ends at t=1; episode 2 (t=2,3,4) succeeds at t=4.
    dones[1, 0] = True
    step_ok[4, 0] = True
    # Env 1: episode 1 succeeds at t=2, ends at t=3; episode 2 (t=4,5) never succeeds.
    step_ok[2, 1] = True
    dones[3, 1] = True
    out = propagate_episode_success(step_ok, dones)
    assert out[:, 0].tolist() == [False, False, True, True, True, False]
    assert out[:, 1].tolist() == [True, True, True, False, False, False]


def test_verified_mirror_loss_backprops_and_handles_empty():
    torch.manual_seed(2)
    net = NeuralPlayer(width=32, history=2, shot_conditioned=True, history_deltas=True)
    empty_loss, empty_n = verified_mirror_loss(net, torch.zeros((0, net.obs_dim)), torch.zeros((0, 6)))
    assert empty_n == 0 and empty_loss.item() == 0.0
    obs = torch.randn(8, net.obs_dim)
    raw = torch.randn(8, 6)
    loss, count = verified_mirror_loss(net, obs, raw, space="pre-squash")
    assert count == 8 and loss.item() > 0
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.actor.parameters())


def test_substep_jerk_and_incoming_cap_costs_charge_only_when_enabled():
    base_kw = dict(stage=5, seed=9, accel=100.0, game_fraction=0.5, shot_conditioned=True,
                   continuous_rallies=True)
    env_off = NeuralTrainingEnv(8, **base_kw)
    env_on = NeuralTrainingEnv(8, **base_kw, substep_accel_effort_weight=50.0, substep_accel_effort_threshold=20.0,
                               jerk_weight=20.0, jerk_threshold=100.0, incoming_cap_weight=30.0,
                               incoming_cap_threshold=30.0)
    env_off.reset(seed=9)
    env_on.reset(seed=9)
    # Force an incoming puck and a high-cap zigzag action to trigger all three terms.
    for e in (env_off, env_on):
        e.engine.puck_x[:] = 0.5
        e.engine.puck_y[:] = 1.2
        e.engine.puck_vx[:] = 0.0
        e.engine.puck_vy[:] = -6.0
    diffs = []
    for k in range(6):
        act = np.tile(np.array([0.8 if k % 2 == 0 else -0.8, 0.2, 0.0, 0.0, -0.8, 1.0], np.float32), (8, 1))
        _, r_off, _, _, info_off = env_off.step(act)
        _, r_on, _, _, info_on = env_on.step(act)
        assert info_off["motion"].shape == (8, len(MOTION_COLUMNS))
        assert "step_success" in info_off and info_off["step_success"].dtype == bool
        diffs.append((r_off - r_on).mean())
    assert sum(diffs) > 1.0, f"expected positive substep/jerk/incoming-cap cost, got {diffs}"
    assert env_on.motion_totals[:, 13].sum() > 0  # substep_accel_effort
    assert env_on.motion_totals[:, 14].sum() > 0  # jerk_effort
    assert env_on.motion_totals[:, 15].sum() > 0  # incoming_cap


def test_temporal_smoothness_weights_relaxes_only_own_slow_possession():
    obs = torch.zeros((3, 2, 45))
    # Env 0: own half (y=0.5), slow (v=0.6 m/s -> 0.1) -> relaxed to 0.2
    obs[:, 0, 1] = 0.5
    obs[:, 0, 3] = 0.1
    # Env 1: t=0 far half (y=1.5), t=1 own half fast incoming (vy=-4.8 -> -0.8), t=2 own half slow
    obs[0, 1, 1] = 1.5
    obs[1, 1, 1] = 0.5
    obs[1, 1, 3] = -0.8
    obs[2, 1, 1] = 0.4
    w = temporal_smoothness_weights(obs, own_scale=0.2)
    assert torch.allclose(w[:, 0], torch.full((3,), 0.2))
    assert torch.allclose(w[:, 1], torch.tensor([1.0, 1.0, 0.2]))


def test_propagate_possession_success_caps_horizon_and_respects_breaks():
    ok = torch.zeros((8, 2), dtype=torch.bool)
    brk = torch.zeros((8, 2), dtype=torch.bool)
    # Env 0: success at t=6, break at t=4 -> only t=5,6 marked (not t=0..4)
    brk[4, 0] = True
    ok[6, 0] = True
    # Env 1: success at t=6, no break, max_horizon=3 -> only t=4,5,6 marked
    ok[6, 1] = True
    out = propagate_possession_success(ok, brk, max_horizon=3)
    assert out[:, 0].tolist() == [False, False, False, False, False, True, True, False]
    assert out[:, 1].tolist() == [False, False, False, False, True, True, True, False]


def test_incoming_cap_logit_loss_targets_saturated_incoming_caps_only():
    obs = torch.zeros((4, 45))
    obs[0, 1], obs[0, 3] = 0.8, -0.8  # incoming (-4.8 m/s), saturated mu5=+2.5 -> penalized
    obs[1, 1], obs[1, 3] = 0.8, -0.8  # incoming, low mu5=0.0 -> zero penalty
    obs[2, 1], obs[2, 3] = 0.5, 0.1   # own slow -> ignored
    obs[3, 1], obs[3, 3] = 1.5, -0.8  # far half -> ignored
    mu = torch.zeros((4, 6), requires_grad=True)
    with torch.no_grad():
        mu[0, 5] = 2.5
        mu[2, 5] = 3.0
    loss, count = incoming_cap_logit_loss(mu, obs, target_cap=65.0, max_accel=100.0)
    assert count == 2 and loss.item() > 0.5
    loss.backward()
    assert mu.grad[0, 5].item() > 0 and mu.grad[1, 5].item() == 0 and mu.grad[2, 5].item() == 0


def test_own_motion_scale_reduces_cost_only_during_own_possession():
    base_kw = dict(stage=5, seed=11, accel=100.0, game_fraction=0.5, shot_conditioned=True,
                   continuous_rallies=True, defense_motion_scale=4.0, incoming_motion_scale=25.0,
                   substep_accel_effort_weight=50.0, substep_accel_effort_threshold=20.0,
                   jerk_weight=10.0, jerk_threshold=100.0)
    env_full = NeuralTrainingEnv(8, **base_kw, own_motion_scale=1.0)
    env_free = NeuralTrainingEnv(8, **base_kw, own_motion_scale=0.1)
    env_full.reset(seed=11)
    env_free.reset(seed=11)
    # Slow puck on own half -> own_motion_scale=0.1 should pay strictly less motion cost.
    for e in (env_full, env_free):
        e.engine.puck_x[:] = 0.5
        e.engine.puck_y[:] = 0.5
        e.engine.puck_vx[:] = 0.0
        e.engine.puck_vy[:] = 0.0
    act = np.tile(np.array([0.8, 0.2, 0.0, 0.0, -0.8, 1.0], np.float32), (8, 1))
    _, r_full, _, _, info_full = env_full.step(act)
    _, r_free, _, _, info_free = env_free.step(act)
    assert "free_shot_success" in info_free and info_free["free_shot_success"].dtype == bool
    assert float(r_free.mean()) > float(r_full.mean())
