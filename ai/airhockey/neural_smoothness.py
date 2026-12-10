"""Training-only policy smoothness (CAPS) and verified-outcome symmetry helpers.

Nothing here runs at deployment: the deployed artifact is the same NeuralPlayer
network. All losses are opt-in regularizers in train_neural_player.py.

- CAPS (Mys et al., ICRA 2021):
    * temporal_smoothness_loss: penalizes tick-to-tick action-mean changes
      ||tanh(mu(s_t)) - tanh(mu(s_{t-1}))||^2 along consecutive same-episode
      transitions, masked out on sudden puck-velocity jumps (contacts/bounces)
      so crisp strike initiations and emergency saves stay sharp.
    * spatial_smoothness_loss: penalizes ||tanh(mu(s_t)) - tanh(mu(s_t + eps))||^2
      under small realistic camera-jitter perturbations on the current frame's
      puck/mallet positions and velocities, bounding the actor's sensitivity to
      tracker noise and elastic cable ringing.
- Outcome-verified mirrored self-imitation:
    * propagate_episode_success: marks every step of a rollout that belongs to a
      drill episode which actually achieved an aimed shot or edge recovery
      (never hovers or positive-advantage stalls, which broke v4.4.16).
    * verified_mirror_loss: reflects only those verified-success rail/fringe
      states and their taken actions left-right to transfer working rail skill
      from one side of the table to the other.
"""

from __future__ import annotations

import torch

from airhockey.neural_finetune import anchor_error
from airhockey.neural_symmetry import reflect_policy_observation, reflect_raw_action

# Current-frame feature indices in the 42-wide physical layout (neural_observation.py):
#   0,1: puck x,y (m); 2,3: puck vx,vy (/6); 4,5: own mallet x,y; 6,7: own vx,vy (/6);
#   34,35: rel puck-own pos; 36,37: rel puck-own vel (/6);
#   38,39: rel opp-own pos;  40,41: rel opp-own vel (/6).
_PUCK_POS = (0, 1)
_PUCK_VEL = (2, 3)
_MALLET_POS = (4, 5)
_MALLET_VEL = (6, 7)


def temporal_smoothness_mask(observations, dones, *, puck_dv_gate=0.6):
    """Boolean [T, N] mask of steps t >= 1 valid for temporal CAPS smoothing.

    Excludes t == 0, episode resets (dones[t-1]), and steps where the observed
    puck velocity jumped by more than `puck_dv_gate` m/s (contacts, wall
    bounces, or sudden launches), so reactive strikes and bounce saves are not
    blurred.
    """
    t_len, n_envs = dones.shape
    mask = torch.zeros((t_len, n_envs), dtype=torch.bool, device=observations.device)
    if t_len <= 1:
        return mask
    same_ep = ~dones[:-1]
    # Observed puck velocity in frame 0 is stored divided by 6 m/s.
    dv = (observations[1:, :, 2:4] - observations[:-1, :, 2:4]).norm(dim=-1) * 6.0
    calm_puck = dv <= puck_dv_gate
    mask[1:] = same_ep & calm_puck
    return mask


def temporal_smoothness_weights(observations, *, own_scale=1.0, own_puck_speed=2.0):
    """Per-step weights [T, N] for temporal CAPS smoothing.

    When own_scale < 1.0, relaxes temporal smoothing while the puck is slow on
    the learner's own half (own possession windup & strike), while keeping full
    (1.0) smoothing on defense, incoming shots, idle and far-half play.
    """
    t_len, n_envs = observations.shape[:2]
    weights = torch.ones((t_len, n_envs), dtype=observations.dtype, device=observations.device)
    if own_scale >= 1.0:
        return weights
    puck_y = observations[:, :, 1]
    puck_speed = observations[:, :, 2:4].norm(dim=-1) * 6.0
    own_slow = (puck_y < 1.0) & (puck_speed < own_puck_speed)
    return torch.where(own_slow, torch.full_like(weights, float(own_scale)), weights)


def temporal_smoothness_loss(net, obs_curr, obs_prev, mu_curr=None, *, detach_prev=True, weights=None):
    """Mean squared difference between squashed actor means on consecutive steps."""
    if len(obs_curr) == 0:
        return obs_curr.new_zeros(())
    if mu_curr is None:
        mu_curr = net.actor(net.trunk(obs_curr))
    if detach_prev:
        with torch.no_grad():
            mu_prev = net.actor(net.trunk(obs_prev))
    else:
        mu_prev = net.actor(net.trunk(obs_prev))
    sq = (mu_curr.tanh() - mu_prev.tanh()).square().mean(dim=-1)
    if weights is not None:
        return (sq * weights).mean()
    return sq.mean()


def perturb_observation(obs, *, pos_noise_m=0.002, vel_noise_m_s=0.06, mallet_noise_m=0.002):
    """Add realistic camera/compliance jitter to the current frame (frame 0).

    Keeps derived relative features (puck - mallet, opp - mallet) consistent
    with the perturbed positions/velocities, and leaves past frames, loads,
    previous actions and shot requests untouched.
    """
    perturbed = obs.clone()
    n = obs.shape[0]
    device, dtype = obs.device, obs.dtype
    dp = torch.randn((n, 2), device=device, dtype=dtype) * pos_noise_m
    dv = torch.randn((n, 2), device=device, dtype=dtype) * (vel_noise_m_s / 6.0)
    dm = torch.randn((n, 2), device=device, dtype=dtype) * mallet_noise_m
    perturbed[:, 0:2] += dp
    perturbed[:, 2:4] += dv
    perturbed[:, 4:6] += dm
    # Keep relative puck-mallet (34:38) and opp-mallet (38:40) features consistent.
    perturbed[:, 34:36] += dp - dm
    perturbed[:, 36:38] += dv
    perturbed[:, 38:40] -= dm
    return perturbed.clamp(-10.0, 10.0)


def spatial_smoothness_loss(net, obs, mu=None, *, pos_noise_m=0.002, vel_noise_m_s=0.06, mallet_noise_m=0.002):
    """Mean squared action-mean shift under realistic sensor noise (CAPS L_S)."""
    if len(obs) == 0:
        return obs.new_zeros(())
    if mu is None:
        mu = net.actor(net.trunk(obs))
    noisy = perturb_observation(obs, pos_noise_m=pos_noise_m, vel_noise_m_s=vel_noise_m_s,
                                mallet_noise_m=mallet_noise_m)
    mu_noisy = net.actor(net.trunk(noisy))
    return (mu.tanh() - mu_noisy.tanh()).square().mean()


def propagate_episode_success(step_success, dones):
    """Propagate within-episode success events backward to all preceding steps
    of the SAME episode inside the [T, N] rollout.

    step_success: bool [T, N] True on steps where an aimed shot or edge recovery
                  was newly achieved.
    dones:        bool [T, N] True on steps where the episode ended.

    Returns bool [T, N] True on step (t, i) iff episode (t, i) achieves a
    verified success at some step t' >= t before ending inside this rollout.
    Steps of episodes that never achieve a success (e.g. hovers) are False.
    """
    t_len, n_envs = step_success.shape
    out = torch.zeros_like(step_success, dtype=torch.bool)
    future_ok = torch.zeros(n_envs, dtype=torch.bool, device=step_success.device)
    for t in range(t_len - 1, -1, -1):
        # If dones[t] is True, step t+1 belonged to the NEXT episode, so clear future_ok.
        future_ok = torch.where(dones[t], torch.zeros_like(future_ok), future_ok)
        future_ok = future_ok | step_success[t]
        out[t] = future_ok
    return out


def propagate_possession_success(step_success, break_mask, *, max_horizon=50):
    """Propagate a verified shot success backward within the SAME possession only.

    Unlike episode-wide propagation, stops at `break_mask` (e.g. episode resets
    or puck leaving own half) and caps lookback to `max_horizon` ticks (50 ticks
    = 1.0 s at 50 Hz) so long 900 s games mirror ONLY the setup and strike of a
    verified fast free shot, never earlier unrelated possessions.
    """
    t_len, n_envs = step_success.shape
    out = torch.zeros_like(step_success, dtype=torch.bool)
    remaining = torch.zeros(n_envs, dtype=torch.int32, device=step_success.device)
    horizon = int(max_horizon)
    for t in range(t_len - 1, -1, -1):
        remaining = torch.where(break_mask[t], torch.zeros_like(remaining), remaining)
        remaining = torch.where(step_success[t], torch.full_like(remaining, horizon), remaining)
        out[t] = remaining > 0
        remaining = (remaining - 1).clamp_min(0)
    return out


def incoming_cap_logit_loss(mu, obs, *, target_cap=65.0, max_accel=100.0, puck_vy_thresh=-2.5):
    """Direct pre-squash penalty on saturated accel-cap logits during incoming shots.

    Because action[..., 5] maps via cap = (0.05 + 0.95 * ((tanh(mu_5) + 1) / 2)^2) * max_accel,
    reward-only penalties vanish when mu_5 is deeply saturated (> +2.0). Penalizing
    relu(mu_5 - target_mu)^2 directly on incoming shots (puck_y < 1.1, puck_vy <= thresh)
    pulls the cap logit out of saturation without touching offensive strikes.
    """
    puck_y = obs[:, 1]
    puck_vy = obs[:, 3] * 6.0
    incoming = (puck_y < 1.1) & (puck_vy <= puck_vy_thresh)
    if not incoming.any():
        return mu.new_zeros(()), 0
    frac = min(max((float(target_cap) / float(max_accel) - 0.05) / 0.95, 1e-4), 0.9999)
    slot = 2.0 * (frac ** 0.5) - 1.0
    target_mu = float(torch.atanh(torch.tensor(slot)))
    excess = (mu[incoming, 5] - target_mu).clamp_min(0.0)
    return excess.square().mean(), int(incoming.sum())


def verified_mirror_loss(net, obs, raw_action, *, space="pre-squash", min_count=32):
    """Mirrored self-imitation on verified-success rail/fringe samples only.

    Caller filters `obs` and `raw_action` to steps that (a) were in a rail or
    fringe zone, (b) belonged to an episode that achieved a real aimed shot or
    edge recovery, and (c) had safe cold motor loads so hardware thermal
    asymmetry does not conflict with geometric symmetry.

    Normalizes by max(count, min_count) so a minibatch with only 1-2 rail
    samples never spikes the actor gradient.
    """
    count = len(obs)
    if not count:
        return obs.new_zeros(()), 0
    mirrored = reflect_policy_observation(obs, net.history)
    target = reflect_raw_action(raw_action).tanh()
    mean = net.actor(net.trunk(mirrored))
    error = anchor_error(mean, target, space)
    return error.sum() / max(count, int(min_count)), count
