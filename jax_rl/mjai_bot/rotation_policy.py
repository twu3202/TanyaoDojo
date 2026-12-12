"""Deterministic deployment and shadow measurements for the paired discard heads."""
import math

import numpy as np
import torch

from rotation_train import LOG_PRIOR, WIDTH


def load_head(path, device):
    head = torch.nn.Linear(WIDTH, 37, device=device).eval()
    head.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return head


def kan_channel(native):
    state = native.state.PlayerState(0)
    normal, _ = state.encode_obs(4, False)
    selection, _ = state.encode_obs(4, True)
    changed = np.flatnonzero(np.any(normal != selection, axis=1))
    if (len(changed) != 1 or not np.all(normal[changed] == 0)
            or not np.all(selection[changed] == 1)):
        raise ValueError("could not identify the kan selection flag")
    return int(changed[0])


def proposals(obs, mask, phi, q, head, channel):
    greedy = q.argmax(1)
    runner = q.scatter(1, greedy[:, None], -torch.inf).argmax(1)
    pair = torch.stack((greedy, runner), dim=1)
    values = q.gather(1, pair)
    eligible = ((mask[:, :37].sum(1) >= 2) & ~mask[:, 37:].any(1)
                & (obs[:, channel, 0] == 0) & (values[:, 0] - values[:, 1] <= .05))
    scores = head(phi).gather(1, pair.clamp_max(36))
    delta = scores[:, 1] - scores[:, 0]
    switch = eligible & (delta >= math.log(1.1))
    return greedy, runner, eligible, switch, torch.sigmoid(LOG_PRIOR + delta)


def install(engine, head, native, counts=None):
    """Preserve native inference and rule guards, modifying only the top-two selection."""
    if engine.version != 4 or engine.is_oracle or engine.boltzmann_epsilon != 0 or engine.enable_amp:
        raise ValueError("expected a greedy, public, FP32 v4 engine")
    channel = kan_channel(native)

    @torch.inference_mode()
    def react(obs, masks, invisible_obs):
        x = torch.as_tensor(np.stack(obs), device=engine.device)
        mask = torch.as_tensor(np.stack(masks), device=engine.device)
        phi = engine.brain(x)
        q = engine.dqn(phi, mask)
        greedy, runner, eligible, switch, prob = proposals(x, mask, phi, q, head, channel)
        if counts is not None:
            counts["eligible"] += int(eligible.sum())
            counts["switches"] += int(switch.sum())
            counts["probability_sum"] += float(prob[switch].sum())
            counts["below_six_percent"] += int((switch & (prob < .06)).sum())
        top = q[switch, greedy[switch]]
        q[switch, runner[switch]] = torch.nextafter(top, torch.full_like(top, torch.inf))
        actions = q.argmax(1)
        if not torch.equal(actions, torch.where(switch, runner, greedy)) or not mask.gather(1, actions[:, None]).all():
            raise ValueError("illegal rotation action")
        return actions.tolist(), q.tolist(), mask.tolist(), [True] * len(obs)

    engine._react_batch = react
