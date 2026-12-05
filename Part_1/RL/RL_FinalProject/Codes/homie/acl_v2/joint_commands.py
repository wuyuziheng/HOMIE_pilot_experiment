"""G1 lower commands, conditional upper draws and fixed 25-cell evaluation bank."""
import hashlib
import torch

from curriculum import CELLS, DEPTH, LEVELS, LOWER, SPEED, prior
from g1_adapter import install_ratio_sampler


def check_g1(env):
    expected = dict(lin_vel_x=[-.8, 1.2], lin_vel_y=[-.5, .5],
                    ang_vel_yaw=[-.8, .8], height=[-.5, 0.])
    if (env.cfg.commands.heading_command or env.cfg.commands.curriculum
            or env.cfg.rewards.base_height_target != .74 or env.commands.shape[1] != 5
            or any(list(env.command_ranges[k]) != v for k, v in expected.items())):
        raise ValueError("The five lower-command definitions require the reference G1 ranges")


def classify(cmd):
    walk = cmd[:, :3].abs().sum(1) > 0
    fast = cmd[:, :2].square().sum(1) >= SPEED**2
    squat = (cmd[:, 4] < .74).long() + (cmd[:, 4] <= .74 - DEPTH).long()
    return torch.where(walk, 3 + fast.long(), squat)


def commands_for(lower, generator):
    """Draw uniform native commands conditional on each requested class."""
    device = lower.device
    def rand(shape):
        return torch.rand(shape, device=device, generator=generator)
    cmd = torch.zeros(len(lower), 5, device=device)
    cmd[:, 4] = .74
    for cls, low, high in ((1, .74-DEPTH, .74), (2, .24, .74-DEPTH)):
        ids = (lower == cls).nonzero(as_tuple=True)[0]
        h = low + (high-low)*rand((len(ids),))
        # Keep the floating-point shallow sample distinct from both boundary categories.
        cmd[ids, 4] = h.clamp(low+1e-7, high-1e-7) if cls == 1 else h
    pending = (lower >= 3).nonzero(as_tuple=True)[0]
    cmd[pending, 2] = 1.6*rand((len(pending),))-.8
    while pending.numel():
        # Parallel rejection proposals preserve the original rectangular velocity law.
        x = 2*rand((len(pending), 8))-.8
        y = rand(x.shape)-.5
        accept = ((x.square()+y.square()) >= SPEED**2) == (lower[pending, None] == 4)
        good = accept.any(1)
        pos = accept.long().argmax(1)
        rows = good.nonzero(as_tuple=True)[0]
        ids = pending[rows]
        cmd[ids, 0] = x[rows, pos[rows]]
        cmd[ids, 1] = y[rows, pos[rows]]
        pending = pending[~good]
    return cmd


class TrainingSampler:
    def __init__(self, env, method, seed):
        check_g1(env)
        self.env, self.method = env, method
        device = env.device
        self.lower_rng = torch.Generator(device=device).manual_seed(seed+8301)
        self.upper_rng = torch.Generator(device=device).manual_seed(seed+7301)
        self.levels = torch.tensor(LEVELS, device=device)
        self.lower = torch.zeros(env.num_envs, dtype=torch.long, device=device)
        self.upper = torch.full_like(self.lower, len(LEVELS))
        self.ones = torch.ones_like(self.lower)
        self.lower_draws = self.lower.new_zeros(len(LOWER))
        self.upper_draws = self.lower.new_zeros(len(CELLS))
        # Last five entries: native reset zeroed the upper plan until its next target.
        self.exposure = self.lower.new_zeros(len(CELLS) + len(LOWER))
        self.set_probabilities(prior(method))
        self.native = env._resample_commands
        self.native_reset = env.reset_idx
        env._resample_commands = self.resample
        env.reset_idx = self.reset
        install_ratio_sampler(env, self.draw_ratio, count_step=self.count_step)

    def reset(self, ids):
        result = self.native_reset(ids)
        self.upper[ids] = len(LEVELS)
        return result

    def set_probabilities(self, probabilities):
        table = torch.tensor(probabilities, device=self.env.device).reshape(len(LOWER), len(LEVELS))
        self.marginal = table.sum(1)
        self.conditional = table / self.marginal[:, None]

    def resample(self, ids):
        if ids.numel() == 0:
            return
        if self.method == "uniform5":
            self.native(ids)
            labels = classify(self.env.commands[ids])
        else:
            labels = torch.multinomial(self.marginal, len(ids), replacement=True, generator=self.lower_rng)
            self.env.commands[ids] = commands_for(labels, self.lower_rng)
        self.lower[ids] = labels
        self.lower_draws.scatter_add_(0, labels, self.ones[:len(ids)])

    def draw_ratio(self):
        if self.method == "uniform5":
            self.upper = torch.multinomial(torch.ones_like(self.levels), len(self.lower), replacement=True,
                                           generator=self.upper_rng)
        else:
            self.upper = torch.multinomial(self.conditional[self.lower], 1, generator=self.upper_rng).squeeze(1)
        self.upper_draws.scatter_add_(0, self.lower*len(LEVELS)+self.upper, self.ones)
        return self.levels[self.upper, None]

    def count_step(self):
        cell = torch.where(self.upper < len(LEVELS), self.lower*len(LEVELS)+self.upper, len(CELLS)+self.lower)
        self.exposure.scatter_add_(0, cell, self.ones)

    def counts(self):
        values = [x.cpu().tolist() for x in (self.lower_draws, self.upper_draws, self.exposure)]
        for x in (self.lower_draws, self.upper_draws, self.exposure):
            x.zero_()
        return values


def probe_commands(env, steps, reps, seed):
    check_g1(env)
    period = int(env.cfg.commands.resampling_time / env.dt)
    generator = torch.Generator(device=env.device).manual_seed(seed+8301)
    labels = torch.arange(len(LOWER), device=env.device).repeat_interleave(reps)
    bank = torch.stack([commands_for(labels, generator) for _ in range(steps//period+2)])
    if not torch.equal(classify(bank.flatten(0, 1)).view(len(bank), -1), labels.expand(len(bank), -1)):
        raise RuntimeError("Probe command crossed its declared class boundary")
    def select(ids):
        cell = ids // reps
        env.commands[ids] = bank[env.common_step_counter//period, (cell//len(LEVELS))*reps + ids%reps]
    env._resample_commands = select
    return hashlib.sha256(bank.cpu().numpy().tobytes()).hexdigest()
