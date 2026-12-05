"""Phase-conditioned F training. The clock is an observation; all torques come from the policy."""
import math
import torch
from pivot_train import PivotEnv


class GaitClock:
    cadence = 4.0  # combined left/right steps per second

    def clock(self):
        angle = self.episode_length_buf * (self.dt * math.pi * self.cadence)
        return torch.stack((angle.sin(), angle.cos()), 1)

    def _sets(self, frames, previous):
        sets = super()._sets(frames, previous)
        phase = self.clock()
        return {key: torch.cat((obs, phase), 1) for key, obs in sets.items()}


class GaitTraining(GaitClock, PivotEnv):
    def __init__(self, args):
        super().__init__(args)
        self.weight = .4
        self.mid = [self.body_names.index(side+'_foot_mid_link') for side in ('left','right')]
        assert [self.body_names[i] for i in self.feet_indices] == ['left_ankle_roll_link','right_ankle_roll_link']

    def compute_reward(self):
        super().compute_reward()
        loc, man, safe = self.components
        phase = self.clock()
        sine = torch.stack((phase[:,0], -phase[:,0]), 1)
        mid = self.rigid_body_states[:, self.mid]
        x,y,z,w = self.base_quat.unbind(1)
        heading = torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        forward = torch.stack((heading.cos(),heading.sin()),1)
        foot_x = (mid[:,:,:2]*forward[:,None]).sum(2)
        gap = foot_x[:,0]-foot_x[:,1]
        vx = self.commands[:,0]
        # Left swing moves from behind to ahead; use relative separation for position invariance.
        span_error = (gap + phase[:,1]*vx/self.cadence).abs()
        force = self.contact_forces[:,self.feet_indices,2]
        swing = sine.clamp_min(0)
        stance = (-sine).clamp_min(0)
        height = mid[:,:,2]-self.env_origins[:,2:3]
        slip = mid[:,:,7:9].norm(dim=2)
        unloading = (1-force.clamp(0,140)/140)*swing
        loaded = (force/140).clamp(0,1)*stance
        clearance = (height/.045).clamp(0,1)*swing
        matching = (unloading+loaded+clearance).sum(1)
        walking = (vx>.2).float() * (1-.8*(self.commands[:,2].abs()/.55).clamp_max(1))
        short = (self.first_contacts*(.17-self.feet_air_time).clamp_min(0)).sum(1)
        shape = self.dt*(15*matching - 32*span_error.clamp_max(.4)
                         - 4*(stance*slip.clamp_max(2)).sum(1)) - 1.8*short
        self.components = (loc+self.weight*walking*shape, man, safe)
        self.rew_buf = sum(self.components)


def initialize(policy, weights):
    # Preserve the source policy exactly at initialization for any phase.
    for key in ('actor.0.weight', 'critic.0.weight'):
        if weights[key].shape[1]+2 == policy.state_dict()[key].shape[1]:
            weights[key] = torch.nn.functional.pad(weights[key], (0,2))
    policy.load_state_dict(weights)
