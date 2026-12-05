"""Episode-level command rehearsal for the bimanual carrying task."""
import torch

from bimanual_gait import AlternatingTraining
from turn_stop import set_command

# Straight, mild arc, slow stop, stronger arc, medium stop, reversal,
# full-speed stop, turn-stop-reverse, and pivot-stop-reverse.
WEIGHTS = (
    (1,),
    (.25, .375, .375),
    (.20, .125, .125, .275, .275),
    (.16, .08, .08, .09, .09, .25, .25),
    (.12, .04, .04, .05, .05, .15, .15, .20, .20),
)
SPEED = ((.38,.46), (.38,.48), (.32,.42), (.40,.56), (.40,.52),
         (.40,.62), (.48,.64), (.40,.62), (.40,.62))
YAW = ((0,0), (.16,.25), (0,0), (.28,.43), (0,0),
       (.30,.50), (0,0), (.30,.50), (.30,.50))


class CurriculumTraining(AlternatingTraining):
    stage = 0

    def __init__(self, args):
        super().__init__(args)
        self.skill = torch.zeros_like(self.episode_length_buf)
        self.speed_ranges = self.root_states.new_tensor(SPEED)
        self.yaw_ranges = self.root_states.new_tensor(YAW)
        self.mixtures = [self.root_states.new_tensor(w) for w in WEIGHTS]
        self.cruise = self.target_v.clone()
        self.turn = self.target_w.clone()
        self.reverse = self.target_w.clone()
        self.ball_radius = self.target_v.clone()
        self.switches = self.episode_length_buf.new_zeros(self.num_envs, 4)
        self.command_rng = torch.Generator(device=self.device).manual_seed(args.seed + 702000)

    def release_radius(self, ids):
        return self.ball_radius[ids]

    def _resample_commands(self, ids):
        super()._resample_commands(ids)
        self.commands[ids, 0] = self.cruise[ids]

    def reset_idx(self, ids):
        if len(ids):
            mix = self.mixtures[min(self.stage, len(self.mixtures)-1)]
            skill = torch.multinomial(mix, len(ids), replacement=True, generator=self.command_rng)
            self.skill[ids] = skill
            u = torch.rand(len(ids), 9, device=self.device, generator=self.command_rng)
            low, high = self.speed_ranges[skill].unbind(1)
            self.cruise[ids] = low + (high-low)*u[:,0]
            low, high = self.yaw_ranges[skill].unbind(1)
            sign = torch.where(u[:,1] < .5, -1., 1.)
            self.turn[ids] = sign*(low + (high-low)*u[:,2])
            self.reverse[ids] = -sign*(low + (high-low)*u[:,3])
            durations = torch.stack((1.7+u[:,4], 2.1+u[:,5], 1.8+.9*u[:,6],
                                     2.1+u[:,7]), dim=1)
            self.switches[ids] = (durations/self.dt).long().cumsum(dim=1)
            radius = torch.full_like(low, .014)
            if self.stage >= 5:
                radius[u[:,8] >= .30] = .040
            if self.stage >= 6:
                radius[u[:,8] >= .55] = .075
            self.ball_radius[ids] = radius
        super().reset_idx(ids)

    def training_commands(self):
        a,b,c,d = self.switches.unbind(1)
        t = self.episode_length_buf % (d + round(1.4/self.dt))
        turn1 = (t >= a) & (t < b)
        braking = (self.skill==2) | (self.skill==4) | (self.skill==6) | (self.skill>=7)
        stop = braking & (t >= b) & (t < c)
        arc = (self.skill==1) | (self.skill==3)
        yaw = torch.where(turn1 | (arc & (t>=b) & (t<d)), self.turn, 0.)
        yaw = torch.where((self.skill==5) & (t>=b) & (t<d), self.reverse, yaw)
        yaw = torch.where((self.skill>=7) & (t>=c) & (t<d), self.reverse, yaw)
        self.target_w = torch.where((self.skill==8) & stop, self.turn, yaw)
        self.target_v = torch.where(stop, 0., self.cruise)
        set_command(self, self.target_v, self.target_w)
