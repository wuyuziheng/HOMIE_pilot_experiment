"""Train the shared-reward F policy on unpredictable turn, brake and restart commands."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import isaacgym
import torch
from train import TrainingEnv, get_args, inputs, make_policies, rewards, update, checkpoint


def set_command(env, vx, yaw):
    env.commands[:, 0] = vx
    env.commands[:, 2] = yaw
    env.history[0][:, 0] = vx
    env.history[0][:, 2] = yaw
    for obs in env.observation_sets.values():
        obs[:, 20] = vx
        obs[:, 22] = yaw


class ManeuverEnv(TrainingEnv):
    def __init__(self, args):
        super().__init__(args, with_ball=True, task_protocol=True, progress_protocol=True,
                         tracking_protocol=True, mesh_protocol=True, curriculum_protocol=True)
        self.level = 0.
        self.fixed_offset = torch.zeros(self.num_envs, 2, device=self.device)
        self.duration = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.target_v = torch.zeros(self.num_envs, device=self.device)
        self.target_w = torch.zeros_like(self.target_v)

    def release_radius(self, ids):
        return .014 + .061*self.level

    def reset_idx(self, ids):
        if len(ids):
            rand = torch.rand(len(ids), 2, device=self.device)
            radius = self.release_radius(ids)*rand[:, 0].sqrt()
            angle = 2*torch.pi*rand[:, 1]
            self.fixed_offset[ids] = torch.stack((radius*angle.cos(), radius*angle.sin()), 1)
            self.duration[ids] = 0
        super().reset_idx(ids)

    def training_commands(self):
        ids = (self.duration <= 0).nonzero().flatten()
        if ids.numel():
            rand = torch.rand(len(ids), 5, device=self.device)
            start = self.episode_length_buf[ids] <= 1
            prev_stop = self.target_v[ids] == 0
            stop = ~start & ~prev_stop & (rand[:, 0] < .40)
            vx = .32+.35*rand[:, 1]
            yaw = (.18+.39*rand[:, 2])*(.45+.55*self.level)
            yaw *= torch.where(rand[:, 3] < .5, -1., 1.)
            yaw = torch.where((rand[:, 0] > .80) | start | stop, 0., yaw)
            self.target_v[ids] = torch.where(stop, 0., vx)
            self.target_w[ids] = yaw
            seconds = torch.where(stop, 1.6+1.5*rand[:, 4], 1.7+2.4*rand[:, 4])
            self.duration[ids] = (seconds/self.dt).long()
        set_command(self, self.target_v, self.target_w)
        self.duration -= 1

    def compute_reward(self):
        super().compute_reward()
        loc, man, safe = self.components
        v_err = (self.base_lin_vel[:, :2]-self.commands[:, :2]).norm(dim=1)
        w_err = (self.base_ang_vel[:, 2]-self.commands[:, 2]).abs()
        stopped = self.commands[:, 0] == 0
        # Separate gradients for the two tasks even when the other tracking error is large.
        shaped = 8*torch.exp(-(v_err/.15).square()) + 8*torch.exp(-(w_err/.16).square())
        shaped -= 8*v_err.clamp_max(1.) + 7*w_err.clamp_max(1.5)
        shaped += stopped*(9*torch.exp(-(v_err/.08).square()) - 12*v_err.clamp_max(1.))
        self.components = (loc+self.dt*shaped, man, safe)
        self.rew_buf = sum(self.components)


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--initial', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--save-every', type=int, default=80)
    p.add_argument('--lr', type=float, default=.0002)
    opt, rest = p.parse_known_args()
    sys.argv = [sys.argv[0]]+rest
    args = get_args()
    env = ManeuverEnv(args)
    env.reset()
    policies = make_policies(env, 'F')
    initial = torch.load(opt.initial, map_location='cpu')
    assert initial['config']['method']=='F' and initial['config']['mesh_protocol']
    for policy, weights in zip(policies, initial['policies']):
        policy.load_state_dict(weights)
    optimizers = [torch.optim.Adam(p.parameters(), lr=opt.lr) for p in policies]
    out = opt.out
    out.mkdir(exist_ok=True, parents=True)
    log = (out/'iterations.jsonl').open('x', buffering=1)
    cfg = dict(initial['config'], seed=args.seed, num_envs=env.num_envs, lr=opt.lr,
               horizon=32, epochs=4, minibatch=4096, maneuver=True, initial=str(opt.initial),
               initial_hash=hashlib.sha256(opt.initial.read_bytes()).hexdigest(), max_iterations=args.max_iterations)
    (out/'config.json').write_text(json.dumps(cfg, indent=2))
    for iteration in range(1, args.max_iterations+1):
        env.level = min(1., (iteration-1)/100)
        begin = time.monotonic()
        rows = [[] for _ in policies]
        metrics = torch.zeros(6, device=env.device)
        with torch.no_grad():
            for t in range(32):
                env.training_commands()
                states = [(a.clone(), c.clone()) for a,c in inputs(env,'F')]
                dists = [p.distribution(a) for p,(a,c) in zip(policies,states)]
                acts = [d.sample() for d in dists]
                values = [p.value(c) for p,(a,c) in zip(policies,states)]
                _,_,_,done,_,_,_ = env.step(torch.cat(acts,1))
                terminal = inputs(env,'F',terminal=True)
                timeout = env.time_out_buf & ~(env.fall|env.drop|env.interference|env.stalled)
                rs = rewards(env,'F')
                assert rs[0] is rs[1]
                for i,(a,c) in enumerate(states):
                    bonus = .99*timeout*policies[i].value(terminal[i][1])
                    rows[i].append((a,c,acts[i],dists[i].log_prob(acts[i]).sum(1),values[i],rs[i]+bonus,
                                    done.bool().clone(),c[:,:0]))
                metrics += torch.stack(((env.target_w!=0).float().mean(),(env.target_v==0).float().mean(),
                                        env.fall.float().mean(),env.drop.float().mean(),
                                        (env.base_ang_vel[:,2]-env.target_w).abs().mean(),
                                        (env.base_lin_vel[:,0]-env.target_v).abs().mean()))
            last = [p.value(c) for p,(_,c) in zip(policies,inputs(env,'F'))]
        losses = [update(p,o,r,v,4,4096) for p,o,r,v in zip(policies,optimizers,rows,last)]
        assert all(torch.isfinite(torch.tensor(x)).all() for x in losses)
        vals = (metrics/32).tolist()
        row = dict(iteration=iteration, steps=iteration*32*env.num_envs, wall_s=time.monotonic()-begin,
                   level=env.level, turn_fraction=vals[0], stop_fraction=vals[1], fall_step=vals[2],
                   drop_step=vals[3], yaw_mae=vals[4], forward_mae=vals[5], losses=losses)
        log.write(json.dumps(row)+'\n')
        if iteration%opt.save_every==0 or iteration==args.max_iterations:
            checkpoint(out/f'model_{iteration:06d}.pt',dict(config=cfg,iteration=iteration,
                       policies=[p.state_dict() for p in policies], optimizers=[o.state_dict() for o in optimizers]))


if __name__=='__main__':
    main()
