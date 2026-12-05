"""Headless PPO/IPPO/MAPPO entry point for the common tray task."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import isaacgym
import torch
from torch import nn
from torch.distributions import Normal
import legged_gym.envs
from legged_gym.utils import get_args
from rsl_rl.modules import HIMActorCritic
from training_env import TrainingEnv

ROOT = Path(__file__).resolve().parents[1]


def mlp(inputs, outputs, widths):
    layers = []
    for width in widths:
        layers.extend((nn.Linear(inputs, width), nn.ELU()))
        inputs = width
    layers.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*layers)


class Policy(nn.Module):
    def __init__(self, actor_size, critic_size, action_size, width, homie, actor_seed=None):
        super().__init__()
        self.homie = homie
        if homie:
            self.original = HIMActorCritic(actor_size, critic_size, 76, 79, 6, 1, 12,
                                           actor_hidden_dims=[512,256,256], critic_hidden_dims=[512,256,256])
        else:
            if actor_seed is None:
                self.actor = mlp(actor_size, action_size, [width, width])
                self.critic = mlp(critic_size, 1, [width, width])
                nn.init.orthogonal_(self.actor[-1].weight, gain=0.02)
            else:
                # Isolate the actor draw from the critic sizes in paired cold-start runs.
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(actor_seed)
                    self.actor = mlp(actor_size, action_size, [width, width])
                    nn.init.orthogonal_(self.actor[-1].weight, gain=0.02)
                self.critic = mlp(critic_size, 1, [width, width])
            nn.init.zeros_(self.actor[-1].bias)
            self.log_std = nn.Parameter(torch.full((action_size,), -0.35))


    def distribution(self, x):
        if self.homie:
            self.original.update_distribution(x)
            return self.original.distribution
        return Normal(self.actor(x), self.log_std.clamp(-4,1).exp())

    def value(self, x):
        net = self.original.critic if self.homie else self.critic
        return net(x).squeeze(-1)


class BrakingPolicy(Policy):
    def __init__(self,*args):
        from copy import deepcopy
        super().__init__(*args)
        self.braking_actor=deepcopy(self.actor)

    def distribution(self,x):
        # Only the current forward command selects the expert; both learn from the same reward.
        moving=x[:,20:21]>0
        mean=torch.where(moving,self.actor(x),self.braking_actor(x))
        return Normal(mean,self.log_std.clamp(-4,1).exp())


def inputs(env, method, terminal=False):
    sets = env.terminal_sets if terminal else env.observation_sets
    if method == "A":
        return [(env.obs_buf, env.privileged_obs_buf)]
    if method == "B":
        return [(sets["full"], sets["global_state"])]
    return [(sets[agent], sets[agent] if method in "CD" else sets["global_state"]) for agent in ("lower","upper")]


def rewards(env, method):
    loc, man, safe = env.components
    if method == "A":
        return [loc + safe]
    if method in "CE":
        return [loc + safe, man + safe]
    return [loc + man + safe] * (1 if method == "B" else 2)


def make_policies(env, method, actor_seed=None):
    sizes = [12] if method == "A" else [27] if method == "B" else [12,15]
    policy=BrakingPolicy if getattr(env,"split_braking",False) else Policy
    return [policy(a.shape[1], c.shape[1], n, 256 if method=="B" else 176, method=="A",
                   None if actor_seed is None else actor_seed+i).to(env.device)
            for i,((a,c),n) in enumerate(zip(inputs(env, method),sizes))]


def compute_gae(value, reward, done, last_value):
    advantage = torch.empty_like(reward)
    gae = torch.zeros_like(last_value)
    for t in reversed(range(len(reward))):
        future = last_value if t == len(reward)-1 else value[t+1]
        delta = reward[t] + 0.99 * (~done[t]) * future - value[t]
        gae = delta + 0.99 * 0.95 * (~done[t]) * gae
        advantage[t] = gae
    return advantage


def update(policy, optimizer, transitions, last_value, epochs, minibatch_size, guard=None):
    obs, critic, action, old_logp, value, reward, done, successor = map(torch.stack, zip(*transitions))
    advantage = compute_gae(value, reward, done, last_value)
    target = (value+advantage).flatten()
    advantage = advantage.flatten()
    advantage = (advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
    obs, critic, action, old_logp, value, successor = (x.flatten(0,1) for x in (obs,critic,action,old_logp,value,successor))
    total = torch.zeros(3, device=obs.device)
    batches = 0
    for _ in range(epochs):
        order = torch.randperm(len(target), device=obs.device)
        for indices in order.split(minibatch_size):
            dist = policy.distribution(obs[indices])
            logp = dist.log_prob(action[indices]).sum(1)
            ratio = (logp-old_logp[indices]).exp()
            adv = advantage[indices]
            actor_loss = -torch.minimum(ratio*adv, ratio.clamp(.8,1.2)*adv).mean()
            prediction = policy.value(critic[indices])
            value_loss = (prediction-target[indices]).square().mean()
            entropy = dist.entropy().sum(1).mean()
            loss = actor_loss + 0.5*value_loss - .005*entropy
            if guard is not None:
                loss = loss + 2.0*guard.penalty(policy)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.)
            optimizer.step()
            if policy.homie:
                policy.original.std.data.clamp_(0.05,2.)
                policy.original.update_estimator(obs[indices], successor[indices])
            total += torch.stack((actor_loss.detach(),value_loss.detach(),entropy.detach()))
            batches += 1
            if guard is not None and batches >= guard.max_batches:
                return (total/batches).tolist()
    return (total/batches).tolist()


def checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--method", choices=list("ABCDEF"), required=True)
    parser.add_argument("--stage", type=int, choices=[1,2], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tracking-protocol", action="store_true")
    parser.add_argument("--progress-protocol", action="store_true")
    parser.add_argument("--task-protocol", action="store_true")
    parser.add_argument("--mesh-protocol", action="store_true")
    parser.add_argument("--curriculum-protocol", action="store_true")
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--save-initial", action="store_true")
    parser.add_argument("--save-every", type=int, default=100)
    opt, other = parser.parse_known_args()
    sys.argv = [sys.argv[0]]+other
    args = get_args()
    if not args.num_envs or not args.max_iterations:
        parser.error("Set --num_envs and --max_iterations.")
    opt.out.mkdir(parents=True, exist_ok=True)
    log = opt.out/"iterations.jsonl"
    if log.exists():
        raise FileExistsError(str(log))
    Normal.set_default_validate_args(False)
    env = TrainingEnv(args, with_ball=opt.stage==2, task_protocol=opt.task_protocol, progress_protocol=opt.progress_protocol,
                      tracking_protocol=opt.tracking_protocol, mesh_protocol=opt.mesh_protocol,
                      curriculum_protocol=opt.curriculum_protocol)
    if opt.curriculum_protocol and not (opt.tracking_protocol and opt.progress_protocol and opt.mesh_protocol):
        parser.error("The Stage 2 curriculum uses mesh contact and three-axis tracking")
    env.reset()
    method = opt.method
    policies = make_policies(env, method)
    optimizers = [torch.optim.Adam(p.parameters(),lr=3e-4) for p in policies]
    meta = dict(method=method, stage=opt.stage, task_protocol=opt.task_protocol, progress_protocol=opt.progress_protocol, tracking_protocol=opt.tracking_protocol, seed=args.seed, num_envs=env.num_envs, horizon=opt.horizon,
                mesh_protocol=opt.mesh_protocol, curriculum_protocol=opt.curriculum_protocol,
                curriculum_base_steps=25165824 if opt.curriculum_protocol else 0,
                curriculum_ramp_steps=25165824 if opt.curriculum_protocol else 0,
                epochs=opt.epochs,minibatch=opt.minibatch, lr=3e-4, gamma=.99, gae_lambda=.95,
                ratio_clip=.2, entropy_coef=.005, value_loss_coef=.5, grad_norm=1., gpu=torch.cuda.get_device_name(), dt=env.dt,
                params=[sum(x.numel() for x in p.parameters()) for p in policies],
                actor_critic_dims=[(a.shape[1],c.shape[1]) for a,c in inputs(env, method)])
    (opt.out/"config.json").write_text(json.dumps(meta, indent=2)+"\n")
    if opt.save_initial:
        checkpoint(opt.out/"model_000000.pt",dict(config=meta,iteration=0,policies=[p.state_dict() for p in policies]))
    for iteration in range(1,args.max_iterations+1):
        if opt.curriculum_protocol:
            collected = (iteration-1)*env.num_envs*opt.horizon
            env.tracking_weight = min(1., max(0., (collected-meta["curriculum_base_steps"])/meta["curriculum_ramp_steps"]))
        transitions = [[] for p in policies]
        metrics = torch.zeros(8, device=env.device)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(opt.horizon):
                states = inputs(env, method)
                # The base environment reuses selected buffers across simulator steps.
                states = [(a.clone(),c.clone()) for a,c in states]
                dists = [p.distribution(a) for p,(a,c) in zip(policies, states)]
                acts = [d.sample() for d in dists]
                values = [p.value(c) for p,(a,c) in zip(policies, states)]
                _, _, _, done, _, reset_ids, last_priv = env.step(torch.cat(acts, dim=1))
                returns = rewards(env, method)
                terminal = inputs(env, method, terminal=True)
                timeout = env.time_out_buf & ~(env.fall | env.drop | env.interference | env.stalled)
                for i,(a,c) in enumerate(states):
                    if method=="A":
                        successor = env.privileged_obs_buf.clone()
                        successor[reset_ids] = last_priv
                    else:
                        successor = terminal[i][1]
                    # Use the pre-reset value only at a truncated time limit.
                    bonus = 0.99*timeout*policies[i].value(successor)
                    auxiliary = successor if method=="A" else successor[:, :0]
                    transitions[i].append((a,c,acts[i],dists[i].log_prob(acts[i]).sum(1),values[i],returns[i]+bonus,
                                           done.bool().clone(),auxiliary))
                loc, man, safe = env.components
                metrics += torch.stack((loc.mean(), man.mean(), safe.mean(), done.sum(), env.fall.sum(),
                                        env.drop.sum(), env.ball_rel[:, :2].square().sum(1).mean(),
                                        (env.base_lin_vel[:,0]-env.commands[:,0]).square().mean()))
            last = [p.value(c) for p,(_,c) in zip(policies,inputs(env,method))]
        torch.cuda.synchronize()
        sampled = time.perf_counter()
        losses = [update(p, o, t, v, opt.epochs, opt.minibatch) for p,o,t,v in zip(policies,optimizers,transitions,last)]
        torch.cuda.synchronize()
        end = time.perf_counter()
        steps = env.num_envs*opt.horizon
        m = metrics.tolist()
        row = dict(end_wall_epoch=time.time(), iteration=iteration, steps=iteration*steps, sample_s=sampled-start, learn_s=end-sampled,
                   fps=steps/(end-start), peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,
                   tracking_weight=env.tracking_weight, reward_components=[x/opt.horizon for x in m[:3]], resets=m[3], falls=m[4], drops=m[5],
                   ball_rmse=(m[6]/opt.horizon)**.5, vx_rmse=(m[7]/opt.horizon)**.5, losses=losses)
        if not all(torch.isfinite(torch.tensor(v)).all() for v in losses):
            raise FloatingPointError(str(row))
        with log.open("a") as f:
            f.write(json.dumps(row)+"\n")
        print(row,flush=True)
        if iteration%opt.save_every==0 or iteration==args.max_iterations:
            checkpoint(opt.out/("model_%06d.pt"%iteration), dict(config=meta,iteration=iteration,
                       policies=[p.state_dict() for p in policies],optimizers=[o.state_dict() for o in optimizers]))


if __name__ == "__main__":
    main()
