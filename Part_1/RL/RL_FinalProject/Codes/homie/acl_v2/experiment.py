"""Headless ACP experiment for G1. Run via run.sh in the existing AFS runtime."""
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import isaacgym  # Load the Preview 4 native bindings before torch.
import torch
from legged_gym import envs  # register G1
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict

from curriculum import ALPHA, CELLS, DEPTH, EXPLORATION, LEVELS, LOWER, SPEED, TEMPERATURE, feedback, motion_rounds, prior
from joint_commands import TrainingSampler, probe_commands
from baseline import check_alignment
from g1_adapter import install_ratio_sampler
from motion import Motion, sensor_task


OUT = Path(os.environ["ACL_OUT"])
ROLE = os.environ.get("ACL_ROLE", "train")
METHOD = os.environ["ACL_METHOD"]
REPS = int(os.environ["ACL_REPS"])
HORIZON = int(os.environ["ACL_SECONDS"])
INTERVAL = int(os.environ["ACL_INTERVAL"])
TOTAL = int(os.environ["ACL_ITERATIONS"])
SCRIPT = Path(__file__).resolve()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str), encoding="utf-8")


def append_csv(name, row):
    path = OUT / name
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=row.keys())
        if new:
            writer.writeheader()
        writer.writerow(row)


def shared_commands(env, steps):
    """Bank drawn from the original command sampler, shared by replica index."""
    period = int(env.cfg.commands.resampling_time / env.dt)
    ids = torch.arange(REPS, device=env.device)
    bank = []
    for _ in range(steps // period + 2):
        env._resample_commands(ids)
        bank.append(env.commands[ids].clone())
    bank = torch.stack(bank)

    def select(ids_to_update):
        block = env.common_step_counter // period
        env.commands[ids_to_update] = bank[block, ids_to_update % REPS]

    env._resample_commands = select
    return hashlib.sha256(bank.cpu().numpy().tobytes()).hexdigest()


@torch.no_grad()
def measure(env, policy, steps, groups):
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    failed = torch.zeros_like(active)
    count = torch.zeros_like(active, dtype=torch.long)
    sums = torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.float64)
    callback = env._post_physics_step_callback

    def observe_before_command_change():
        score = (env._reward_tracking_x_vel() + env._reward_tracking_y_vel()
                 + env._reward_tracking_ang_vel() + env._reward_tracking_base_height()) / 4
        height = (env.root_states[:, 2] - env.feet_pos[:, :, 2].min(dim=1).values
                  + env.cfg.asset.ankle_sole_distance)
        row = torch.stack((score, (env.base_lin_vel[:, :2] - env.commands[:, :2]).norm(dim=1),
                           (env.base_ang_vel[:, 2] - env.commands[:, 2]).abs(),
                           (height - env.commands[:, 4]).abs()), dim=1)
        sums.add_(torch.where(active[:, None], row, torch.zeros_like(row)))
        callback()

    env._post_physics_step_callback = observe_before_command_change
    try:
        obs = env.get_observations()
        for _ in range(steps):
            count += active.long()
            obs, _, _, done, _, _, _ = env.step(policy(obs))
            failed |= active & done.bool() & ~env.time_out_buf.bool()
            active &= ~done.bool()
    finally:
        env._post_physics_step_callback = callback
    values = torch.cat((sums[:, :1] / steps, failed[:, None].double(),
                        count[:, None] * env.dt, sums[:, 1:] / count[:, None]), dim=1)
    if not torch.isfinite(values).all().item():
        raise ValueError("Nonfinite evaluation data")
    keys = ("score", "failure_rate", "survival_s", "planar_error_m_s",
            "yaw_error_rad_s", "height_error_m")
    means = values.reshape(len(groups), REPS, len(keys)).mean(dim=1).cpu().tolist()
    labels = [dict(lower=g[0], rho=g[1]) if isinstance(g, tuple) else dict(rho=g) for g in groups]
    return [dict(label, **dict(zip(keys, row))) for label, row in zip(labels, means)]


def evaluate(args, env, cfg):
    groups = CELLS if ROLE == "probe" else (1.0,) if ROLE == "target" else LEVELS
    if env.num_envs != len(groups) * REPS:
        raise ValueError("Unequal samples per condition")
    result_path = Path(os.environ["ACL_RESULT"])
    motion = None
    if ROLE == "motion":
        motion = Motion(env, result_path.with_suffix(""), REPS, HORIZON, args.seed + 1,
                        os.environ.get("ACL_UPPER_FORCE", "1") == "1")
    if ROLE in ("probe", "motion"):
        rho_levels = [g[1] for g in CELLS] if ROLE == "probe" else groups
        fixed = torch.tensor(rho_levels, device=env.device).repeat_interleave(REPS)[:, None]
        noise_generator = torch.Generator(device=env.device).manual_seed(args.seed+8302)
        def upper_noise():
            values = torch.rand((REPS, env.num_actions-env.num_lower_dof), device=env.device, generator=noise_generator)
            return values.repeat(len(groups), 1)
        install_ratio_sampler(env, lambda: fixed, motion, probe_noise=upper_noise if ROLE == "probe" else None)
    steps = round(HORIZON / env.dt)
    if steps > env.max_episode_length or abs(steps * env.dt - HORIZON) > 1e-6:
        raise ValueError("Evaluation window exceeds one episode or does not fit control dt")
    bank_hash = (probe_commands(env, steps, REPS, args.seed) if ROLE == "probe" else
                 shared_commands(env, steps + (motion.period if motion else 0)))
    cfg.runner.num_steps_per_env = 1
    runner, _ = task_registry.make_alg_runner(env, args=args, train_cfg=cfg, log_root=None)
    checkpoint = os.environ.get("ACL_CHECKPOINT") or str(OUT / "probe_policy.pt")
    runner.load(checkpoint, load_optimizer=False)
    env.episode_length_buf.zero_()
    if motion:
        summary = motion.record(runner, dict(method=METHOD, iteration=int(os.environ["ACL_ITERATION"]),
                                             checkpoint=checkpoint, seed=args.seed, command_sha256=bank_hash,
                                             policy_file_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()))
        write_json(result_path, summary)
        print("ACL_MOTION_PASS", METHOD, summary["iteration"], "events", summary["events"], motion.path)
        return
    rows = measure(env, runner.get_inference_policy(device=env.device), steps, groups)
    write_json(Path(os.environ["ACL_RESULT"]), dict(rows=rows, command_sha256=bank_hash,
               seed=args.seed, envs=env.num_envs, steps=steps, interactions=env.num_envs * steps))


def run_eval(role, seed, iteration):
    count = REPS * {"target": 1, "probe": len(CELLS), "motion": len(LEVELS)}[role]
    path = OUT / ("%s_%05d.json" % (role, iteration))
    command = [sys.executable, "-u", str(SCRIPT), "--task", "g1", "--headless",
               "--seed", str(seed), "--num_envs", str(count),
               "--rl_device", "cuda:0", "--sim_device", "cuda:0"]
    print("ACL_EVAL_START", METHOD, role, "iteration", iteration, "envs", count, flush=True)
    start = time.monotonic()
    subprocess.run(command, check=True, env=dict(os.environ, ACL_ROLE=role, ACL_RESULT=str(path),
                                                 ACL_ITERATION=str(iteration)))
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, round(time.monotonic() - start, 3)


def train(args, env, cfg):
    sampler = TrainingSampler(env, METHOD, args.seed)

    cfg.runner.logger = "tensorboard"
    full = os.environ.get("ACL_STAGE") == "full"
    cfg.runner.resume = False
    cfg.runner.save_interval = 100 if full else INTERVAL
    runner, cfg = task_registry.make_alg_runner(env, args=args, train_cfg=cfg, log_root=str(OUT / "training"))
    write_json(OUT / "config.json", dict(method=METHOD, seed=args.seed, levels=LEVELS,
               alpha=ALPHA, temperature=TEMPERATURE, exploration_fraction=EXPLORATION, interval=INTERVAL,
               lower_modes=LOWER, prior=prior(METHOD), deep_threshold_m=DEPTH, fast_threshold_m_s=SPEED,
               iterations=TOTAL, reps=REPS, horizon_s=HORIZON, dt=env.dt,
               env=class_to_dict(env.cfg), train=class_to_dict(cfg), graphics_device=env.graphics_device_id))
    if full:
        actual = dict(env=class_to_dict(env.cfg), train=class_to_dict(cfg), args=vars(args))
        source = Path(os.environ["HOMIE_CODE_DIR"]).resolve()
        for obj in (type(env).step, type(runner).learn, type(runner.alg).update, type(runner.alg.actor_critic)):
            if source not in Path(inspect.getfile(obj)).resolve().parents:
                raise RuntimeError("Training loaded a different HomieRL checkout: " + inspect.getfile(obj))
        check_alignment(OUT, actual, METHOD, source, args.seed)
    motion_nodes = motion_rounds(TOTAL, INTERVAL)
    previous = None
    last_target = None
    area = 0.0

    def snapshot(iteration):
        torch.save(dict(model_state_dict=runner.alg.actor_critic.state_dict(), iter=iteration, infos=None),
                   OUT / "probe_policy.pt")

    def assess(iteration):
        nonlocal previous, last_target, area
        probe, probe_time = run_eval("probe", args.seed + 10000, iteration)
        rows = probe["rows"]
        if tuple((r["lower"], r["rho"]) for r in rows) != CELLS:
            raise ValueError("Joint probe cells are missing or misordered")
        mu, delta, next_p = feedback(METHOD, [r["score"] for r in rows],
                                    [r["failure_rate"] for r in rows], previous)
        previous = mu
        lower_draws, samples, exposure = sampler.counts()
        if iteration == 0:
            # The runner reset includes one simulator step outside the PPO budget.
            lower_draws, samples, exposure = [0]*len(LOWER), [0]*len(CELLS), [0]*(len(CELLS)+len(LOWER))
        sampler.set_probabilities(next_p)
        interactions = iteration * env.num_envs * runner.num_steps_per_env
        for i, row in enumerate(rows):
            lower_index = i // len(LEVELS)
            start = lower_index * len(LEVELS)
            marginal = sum(next_p[start:start+len(LEVELS)])
            append_csv("curriculum.csv", dict(iteration=iteration, train_interactions=interactions,
                       **row, mu=mu[i], signed_progress=delta[i],
                       next_probability=next_p[i], next_lower_probability=marginal,
                       next_rho_given_lower=next_p[i]/marginal, draws_since_probe=samples[i],
                       lower_draws_since_probe=lower_draws[lower_index], env_steps_since_probe=exposure[i],
                       lower_reset_wait_steps=exposure[len(CELLS)+lower_index]))
        target, target_time = run_eval("target", args.seed + 20000, iteration)
        row = target["rows"][0]
        if last_target is not None:
            x, y = last_target
            area += (interactions - x) * (row["score"] + y) / 2
        last_target = (interactions, row["score"])
        append_csv("target_curve.csv", dict(iteration=iteration, train_interactions=interactions,
                   **row, score_auc=area, mean_score_auc=area / interactions if interactions else "",
                   command_sha256=target["command_sha256"], probe_interactions=probe["interactions"],
                   target_interactions=target["interactions"], probe_wall_s=probe_time, target_wall_s=target_time))
        print("ACL_ROUND", METHOD, iteration, "probabilities", next_p, "target_score", row["score"], flush=True)

    # Base runner calls log once after each completed PPO update and its timing.
    # One continuous learn() call preserves rollout storage and iteration numbering.
    original_log = runner.log

    def diagnostics(completed):
        feedback_due = completed % INTERVAL == 0 or completed == TOTAL
        if feedback_due or completed in motion_nodes:
            snapshot(completed)
        if feedback_due:
            assess(completed)
        if completed in motion_nodes:
            info, elapsed = run_eval("motion", args.seed + 30000, completed)
            append_csv("motion_budget.csv", dict(iteration=completed, interactions=info["interactions"],
                       seconds=elapsed, events=info["events"], command_sha256=info["command_sha256"],
                       upper_noise_sha256=info["upper_noise_sha256"]))

    def log_with_probe(locs):
        original_log(locs)
        diagnostics(locs["it"] + 1)

    runner.log = log_with_probe
    diagnostics(0)
    runner.learn(num_learning_iterations=TOTAL, init_at_random_ep_len=True)
    runner.writer.flush()
    if not (Path(runner.log_dir) / ("model_%d.pt" % (TOTAL - 1))).is_file():
        raise RuntimeError("Final training checkpoint missing")
    print("ACL_METHOD_PASS", METHOD, OUT)


def main():
    args = get_args()
    args.resume = False
    env_cfg, cfg = task_registry.get_cfgs("g1")
    if ROLE != "train":
        env_cfg.viewer.enable_camera_sensors = False
    if ROLE != "train" or METHOD != "homie":
        env_cfg.env.action_curriculum = False
    if ROLE != "train":
        env_cfg.domain_rand.init_upper_ratio = 1.0
        env_cfg.commands.curriculum = False
        env_cfg.commands.heading_command = False
    if ROLE == "motion" and os.environ.get("ACL_UPPER_FORCE", "1") == "1":
        task_registry.task_classes["g1"] = sensor_task(task_registry.get_task_class("g1"))
    env, _ = task_registry.make_env("g1", args=args, env_cfg=env_cfg)
    try:
        if not args.headless or env.graphics_device_id != -1:
            raise RuntimeError("Expected headless physics with graphics disabled")
        if ROLE == "train":
            train(args, env, cfg)
        else:
            evaluate(args, env, cfg)
    finally:
        env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    main()
