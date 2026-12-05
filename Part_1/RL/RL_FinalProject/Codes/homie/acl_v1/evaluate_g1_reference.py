"""G1 checkpoint evaluation, authored for the course project, based on HOMIE IV-A.

One first episode per environment; the four error columns are time means per
environment, then equally weighted across environments. See protocol.json.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    import isaacgym  # Preview 4 loads its native bindings before torch.
import torch


METRICS = (
    ("linear_velocity_error", "m/s"),
    ("yaw_rate_error", "rad/s"),
    ("height_error", "m"),
    ("actor_symmetry_loss", "1"),
    ("living_time", "s"),
)


def tracking_errors(env):
    # Called after the simulator refreshes state but before command resampling
    # and automatic reset. Height follows _reward_tracking_base_height.
    height = (env.root_states[:, 2] - env.feet_pos[:, :, 2].min(dim=1).values
              + env.cfg.asset.ankle_sole_distance)
    return torch.stack((
        (env.base_lin_vel[:, :2] - env.commands[:, :2]).norm(dim=1),
        (env.base_ang_vel[:, 2] - env.commands[:, 2]).abs(),
        (height - env.commands[:, 4]).abs(),
    ), dim=1)


@torch.no_grad()
def evaluate(env, policy, alg, steps):
    counts = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    totals = torch.zeros((env.num_envs, 4), dtype=torch.float64, device=env.device)
    active = torch.ones_like(counts, dtype=torch.bool)
    previous_callback = env._post_physics_step_callback

    def measure_then_resample():
        errors = tracking_errors(env)
        totals[:, :3].add_(torch.where(active[:, None], errors, 0.0))
        previous_callback()

    env._post_physics_step_callback = measure_then_resample
    try:
        obs = env.get_observations()
        for _ in range(steps):
            action = policy(obs)
            mirrored_action = policy(alg.flip_g1_actor_obs(obs))
            symmetry = (mirrored_action - alg.flip_g1_actions(action)).square().sum(dim=1)
            totals[:, 3].add_(torch.where(active, symmetry, 0.0))
            counts.add_(active.long())
            obs, _, _, done, _, _, _ = env.step(action)
            active = active & ~done.bool()
    finally:
        env._post_physics_step_callback = previous_callback
    values = torch.cat((totals / counts[:, None], counts[:, None].double() * env.dt), dim=1)
    if not torch.isfinite(values).all().item():
        raise ValueError("Non-finite first-episode metric; inspect the checkpoint and simulator")
    return values.cpu(), counts.cpu(), active.cpu()


def write_results(output, values, counts, active, metadata):
    with (output / "per_environment.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["env_id", "steps", "terminated_within_window"] + [k for k, _ in METRICS])
        for idx, row in enumerate(values.tolist()):
            writer.writerow([idx, counts[idx].item(), int(not active[idx].item())] + row)
    metadata["first_episodes_terminated"] = int((~active).sum().item())
    metadata["valid_transitions"] = counts.sum().item()
    (output / "protocol.json").write_text(json.dumps(metadata, indent=2, allow_nan=False, default=str))
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "unit", "single_checkpoint_mean"])
        for (name, unit), value in zip(METRICS, values.mean(dim=0).tolist()):
            writer.writerow([name, unit, value])
            print(f"{name}: {value:.6f} {unit}")


def main():
    from legged_gym import envs  # registers g1
    from legged_gym.utils import get_args, task_registry
    from legged_gym.utils.helpers import class_to_dict

    args = get_args()
    checkpoint = Path(os.environ["HOMIE_RECORD_CHECKPOINT"]).resolve(strict=True)
    output = Path(os.environ["HOMIE_RECORD_DIR"])
    env_cfg, train_cfg = task_registry.get_cfgs(args.task)
    env_cfg.env.action_curriculum = False
    env_cfg.domain_rand.init_upper_ratio = 1.0
    env_cfg.commands.curriculum = False
    env_cfg.commands.heading_command = False
    env_cfg.viewer.enable_camera_sensors = False
    args.resume = False
    # Runner needs storage only during construction. No learning batches are used.
    train_cfg.runner.num_steps_per_env = 1
    env, _ = task_registry.make_env(args.task, args=args, env_cfg=env_cfg)
    try:
        runner, _ = task_registry.make_alg_runner(env, args=args, train_cfg=train_cfg, log_root=None)
        runner.load(str(checkpoint), load_optimizer=False)
        policy = runner.get_inference_policy(device=env.device)
        # Runner.reset already took one zero-action initialization step.
        env.episode_length_buf.zero_()
        steps = round(20.0 / env.dt)
        if abs(steps * env.dt - 20.0) > 1e-6 or env.action_curriculum_ratio != 1.0:
            raise ValueError("Expected a 20-second window and a fixed full upper-body range")
        values, counts, active = evaluate(env, policy, runner.alg, steps)
        write_results(output, values, counts, active, {
            "source": "HOMIE IV-A, Table II; course-project implementation",
            "checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "evaluation_seed": args.seed, "num_envs": env.num_envs, "horizon_s": 20,
            "dt": env.dt, "steps": steps, "upper_body_ratio": env.action_curriculum_ratio,
            "metric_definitions": [
                "L2 norm of body-frame planar velocity minus commanded (vx, vy)",
                "absolute body-frame yaw-rate error",
                "absolute error of root z minus lower foot z plus ankle-to-sole offset",
                "sum across 12 actions of squared difference: policy(mirror(obs)) vs mirror(policy(obs))",
                "time from first policy action to first termination, capped at 20 s",
            ],
            "aggregation": "Terminal transition included. Average first within each initial episode, then across environments. Later reset episodes excluded.",
            "initialization": "One zero-action step from runner.reset precedes the timed window.",
            "sampling": "G1 source command sampler, training observation noise and domain randomization; upper-body ratio fixed to 1.",
            "env_config": class_to_dict(env.cfg),
        })
        print("EVAL_PASS", output / "metrics.csv")
    finally:
        env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    main()
