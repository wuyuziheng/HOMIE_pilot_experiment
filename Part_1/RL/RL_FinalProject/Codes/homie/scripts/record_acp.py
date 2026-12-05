"""Assistant-authored fixed-command checkpoint rollout, not a training recording.

Requires a graphics-capable Isaac Gym container. See the monitoring guide.
"""

import hashlib
import json
import math
import os
from pathlib import Path
from types import MethodType

import isaacgym  # Must precede torch imports.
from isaacgym import gymapi
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict
import numpy as np
import torch

from video_output import VideoOutput


def main():
    checkpoint_text = os.environ.get("HOMIE_RECORD_CHECKPOINT", "")
    checkpoint = Path(checkpoint_text)
    if not checkpoint_text or not checkpoint.is_file():
        raise FileNotFoundError("Set HOMIE_RECORD_CHECKPOINT to a fully saved model_*.pt")
    seconds = float(os.environ.get("HOMIE_VIDEO_SECONDS", "10"))
    fps = 25
    width, height = 640, 360
    if not math.isfinite(seconds) or not 0 < seconds <= 20:
        raise ValueError("HOMIE_VIDEO_SECONDS must be in (0, 20]")
    command = [float(os.environ.get(key, default)) for key, default in [
        ("HOMIE_VIDEO_VX", "0.5"), ("HOMIE_VIDEO_VY", "0"),
        ("HOMIE_VIDEO_YAW", "0"), ("HOMIE_VIDEO_HEIGHT", "0.74"),
    ]]
    if not all(math.isfinite(value) for value in command):
        raise ValueError("Video commands must be finite")
    args = get_args()
    args.headless, args.resume = True, False
    if not 1 <= args.num_envs <= 16:
        raise ValueError("Record only 1 to 16 environments; the camera follows env 0")
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.viewer.enable_camera_sensors = True
    env_cfg.terrain.mesh_type = "plane"
    env_cfg.terrain.curriculum = False
    env_cfg.commands.curriculum = False
    env_cfg.commands.heading_command = False
    env_cfg.noise.add_noise = False
    for name in ("randomize_friction", "push_robots", "disturbance",
                 "randomize_payload_mass", "randomize_body_displacement"):
        setattr(env_cfg.domain_rand, name, False)
    env_cfg.env.upper_teleop = False
    train_cfg.runner.resume = False
    print("Creating offscreen graphics. GPU_PHYSICS_PASS alone does not validate rendering.")
    env = None
    sink = None
    completed = False
    output = Path(os.environ["HOMIE_RECORD_DIR"])
    try:
        env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
        if env.graphics_device_id < 0:
            raise RuntimeError("Upload the updated base_task.py to enable offscreen graphics")

        def fixed_commands(task, env_ids):
            task.commands[env_ids, 0] = command[0]
            task.commands[env_ids, 1] = command[1]
            task.commands[env_ids, 2] = command[2]
            task.commands[env_ids, 3] = 0
            task.commands[env_ids, 4] = command[3]

        # Also fixes commands after episode resets and before computing observations.
        env._resample_commands = MethodType(fixed_commands, env)
        env.action_curriculum_ratio = 1.0
        runner, _ = task_registry.make_alg_runner(
            env=env, args=args, train_cfg=train_cfg, log_root=None,
        )
        runner.load(str(checkpoint), load_optimizer=False)
        policy = runner.get_inference_policy(device=env.device)
        obs = env.get_observations()
        camera_props = gymapi.CameraProperties()
        camera_props.width, camera_props.height = width, height
        camera = env.gym.create_camera_sensor(env.envs[0], camera_props)
        if camera < 0:
            raise RuntimeError("Camera creation failed: check GPU Vulkan support and container graphics libraries")
        origin = env.gym.get_env_origin(env.envs[0])
        origin_xyz = np.array([origin.x, origin.y, origin.z])
        sink = VideoOutput(output, fps, width, height)
        resets = 0
        timeline = []
        sim_time = 0.0
        for frame in range(math.ceil(seconds * fps)):
            target_time = (frame + 1) / fps
            with torch.inference_mode():
                while sim_time + 1e-9 < target_time:
                    obs, _, _, dones, _, _, _ = env.step(policy(obs.detach()).detach())
                    resets += int(dones[0].item())
                    sim_time += env.dt
            position = env.root_states[0, :3].detach().cpu().numpy() - origin_xyz
            target = position.copy()
            target[2] = max(0.4, position[2] - 0.15)
            eye = target + np.array([2.5, -2.5, 1.3])
            env.gym.set_camera_location(camera, env.envs[0],
                                        gymapi.Vec3(*eye), gymapi.Vec3(*target))
            env.gym.step_graphics(env.sim)
            env.gym.render_all_camera_sensors(env.sim)
            rgba = env.gym.get_camera_image(env.sim, env.envs[0], camera, gymapi.IMAGE_COLOR)
            rgb = np.ascontiguousarray(np.asarray(rgba).reshape(height, width, 4)[:, :, :3])
            sink.append(rgb)
            timeline.append(sim_time)
        sink.close()
        sink = None
        metadata = {
            "kind": "fixed-command checkpoint rollout, not original training trajectory",
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "command": dict(zip(("vx_m_s", "vy_m_s", "yaw_rad_s", "height_m"), command)),
            "fps": fps, "resolution": [width, height], "frame_sim_times": timeline,
            "env0_resets_including_timeouts": resets,
            "env": class_to_dict(env.cfg), "train": class_to_dict(train_cfg),
            "args": vars(args),
        }
        (output / "video.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        completed = True
        print("VIDEO_PASS: saved policy.mp4 or policy.gif in", output)
    finally:
        if sink is not None:
            sink.close(success=False)
        if env is not None:
            env.gym.destroy_sim(env.sim)
        if not completed:
            print("VIDEO_NOT_COMPLETE: no successful recording was verified")


if __name__ == "__main__":
    main()
