"""GPU PhysX calibration with a fixed tray and an independent dynamic sphere."""
import json
import math
from pathlib import Path

from isaacgym import gymapi, gymtorch
import torch

TRAY = (0.36, 0.28, 0.012)
RADIUS = 0.025
BALL_MASS = 0.045
FRICTION = 0.6
DT = 0.005


def main():
    gym = gymapi.acquire_gym()
    params = gymapi.SimParams()
    params.dt = DT
    params.substeps = 1
    params.up_axis = gymapi.UP_AXIS_Z
    params.gravity = gymapi.Vec3(0, 0, -9.81)
    params.use_gpu_pipeline = True
    params.physx.use_gpu = True
    params.physx.solver_type = 1
    params.physx.num_position_iterations = 4
    params.physx.num_velocity_iterations = 0
    params.physx.contact_offset = 0.01
    params.physx.rest_offset = 0
    params.physx.bounce_threshold_velocity = 0.5
    params.physx.max_depenetration_velocity = 1
    sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, params)
    if sim is None:
        raise RuntimeError("PhysX simulation creation failed")
    opts = gymapi.AssetOptions()
    opts.fix_base_link = True
    tray = gym.create_box(sim, *TRAY, opts)
    opts = gymapi.AssetOptions()
    opts.density = BALL_MASS / (4 * math.pi * RADIUS**3 / 3)
    opts.linear_damping = opts.angular_damping = 0
    ball = gym.create_sphere(sim, RADIUS, opts)
    angles = [0., 5., -5.] * 8
    balls, trays = [], []
    for i, degrees in enumerate(angles):
        env = gym.create_env(sim, gymapi.Vec3(-1, -1, 0), gymapi.Vec3(1, 1, 2), 6)
        angle = math.radians(degrees)
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(0, 0, 1)
        pose.r = gymapi.Quat.from_axis_angle(gymapi.Vec3(0, 1, 0), angle)
        handle = gym.create_actor(env, tray, pose, "tray", i, 0)
        trays.append(gym.get_actor_index(env, handle, gymapi.DOMAIN_SIM))
        spawn = gymapi.Transform()
        height = RADIUS + TRAY[2] / 2 + 0.001
        spawn.p = gymapi.Vec3(height * math.sin(angle), 0, 1 + height * math.cos(angle))
        sphere = gym.create_actor(env, ball, spawn, "ball", i, 0)
        balls.append(gym.get_actor_index(env, sphere, gymapi.DOMAIN_SIM))
        for actor in (handle, sphere):
            props = gym.get_actor_rigid_shape_properties(env, actor)
            props[0].friction = FRICTION
            props[0].restitution = props[0].rolling_friction = props[0].torsion_friction = 0
            gym.set_actor_rigid_shape_properties(env, actor, props)
    gym.prepare_sim(sim)
    state = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
    gym.refresh_actor_root_state_tensor(sim)
    initial = state.clone()
    ball_ids = torch.tensor(balls, device=state.device)
    tray_ids = torch.tensor(trays, device=state.device)
    theta = torch.tensor(angles, device=state.device).deg2rad()
    picked = torch.arange(len(angles), device=state.device) < 3
    reset_ids = ball_ids[picked].int().contiguous()
    max_drift = 0.
    first_drop = torch.zeros_like(theta)
    for step in range(1, 401):
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.refresh_actor_root_state_tensor(sim)
        relative = state[ball_ids, :3] - state[tray_ids, :3]
        x = relative[:, 0] * theta.cos() - relative[:, 2] * theta.sin()
        max_drift = max(max_drift, relative[theta == 0, :2].norm(dim=1).max().item())
        dropped = (relative[:, 2] < -RADIUS) & (first_drop == 0)
        first_drop[dropped] = step * DT
        if step == 50:
            early_x = x.clone()
            early_spin = state[ball_ids, 11].clone()
            before = state.clone()
            state[reset_ids.long()] = initial[reset_ids.long()]
            gym.set_actor_root_state_tensor_indexed(sim, gymtorch.unwrap_tensor(state),
                                                    gymtorch.unwrap_tensor(reset_ids), reset_ids.numel())
        if step == 51:
            reset_error = (state[reset_ids.long(), :2] - initial[reset_ids.long(), :2]).abs().max().item()
            # Untouched replicas of each angle should advance smoothly across the reset.
            neighbor_jump = (state[ball_ids[~picked], :3] - before[ball_ids[~picked], :3]).norm(dim=1).max().item()
    data = dict(n=len(angles), seconds=400*DT, dt=DT, tray_m=TRAY, ball_radius_m=RADIUS, ball_mass_kg=BALL_MASS,
                friction=FRICTION, max_level_drift_m=max_drift, selected_reset_xy_error_m=reset_error,
                untouched_one_step_max_motion_m=neighbor_jump, groups=[])
    for angle in [0, 5, -5]:
        mask = (torch.tensor(angles, device=state.device) == angle) & ~picked
        data["groups"].append(dict(pitch_deg=angle, n=int(mask.sum()), x_at_250ms_m=early_x[mask].mean().item(),
                                   spin_y_at_250ms_rad_s=early_spin[mask].mean().item(),
                                   drop_fraction=(first_drop[mask]>0).float().mean().item(),
                                   first_drop_s=first_drop[mask].mean().item() or None))
    data["passed"] = bool(max_drift < 0.001 and reset_error < 0.001 and neighbor_jump < 0.003
                          and data["groups"][0]["drop_fraction"] == 0
                          and all(g["x_at_250ms_m"] * (1 if g["pitch_deg"] > 0 else -1) > 0.008
                                  and g["drop_fraction"] == 1 for g in data["groups"][1:]))
    path = Path(__file__).resolve().parents[1] / "results/02_ball_contact.json"
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(data)
    gym.destroy_sim(sim)
    if not data["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
