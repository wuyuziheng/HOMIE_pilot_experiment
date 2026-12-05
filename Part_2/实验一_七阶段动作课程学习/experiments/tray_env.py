"""HomieRL task with a left-palm-mounted tray and an optional rolling ball."""
import math

from isaacgym import gymapi, gymtorch
from isaacgym.torch_utils import quat_apply, quat_conjugate, quat_from_euler_xyz, quat_mul, quat_rotate_inverse
import torch

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.g1.g1_29dof_config import G1RoughCfg
from legged_gym.utils.helpers import class_to_dict, parse_sim_params, set_seed
from ball_contact import BALL_MASS, FRICTION, RADIUS
from tray_asset import CENTER, MOUNT, TRAY, make_asset, palm_in_tray


class TrayEnv(LeggedRobot):
    def __init__(self, args, with_ball=True):
        cfg = G1RoughCfg()
        flat_palms = getattr(self, "flat_palms", False)
        self.wrist_tray_contact = getattr(args, 'wrist_tray_contact', False)
        if self.wrist_tray_contact and not flat_palms:
            raise ValueError('Selective wrist/tray contact requires the two-palm grasp')
        self.asset_folder, path, angles, jacobians = make_asset(flat_palms)
        cfg.asset.file = str(path)
        cfg.init_state.default_joint_angles = dict(cfg.init_state.default_joint_angles)
        cfg.init_state.default_joint_angles.update(angles)
        cfg.env.num_envs = args.num_envs
        cfg.env.action_curriculum = False
        cfg.noise.add_noise = False
        for name in dir(cfg.domain_rand):
            if name.startswith("randomize_") or name in ("delay", "push_robots"):
                setattr(cfg.domain_rand, name, False)
        self.with_ball = with_ball
        self.ball_indices_list = []
        self.command_speed = None
        self.fixed_offset = None
        self.feedback = None
        set_seed(args.seed if args.seed is not None else 11)
        sim_params = parse_sim_params(args, {"sim": class_to_dict(cfg.sim)})
        super().__init__(cfg, sim_params, args.physics_engine, args.sim_device, args.headless)
        self.tray_index = self.body_names.index("carrying_tray")
        self.center = torch.tensor(CENTER, device=self.device, dtype=torch.float)
        self.mount = torch.tensor(MOUNT, device=self.device, dtype=torch.float)
        self.right_offset = self.mount * self.mount.new_tensor([-1., 1., -1.])
        if flat_palms:
            self.right_offset = self.mount.new_tensor(palm_in_tray("right")[0])
        self.ball_indices = torch.tensor(self.ball_indices_list, dtype=torch.int32, device=self.device)
        self.first_action = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self.ball_kp = 0.65
        self.ball_kd = 0.32
        self.pitch_bias = -0.19
        self.roll_bias = -0.04
        self.filter_weight = 0.25
        self.filtered_vel = torch.zeros(self.num_envs, 2, device=self.device)
        self.inv_jac = []
        for j in jacobians:
            jac = torch.tensor(j, dtype=torch.float, device=self.device)
            self.inv_jac.append(torch.linalg.solve(jac @ jac.T + 0.03**2 * torch.eye(6, device=self.device), jac).T)
        self.arm_columns = []
        for side in ("left", "right"):
            indices = [i for i, name in enumerate(self.dof_names)
                       if name.startswith(side) and any(k in name for k in ["wrist", "elbow", "shoulder"])]
            self.arm_columns.append(torch.tensor(indices, device=self.device))

    def _add_task_actors(self, env, env_id):
        # Fixed tray is part of the robot. Apply the same material as the fixed test.
        body = self.gym.find_actor_rigid_body_index(env, self.actor_handles[-1], "carrying_tray", gymapi.DOMAIN_ACTOR)
        shapes = self.gym.get_actor_rigid_body_shape_indices(env, self.actor_handles[-1])
        props = self.gym.get_actor_rigid_shape_properties(env, self.actor_handles[-1])
        # Each welded hand shares a filter bit with the tray. A free right hand
        # collides with the tray. Both hands remain in the independent mesh guard.
        if env_id == 0:
            self.hand_shape_masks = {}
            self.wrist_contact_shapes = set()
            for name, index in self.gym.get_actor_rigid_body_dict(env, self.actor_handles[-1]).items():
                if "_hand_" in name or "_wrist_" in name:
                    indices = shapes[index]
                    if indices.count == 0:
                        raise RuntimeError(f"Missing hand collider for {name}")
                    for j in range(indices.start, indices.start + indices.count):
                        self.hand_shape_masks[j] = 1 if name.startswith("left_") else 2
                        if name.endswith(('_wrist_roll_link', '_wrist_pitch_link')):
                            self.wrist_contact_shapes.add(j)
        for j, mask in self.hand_shape_masks.items():
            props[j].filter = mask
            props[j].contact_offset = .002
        props[shapes[body].start].filter = 3 if getattr(self,"flat_palms",False) else 1
        if self.wrist_tray_contact:
            # Give the tray its own two filter bits. Preserve every other original pair.
            tray_shape = shapes[body].start
            old_masks = [int(p.filter) for p in props]
            left_bit, right_bit = 1 << 24, 1 << 25
            if env_id == 0:
                assert len(self.wrist_contact_shapes) >= 4
                assert not any(mask & (left_bit | right_bit) for mask in old_masks)
            for j, mask in enumerate(old_masks):
                if j == tray_shape:
                    props[j].filter = left_bit | right_bit
                elif j not in self.wrist_contact_shapes:
                    props[j].filter = mask | (left_bit if mask & 1 else 0) | (right_bit if mask & 2 else 0)
            if env_id == 0:
                for j in range(len(props)):
                    for k in range(j):
                        opened = (j == tray_shape and k in self.wrist_contact_shapes) or (k == tray_shape and j in self.wrist_contact_shapes)
                        before = bool(old_masks[j] & old_masks[k])
                        after = bool(props[j].filter & props[k].filter)
                        assert (before and not after) if opened else before == after
        props[shapes[body].start].contact_offset = .002
        props[shapes[body].start].friction = FRICTION
        props[shapes[body].start].restitution = 0.
        self.gym.set_actor_rigid_shape_properties(env, self.actor_handles[-1], props)
        if not self.with_ball:
            return
        if env_id == 0:
            opts = gymapi.AssetOptions()
            opts.density = BALL_MASS / (4 * math.pi * RADIUS**3 / 3)
            opts.linear_damping = opts.angular_damping = 0.
            self.ball_asset = self.gym.create_sphere(self.sim, RADIUS, opts)
            self.spawn_origins = self.env_origins.cpu().numpy()
        pose = gymapi.Transform()
        x, y, z = self.spawn_origins[env_id]
        pose.p = gymapi.Vec3(float(x+CENTER[0]), float(y), float(z+1.0))
        sphere = self.gym.create_actor(env, self.ball_asset, pose, "ball", env_id, 0)
        props = self.gym.get_actor_rigid_shape_properties(env, sphere)
        props[0].friction = FRICTION
        props[0].restitution = props[0].rolling_friction = props[0].torsion_friction = 0.
        self.gym.set_actor_rigid_shape_properties(env, sphere, props)
        self.ball_indices_list.append(self.gym.get_actor_index(env, sphere, gymapi.DOMAIN_SIM))

    def refresh_actor_rigid_shape_props(self, env_ids):
        # Shapes have a fixed material for all training and evaluation episodes.
        return

    def _resample_commands(self, ids):
        self.commands[ids] = 0.
        self.commands[ids, 0] = (0.35 + 0.30 * torch.rand(len(ids), device=self.device)
                                 if self.command_speed is None else self.command_speed[ids])
        self.commands[ids, 4] = 0.74

    def _post_physics_step_callback(self):
        self.update_task_state()

    def _reset_root_states(self, ids):
        self.root_states[ids] = self.base_init_state
        self.root_states[ids, :3] += self.env_origins[ids]
        actors = self.robot_actor_indices[ids]
        if self.with_ball:
            sphere = self.ball_indices[ids]
            self.all_root_states[sphere.long()] = self.root_states[ids]
            offset = torch.zeros(len(ids), 3, device=self.device)
            if self.fixed_offset is None:
                offset[:, :2].uniform_(-0.012, 0.012)
            else:
                offset[:, :2] = self.fixed_offset[ids]
            offset[:, 2] = RADIUS + TRAY[2]/2 + 0.001
            self.all_root_states[sphere.long(), :3] += self.center + offset
            actors = torch.cat((actors, sphere))
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.all_root_states),
                                                     gymtorch.unwrap_tensor(actors), len(actors))
        self.first_action[ids] = True
        self.filtered_vel[ids] = 0.

    def update_task_state(self):
        t = self.rigid_body_states[:, self.tray_index]
        self.tray = t
        if self.with_ball:
            ball = self.all_root_states[self.ball_indices.long()]
            delta = ball[:, :3] - t[:, :3]
            self.ball_rel = quat_rotate_inverse(t[:, 3:7], delta)
            self.ball_vel = quat_rotate_inverse(t[:, 3:7], ball[:, 7:10] - t[:, 7:10]
                                                - torch.cross(t[:, 10:13], delta, dim=1))
        else:
            self.ball_rel = torch.zeros_like(t[:, :3])
            self.ball_vel = torch.zeros_like(t[:, :3])
        self.tray_body = quat_rotate_inverse(self.base_quat, t[:, :3] - self.root_states[:, :3])
        right = self.rigid_body_states[:, self.right_hand_index, :3]
        self.grasp_error = quat_rotate_inverse(t[:, 3:7], right - t[:, :3]) - self.right_offset
        self.tray_gravity = quat_rotate_inverse(t[:, 3:7], self.gravity_vec)
        self.drop = ((self.ball_rel[:, 2] < -RADIUS)
                     | (self.ball_rel[:, 0].abs() > TRAY[0]/2 + RADIUS)
                     | (self.ball_rel[:, 1].abs() > TRAY[1]/2 + RADIUS))

    def check_termination(self):
        super().check_termination()
        self.fall = self.gravity_termination_buf | (self.contact_forces[:, self.termination_contact_indices].norm(dim=2)>10).any(1)
        self.reset_buf |= self.drop

    def _joint_actions(self, actions):
        if actions.size(1) == self.num_dof:
            return actions
        if actions.size(1) != 12:
            raise ValueError("Expected 12 leg actions or 27 full-body actions")
        upper = torch.zeros(self.num_envs, 15, device=self.device)
        if hasattr(self, "tray"):
            upper = self.ik_upper()
        upper[self.first_action] = 0
        self.first_action.fill_(False)
        return torch.cat((actions, upper), dim=1)

    def ik_upper(self):
        gain = 1. if self.feedback is None else self.feedback[:, None]
        self.filtered_vel.lerp_(self.ball_vel[:, :2], self.filter_weight)
        correction = ((self.ball_kp * self.ball_rel[:, :2] + self.ball_kd * self.filtered_vel) * gain).clamp(-0.35, 0.35)
        target_q = quat_from_euler_xyz(correction[:, 1] + self.roll_bias,
                                       -correction[:, 0] + self.pitch_bias, self.yaw.flatten())
        desired = quat_mul(quat_conjugate(self.base_quat), target_q)
        rotation = 2 * desired[:, :3] * torch.sign(desired[:, 3:])
        result = torch.zeros_like(self.dof_pos)
        # Linearized damped IK about the URDF reset grasp. Both palms follow one rigid target.
        for cols, inverse, offset in zip(self.arm_columns, self.inv_jac, (-self.mount, self.right_offset)):
            translation = quat_apply(desired, offset.expand(self.num_envs, -1)) - offset
            delta = torch.cat((translation, rotation), dim=1) @ inverse.T
            target = (self.default_dof_pos[:, cols] + delta).clamp(self.hard_dof_pos_limits[cols, 0],
                                                                    self.hard_dof_pos_limits[cols, 1])
            result[:, cols] = (target - self.default_dof_pos[:, cols]) / self.cfg.control.action_scale
        return result[:, 12:]
