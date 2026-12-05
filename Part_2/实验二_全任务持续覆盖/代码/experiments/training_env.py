"""State and reward routing for the A–F comparisons."""
import torch
from isaacgym.torch_utils import quat_apply, quat_rotate_inverse

from tray_env import TrayEnv
from ball_contact import RADIUS
from tray_asset import TRAY
from mesh_contact import HandContact


class TrainingEnv(TrayEnv):
    # Strict defaults preserve the historical task outside the three-stage trainer.
    contact_mode = 'terminate'
    contact_tolerance = .001
    severe_contact_tolerance = .001
    contact_penalty = 0.

    def __init__(self, args, with_ball, task_protocol=False, progress_protocol=False, tracking_protocol=False,
                 mesh_protocol=False, curriculum_protocol=False):
        super().__init__(args, with_ball)
        self.task_protocol = task_protocol
        self.progress_protocol = progress_protocol
        self.tracking_protocol = tracking_protocol
        self.curriculum_protocol = curriculum_protocol
        self.tracking_weight = 1.
        self.mesh_contact = None
        if mesh_protocol:
            from mesh_contact import MeshContact
            if not task_protocol or not with_ball:
                raise ValueError("Mesh contact requires the Stage 2 task protocol")
            self.mesh_contact = MeshContact(RADIUS)
        self.hand_contact = HandContact()
        self.hand_indices = [self.body_names.index(name) for name in self.hand_contact.names]
        self.forward_distance = torch.zeros(self.num_envs, device=self.device)
        self.demanded_distance = torch.zeros_like(self.forward_distance)
        self.history = None
        self.observation_sets = {}
        self.terminal_sets = {}

    def check_termination(self):
        super().check_termination()
        self.interference = torch.zeros_like(self.fall)
        if self.mesh_contact is not None:
            indices = [self.torso_body_index, self.left_hand_index, self.right_hand_index]
            bodies = self.rigid_body_states[:, indices, :7].flatten(1)
            sphere = self.all_root_states[self.ball_indices.long(), :3]
            frame = torch.cat((self.tray[:, :7], bodies, sphere), dim=1)
            flags = self.mesh_contact.query(frame.cpu().numpy())
            self.contact_kinds = torch.from_numpy(flags).to(self.device)
            self.interference = self.contact_kinds.any(1)
            self.reset_buf |= self.interference
        elif self.task_protocol:
            # This legacy proxy checks tray
            # intrusion into a compact torso volume and gestures intercepting the ball.
            half = self.tray.new_tensor(TRAY) / 2
            torso = self.rigid_body_states[:, self.torso_body_index]
            for z in (0.04, 0.15, 0.24):
                offset = torch.zeros_like(torso[:, :3])
                offset[:, 2] = z
                center = torso[:, :3] + quat_apply(torso[:, 3:7], offset)
                local = quat_rotate_inverse(self.tray[:, 3:7], center - self.tray[:, :3])
                distance = (local.abs()-half).clamp_min(0).norm(dim=1)
                self.interference |= distance < 0.092
            if self.with_ball:
                sphere = self.all_root_states[self.ball_indices.long(), :3]
                for body in (self.left_hand_index, self.right_hand_index):
                    hand = self.rigid_body_states[:, body]
                    ball_in_hand = quat_rotate_inverse(hand[:, 3:7], sphere-hand[:, :3])
                    nearest = ball_in_hand[:, 0].clamp(0,0.12)
                    delta = ball_in_hand.clone()
                    delta[:, 0] -= nearest
                    self.interference |= delta.norm(dim=1) < RADIUS + 0.023
            self.reset_buf |= self.interference

        hand_poses = self.rigid_body_states[:, self.hand_indices, :7].flatten(1)
        ball_position = (self.all_root_states[self.ball_indices.long(), :3] if self.with_ball
                         else self.tray[:, :3])
        hand_frame = torch.cat((self.tray[:, :7], hand_poses, ball_position), dim=1)
        hits = self.hand_contact.query(hand_frame.cpu().numpy(), RADIUS if self.with_ball else 0.,
                                       tolerance=self.contact_tolerance)
        if getattr(self,'record_hand_links',False):
            self.link_tray_hits=hits[:,:,0]
        left = self.hand_contact.left
        left_hits = torch.as_tensor(hits[:,left].any(axis=1), device=self.device)
        right_hits = torch.as_tensor(hits[:,~left].any(axis=1), device=self.device)
        self.hand_tray = torch.stack((left_hits[:,0],right_hits[:,0]), dim=1)
        self.hand_ball = torch.stack((left_hits[:,1],right_hits[:,1]), dim=1)
        if self.contact_mode not in ('record_only','penalty','terminate'):
            raise ValueError(f'Unknown contact mode: {self.contact_mode}')
        tray_terminal = self.hand_tray
        if self.contact_mode != 'terminate' and self.severe_contact_tolerance > self.contact_tolerance:
            severe = self.hand_contact.query(hand_frame.cpu().numpy(), RADIUS if self.with_ball else 0.,
                                             tolerance=self.severe_contact_tolerance)
            severe_left = torch.as_tensor(severe[:,left].any(axis=1), device=self.device)
            severe_right = torch.as_tensor(severe[:,~left].any(axis=1), device=self.device)
            tray_terminal = torch.stack((severe_left[:,0],severe_right[:,0]), dim=1)
        # Hand-ball contact is never relaxed. Only shallow hand/tray penetration is staged.
        self.interference |= tray_terminal.any(1) | self.hand_ball.any(1)
        self.reset_buf |= self.interference

        self.stalled = torch.zeros_like(self.fall)
        if self.progress_protocol:
            self.forward_distance += self.base_lin_vel[:, 0] * self.dt
            self.demanded_distance += self.commands[:, 0] * self.dt
            end_window = self.episode_length_buf.remainder(round(2/self.dt)) == 0
            if self.tracking_weight >= .5:
                self.stalled = end_window & (self.demanded_distance > 0.25) & (self.forward_distance < 0.35*self.demanded_distance)
            self.reset_buf |= self.stalled
            self.forward_distance[end_window] = 0
            self.demanded_distance[end_window] = 0

    def reset_idx(self, ids):
        super().reset_idx(ids)
        self.forward_distance[ids] = 0
        self.demanded_distance[ids] = 0

    def compute_reward(self):
        dt = self.dt
        # Preserve the G1 tracking, stability and gait terms with their original coefficients.
        # Route whole-body regularization separately so each agent receives it once.
        regularizers = {"action_rate", "smoothness", "joint_power", "dof_pos_limits", "torques",
                        "dof_vel_limits", "torque_limits", "dof_acc", "dof_vel"}
        loc = torch.zeros(self.num_envs, device=self.device)
        safe = torch.zeros_like(loc)
        for name, func in zip(self.reward_names, self.reward_functions):
            if name == "joint_power":
                # Lower-body applied torques have physical units under mixed-drive control.
                value = (self.torques[:, :12] * self.dof_vel[:, :12]).abs().sum(1)
            else:
                value = func()
            term = value * self.reward_scales[name]
            if name in regularizers:
                safe += term
            else:
                loc += term
        if self.progress_protocol:
            error = self.base_lin_vel[:, 0] - self.commands[:, 0]
            if self.tracking_protocol:
                planar = self.base_lin_vel[:, :2] - self.commands[:, :2]
                yaw_error = self.base_ang_vel[:, 2] - self.commands[:, 2]
                error = (planar.square().sum(1) + ((0.22/0.28)*yaw_error).square()).sqrt()
            agreement = 1 - (error.abs() / self.commands[:,0].abs().clamp_min(0.35)).clamp_max(2.)
            tracking = torch.exp(-(error / 0.22).square())
            if self.curriculum_protocol:
                loc += dt * self.tracking_weight * (12 * tracking + 6 * agreement.clamp_min(0))
            else:
                loc += dt * (12 * (tracking - 0.5) + 6 * agreement)
        grasp = self.grasp_error.norm(dim=1)
        pos = (self.tray_body - self.center).norm(dim=1)
        tilt = (-self.tray_gravity[:, 2]).clamp(-1,1).acos()
        if self.with_ball:
            xy = self.ball_rel[:, :2].norm(dim=1)
            speed = self.ball_vel[:, :2].norm(dim=1)
            man = 3.0*torch.exp(-(xy / 0.07).square()) + torch.exp(-(speed / 0.35).square())
            man -= 3 * (tilt - 0.35).clamp_min(0).square()
        else:
            man = 3.0*torch.exp(-(tilt / 0.16).square()) - 0.025*self.tray[:, 10:13].square().sum(1)
        man = dt*(man + torch.exp(-(grasp / 0.04).square()) + torch.exp(-(pos / 0.06).square()))
        safe -= 2. * (self.fall | self.drop | self.interference | self.stalled).float()
        if self.contact_mode == 'penalty' and self.contact_penalty:
            safe -= dt*self.contact_penalty*self.hand_tray.any(1).float()
        self.lower_power_step = (self.torques[:, :12] * self.dof_vel[:, :12]).abs().sum(1) * dt
        self.components = (loc, man, safe)
        self.rew_buf = loc + man + safe
        self.episode_sums.clear()  # This runner logs physical outcomes and individual components directly.

    def _frames(self):
        imu = self.rigid_body_states[:, self.imu_index]
        imu_vel = quat_rotate_inverse(imu[:, 3:7], imu[:, 10:13])
        imu_gravity = quat_rotate_inverse(imu[:, 3:7], self.gravity_vec)
        common = torch.cat((self.commands[:, :3], self.commands[:, 4:5], imu_vel*0.25, imu_gravity,
                            self.tray_body, self.tray_gravity, self.ball_rel[:, :2]*5, self.ball_vel[:, :2]), dim=1)
        pos = self.dof_pos-self.default_dof_pos
        low = torch.cat((pos[:, :12], self.dof_vel[:, :12]*0.05, self.actions[:, :12],
                         self.contact_filt.float()), dim=1)
        high = torch.cat((pos[:, 12:], self.dof_vel[:, 12:]*0.05, self.actions[:, 12:], self.grasp_error), dim=1)
        privileged = torch.cat((self.base_lin_vel, self.contact_forces[:, self.feet_indices].flatten(1)*0.005), dim=1)
        return (common, low, high, privileged)

    @staticmethod
    def _sets(frames, previous):
        common, low, high, priv = frames
        c0, l0, h0 = previous
        shared = torch.cat((c0, common), dim=1)
        lower = torch.cat((l0, low), dim=1)
        upper = torch.cat((h0, high), dim=1)
        full = torch.cat((shared, lower, upper), dim=1)
        return dict(lower=torch.cat((shared, lower), dim=1), upper=torch.cat((shared, upper), dim=1),
                    full=full, global_state=torch.cat((full, priv), dim=1))

    def compute_termination_observations(self, ids):
        # Called after physics and before resets. Retain the correct state for time-limit bootstrap.
        self.next_frames = self._frames()
        previous = self.history if self.history is not None else self.next_frames[:3]
        self.terminal_sets = self._sets(self.next_frames, previous)
        return super().compute_termination_observations(ids)

    def compute_observations(self):
        super().compute_observations()
        frames = self.next_frames
        ids = self.reset_buf.bool()
        if ids.any():
            # Isaac Gym updates body transforms on the next simulate(). Use the analytical
            # reset pose for reset rows and clear all history across the episode boundary.
            c, lo, hi, priv = [item.clone() for item in frames]
            c[ids] = 0
            c[ids, :3] = self.commands[ids, :3]
            c[ids, 3] = self.commands[ids, 4]
            c[ids, 9] = c[ids, 15] = -1
            c[ids, 10:13] = self.center
            if self.with_ball:
                relative = self.all_root_states[self.ball_indices[ids].long(), :3] - self.root_states[ids, :3] - self.center
                c[ids, 16:18] = relative[:, :2] * 5
            lo[ids] = 0
            hi[ids] = 0
            priv[ids] = 0
            frames = (c, lo, hi, priv)
            reset_obs = torch.zeros(ids.sum().item(), self.num_one_step_obs, device=self.device)
            reset_obs[:, :3] = self.commands[ids, :3]*self.commands_scale
            reset_obs[:, 3] = self.commands[ids, 4]
            reset_obs[:, 9] = -1
            self.obs_buf[ids] = reset_obs.repeat(1,self.actor_history_length)
            self.privileged_obs_buf[ids] = torch.cat((reset_obs, priv[ids, :3]), dim=1)
        previous = list(self.history) if self.history is not None else list(frames[:3])
        previous = [torch.where(ids[:, None], current, old) for current, old in zip(frames, previous)]
        self.observation_sets = self._sets(frames, previous)
        self.history = frames[:3]
