"""Read-only measurements in a separate, fixed-policy G1 simulation."""
import csv
import gzip
import hashlib
import json
from contextlib import ExitStack

import numpy as np
import torch

from curriculum import LEVELS
from heatmaps import ANGLE_EDGES, SPEED_EDGES, plot_window


def difficulty_table(path, one_second=False):
    """Same bins at all checkpoints, one vote per event, including failures."""
    angle_edges, speed_edges = ANGLE_EDGES, SPEED_EDGES
    prefix = "window1s_" if one_second else ""
    flags = ("pre_push", "pre_cmd_change", "window1s_push", "window1s_cmd_change", "window1s_censored"
             ) if one_second else ("pre_push", "pre_cmd_change", "segment_push", "segment_cmd_change")
    totals = {}
    with gzip.open(path / "events.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            if not row["slope_change_rms_rad_s"] or any(int(row[k]) for k in flags):
                continue
            a = np.searchsorted(angle_edges, np.degrees(float(row["plan_rms_rad"])), side="right")
            v = np.searchsorted(speed_edges, np.degrees(float(row["slope_change_rms_rad_s"])), side="right")
            key = (float(row["rho"]), int(a), int(v))
            total = totals.setdefault(key, np.zeros(5))
            total += [1, int(row[prefix + "failed"]), float(row[prefix + "planar_error_m_s"]),
                      float(row[prefix + "torso_xy_rate_peak_rad_s"]), float(row[prefix + "observed_s"])]
    name = "difficulty_bins_1s.csv" if one_second else "difficulty_bins.csv"
    with (path / name).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rho", "plan_min_deg", "plan_max_deg", "slope_change_min_deg_s",
                         "slope_change_max_deg_s", "n", "failure_rate", "mean_planar_error_m_s",
                         "mean_torso_peak_rad_s", "mean_observed_s"])
        for (rho, a, v), total in sorted(totals.items()):
            writer.writerow([rho, ([0.] + angle_edges)[a], (angle_edges + ["inf"])[a],
                             ([0.] + speed_edges)[v], (speed_edges + ["inf"])[v],
                             int(total[0]), *(total[1:] / total[0])])
    return int(sum(row[0] for row in totals.values()))


def cpu(tensor):
    return tensor.detach().cpu().numpy().copy()


def sensor_task(base):
    class SensorG1(base):
        def _create_envs(self):
            super()._create_envs()
            for handle, actor in zip(self.envs, self.actor_handles):
                self.gym.enable_actor_dof_force_sensors(handle, actor)
    return SensorG1


class Motion:
    def __init__(self, env, path, reps, seconds, seed, use_sensor):
        self.env, self.path, self.reps = env, path, reps
        self.period = int(env.cfg.domain_rand.upper_interval)
        self.window = round(1.0 / env.dt)
        if self.period < self.window or abs(self.window * env.dt - 1) > 1e-6:
            raise ValueError("A full 1 s tracking window must fit the upper-body period")
        self.dec = env.cfg.control.decimation
        self.dt = env.sim_params.dt
        self.pre, self.post = round(.1 / self.dt), round(.2 / self.dt)
        self.blocks = round(seconds / (self.period * env.dt))
        self.lower = env.num_lower_dof
        self.upper = env.num_dof - self.lower
        self.limits = cpu(env.torque_limits[:self.lower])
        self.selected = np.arange(len(LEVELS)) * reps
        noise = np.random.RandomState(seed).uniform(size=(
            self.blocks + 1, 3, env.num_envs, self.upper)).astype(np.float32)
        self.noise_hash = hashlib.sha256(noise.tobytes()).hexdigest()
        self.bank = torch.as_tensor(noise, device=env.device)
        self.sensor = None
        self.sensor_peak = 0.
        if use_sensor:
            from isaacgym import gymtorch
            self.sensor = gymtorch.wrap_tensor(env.gym.acquire_dof_force_tensor(env.sim)).view(
                env.num_envs, env.num_dof)
        self.samples = None  # runner.reset takes one zero-action control step

    def noise(self, channel):
        return self.bank[self.env.common_step_counter // self.period, channel]

    def physics_sample(self):
        if self.samples is None:
            return
        env = self.env
        parts = [env.dof_pos[:, self.lower:], env.dof_vel[:, self.lower:], env.torques[:, :self.lower]]
        if self.sensor is not None:
            env.gym.refresh_dof_force_tensor(env.sim)
            parts.append(self.sensor[:, self.lower:])
        self.samples.append(torch.cat(parts, dim=1))

    def collect(self, policy, controls):
        """Collect one segment, including the last physical sample before an automatic reset."""
        env = self.env
        self.samples = []
        statuses, pushes = [], []
        q0 = cpu(env.dof_pos[:, self.lower:])
        v0 = cpu(env.dof_vel[:, self.lower:])
        contacts = cpu(env.contact_forces[:, env.feet_indices, :].norm(dim=2) > 1)
        commands = cpu(env.commands[:, [0, 1, 2, 4]])
        start = cpu(env.current_upper_actions)
        old_slope = cpu(env.delta_upper_actions) * env.cfg.control.action_scale / env.dt
        callback, push = env._post_physics_step_callback, env._push_robots
        resample = env._resample_commands
        all_ids = torch.arange(env.num_envs, device=env.device)
        cmd_period = int(env.cfg.commands.resampling_time / env.dt)

        def mark_push():
            pushes[-1] = True
            push()

        def before_reset():
            height = (env.root_states[:, 2] - env.feet_pos[:, :, 2].min(1).values
                      + env.cfg.asset.ankle_sole_distance)
            metrics = [(env.base_lin_vel[:, :2] - env.commands[:, :2]).norm(dim=1),
                       (env.base_ang_vel[:, 2] - env.commands[:, 2]).abs(),
                       (height - env.commands[:, 4]).abs(),
                       env.rigid_body_states[:, env.torso_body_index, 10:12].norm(dim=1)]
            old = env.commands.clone()
            callback()
            # Apply the shared command bank on the global clock even after a reset.
            if env.common_step_counter % cmd_period == 0:
                resample(all_ids)
            metrics.append((env.commands != old).any(dim=1))
            statuses.append(torch.stack(metrics, dim=1))

        env._post_physics_step_callback, env._push_robots = before_reset, mark_push
        done_list, timeouts = [], []
        plan = None
        try:
            for step in range(controls):
                pushes.append(False)
                _, _, _, done, _, _, _ = env.step(policy(env.get_observations()))
                done_list.append(done.clone().bool())
                timeouts.append(env.time_out_buf.clone().bool())
                if step == 0:
                    # The first control step may already have reset the robot.
                    # on_target captured its sampled endpoint before interpolation.
                    plan = self.sampled_plan
        finally:
            env._post_physics_step_callback, env._push_robots = callback, push
        data = cpu(torch.stack(self.samples))
        self.samples = None
        if len(data) != controls * self.dec or not np.isfinite(data).all():
            raise ValueError("Missing/nonfinite physics samples")
        status = cpu(torch.stack(statuses))
        if not np.isfinite(status).all():
            raise ValueError("Nonfinite tracking response")
        return dict(q0=q0, v0=v0, contacts=contacts, commands=commands, old_slope=old_slope,
                    start=start, plan=plan, samples=data, status=status,
                    done=cpu(torch.stack(done_list)), timeout=cpu(torch.stack(timeouts)),
                    push=np.array(pushes))

    def on_target(self):
        self.sampled_plan = cpu(self.env.random_upper_actions)

    @torch.no_grad()
    def record(self, runner, meta):
        env = self.env
        policy = runner.get_inference_policy(device=env.device)
        warm = (-env.common_step_counter) % self.period
        if warm * self.dec < self.pre or env.common_step_counter != 1:
            raise ValueError("Unexpected runner reset or insufficient pre-boundary window")
        self.path.mkdir(parents=True)
        self.sampled_plan = None
        initial_valid = ~cpu(env.reset_buf.bool())
        previous = self.collect(policy, warm)
        history = initial_valid & ~previous["done"].any(axis=0)
        n = env.num_envs
        episodes = previous["done"].sum(axis=0)
        turns = np.zeros((len(LEVELS), self.upper, 2), dtype=np.int64)
        with ExitStack() as stack:
            def writer(name, header):
                stream = stack.enter_context(gzip.open(self.path / name, "wt", newline="", compresslevel=1))
                w = csv.writer(stream)
                w.writerow(header.split())
                return w
            events = writer("events.csv.gz", "segment env episode rho start_step observed_s failed timeout "
                            "complete_window pre_observed_s post_observed_s pre_push post_push segment_push pre_cmd_change post_cmd_change "
                            "segment_cmd_change contact0 contact1 vx_cmd vy_cmd yaw_cmd height_cmd "
                            "plan_rms_rad slope_change_rms_rad_s planar_error_m_s yaw_error_rad_s "
                            "height_error_m torso_xy_rate_peak_rad_s "
                            "window1s_observed_s window1s_failed window1s_censored window1s_push "
                            "window1s_cmd_change window1s_planar_error_m_s window1s_torso_xy_rate_peak_rad_s")
            joints = writer("upper_joints.csv.gz", "segment env joint q_start_cmd_rad q_end_cmd_rad "
                            "plan_rad old_slope_rad_s new_slope_rad_s slope_change_rad_s reversal "
                            "actual_net_rad actual_path_rad pre_acc_rms post_acc_rms post_acc_peak "
                            "sensor_pre_abs_mean_nm sensor_post_abs_peak_nm sensor_peak_minus_pre_nm sensor_first_delta_nm")
            legs = writer("lower_torques.csv.gz", "segment env joint pre_abs_mean_nm post_abs_peak_nm "
                          "peak_minus_pre_nm post_fraction_near_limit first_delta_nm")
            for block in range(self.blocks):
                start_step = env.common_step_counter
                current = self.collect(policy, self.period)
                self.emit(block, start_step, previous, current, history, episodes, turns, events, joints, legs)
                episodes += current["done"].sum(axis=0)
                history = ~current["done"].any(axis=0)
                previous = current
        with (self.path / "reversals.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rho", "joint", "reversals", "eligible", "rate"])
            for gi, rho in enumerate(LEVELS):
                for j, name in enumerate(env.dof_names[self.lower:]):
                    hits, eligible = turns[gi, j]
                    w.writerow([rho, name, hits, eligible, hits / eligible if eligible else ""])
        meta.update(events=n * self.blocks, segments=self.blocks, envs=n, warmup_steps=warm,
                    interactions=n * (warm + self.blocks * self.period), physics_dt=self.dt,
                    control_dt=env.dt, pre_samples=self.pre, post_samples=self.post,
                    upper_sensor=self.sensor is not None, upper_noise_sha256=self.noise_hash,
                    joints=list(env.dof_names), foot_bodies=[env.body_names[i] for i in cpu(env.feet_indices)],
                    trace_env_ids=self.selected.tolist(), eligible_binned_events=difficulty_table(self.path),
                    eligible_binned_events_1s=difficulty_table(self.path, one_second=True),
                    upper_period_steps=self.period, response_steps=self.window,
                    upper_sensor_abs_max_nm=self.sensor_peak if self.sensor is not None else None)
        plot_window(self.path, meta.get("method", "test"), meta.get("iteration", -1))
        if self.sensor is not None and self.sensor_peak == 0:
            print("ACL_SENSOR_ALL_ZERO: check DOF sensor before interpreting upper torque")
        (self.path / "protocol.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
        return meta

    def emit(self, block, start_step, prev, cur, history, episodes, turns, events, joints, legs):
        env, u, lo = self.env, self.upper, self.lower
        scale = env.cfg.control.action_scale
        dt = self.dt
        data = cur["samples"]
        # The first control step may terminate. Its physical samples are valid;
        # all samples after that reset belong to a different episode.
        has_done = cur["done"].any(axis=0)
        lengths = np.where(has_done, cur["done"].argmax(axis=0) + 1, self.period)
        offset = cpu(env.default_dof_pos)[0, lo:]
        start = offset + cur["start"] * scale
        end = offset + cur["plan"] * scale
        delta = end - start
        slope = delta / (self.period * env.dt)
        old = cur["old_slope"]
        # Time after the most recent reset, in whole control steps.
        prior_steps = np.where(prev["done"].any(axis=0),
                               prev["done"][::-1].argmax(axis=0), len(prev["done"]))
        trace = []
        for i, steps in enumerate(lengths):
            gi = i // self.reps
            prior = min(prior_steps[i] * self.dec, self.pre)
            past = prev["samples"][len(prev["samples"])-prior:, i]
            segment = data[:steps*self.dec, i]
            post = segment[:self.post]
            q, v = segment[:, :u], segment[:, u:2*u]
            acc = np.diff(v[:self.post], axis=0, prepend=cur["v0"][None, i]) / dt
            # Include the first pre-window acceleration only with a same-episode predecessor.
            pre_v = past[:, u:2*u]
            if prior_steps[i]*self.dec > prior and len(prev["samples"]) > prior:
                pre_v = prev["samples"][-prior-1:, i, u:2*u]
            pre_acc = np.diff(pre_v, axis=0) / dt
            path = np.abs(np.diff(q, axis=0, prepend=cur["q0"][None, i])).sum(axis=0)
            dv = slope[i] - old[i]
            eligible = history[i] & (np.abs(slope[i]) > .01) & (np.abs(old[i]) > .01)
            rev = eligible & (slope[i] * old[i] < 0)
            turns[gi, :, 0] += rev
            turns[gi, :, 1] += eligible
            counts = len(post) // self.dec
            st = cur["status"][:steps, i]
            window = st[:self.window]
            terminal_in_window = has_done[i] and steps <= self.window
            timed_out = bool(cur["timeout"][steps-1, i])
            pc = prior // self.dec
            pre_status = prev["status"][len(prev["status"])-pc:, i]
            contacts = cur["contacts"][i] if prior else ("", "")
            events.writerow([block, i, episodes[i], LEVELS[gi], start_step, steps*env.dt,
                             int(has_done[i] and not cur["timeout"][steps-1, i]),
                             int(has_done[i] and cur["timeout"][steps-1, i]), int(steps == self.period),
                             prior*dt, len(post)*dt,
                             int(prev["push"][len(prev["push"])-pc:].any()), int(cur["push"][:counts].any()),
                             int(cur["push"][:steps].any()), int(pre_status[:, 4].any()),
                             int(st[:counts, 4].any()), int(st[:, 4].any()), *contacts, *cur["commands"][i],
                             np.sqrt(np.mean(delta[i]**2)), np.sqrt(np.mean(dv**2)) if history[i] else "",
                             *st[:, :3].mean(axis=0), st[:, 3].max(),
                             len(window)*env.dt, int(terminal_in_window and not timed_out),
                             int(terminal_in_window and timed_out and steps < self.window),
                             int(cur["push"][:len(window)].any()), int(window[:, 4].any()),
                             window[:, 0].mean(), window[:, 3].max()])
            peak = np.max(np.abs(acc), axis=0)
            rms = np.sqrt(np.mean(acc**2, axis=0))
            pre_rms = np.sqrt(np.mean(pre_acc**2, axis=0)) if len(pre_acc) else [""]*u
            tau = 2*u
            base = np.abs(past[:, tau:]).mean(axis=0) if prior else None
            maximum = np.abs(post[:, tau:]).max(axis=0)
            if self.sensor is not None:
                self.sensor_peak = max(self.sensor_peak, float(maximum[lo:].max()))
            near = (np.abs(post[:, tau:tau+lo]) >= .95 * self.limits).mean(axis=0)
            for j, name in enumerate(env.dof_names[lo:]):
                sensor = ["", "", "", ""]
                if self.sensor is not None:
                    sensor = [base[lo+j] if prior else "", maximum[lo+j],
                              maximum[lo+j]-base[lo+j] if prior else "",
                              post[0,tau+lo+j]-past[-1,tau+lo+j] if prior else ""]
                joints.writerow([block, i, name, start[i,j], end[i,j], delta[i,j],
                                 old[i,j] if history[i] else "", slope[i,j], dv[j] if history[i] else "",
                                 int(rev[j]) if eligible[j] else "", q[-1,j]-cur["q0"][i,j], path[j],
                                 pre_rms[j], rms[j], peak[j], *sensor])
            for j, name in enumerate(env.dof_names[:lo]):
                legs.writerow([block, i, name, base[j] if prior else "", maximum[j],
                               maximum[j]-base[j] if prior else "", near[j],
                               post[0,tau+j]-past[-1,tau+j] if prior else ""])
            if i in self.selected:
                raw = np.full((self.pre+self.post, data.shape[-1]), np.nan, dtype=np.float32)
                raw[self.pre-prior:self.pre] = past
                raw[self.pre:self.pre+len(post)] = post
                trace.append(raw)
        np.savez_compressed(self.path / ("trace_%03d.npz" % block),
                            t_s=(np.arange(-self.pre, self.post)+1)*dt,
                            env_ids=self.selected, data=np.stack(trace),
                            q_boundary=cur["q0"][self.selected], v_boundary=cur["v0"][self.selected])
