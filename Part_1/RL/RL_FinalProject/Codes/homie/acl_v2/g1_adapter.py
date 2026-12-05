"""Adapt exactly two scalar operations in the installed G1 step, in memory."""
import inspect
import textwrap
from types import MethodType


def install_ratio_sampler(env, get_ratio, motion=None, count_step=None, probe_noise=None):
    # Preserve the installed implementation of joint limits, interpolation, PD,
    # PhysX, reset and observation handling. Fail explicitly on source drift.
    original = env.step.__func__
    source = textwrap.dedent(inspect.getsource(original))
    replacements = [
        ("min(self.action_curriculum_ratio, 1.0)", "self.acl_next_rho()"),
        ("np.exp(-20 * (1-self.random_upper_ratio*0.99))",
         "torch.exp(-20 * (1-self.random_upper_ratio*0.99))"),
    ]
    if count_step is not None:
        env.acl_count_step = count_step
        replacements.append(("self.current_upper_actions += self.delta_upper_actions",
                             "self.acl_count_step()\n    self.current_upper_actions += self.delta_upper_actions"))
    if probe_noise is not None:
        env.acl_probe_noise = probe_noise
        shape = "self.num_envs, self.num_actions - self.num_lower_dof"
        replacements.extend([
            ("uu = torch.rand(" + shape + ", device=self.device)", "uu = self.acl_probe_noise()"),
            ("torch.rand(" + shape + ").to(self.device)", "self.acl_probe_noise()"),
            ("rand_pos = torch.rand(" + shape + ", device=self.device)", "rand_pos = self.acl_probe_noise()"),
        ])
    if motion is not None:
        # Use the same HOMIE sampling formula, with identical random inputs for
        # every frozen policy. Resets otherwise change the global RNG stream.
        shape = "self.num_envs, self.num_actions - self.num_lower_dof"
        replacements.extend([
            ("uu = torch.rand(" + shape + ", device=self.device)", "uu = self.motion.noise(0)"),
            ("torch.rand(" + shape + ").to(self.device)", "self.motion.noise(1)"),
            ("rand_pos = torch.rand(" + shape + ", device=self.device)", "rand_pos = self.motion.noise(2)"),
            ("self.current_upper_actions += self.delta_upper_actions",
             "    self.motion.on_target()\n    self.current_upper_actions += self.delta_upper_actions"),
            ("self.gym.refresh_dof_state_tensor(self.sim)",
             "self.gym.refresh_dof_state_tensor(self.sim)\n        self.motion.physics_sample()"),
        ])
        env.motion = motion
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError("Unexpected G1 step implementation: missing or repeated " + old)
        source = source.replace(old, new)
    namespace = {}
    exec(compile(source, "<G1 per-environment rho>", "exec"), original.__globals__, namespace)
    env.acl_next_rho = get_ratio
    env.step = MethodType(namespace["step"], env)
