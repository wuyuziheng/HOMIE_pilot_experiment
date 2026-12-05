"""Assistant GPU/PhysX gate; run on ACP, never on real robot hardware."""

from isaacgym import gymapi, gymtorch
import torch


def main():
    print("torch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this worker")
    print("GPU:", torch.cuda.get_device_name(0))
    gym = gymapi.acquire_gym()
    params = gymapi.SimParams()
    params.dt = 1.0 / 60.0
    params.up_axis = gymapi.UP_AXIS_Z
    params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
    params.use_gpu_pipeline = True
    params.physx.use_gpu = True
    sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, params)
    if sim is None:
        raise RuntimeError("Cannot create GPU PhysX simulation")
    try:
        plane = gymapi.PlaneParams()
        plane.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        gym.add_ground(sim, plane)
        env = gym.create_env(
            sim, gymapi.Vec3(-1, -1, 0), gymapi.Vec3(1, 1, 2), 1
        )
        asset = gym.create_box(sim, 0.2, 0.2, 0.2, gymapi.AssetOptions())
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(0.0, 0.0, 1.0)
        gym.create_actor(env, asset, pose, "box", 0, 0)
        gym.prepare_sim(sim)
        state = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
        gym.refresh_actor_root_state_tensor(sim)
        before = state[0, 2].item()
        for _ in range(20):
            gym.simulate(sim)
            gym.fetch_results(sim, True)
            gym.refresh_actor_root_state_tensor(sim)
        torch.cuda.synchronize()
        after = state[0, 2].item()
        if not state.is_cuda or not torch.isfinite(state).all().item():
            raise RuntimeError("GPU state is missing or non-finite")
        if not after < before:
            raise RuntimeError("Gravity check failed: {} -> {}".format(before, after))
        print("GPU_PHYSICS_PASS:", before, "->", after)
    finally:
        gym.destroy_sim(sim)


if __name__ == "__main__":
    main()
