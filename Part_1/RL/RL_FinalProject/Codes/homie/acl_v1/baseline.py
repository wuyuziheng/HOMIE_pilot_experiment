"""Audit full-budget runs against the downloaded November 24 G1 run."""
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE_TASK = "legged_gym/legged_gym/envs/base/base_task.py"
HEADLESS_CAMERA_PATCH = "7f5f892d7e44a6ba0a3aa6785e332cc9cd3ad8e32b17aeb08ecdf9ad5666d83d"
CORE = (
    BASE_TASK,
    "legged_gym/legged_gym/envs/g1/g1_29dof_config.py",
    "legged_gym/legged_gym/envs/base/legged_robot_config.py",
    "legged_gym/legged_gym/envs/base/legged_robot.py",
    "legged_gym/legged_gym/utils/helpers.py",
    "legged_gym/legged_gym/utils/task_registry.py",
    "legged_gym/resources/robots/g1_description/g1.urdf",
    "rsl_rl/rsl_rl/runners/him_on_policy_runner.py",
    "rsl_rl/rsl_rl/algorithms/him_ppo.py",
    "rsl_rl/rsl_rl/modules/him_actor_critic.py",
    "rsl_rl/rsl_rl/modules/him_estimator.py",
    "rsl_rl/rsl_rl/storage/him_rollout_storage.py",
)


def differences(old, new, prefix=""):
    if isinstance(old, dict) and isinstance(new, dict):
        result = []
        for key in sorted(old.keys() | new.keys()):
            result.extend(differences(old.get(key, "<absent>"), new.get(key, "<absent>"),
                                      (prefix + "." + key).lstrip(".")))
        return result
    return [] if old == new else [dict(field=prefix, expected=old, actual=new)]


def check_alignment(out, actual, method, source, seed):
    archive = json.loads((HERE / "reference_config.json").read_text(encoding="utf-8"))
    expected = {k: archive[k] for k in ("env", "train", "args")}
    expected["env"]["env"]["action_curriculum"] = method == "homie"
    for cfg in expected.values():
        cfg["seed"] = seed
    expected["train"]["runner"]["run_name"] = expected["args"]["run_name"] = "train_s%d" % seed
    actual = json.loads(json.dumps(actual, default=str))
    # An explicit false is equivalent to the archived headless camera default.
    if actual["env"]["viewer"].get("enable_camera_sensors") is False:
        actual["env"]["viewer"].pop("enable_camera_sensors")
    diff = differences(expected, actual)
    archived_hashes = json.loads((HERE / "reference_sources.json").read_text(encoding="utf-8"))
    hashes = {}
    for name in CORE:
        raw = (source / name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        lf = raw.replace(b"\r\n", b"\n")
        variants = {digest, hashlib.sha256(lf).hexdigest(), hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}
        matches = archived_hashes[name] in variants
        camera_only = name == BASE_TASK and HEADLESS_CAMERA_PATCH in variants
        hashes[name] = dict(actual=digest, archived=archived_hashes[name], matching_text=matches,
                            accepted_headless_camera_patch=camera_only)
    passed = not diff and all(h["matching_text"] or h["accepted_headless_camera_patch"] for h in hashes.values())
    report = dict(reference_run="train_s1_20261124_070618.Xty1Ik", method=method,
                  train_seed=seed, sampler="upstream" if method == "homie" else "five_condition_" + method,
                  config_differences=diff, core_sources=hashes, passed=passed)
    dest = out / "baseline_alignment.json"
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not passed:
        raise ValueError("Baseline configuration/source mismatch; see " + str(dest) + ": " + str(diff[:3]))
    print("ACL_BASELINE_MATCH", method, dest, flush=True)
