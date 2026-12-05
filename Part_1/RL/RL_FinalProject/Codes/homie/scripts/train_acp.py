"""ACP entry point using upstream APIs without editing the source snapshot."""

import hashlib
import json
import os
from pathlib import Path

import isaacgym  # Import before torch and upstream modules.
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict


def main():
    args = get_args()
    args.headless = True
    resume_requested = args.resume
    checkpoint = os.environ.get("HOMIE_RESUME_PATH", "")
    if resume_requested and not Path(checkpoint).is_file():
        raise FileNotFoundError("HOMIE_RESUME_PATH must name an existing checkpoint")

    # Avoid the upstream hardcoded ./example_model.pt resume branch.
    args.resume = False
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    train_cfg.runner.logger = "tensorboard"
    train_cfg.runner.resume = False
    train_cfg.runner.save_interval = int(os.environ.get("HOMIE_SAVE_INTERVAL", "10"))
    if train_cfg.runner.save_interval <= 0:
        raise ValueError("HOMIE_SAVE_INTERVAL must be positive")
    record_dir = Path(os.environ["HOMIE_RECORD_DIR"])
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    runner, train_cfg = task_registry.make_alg_runner(
        env=env, args=args, train_cfg=train_cfg, log_root=str(record_dir / "training")
    )
    config = {
        "env": class_to_dict(env.cfg),
        "train": class_to_dict(train_cfg),
        "args": vars(args),
        "resume_requested": resume_requested,
        "resume_path": checkpoint if resume_requested else None,
    }
    (record_dir / "config.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )
    source = Path(os.environ["HOMIE_CODE_DIR"])
    hashes = {}
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".urdf", ".yaml", ".txt"}:
            hashes[str(path.relative_to(source))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (record_dir / "source-text-sha256.json").write_text(
        json.dumps(hashes, indent=2), encoding="utf-8"
    )
    if resume_requested:
        print("Loading explicit checkpoint:", checkpoint)
        runner.load(checkpoint)
    print("Training logs:", runner.log_dir)
    runner.learn(
        num_learning_iterations=train_cfg.runner.max_iterations,
        init_at_random_ep_len=True,
    )


if __name__ == "__main__":
    main()
