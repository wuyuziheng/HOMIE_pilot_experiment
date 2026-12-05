"""Check interpreter and native library isolation; no GPU is required."""

import argparse
import ctypes
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", type=Path, required=True)
    args = parser.parse_args()
    prefix = args.prefix.resolve()
    if sys.version_info[:2] != (3, 8) or Path(sys.prefix).resolve() != prefix:
        raise RuntimeError("Wrong interpreter: {} / {}".format(sys.version, sys.prefix))
    print("Python:", sys.executable)
    print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH"))
    for name in ("libX11.so.6", "libGL.so.1", "libXext.so.6"):
        ctypes.CDLL(name)
    import isaacgym
    import torch
    import numpy
    import legged_gym
    import rsl_rl
    from torch.utils.tensorboard import SummaryWriter

    print("Isaac Gym:", isaacgym.__file__)
    print("torch:", torch.__version__, torch.__file__)
    print("torch CUDA runtime:", torch.version.cuda)
    print("numpy:", numpy.__version__)
    print("legged_gym:", legged_gym.__file__)
    print("rsl_rl:", rsl_rl.__file__)
    for path in (Path(torch.__file__), Path(torch._C.__file__)):
        if prefix not in path.resolve().parents:
            raise RuntimeError("torch loaded outside selected environment: " + str(path))
    mapped = set()
    maps = Path("/proc/self/maps")
    if maps.exists():
        for line in maps.read_text().splitlines():
            if "libtorch_python.so" in line:
                path = Path(line.split()[-1])
                mapped.add(str(path))
                if prefix not in path.resolve().parents:
                    raise RuntimeError("Foreign native torch library: " + str(path))
    print("Native torch libraries:", sorted(mapped))
    if not torch.isfinite(torch.ones(2) + 1).all().item():
        raise RuntimeError("CPU tensor check failed")
    print("RUNTIME_IMPORT_PASS (GPU PhysX has not been checked)")


if __name__ == "__main__":
    main()
