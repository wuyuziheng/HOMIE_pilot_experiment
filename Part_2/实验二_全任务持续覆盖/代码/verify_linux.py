"""Fast, non-simulation verification for the standalone Linux package."""
import ast
import os
from pathlib import Path
import platform
import sys

import isaacgym
import numpy
import scipy
import torch


ROOT=Path(__file__).resolve().parent
required=(
    ROOT/'experiments'/'three_stage_worker.py',
    ROOT/'experiments'/'three_stage_curriculum.py',
    ROOT/'experiments'/'pivot_train.py',
    ROOT/'experiments'/'gait_eval.py',
    ROOT/'OpenHomie'/'HomieRL'/'legged_gym'/'resources'/'robots'/'g1_description'/'g1.urdf',
)
missing=[str(path) for path in required if not path.is_file()]
if missing:
    raise FileNotFoundError('\n'.join(missing))

for path in ROOT.rglob('*.py'):
    ast.parse(path.read_text(),filename=str(path))

print('package:',ROOT)
print('platform:',platform.platform())
print('python:',sys.version.split()[0])
print('torch:',torch.__version__)
print('numpy:',numpy.__version__)
print('scipy:',scipy.__version__)
print('cuda_available:',torch.cuda.is_available())
print('cuda_devices:',torch.cuda.device_count())
if torch.cuda.device_count():
    print('visible_gpu:',torch.cuda.get_device_name(0))
if platform.system()!='Linux':
    raise RuntimeError('Training package is supported on Linux only')
if not torch.cuda.is_available() and os.environ.get('ALLOW_NO_CUDA')!='1':
    raise RuntimeError('CUDA policy training requested but CUDA is unavailable')
print('VERIFY_OK')
