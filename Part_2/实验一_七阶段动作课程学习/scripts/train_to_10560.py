"""Run the Study 2A action-curriculum worker in a new experiment directory."""
import argparse
from pathlib import Path
import sys
import os

training_code = Path(__file__).resolve().parents[1] / '训练代码'
sys.path.insert(0, str(training_code))
import worker

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=list('BDF'))
    parser.add_argument('output', type=Path, help='New or existing reproduction run directory')
    args = parser.parse_args()
    worker.ROOT = args.output.resolve()
    worker.END = 10560
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    worker.run(args.method)
