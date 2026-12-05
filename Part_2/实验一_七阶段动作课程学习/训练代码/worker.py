"""One ACP worker owns one training trajectory and its development evaluations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO/'runs'/'curriculum'
BASELINE = REPO.parent/'old_mixed'/'weights'
END = 54720
INTERVAL = 240
TRIALS = 16
REQUIRED = 13
DEV_SEED = 168091
TEST_SEED = 169091
METHODS = 'BDF'
SIM = ['--headless','--task','g1','--sim_device','cpu','--pipeline','cpu','--num_threads','3']


def atomic(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    os.replace(tmp,path)


def evaluate(method, it, phase, stage=None, baseline=False):
    model = (BASELINE if baseline else ROOT)/method/f'model_{it:06d}.pt'
    dest = ROOT/('mixed_test' if baseline else phase)/method/str(it)
    dest.mkdir(exist_ok=True,parents=True)
    seed = TEST_SEED if phase=='test' else DEV_SEED if phase=='dev' else 702001+it//INTERVAL
    summary = dest/'summary.json'
    if not summary.exists():
        args = ['experiments/run.sh','experiments/gait_eval.py','--model',str(model),'--out',str(dest),
                '--split','test' if phase=='test' else 'dev','--bimanual-study','--tray-height',
                '--trial-seed',str(seed),'--seed','1611','--num_envs','288' if phase=='test' else '96']
        if stage is not None:
            args += ['--curriculum-stage',str(stage)]
        if phase=='test':
            args += ['--record-ids','0','1','2','4']
        for attempt in range(3):
            with (dest/'console.log').open('a') as log:
                job = subprocess.run([*args,*SIM],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
            if job.returncode==0:break
            if attempt==2:job.check_returncode()
            time.sleep(5)
    result=json.loads(summary.read_text())
    assert result['seed']==seed and result['sha256']==hashlib.sha256(model.read_bytes()).hexdigest()
    assert all(v['n']==(48 if phase=='test' else TRIALS) for v in result['groups'].values())
    return result


def promotion(stage, result):
    groups=result['groups']
    counts={'straight_gait':groups['straight']['gait_pass']}
    if stage>=1:
        for case in ('gentle_turn','stop_restart'):
            counts[case]=groups[case]['success']
    if stage>=3:counts['reverse_turn']=groups['reverse_turn']['success']
    if stage>=4:
        for case in ('turn_stop_restart','pivot_stop_restart'):
            counts[case]=groups[case]['success']
    return counts


def run(method):
    out=ROOT/method;out.mkdir(exist_ok=True,parents=True)
    lock=(out/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    decisions=ROOT/'decisions'/method;decisions.mkdir(exist_ok=True,parents=True)
    ckpts=sorted(out.glob('model_*.pt'))
    saved=int(ckpts[-1].stem.split('_')[-1]) if ckpts else 0
    stage=0;streak=0
    for it in range(INTERVAL,saved+1,INTERVAL):
        path=decisions/f'after_{it}.json'
        if path.exists():
            previous=json.loads(path.read_text());stage=previous['stage'];streak=previous['next_streak']
        else:break
    else:it=(saved//INTERVAL+1)*INTERVAL
    # A preemption may fall between the boundary checkpoint and its decision.
    # Evaluate that pending checkpoint first, then resume its Adam and noise states.
    def assess(it, stage, streak):
        with ThreadPoolExecutor(2) as pool:
            fixed=pool.submit(evaluate,method,it,'dev')
            rotated=pool.submit(evaluate,method,it,'promotion',stage)
            fixed.result();result=rotated.result()
        counts=promotion(stage,result)
        streak=streak+1 if min(counts.values())>=REQUIRED else 0
        advance=stage<6 and streak>=3
        decision=dict(target=min(it+INTERVAL,END),trained_stage=stage,stage=stage+int(advance),
                      trial_seed=result['seed'],counts=counts,streak=streak,next_streak=0 if advance else streak)
        atomic(decisions/f'after_{it}.json',decision)
        return decision['stage'],decision['next_streak']
    if it<=saved:
        stage,streak=assess(it,stage,streak);it+=INTERVAL
    trainer=None
    if saved<END:
        if saved==0 and ckpts:
            raise RuntimeError('Only the zero checkpoint exists; inspect the partial initialization before requeueing')
        start=['--resume',str(ckpts[-1])] if ckpts else ['--from-scratch']
        args=['experiments/run.sh','experiments/pivot_train.py',*start,'--paired-training','--alternating','--command-curriculum',
              '--method',method,'--num_envs','96','--max_iterations',str(it),'--seed','1621','--cadence','3.2',
              '--gait-weight','1.1','--learning-rate','0.00025','--out',str(out),'--budget-decisions',str(decisions),*SIM]
        with (out/'console.log').open('a') as log:
            trainer=subprocess.Popen(args,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
    def wait_checkpoint(point):
        while not (out/f'model_{point:06d}.pt').exists():
            if trainer is None or trainer.poll() is not None:raise RuntimeError(f'Trainer exited before {point}')
            time.sleep(2)
    try:
        for point in (0,80):
            wait_checkpoint(point);evaluate(method,point,'dev')
        while it<=END:
            wait_checkpoint(it)
            stage,streak=assess(it,stage,streak)
            it+=INTERVAL
        if trainer and trainer.wait()!=0:raise RuntimeError('Trainer failed')
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(evaluate,method,END,'test')]
            if (BASELINE/method/f'model_{END:06d}.pt').is_file():
                jobs.append(pool.submit(evaluate,method,END,'test',None,True))
            else:
                print('Old mixed checkpoint unavailable; only the curriculum policy is tested.', flush=True)
            for job in jobs:job.result()
        atomic(out/'finished.json',dict(method=method,updates=END,steps=END*96*32,stage=stage))
    finally:
        if trainer and trainer.poll() is None:
            trainer.terminate();trainer.wait()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('method',choices=list(METHODS))
    run(parser.parse_args().method)
