"""Own one B/D/F trajectory for the three-stage constraint curriculum."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


REPO = Path(__file__).resolve().parents[1]
METHODS = 'BDF'
CASES = ('straight','gentle_turn','reverse_turn','stop_restart',
         'turn_stop_restart','pivot_stop_restart')
DEV_SEED = 168091
TEST_SEED = 169091
PROMOTION_REQUIRED = 10
PROMOTION_STREAK = 3


def atomic(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def compact(result, key):
    return {name:result['groups'][name][key] for name in CASES}


class Worker:
    def __init__(self,opt):
        self.opt=opt
        self.root=Path(opt.run_root).expanduser().resolve()/f'seed_{opt.seed}'
        self.out=self.root/opt.method
        self.decisions=self.root/'decisions'/opt.method
        self.sim=['--headless','--task','g1','--sim_device','cpu','--pipeline','cpu',
                  '--num_threads',str(opt.num_threads)]

    def evaluate(self,it,phase,contact_mode='terminate'):
        model=self.out/f'model_{it:06d}.pt'
        dest=self.root/phase/self.opt.method/str(it)
        dest.mkdir(exist_ok=True,parents=True)
        is_test=phase in ('test','diagnostic_test')
        seed=(TEST_SEED+self.opt.seed-1621 if is_test else
              DEV_SEED+self.opt.seed-1621 if phase=='dev' else
              702001+self.opt.seed+it//self.opt.interval)
        summary=dest/'summary.json'
        if not summary.exists():
            args=['bash','experiments/run.sh','experiments/gait_eval.py','--model',str(model),
                  '--out',str(dest),'--split','test' if is_test else 'dev','--bimanual-study',
                  '--tray-height','--contact-mode',contact_mode,'--trial-seed',str(seed),
                  '--seed','1611','--num_envs','288' if is_test else '96']
            if phase=='test':
                args += ['--record-ids','0','1','2','4']
            for attempt in range(3):
                with (dest/'console.log').open('a') as log:
                    job=subprocess.run([*args,*self.sim],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
                if job.returncode==0:
                    break
                if attempt==2:
                    job.check_returncode()
                time.sleep(5)
        result=json.loads(summary.read_text())
        expected=48 if is_test else 16
        if result['seed']!=seed or result['sha256']!=hashlib.sha256(model.read_bytes()).hexdigest():
            raise ValueError(f'Stale evaluation in {dest}')
        if result.get('contact_mode')!=contact_mode:
            raise ValueError(f'Wrong contact mode in {dest}')
        if any(result['groups'][name]['n']!=expected for name in CASES):
            raise ValueError(f'Wrong episode count in {dest}')
        return result

    def assess(self,it,stage,streak,alarm_streak,stage_started):
        # Keep these sequential: three B/D/F workers already run concurrently and
        # CPU PhysX is the bottleneck. Parallel pairs would create six evaluators.
        strict=self.evaluate(it,'dev','terminate')
        diagnostic=self.evaluate(it,'promotion','record_only')
        action=compact(diagnostic,'success')
        clean=compact(diagnostic,'clean_success')
        if stage==1:
            passed=min(action.values())>=PROMOTION_REQUIRED
        elif stage==2:
            passed=min(clean.values())>=PROMOTION_REQUIRED
        else:
            passed=False
        streak=streak+1 if passed else 0

        total_action=sum(action.values()); total_clean=sum(clean.values())
        clean_ratio=total_clean/max(total_action,1)
        contact_alarm=(stage==1 and total_action>=PROMOTION_REQUIRED*len(CASES)
                       and clean_ratio<.20)
        alarm_streak=alarm_streak+1 if contact_alarm else 0
        normal_advance=stage<3 and streak>=PROMOTION_STREAK
        early_tighten=stage==1 and alarm_streak>=PROMOTION_STREAK
        advance=normal_advance or early_tighten
        next_stage=stage+int(advance)
        if advance:
            stage_started=it
        reason=('contact_alarm' if early_tighten else 'criteria_met' if normal_advance else 'stay')
        decision=dict(target=min(it+self.opt.interval,self.opt.end),trained_stage=stage,
                      stage=next_stage,stage_started=stage_started,reason=reason,
                      trial_seed=diagnostic['seed'],action_success=action,clean_success=clean,
                      strict_success=compact(strict,'success'),clean_ratio=clean_ratio,
                      streak=streak,next_streak=0 if advance else streak,
                      contact_alarm=contact_alarm,contact_alarm_streak=alarm_streak,
                      next_contact_alarm_streak=0 if advance else alarm_streak)
        atomic(self.decisions/f'after_{it}.json',decision)
        return next_stage,decision['next_streak'],decision['next_contact_alarm_streak'],stage_started

    def run(self):
        self.out.mkdir(exist_ok=True,parents=True)
        self.decisions.mkdir(exist_ok=True,parents=True)
        lock=(self.out/'worker.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ckpts=sorted(self.out.glob('model_*.pt'))
        saved=int(ckpts[-1].stem.split('_')[-1]) if ckpts else 0
        stage,streak,alarm_streak,stage_started=1,0,0,0
        it=self.opt.interval
        for point in range(self.opt.interval,saved+1,self.opt.interval):
            path=self.decisions/f'after_{point}.json'
            if not path.exists():
                it=point
                break
            previous=json.loads(path.read_text())
            stage=previous['stage']; streak=previous['next_streak']
            alarm_streak=previous.get('next_contact_alarm_streak',0)
            stage_started=previous.get('stage_started',stage_started)
            it=point+self.opt.interval

        if it<=saved:
            stage,streak,alarm_streak,stage_started=self.assess(
                it,stage,streak,alarm_streak,stage_started)
            it+=self.opt.interval

        trainer=None
        if saved<self.opt.end:
            if saved==0 and ckpts:
                raise RuntimeError('Only model_000000.pt exists; inspect initialization before requeueing')
            start=['--resume',str(ckpts[-1])] if ckpts else ['--from-scratch']
            args=['bash','experiments/run.sh','experiments/pivot_train.py',*start,
                  '--paired-training','--alternating','--command-curriculum','--three-stage-curriculum',
                  '--method',self.opt.method,'--num_envs',str(self.opt.num_envs),
                  '--max_iterations',str(it),'--planned-total-budget',str(self.opt.end),
                  '--seed',str(self.opt.seed),'--cadence','3.2','--gait-weight','1.1',
                  '--learning-rate','0.00025','--out',str(self.out),
                  '--budget-decisions',str(self.decisions),'--policy-device',self.opt.policy_device,*self.sim]
            with (self.out/'console.log').open('a') as log:
                trainer=subprocess.Popen(args,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)

        def wait_checkpoint(point):
            while not (self.out/f'model_{point:06d}.pt').exists():
                if trainer is None or trainer.poll() is not None:
                    raise RuntimeError(f'Trainer exited before checkpoint {point}')
                time.sleep(2)

        try:
            # The 0/80 development checks belong to a cold start.  A completed
            # trajectory may have had those bulky historical evaluations
            # archived or removed; they are not needed to resume from the
            # latest checkpoint because curriculum state is reconstructed from
            # decisions/ and embedded in the checkpoint itself.
            if saved <= 80:
                for point in (0,80):
                    wait_checkpoint(point)
                    self.evaluate(point,'dev','terminate')
            while it<=self.opt.end:
                wait_checkpoint(it)
                stage,streak,alarm_streak,stage_started=self.assess(
                    it,stage,streak,alarm_streak,stage_started)
                it+=self.opt.interval
            if trainer and trainer.wait()!=0:
                raise RuntimeError('Trainer failed')
            self.evaluate(self.opt.end,'test','terminate')
            self.evaluate(self.opt.end,'diagnostic_test','record_only')
            atomic(self.out/'finished.json',dict(method=self.opt.method,seed=self.opt.seed,
                   updates=self.opt.end,steps=self.opt.end*self.opt.num_envs*32,stage=stage,
                   stage_started=stage_started))
        finally:
            if trainer and trainer.poll() is None:
                trainer.terminate(); trainer.wait()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=list(METHODS))
    p.add_argument('--seed',type=int,default=1621)
    p.add_argument('--end',type=int,default=54720)
    p.add_argument('--interval',type=int,default=240)
    p.add_argument('--num-envs',type=int,default=96)
    p.add_argument('--num-threads',type=int,default=3)
    p.add_argument('--policy-device',default='cuda:0')
    p.add_argument('--run-root',default=os.environ.get(
        'THREE_STAGE_RUN_ROOT',str(REPO/'runs'/'three_stage')))
    opt=p.parse_args()
    if opt.end%opt.interval:
        p.error('--end must be divisible by --interval')
    if opt.num_envs!=96:
        p.error('The paired evaluation protocol currently requires --num-envs 96')
    Worker(opt).run()


if __name__=='__main__':
    main()
