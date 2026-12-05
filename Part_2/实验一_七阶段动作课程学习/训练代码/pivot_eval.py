"""Evaluate five held-out F maneuvers including braking while rotating in place."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import isaacgym
import numpy as np
import torch
from train import get_args,inputs,make_policies
from turn_stop import set_command
from turn_stop_eval import CASES,DT,MeasurementEnv,schedule,score

NAMES=(*CASES,'pivot_stop_restart')


def commands(per_case,seed):
    # Draw the ordinary four cases and a fresh batch used only for the overlapping maneuver.
    groups=np.arange(5*per_case)%5
    base=schedule(4*per_case,seed)
    independent=schedule(4*per_case,seed+902)
    offset=np.empty((len(groups),2))
    vx=np.empty((600,len(groups))); yaw=vx.copy(); phase=np.zeros_like(vx,dtype=np.int8)
    for i in range(5):
        src=base if i<4 else independent
        k=min(i,3)
        dest=groups==i
        orig=src[0]==k
        offset[dest]=src[2][orig]
        for out,raw in zip((vx,yaw,phase),src[3:]):
            out[:,dest]=raw[:,orig]
    rng=np.random.default_rng(seed+903)
    for j in np.flatnonzero(groups==4):
        stop=np.flatnonzero(phase[:,j]==3)
        mid=stop[0]
        restart=stop[-1]+1
        yaw[stop,j]=yaw[mid-1,j]
        if (j//5)%4>=2:
            yaw[phase[:,j]==2,j]*=-1
        vx[mid-50:mid,j]=rng.uniform(.4,.62)
        vx[restart:,j]=rng.uniform(.4,.62)
    return groups,offset,vx,yaw,phase


class PivotMeasurement(MeasurementEnv):
    def check_termination(self):
        super().check_termination()
        if getattr(self,'capture_five',False):
            self.poses=self.rigid_body_states[:5,:,:7].clone()
            self.spheres=self.all_root_states[self.ball_indices[:5].long(),:3].clone()


def score_all(groups,offset,vx,yaw,phase,samples,initial):
    rows=[]
    for j,k in enumerate(groups):
        r=score(j,min(k,3),offset[j],vx,yaw,phase,samples,initial[j])
        r['case']=NAMES[k]
        if k==4:
            idx=np.flatnonzero(phase[:,j]==3)
            lo,hi=idx[0],idx[-1]+1
            reached=round(r['duration']/DT)>=hi
            heading=np.unwrap(np.r_[initial[j,2],samples[:,j,2]])
            target=float(yaw[idx,j].sum()*DT)
            actual=float(heading[hi]-heading[lo]) if reached else None
            gain=actual/target if reached else None
            err=float(np.mean((samples[idx,j,5]-yaw[idx,j])**2)**.5) if reached else None
            r.update(pivot_actual_rad=actual,pivot_cmd_rad=target,pivot_gain=gain,pivot_yaw_rmse=err)
            r['success']=bool(r['success'] and reached and .8<=gain<=1.2 and err<=.18)
        rows.append(r)
    return rows


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=('dev','test'),required=True)
    p.add_argument('--record',action='store_true')
    opt,rest=p.parse_known_args(); sys.argv=[sys.argv[0]]+rest
    args=get_args()
    per=48 if opt.split=='dev' else 128
    seed=5323 if opt.split=='dev' else 48163
    assert args.num_envs==5*per
    groups,offset,vx,yaw,phase=commands(per,seed)
    env=PivotMeasurement(args,with_ball=True,task_protocol=True,progress_protocol=True,
                         mesh_protocol=True,tracking_protocol=True,curriculum_protocol=True)
    device=env.device
    v,w=[torch.tensor(a,dtype=torch.float,device=device) for a in (vx,yaw)]
    env.command_speed=v[0]
    env.fixed_offset=torch.tensor(offset,dtype=torch.float,device=device)
    env.reset()
    q=env.root_states[:,3:7].cpu().numpy().T
    angle=np.arctan2(2*(q[3]*q[2]+q[0]*q[1]),1-2*(q[1]**2+q[2]**2))
    initial=np.column_stack((env.root_states[:,:2].cpu().numpy(), angle))
    env.capture=True;env.record_mesh=False;env.capture_five=opt.record
    agents=make_policies(env,'F')
    model=torch.load(opt.model,map_location='cpu')
    assert model['config']['method']=='F'
    for agent,weights in zip(agents,model['policies']):
        agent.load_state_dict(weights);agent.eval()
    readings=[];poses=[];balls=[]
    with torch.no_grad():
        for t in range(len(v)):
            set_command(env,v[t],w[t])
            actions=[a.distribution(obs).mean for a,(obs,state) in zip(agents,inputs(env,'F'))]
            env.step(torch.cat(actions,1))
            readings.append(env.sample)
            if opt.record and t%2==0:
                poses.append(env.poses.cpu().numpy())
                balls.append(env.spheres.cpu().numpy())
    samples=torch.stack(readings).cpu().numpy()
    rows=score_all(groups,offset,vx,yaw,phase,samples,initial)
    opt.out.mkdir(parents=True,exist_ok=True)
    with (opt.out/'episodes.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)
    np.savez_compressed(opt.out/'traces.npz',samples=samples,vx=vx,yaw=yaw,phases=phase,initial=initial,offset=offset)
    if opt.record:
        np.savez_compressed(opt.out/'bodies.npz',pose=poses,ball=balls,names=env.body_names)
    result={}
    for name in NAMES:
        rr=[r for r in rows if r['case']==name]
        g=dict(n=len(rr),success=sum(r['success'] for r in rr),fall_or_drop=sum(r['fall'] or r['drop'] for r in rr))
        for key in ('turn1_gain','turn2_gain','pivot_gain','pivot_yaw_rmse','stop_latency','stop_rms','stop_displacement','restart_gain'):
            a=[r[key] for r in rr if r.get(key) is not None]
            if a:
                g[key]=float(np.median(a))
        result[name]=g
    info=dict(model=str(opt.model),sha256=hashlib.sha256(opt.model.read_bytes()).hexdigest(),groups=result,seed=seed,split=opt.split,
              passed=all(g['success']/g['n']>=.95 and g['fall_or_drop']/g['n']<=.01 for g in result.values()))
    tmp=opt.out/'summary.tmp';tmp.write_text(json.dumps(info,indent=2));tmp.replace(opt.out/'summary.json')
    print([(k,g['success'],g['n']) for k,g in result.items()])


if __name__=='__main__':
    main()
