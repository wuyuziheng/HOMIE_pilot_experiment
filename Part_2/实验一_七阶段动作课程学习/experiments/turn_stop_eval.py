"""Held-out first-episode maneuver evaluation. Capture physical states before automatic resets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import isaacgym
import numpy as np
import torch
from train import TrainingEnv, get_args, inputs, make_policies
from turn_stop import set_command

CASES = ('straight', 'reverse_turn', 'stop_restart', 'turn_stop_restart')
DT = .02


def schedule(n, release_seed):
    rng = np.random.default_rng(release_seed)
    ids = np.arange(n)
    case = ids % 4
    sign = np.where(ids//4%2==0, 1., -1.)
    far = ids//8%2==1
    radius = np.where(far, .07, .012*rng.random(n)**.5)
    angle = rng.uniform(0, 2*np.pi, n)
    offsets = np.stack((radius*np.cos(angle),radius*np.sin(angle)), axis=1)
    forward = rng.uniform(.40,.62,n)
    rates = rng.uniform(.30,.50,(2,n))*np.stack((sign,-sign))
    start = rng.integers(85,135,n)
    switch = start+rng.integers(105,155,n)
    restart = switch+rng.integers(90,135,n)
    vx = np.broadcast_to(forward,(600,n)).copy()
    yaw = np.zeros_like(vx)
    phases = np.zeros((600,n), dtype=np.int8)
    for i in ids:
        if case[i] in (1,3):
            begin2 = switch[i] if case[i]==1 else restart[i]
            end2 = begin2+rng.integers(105,155)
            for begin,end,phase,rate in ((start[i],switch[i],1,rates[0,i]),(begin2,end2,2,rates[1,i])):
                yaw[begin:end,i]=rate
                phases[begin:end,i]=phase
        if case[i] in (2,3):
            vx[switch[i]:restart[i],i]=0.
            phases[switch[i]:restart[i],i]=3
    return case,far,offsets,vx,yaw,phases


class MeasurementEnv(TrainingEnv):
    def check_termination(self):
        super().check_termination()
        if getattr(self,'capture',False):
            q = self.root_states[:,3:7]
            x,y,z,w = q.unbind(1)
            heading = torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            self.sample = torch.cat((self.root_states[:,:2],heading[:,None],self.base_lin_vel[:,:2],
                                     self.base_ang_vel[:,2:3],self.ball_rel[:,:2],
                                     torch.stack((self.reset_buf,self.fall,self.drop,self.interference,self.stalled),1),
                                     self.hand_tray,self.hand_ball),1)
            if self.record_mesh:
                self.mesh_sample = self.rigid_body_states[:4,:,:7].clone()
                self.ball_sample = self.all_root_states[self.ball_indices[:4].long(),:3].clone()


def score(i, case, offset, vx, yaw, phases, samples, initial):
    data = samples[:,i]
    terminal = np.flatnonzero(data[:,8])
    n = int(terminal[0]+1) if len(terminal) else len(data)
    d = data[:n]
    vx, yaw, phases = vx[:,i],yaw[:,i],phases[:,i]
    planar = np.linalg.norm(d[:,3:5],axis=1)
    err = np.column_stack((d[:,3]-vx[:n],d[:,4]))
    rms = lambda a:float(np.sqrt(np.mean(a**2)))
    planar_rmse = float(np.sqrt(np.mean((err**2).sum(1))))
    yaw_rmse = rms(d[:,5]-yaw[:n])
    ball_rmse = float(np.sqrt(np.mean((d[:,6:8]**2).sum(1))))
    row = dict(env=i,case=CASES[case],offset_x=float(offset[0]),offset_y=float(offset[1]),
               survived=not len(terminal),duration=n*DT,fall=bool(d[:,9].any()),drop=bool(d[:,10].any()),
               interference=bool(d[:,11].any()),stalled=bool(d[:,12].any()),planar_rmse=planar_rmse,
               yaw_rmse=yaw_rmse,ball_rmse=ball_rmse)
    if d.shape[1]>=17:
        for column,name in enumerate(('left_hand_tray','right_hand_tray','left_hand_ball','right_hand_ball'),13):
            row[name]=bool(d[:,column].any())
    passed = [row['survived'],planar_rmse<.22,yaw_rmse<.28,ball_rmse<.09]
    xy = np.vstack((initial[:2],d[:,:2]))
    heading = np.unwrap(np.r_[initial[2],d[:,2]])
    for phase in (1,2):
        idx=np.flatnonzero(phases==phase)
        if not len(idx):
            continue
        lo,hi=idx[0],idx[-1]+1
        cmd=float(DT*yaw[idx].sum())
        complete=hi<=n
        real=float(heading[hi]-heading[lo]) if complete else None
        gain=real/cmd if complete else None
        e=rms(d[lo:hi,5]-yaw[idx]) if complete else None
        row.update({f'turn{phase}_cmd_rad':cmd,f'turn{phase}_actual_rad':real,
                    f'turn{phase}_gain':gain,f'turn{phase}_yaw_rmse':e})
        passed.append(complete and .80<=gain<=1.20 and e<=.18)
    idx=np.flatnonzero(phases==3)
    if len(idx):
        lo,hi=idx[0],idx[-1]+1
        complete = hi+75<=n
        pre=float(d[lo-25:lo,3].mean()/vx[lo-1]) if n>=lo else None
        row['pre_stop_gain']=pre
        passed.append(pre is not None and pre>=.80)
        if hi<=n:
            low=planar[lo:hi]<=.10
            starts=np.flatnonzero(np.convolve(low.astype(int),np.ones(15,dtype=int),'valid')==15)
            latency=float((starts[0]+1)*DT) if len(starts) else None
            residual=rms(planar[lo+40:hi])
            displacement=float(np.linalg.norm(xy[lo+1:hi+1]-xy[lo],axis=1).max())
        else:
            latency=residual=displacement=None
        restart=float(d[hi+25:hi+75,3].mean()/vx[hi]) if complete else None
        row.update(stop_latency=latency,stop_rms=residual,stop_displacement=displacement,restart_gain=restart)
        passed.append(complete and latency is not None and latency<=.8 and residual<=.08 and displacement<=.22 and restart>=.80)
    row['success']=bool(all(passed))
    return row


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=('dev','test'),required=True)
    p.add_argument('--record',action='store_true')
    opt,rest=p.parse_known_args()
    sys.argv=[sys.argv[0]]+rest
    args=get_args()
    n=args.num_envs
    assert n==(192 if opt.split=='dev' else 512)
    release=2081 if opt.split=='dev' else 9157
    case,far,offset,vx,yaw,phases=schedule(n,release)
    env=MeasurementEnv(args,with_ball=True,task_protocol=True,progress_protocol=True,tracking_protocol=True,
                       mesh_protocol=True,curriculum_protocol=True)
    vx_gpu=torch.tensor(vx,dtype=torch.float,device=env.device)
    yaw_gpu=torch.tensor(yaw,dtype=torch.float,device=env.device)
    env.fixed_offset=torch.tensor(offset,dtype=torch.float,device=env.device)
    env.command_speed=vx_gpu[0]
    env.reset()
    initial=env.root_states[:,:2].cpu().numpy().copy()
    q=env.root_states[:,3:7].cpu().numpy().T
    initial=np.column_stack((initial,np.arctan2(2*(q[3]*q[2]+q[0]*q[1]),1-2*(q[1]**2+q[2]**2))))
    env.capture=True
    env.record_mesh=opt.record
    ckpt=torch.load(opt.model,map_location='cpu')
    assert ckpt['config']['method']=='F'
    policies=make_policies(env,'F')
    for pol,weights in zip(policies,ckpt['policies']):
        pol.load_state_dict(weights)
        pol.eval()
    frames=[]; mesh=[]; spheres=[]
    with torch.no_grad():
        for step in range(len(vx)):
            set_command(env,vx_gpu[step],yaw_gpu[step])
            acts=[p.distribution(a).mean for p,(a,c) in zip(policies,inputs(env,'F'))]
            env.step(torch.cat(acts,1))
            frames.append(env.sample)
            if opt.record and step%2==0:
                mesh.append(env.mesh_sample.cpu().numpy())
                spheres.append(env.ball_sample.cpu().numpy())
    samples=torch.stack(frames).cpu().numpy()
    rows=[score(i,case[i],offset[i],vx,yaw,phases,samples,initial[i]) for i in range(n)]
    opt.out.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with (opt.out/'episodes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    np.savez_compressed(opt.out/'traces.npz',samples=samples,vx=vx,yaw=yaw,phases=phases,initial=initial,offset=offset)
    if opt.record:
        np.savez_compressed(opt.out/'bodies.npz',pose=mesh,ball=spheres,names=env.body_names)
    groups={}
    for name in CASES:
        rr=[r for r in rows if r['case']==name]
        groups[name]=dict(n=len(rr),success=sum(r['success'] for r in rr),fall_or_drop=sum(r['fall'] or r['drop'] for r in rr))
        for key in ('turn1_gain','turn2_gain','turn1_yaw_rmse','turn2_yaw_rmse','stop_latency','stop_rms','stop_displacement','pre_stop_gain','restart_gain','ball_rmse'):
            a=[r[key] for r in rr if r.get(key) is not None]
            if a:
                groups[name][key]=dict(n=len(a),median=float(np.median(a)),p90=float(np.percentile(a,90)))
    obj=dict(model=str(opt.model),sha256=hashlib.sha256(opt.model.read_bytes()).hexdigest(),split=opt.split,seed=release,groups=groups,
             passed=all(g['success']/g['n']>=.95 and g['fall_or_drop']/g['n']<=.01 for g in groups.values()))
    tmp=opt.out/'summary.tmp'
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(opt.out/'summary.json')
    print('PASS',obj['passed'],[(k,g['success'],g['n']) for k,g in groups.items()])


if __name__=='__main__':
    main()
