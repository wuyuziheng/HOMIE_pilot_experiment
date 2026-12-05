"""Paired first-episode tests of task success, gait and braking by swing phase."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import isaacgym
import numpy as np
import torch

from natural_gait import GaitClock
from pivot_eval import commands, score_all, NAMES
from turn_stop_eval import MeasurementEnv, DT
from train import get_args, inputs, make_policies
from turn_stop import set_command

CASES = (*NAMES, 'gentle_turn')


def trials(per, seed):
    groups, offset, vx, yaw, phase = commands(per, seed)
    # One sustained gentle arc, balanced left/right, with independent ball releases.
    rng = np.random.default_rng(seed+154)
    src = np.flatnonzero(groups == 0)
    result = np.full((600, per), 0.)
    result[100:450] = rng.uniform(.17, .25, per)*np.where(np.arange(per)%2, -1, 1)
    return (np.r_[groups, np.full(per,5)], np.vstack((offset,offset[src][::-1])),
            np.column_stack((vx,vx[:,src])), np.column_stack((yaw,result)),
            np.column_stack((phase,(result!=0).astype(int))))


def curriculum_trials(per, seed, stage):
    groups, offsets, vx, yaw, phase = trials(per, seed)
    rng = np.random.default_rng(seed + 1841)
    limit = (.014, .014, .014, .014, .014, .040, .075)[stage]
    angle = rng.uniform(0, 2*np.pi, len(groups))
    radius = limit*np.sqrt(rng.random(len(groups)))
    offsets = radius[:, None]*np.stack((np.cos(angle), np.sin(angle)), axis=1)
    # Preserve the zero-speed interval and the post-stop restart.
    limits = {0:(.38,.46), 2:((.32,.42) if stage <= 1 else (.40,.52) if stage == 2 else (.48,.64)),
              5:((.38,.48) if stage <= 1 else (.40,.56))}
    for case,(low,high) in limits.items():
        mask = groups == case
        vx[:, mask] = (vx[:, mask] > 0)*rng.uniform(low, high, mask.sum())
    if stage == 2:
        mask = groups == 5
        yaw[:,mask] = np.sign(yaw[:,mask])*rng.uniform(.28,.43,mask.sum())
    return groups, offsets, vx, yaw, phase


class Capture(MeasurementEnv):
    def check_termination(self):
        super().check_termination()
        if getattr(self,'capture',False):
            state = self.rigid_body_states[:,self.mid]
            self.foot = torch.cat((self.contact_forces[:,self.feet_indices,2],state[:,:,:3].flatten(1)),1)
            if self.record_ids:
                self.poses = self.rigid_body_states[self.record_ids,:,:7].clone()
                self.spheres = self.all_root_states[self.ball_indices[self.record_ids].long(),:3].clone()


class ClockCapture(GaitClock,Capture):
    pass


from bimanual_gait import BimanualTask, StrideFeedback

class BimanualCapture(BimanualTask,ClockCapture):
    tray_height_body_ids = ()

    def check_termination(self):
        super().check_termination()
        if getattr(self,'capture',False):
            self.sample[:,8]=self.reset_buf
            self.sample[:,11]=self.interference
            self.sample=torch.cat((self.sample,self.weld_distance[:,None],self.weld_angle[:,None]),1)
            if self.tray_height_body_ids:
                heights = self.rigid_body_states[:, self.tray_height_body_ids, 2]
                relative_height = heights[:, 0] - heights[:, 1:].mean(dim=1)
                self.sample = torch.cat((self.sample, relative_height[:, None]), dim=1)


class StrideCapture(StrideFeedback,BimanualCapture):
    pass


def air_segments(force):
    start,end = np.flatnonzero(np.diff(np.r_[False,force<10,False])).reshape(-1,2).T
    return [(a,b) for a,b in zip(start,end) if a>0 and b-a>=2 and b+1<len(force) and (force[b:b+2]>=10).all()]


def measures(row, feet, data, phase, initial):
    n = round(row['duration']/DT)
    feet = feet[:n]
    pos = feet[:,2:].reshape(-1,2,3)
    swings = [air_segments(feet[:,s]) for s in (0,1)]
    if row['case']=='straight' and n>=150:
        heading = np.unwrap(np.r_[initial[2],data[:n,2]]) - initial[2]
        row['heading_abs_deg'] = float(abs(np.rad2deg(heading[-1])))
        lateral = np.array([-np.sin(initial[2]), np.cos(initial[2])])
        row['cross_track_abs_m'] = float(abs((data[n-1,:2]-initial[:2]) @ lateral))
        ev = sorted((b,s,a) for s in (0,1) for a,b in swings[s] if a>=100)
        duration = (n-100)*DT
        row['cadence'] = len(ev)/duration
        row['actual_v'] = float(data[100:n,3].mean())
        if len(ev)>1:
            row['advance'] = row['actual_v']/row['cadence']
            row['alternation'] = np.mean([a[1]!=b[1] for a,b in zip(ev,ev[1:])])
            row['clearance'] = np.median([pos[a:b,s,2].max()-np.median(pos[100:,s,2][feet[100:,s]>=10]) for b,s,a in ev])
            # Footprint separation projected along heading at opposite touchdowns.
            distances=[[],[]]
            for (previous,prev,_),(b,side,_) in zip(ev,ev[1:]):
                if side!=prev:
                    heading = data[b,2]
                    distances[side].append((pos[b,side,:2]-pos[previous,prev,:2]) @ [np.cos(heading),np.sin(heading)])
            if all(distances):
                row['left_footprint'],row['right_footprint'] = map(np.median,distances)
                row['footprint'] = (row['left_footprint']+row['right_footprint'])/2
        v = np.linalg.norm(np.diff(pos[100:,:,:2],axis=0),axis=2)/DT
        loaded = (feet[101:,:2]>=10)&(feet[100:-1,:2]>=10)
        if loaded.any():
            row['stance_marker_speed'] = v[loaded].mean()
    idx = np.flatnonzero(phase==3)
    if len(idx) and idx[0]<n:
        t = idx[0]-1
        row['brake_phase']='support'
        for side in (0,1):
            if feet[t,side]>=10: continue
            prior = np.flatnonzero(feet[:t,side]>=10)
            history = [b-a for a,b in swings[side] if b<=t][-5:]
            if len(prior) and history:
                fraction = (t-prior[-1]-.5)/np.median(history)
                stage = 'early' if fraction<1/3 else 'mid' if fraction<2/3 else 'late'
                row['brake_phase'] = ('L','R')[side]+'_'+stage
                break


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=['dev','test'],required=True)
    p.add_argument('--bimanual-study',action='store_true')
    p.add_argument('--bdf-test',action='store_true')
    p.add_argument('--tray-height', action='store_true', help='Measure tray height relative to the shoulder joints')
    p.add_argument('--contact-mode',choices=('terminate','record_only'),default='terminate',
                   help='record_only keeps shallow hand/tray violations alive for action-vs-clean diagnostics')
    p.add_argument('--curriculum-stage', type=int, choices=range(7))
    p.add_argument('--trial-seed',type=int,help='Deterministic command and ball release seed')
    p.add_argument('--record-ids',type=int,nargs='+',default=[])
    opt,rest=p.parse_known_args();sys.argv=[sys.argv[0]]+rest
    args=get_args()
    per,seed=(64,71629) if opt.split=='dev' else (128,82657)
    if opt.bimanual_study:
        per,seed=(16,528031) if opt.split=='dev' else (48,628043)
    if opt.bdf_test:
        assert opt.split=='test' and opt.bimanual_study
        per,seed=48,736013
    if opt.trial_seed is not None:
        seed=opt.trial_seed
    groups,offset,vx,yaw,phase=(trials(per,seed) if opt.curriculum_stage is None
                               else curriculum_trials(per,seed,opt.curriculum_stage))
    assert args.num_envs==len(groups)
    model=torch.load(opt.model,map_location='cpu')
    cfg=model['config']
    if opt.bdf_test and cfg.get('paired_training') and cfg['seed']==1321 and not opt.record_ids:
        opt.record_ids=[0,4]
    method=cfg['method']
    assert method in ('B','D','F')
    env_class=ClockCapture if cfg.get('natural_gait') else Capture
    if cfg.get('bimanual'):
        env_class=StrideCapture if cfg.get('stride_feedback') else BimanualCapture
    env=env_class(args,with_ball=True,task_protocol=True,progress_protocol=True,tracking_protocol=True,mesh_protocol=True,curriculum_protocol=True)
    env.contact_mode=opt.contact_mode
    env.contact_tolerance=.001
    env.severe_contact_tolerance=.005 if opt.contact_mode=='record_only' else .001
    env.contact_penalty=0.
    env.cadence=cfg.get('cadence',4.)
    env.split_braking=cfg.get('split_braking',False)
    env.mid=[env.body_names.index(side+'_foot_mid_link') for side in ('left','right')]
    assert [env.body_names[i] for i in env.feet_indices]==['left_ankle_roll_link','right_ankle_roll_link']
    vec=lambda a: torch.as_tensor(a,dtype=torch.float,device=env.device)
    v,w=vec(vx),vec(yaw)
    env.command_speed=v[0];env.fixed_offset=vec(offset)
    env.reset()
    q=env.root_states[:,3:7].cpu().numpy().T
    initial=np.column_stack((env.root_states[:,:2].cpu().numpy(),np.arctan2(2*(q[3]*q[2]+q[0]*q[1]),1-2*(q[1]**2+q[2]**2))))
    env.capture=True;env.record_mesh=False;env.record_ids=opt.record_ids
    agents=make_policies(env,method)
    for agent,state in zip(agents,model['policies']):
        agent.load_state_dict(state);agent.eval()
    frames=[];feet=[];poses=[];balls=[]
    track_first=opt.bimanual_study and cfg.get('initialization')=='random'
    measure_height = opt.tray_height or (track_first and opt.split == 'test')
    if measure_height:
        if not cfg.get('bimanual'):
            raise ValueError('Tray-height diagnostics require a bimanual model')
        env.tray_height_body_ids = [env.body_names.index(name) for name in
                                    ('carrying_tray', 'left_shoulder_pitch_link', 'right_shoulder_pitch_link')]
    ended=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    env.record_hand_links = track_first and (opt.split == 'test' or model['iteration'] == cfg.get('max_iterations'))
    if env.record_hand_links:
        terminal_links=np.zeros((env.num_envs,len(env.hand_contact.names)),dtype=bool)
    with torch.no_grad():
        for t in range(len(v)):
            set_command(env,v[t],w[t])
            actions=[a.distribution(s).mean for a,(s,_) in zip(agents,inputs(env,method))]
            env.step(torch.cat(actions,1))
            frames.append(env.sample);feet.append(env.foot)
            if opt.record_ids and t%2==0:
                poses.append(env.poses.cpu().numpy());balls.append(env.spheres.cpu().numpy())
            if track_first:
                terminal=env.sample[:,8].bool()
                if env.record_hand_links:
                    first=(terminal & ~ended).cpu().numpy()
                    terminal_links[first]=env.link_tray_hits[first]
                ended |= terminal
                if ended.all():
                    break
    samples=torch.stack(frames).cpu().numpy();feet=torch.stack(feet).cpu().numpy()
    rows=score_all(np.where(groups==5,1,groups),offset,vx,yaw,phase,samples,initial)
    for i,row in enumerate(rows):
        row['case']=CASES[groups[i]]
        measures(row,feet[:,i],samples[:,i],phase[:,i],initial[i])
        if cfg.get('bimanual'):
            n=round(row['duration']/DT)
            row['weld_max_mm']=float(samples[:n,i,17].max()*1000)
            row['weld_angle_max_deg']=float(np.rad2deg(samples[:n,i,18].max()))
            if measure_height:
                heights = samples[:n, i, 19]
                row['tray_above_shoulders_fraction'] = float(np.mean(heights > 0))
                row['tray_minus_shoulders_median_m'] = float(np.median(heights))
        if track_first:
            n=round(row['duration']/DT)
            row['forward_until_end_m']=float(samples[:n,i,3].sum()*DT)
            row['commanded_total_m']=float(vx[:,i].sum()*DT)
            if env.record_hand_links:
                row['terminal_tray_links']=' '.join(np.asarray(env.hand_contact.names)[terminal_links[i]])
        if opt.bimanual_study and row['case']=='straight':
            row['gait_pass']=bool(row['success'] and row.get('heading_abs_deg',999)<=10 and
                row.get('cross_track_abs_m',999)<=.30 and 2.5<=row.get('cadence',0)<=4.0 and
                row.get('alternation',0)>=.9 and row.get('footprint',0)>=.10 and
                row.get('actual_v',0)>=.8*vx[0,i])
        contact_keys=('left_hand_tray','right_hand_tray','left_hand_ball','right_hand_ball')
        row['contact_violation']=bool(any(row.get(key,False) for key in contact_keys))
        row['clean_success']=bool(row['success'] and not row['contact_violation'])
    opt.out.mkdir(exist_ok=True,parents=True)
    with (opt.out/'episodes.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)
    if opt.record_ids:
        ids=opt.record_ids
        np.savez_compressed(opt.out/'bodies.npz',pose=poses,ball=balls,names=env.body_names,ids=ids)
        np.savez_compressed(opt.out/'traces.npz',samples=samples[:,ids],vx=vx[:len(frames),ids],yaw=yaw[:len(frames),ids],phases=phase[:len(frames),ids],initial=initial[ids],feet=feet[:,ids])
    result={}
    for name in CASES:
        rr=[r for r in rows if r['case']==name]
        stats=dict(n=len(rr),success=sum(r['success'] for r in rr),
                   clean_success=sum(r['clean_success'] for r in rr),
                   contact_violation=sum(r['contact_violation'] for r in rr),
                   fall=sum(r['fall'] for r in rr),drop=sum(r['drop'] for r in rr))
        if 'gait_pass' in rr[0]:
            stats['gait_pass']=sum(r['gait_pass'] for r in rr)
        for key in ('left_hand_tray','right_hand_tray','left_hand_ball','right_hand_ball'):
            stats[key]=sum(row[key] for row in rr)
        for key in ('weld_max_mm','weld_angle_max_deg','heading_abs_deg','cross_track_abs_m','cadence','advance','footprint','actual_v','clearance','alternation','stance_marker_speed','ball_rmse','planar_rmse','turn1_gain','turn2_gain','pivot_gain','stop_latency','stop_displacement'):
            vals=[r[key] for r in rr if r.get(key) is not None and np.isfinite(r[key])]
            if vals:
                stats[key]=np.quantile(vals,[.1,.5,.9]).tolist()
        result[name]=stats
    summary = dict(contact_mode=opt.contact_mode,
                   hand_tray_tolerance_mm=1000*env.contact_tolerance,
                   severe_hand_tray_tolerance_mm=1000*env.severe_contact_tolerance, groups=result,
                   model=str(opt.model), sha256=hashlib.sha256(opt.model.read_bytes()).hexdigest(), seed=seed)
    pending = opt.out/'summary.json.tmp'
    pending.write_text(json.dumps(summary, indent=2))
    pending.replace(opt.out/'summary.json')
    print([(k,g['success']) for k,g in result.items()],result['straight'].get('cadence'))


if __name__=='__main__':
    main()
