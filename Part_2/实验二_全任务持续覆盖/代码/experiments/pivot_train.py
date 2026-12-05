"""Continue F training on braking and pivoting simultaneously, without a scripted controller."""
import argparse
import hashlib
from itertools import count
import json
from pathlib import Path
import sys
import time
import isaacgym
import torch
from train import checkpoint, get_args, inputs, make_policies, rewards, update
from turn_stop import ManeuverEnv, set_command


class PivotEnv(ManeuverEnv):
    def training_commands(self):
        switched=(self.duration<=0).nonzero().flatten()
        previous=self.target_w[switched].clone()
        super().training_commands()
        if switched.numel():
            ids=switched[self.target_v[switched]==0]
            if ids.numel():
                r=torch.rand(len(ids),3,device=self.device)
                prev=previous[self.target_v[switched]==0]
                sign=torch.where(r[:,1]<.5,-1.,1.)
                sign=torch.where((r[:,2]<.6)&(prev!=0),prev.sign(),sign)
                self.target_w[ids]=torch.where(r[:,0]<.64,sign*(.22+.32*r[:,2])*(.45+.55*self.level),0.)
                set_command(self,self.target_v,self.target_w)

    def compute_reward(self):
        super().compute_reward()
        loc,man,safe=self.components
        pivot=(self.commands[:,0]==0)&(self.commands[:,2]!=0)
        err=(self.base_ang_vel[:,2]-self.commands[:,2]).abs()
        vel=self.base_lin_vel[:,:2].norm(dim=1)
        loc=loc+self.dt*pivot*(6*torch.exp(-(err/.12).square())-5*err.clamp_max(1.)
                                -5*vel.clamp_max(1.))
        self.components=(loc,man,safe)
        self.rew_buf=loc+man+safe


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--method',choices=('B','D','F'),default='F')
    parser.add_argument('--paired-training',action='store_true')
    parser.add_argument('--learning-rate',type=float,default=None)
    parser.add_argument('--budget-decisions',type=Path,help='Keep cold-start simulators live while a common development budget decision is pending')
    parser.add_argument('--planned-total-budget',type=int,default=None)
    parser.add_argument('--policy-device',default='cpu',help='cpu or cuda:0; physics remains on CPU')
    start=parser.add_mutually_exclusive_group()
    start.add_argument('--initial',type=Path)
    start.add_argument('--from-scratch',action='store_true')
    start.add_argument('--extend-from',type=Path,help='Extend a paired cold-start run using its own weights and Adam state')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--resume', type=Path, help='Resume gait training with saved optimizer states')
    parser.add_argument('--alternating',action='store_true')
    parser.add_argument('--command-curriculum', action='store_true')
    parser.add_argument('--three-stage-curriculum', action='store_true')
    parser.add_argument('--split-braking',action='store_true')
    parser.add_argument('--stride-feedback',action='store_true')
    parser.add_argument('--bimanual',action='store_true')
    parser.add_argument('--natural-gait', action='store_true')
    parser.add_argument('--gait-weight', type=float, default=1.6)
    parser.add_argument('--explore-legs', type=float, default=0.,
                        help='Minimum initial action standard deviation for a gait continuation')
    parser.add_argument('--cadence', type=float, default=4.)
    args,other=parser.parse_known_args()
    recovering = args.resume is not None and args.initial is None
    if args.three_stage_curriculum and not args.command_curriculum:
        parser.error('--three-stage-curriculum also requires --command-curriculum')
    if args.command_curriculum and not (args.alternating and args.paired_training and args.budget_decisions and (args.from_scratch or recovering)):
        parser.error('The command curriculum requires a paired alternating cold start or its own recovery checkpoint')
    if not (args.from_scratch or args.extend_from or args.initial or args.resume):
        parser.error('Select a starting model, a cold start, or a checkpoint to resume')
    if recovering and not (args.budget_decisions and args.paired_training and args.alternating):
        parser.error('A standalone resume requires the original paired cold-start study')
    sys.argv=[sys.argv[0]]+other
    sim=get_args()
    # Environment constructors receive the simulator namespace, while gait_weight
    # belongs to this trainer's parser. Propagate it before constructing the
    # three-stage environment so the curriculum can preserve the requested scale.
    sim.gait_weight=args.gait_weight
    policy_device=torch.device(args.policy_device)
    if policy_device.type=='cuda' and not torch.cuda.is_available():
        parser.error(f'Policy device {policy_device} requested but CUDA is unavailable')
    if args.split_braking or args.alternating:
        args.stride_feedback=True
    if args.stride_feedback:
        args.bimanual=True
    if args.bimanual:
        args.natural_gait=True
    if args.natural_gait:
        from natural_gait import GaitTraining, initialize
        if args.bimanual:
            from bimanual_gait import BimanualTraining, StrideTraining, BrakeTraining, AlternatingTraining
            task=BrakeTraining if args.split_braking else StrideTraining if args.stride_feedback else BimanualTraining
            if args.alternating:
                task=AlternatingTraining
            if args.command_curriculum:
                if args.three_stage_curriculum:
                    from three_stage_curriculum import ThreeStageTraining
                    task = ThreeStageTraining
                else:
                    from command_curriculum import CurriculumTraining
                    task = CurriculumTraining
            env=task(sim)
        else:
            env=GaitTraining(sim)
        env.cadence=args.cadence
    else:
        env=PivotEnv(sim)
    if recovering and args.command_curriculum:
        recovery = torch.load(args.resume,map_location='cpu')
        env.stage = recovery['curriculum_stage']
        env.stage_started = recovery.get('stage_started', 0)
        if 'command_rng' in recovery:
            env.command_rng.set_state(recovery['command_rng'])
        else:
            env.command_rng.manual_seed(sim.seed + 702000 + recovery['iteration'])
        decision_path = args.budget_decisions / f"after_{recovery['iteration']}.json"
        if decision_path.exists():
            decision = json.loads(decision_path.read_text())
            env.stage = decision['stage']
            env.stage_started = decision.get('stage_started', env.stage_started)
        if args.three_stage_curriculum:
            env.configure_stage(env.stage, 0.)
    env.reset()
    method=args.method
    if (args.from_scratch or args.extend_from) and args.resume:
        parser.error('For a fresh experiment use a new output directory without --resume')
    policies=make_policies(env,method,actor_seed=sim.seed if args.from_scratch else None,
                           device=policy_device)
    if args.from_scratch:
        base_cfg=dict(method=method,maneuver=True,initial=None,initial_hash=None,
                      initialization='random',actor_seed=sim.seed,optimizer='Adam',
                      horizon=32,epochs=4,dt=env.dt,gamma=.99,gae_lambda=.95)
        saved_weights=[]
    else:
        ckpt=torch.load(args.resume or args.extend_from or args.initial,map_location='cpu')
        assert ckpt['config']['method']==method and ckpt['config']['maneuver']
        if recovering:
            base_cfg = dict(ckpt['config'])
            if base_cfg.get('initialization') != 'random' or base_cfg.get('initial') is not None:
                raise ValueError('The checkpoint must belong to the original cold-start run')
        elif args.extend_from:
            base_cfg=dict(ckpt['config'])
            if base_cfg.get('initialization')!='random' or not args.paired_training or base_cfg.get('initial') is not None:
                raise ValueError('An extension requires a paired cold-start lineage')
            base_cfg.update(parent_checkpoint=str(args.extend_from),parent_iteration=ckpt['iteration'],
                            parent_sha256=hashlib.sha256(args.extend_from.read_bytes()).hexdigest())
        else:
            base_cfg=dict(ckpt['config'],initial=str(args.initial),
                          initial_hash=hashlib.sha256(args.initial.read_bytes()).hexdigest())
        saved_weights=ckpt['policies']
    for p,weights in zip(policies,saved_weights):
        if args.natural_gait:
            if args.bimanual and not ckpt['config'].get('bimanual'):
                assert ckpt['config'].get('natural_gait')
                for key in ('actor.0.weight','critic.0.weight'):
                    weights[key]=torch.nn.functional.pad(weights[key],(0,3))
            if args.stride_feedback and not ckpt['config'].get('stride_feedback'):
                for key in ('actor.0.weight','critic.0.weight'):
                    weights[key]=torch.nn.functional.pad(weights[key],(0,3))
            if args.split_braking and not ckpt['config'].get('split_braking'):
                weights.update({'braking_'+k:v.clone() for k,v in list(weights.items()) if k.startswith('actor.')})
            initialize(p,weights)
        else:
            p.load_state_dict(weights)
    if args.explore_legs and not args.resume:
        assert args.natural_gait and 0 < args.explore_legs < 1
        with torch.no_grad():
            policies[0].log_std.clamp_min_(torch.tensor(args.explore_legs).log().item())
    lr=.00025 if args.natural_gait else .00012
    if args.learning_rate is not None:
        if args.learning_rate<=0:
            raise ValueError('learning rate must be positive')
        lr=args.learning_rate
    opts=[torch.optim.Adam(p.parameters(),lr=lr) for p in policies]
    cfg=dict(base_cfg,
             seed=sim.seed,num_envs=env.num_envs,max_iterations=sim.max_iterations,pivot=True,lr=lr,
             physics_device=str(env.device),policy_device=str(policy_device))
    if args.planned_total_budget is not None:
        cfg['planned_total_budget']=args.planned_total_budget
    if args.command_curriculum:
        cfg['command_curriculum'] = True
    if args.three_stage_curriculum:
        cfg['three_stage_curriculum'] = True
    if args.natural_gait:
        cfg.update(natural_gait=True,cadence=args.cadence,gait_weight=args.gait_weight,explore_legs=args.explore_legs,
                   actor_critic_dims=[[a.shape[1],c.shape[1]] for a,c in inputs(env,method)],
                   params=[sum(x.numel() for x in p.parameters()) for p in policies])
    minibatch=4096
    if args.bimanual:
        minibatch=512
        cfg.update(paired_training=args.paired_training,bimanual=True,alternating=args.alternating,split_braking=args.split_braking,stride_feedback=args.stride_feedback,physics='cpu',gpu=None,minibatch=minibatch)
    args.out.mkdir(parents=True,exist_ok=True)
    first=1
    if args.extend_from:
        for key in ('method','seed','lr','num_envs','cadence','gait_weight','alternating','stride_feedback','split_braking','paired_training','minibatch','actor_critic_dims'):
            if cfg[key]!=ckpt['config'][key]:
                raise ValueError(f'Extension changed {key}')
        first=ckpt['iteration']+1
        if first>sim.max_iterations:
            raise ValueError('Extension target must exceed the parent iteration')
        for opt,state in zip(opts,ckpt['optimizers']):
            opt.load_state_dict(state)
    if args.resume:
        assert args.natural_gait and args.resume.parent==args.out
        original=json.loads((args.out/'config.json').read_text())
        if recovering:
            if ckpt['iteration'] >= sim.max_iterations:
                raise ValueError('The next decision must follow the recovery checkpoint')
            cfg['max_iterations'] = original['max_iterations']
            # A completed curriculum may be deliberately extended from its
            # latest checkpoint.  The total budget is scheduling metadata, not
            # an optimizer/environment hyperparameter, so allow it to grow
            # while requiring every other setting to remain byte-for-byte
            # equivalent.  This also accepts the last pre-extension checkpoint
            # if a job is preempted before writing its first extended checkpoint.
            requested_budget=cfg.get('planned_total_budget',sim.max_iterations)
            original_budget=original.get('planned_total_budget',original['max_iterations'])
            if requested_budget < original_budget:
                raise ValueError('Recovery cannot reduce the planned total budget')
            immutable=set(original)|set(cfg)|set(ckpt['config'])
            immutable.discard('planned_total_budget')
            if (any(cfg.get(key)!=original.get(key) for key in immutable)
                    or any(ckpt['config'].get(key)!=original.get(key) for key in immutable)):
                raise ValueError('Recovery settings differ from the original training settings')
            if requested_budget != original_budget:
                original['planned_total_budget']=requested_budget
                (args.out/'config.json').write_text(json.dumps(original,indent=2))
            cfg=original
        for key in ('initial_hash','cadence','gait_weight','explore_legs','lr','num_envs','seed','max_iterations'):
            assert cfg[key]==original[key], key
        for opt,state in zip(opts,ckpt['optimizers']):
            opt.load_state_dict(state)
        first=ckpt['iteration']+1
        logpath=args.out/'iterations.jsonl'
        records=logpath.read_text().splitlines()
        assert len(records)>=first-1
        if len(records)>=first:
            (args.out/f'interrupted_after_{first-1}.jsonl').write_text('\n'.join(records[first-1:])+'\n')
            tmp = logpath.with_suffix('.recovering')
            tmp.write_text('\n'.join(records[:first-1])+'\n')
            tmp.replace(logpath)
        log=logpath.open('a',buffering=1)
    else:
        log=(args.out/'iterations.jsonl').open('x',buffering=1)
        (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
        if args.from_scratch:
            initial_lesson = (dict(curriculum_stage=env.stage,stage_started=getattr(env,'stage_started',0))
                              if args.command_curriculum else {})
            checkpoint(args.out/'model_000000.pt',dict(config=cfg,iteration=0,
                       policies=[p.state_dict() for p in policies],**initial_lesson))
    if args.paired_training:
        if not args.bimanual or str(env.device)!='cpu':
            raise ValueError('Paired B/D/F training requires the CPU bimanual task')
        torch.manual_seed(sim.seed+30000+first-1)
        noise_rng=torch.Generator().manual_seed(sim.seed+40000)
        if args.extend_from or recovering:
            if 'noise_rng' in ckpt:
                noise_rng.set_state(ckpt['noise_rng'])
            else:
                # Earlier paired checkpoints used one draw of exactly this shape per control step.
                for _ in range(32*(first-1)):
                    torch.randn((env.num_envs,27),generator=noise_rng)
    env.training_commands()
    target=sim.max_iterations
    if args.budget_decisions and not ((args.from_scratch or recovering) and args.paired_training and args.alternating):
        raise ValueError('Live budget decisions require the continuous paired cold-start study')
    for it in count(first):
        start=time.monotonic()
        env.level=min(1.,(it-1)/60)
        if args.natural_gait:
            env.level=0. if args.command_curriculum else 1.
            if args.three_stage_curriculum:
                progress=(it-getattr(env,'stage_started',0)-1)/2400 if env.stage in (2,3) else 0.
                env.configure_stage(env.stage,progress)
            else:
                env.weight=min(1., .35+it/70)*args.gait_weight
        buffers=[[] for _ in policies]
        telemetry=torch.zeros(5,device=env.device)
        with torch.no_grad():
            for _ in range(32):
                states=[(a.clone().to(policy_device),c.clone().to(policy_device))
                        for a,c in inputs(env,method)]
                dist=[p.distribution(a) for p,(a,c) in zip(policies,states)]
                values=[p.value(c) for p,(a,c) in zip(policies,states)]
                if args.paired_training:
                    noise=torch.randn((env.num_envs,27),generator=noise_rng)
                    parts=noise.split([d.mean.shape[1] for d in dist],dim=1)
                    acts=[d.mean+d.stddev*part.to(policy_device) for d,part in zip(dist,parts)]
                else:
                    acts=[d.sample() for d in dist]
                _,_,_,done,_,_,_=env.step(torch.cat(acts,1).to(env.device))
                rs=rewards(env,method)
                assert len(rs)==len(policies) and all(r is rs[0] for r in rs)
                terminal=inputs(env,method,terminal=True)
                timeout=env.time_out_buf & ~(env.fall|env.drop|env.interference|env.stalled)
                for i,(a,c) in enumerate(states):
                    successor=terminal[i][1].to(policy_device)
                    boot=.99*timeout.to(policy_device)*policies[i].value(successor)
                    buffers[i].append((a,c,acts[i],dist[i].log_prob(acts[i]).sum(1),values[i],
                                       rs[i].to(policy_device)+boot,done.bool().to(policy_device),c[:,:0]))
                pivot=(env.target_v==0)&(env.target_w!=0)
                telemetry+=torch.stack((pivot.float().mean(),(env.target_v==0).float().mean(),
                    (pivot*(env.base_ang_vel[:,2]-env.target_w).abs()).mean(),env.fall.float().mean(),env.drop.float().mean()))
                env.training_commands()
            last=[p.value(c.to(policy_device)) for p,(_,c) in zip(policies,inputs(env,method))]
        if args.paired_training:
            # Keep PPO minibatch shuffles out of the simulation command/reset RNG stream.
            simulation_rng=torch.get_rng_state()
            torch.manual_seed(sim.seed+50000+it)
        losses=[update(p,o,b,v,4,minibatch) for p,o,b,v in zip(policies,opts,buffers,last)]
        if args.paired_training:
            torch.set_rng_state(simulation_rng)
        assert all(torch.isfinite(torch.tensor(x)).all() for x in losses)
        pivot,stop,err,fall,drop=(telemetry/32).tolist()
        lesson = (dict(curriculum_stage=env.stage,stage_started=getattr(env,'stage_started',0),
                       stage_progress=getattr(env,'stage_progress',0.),
                       contact_mode=getattr(env,'contact_mode','terminate'),
                       contact_tolerance=getattr(env,'contact_tolerance',.001),
                       severe_contact_tolerance=getattr(env,'severe_contact_tolerance',.001),
                       gait_scale=getattr(env,'stride_gait_scale',1.))
                  if args.command_curriculum else {})
        log.write(json.dumps(dict(iteration=it,steps=it*32*env.num_envs,wall_s=time.monotonic()-start,level=env.level,**lesson,
                  pivot_fraction=pivot,stop_fraction=stop,pivot_yaw_mae=err/max(pivot,1e-10),
                  fall_step=fall,drop_step=drop,losses=losses))+'\n')
        save_every=80 if args.budget_decisions else 120 if args.extend_from else 40
        if it%save_every==0 or it==target:
            data=dict(config=cfg,iteration=it,policies=[p.state_dict() for p in policies],
                      optimizers=[o.state_dict() for o in opts], **lesson)
            if args.paired_training:
                data['noise_rng']=noise_rng.get_state()
            if args.command_curriculum:
                data['command_rng'] = env.command_rng.get_state()
            checkpoint(args.out/f'model_{it:06d}.pt',data)
        if it==target:
            if not args.budget_decisions:
                break
            decision=args.budget_decisions/f'after_{it}.json'
            while not decision.is_file():
                time.sleep(2)
            budget=json.loads(decision.read_text())
            next_target=int(budget['target'])
            if args.command_curriculum:
                next_stage = budget['stage']
                valid_range = (1 <= next_stage <= 3) if args.three_stage_curriculum else (0 <= next_stage <= 6)
                if next_stage not in (env.stage, env.stage+1) or not valid_range:
                    raise ValueError('Invalid curriculum stage transition')
                if next_stage != env.stage:
                    env.stage_started = budget.get('stage_started',it)
                env.stage = next_stage
            if next_target==it:
                break
            if next_target<it:
                raise ValueError('New budget cannot precede the current update')
            target=next_target


if __name__=='__main__':
    main()
