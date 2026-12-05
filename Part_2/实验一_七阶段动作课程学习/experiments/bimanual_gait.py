"""Bimanual weld task with measured path tracking and speed-conditioned step rewards."""
import math
import torch
from isaacgym.torch_utils import quat_mul,quat_conjugate
from natural_gait import GaitTraining
from tray_asset import palm_in_tray
from palm_weld import install


class BimanualTask:
    flat_palms=True

    def create_sim(self):
        if self.sim_params.use_gpu_pipeline or self.sim_params.physx.use_gpu:
            raise ValueError('Use CPU PhysX for the two-palm articulation loop (--sim_device cpu --pipeline cpu)')
        self.sim_params.physx.num_position_iterations=16
        self.sim_params.physx.num_velocity_iterations=2
        super().create_sim()
        pos,rot=palm_in_tray('right')
        self.fixed_joints=install(self,pos,rot.as_quat())

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.ref_heading=torch.zeros(self.num_envs,device=self.device)
        self.ref_xy=self.env_origins[:,:2].clone()
        self.path_obs=torch.zeros(self.num_envs,3,device=self.device)
        self.grip_q=self.base_quat.new_tensor(palm_in_tray('right')[1].as_quat())

    def _compute_torques(self, actions):
        drives = super()._compute_torques(actions)
        if getattr(self, 'limit_carry_targets', False):
            # M-mode sends joint position targets to the waist and arm drives.
            assert self.cfg.control.control_type == 'M' and self.num_lower_dof == 12
            limits = self.hard_dof_pos_limits[12:]
            sent = torch.maximum(limits[:, 0], torch.minimum(drives[:, 12:], limits[:, 1]))
            drives[:, 12:] = sent
            self.joint_pos_target[:, 12:] = sent
        return drives

    def _joint_actions(self,action):
        if action.shape[1]==self.num_dof:
            # Restrict opposing arm drives at the rigid attachment. Waist remains active.
            return torch.cat((action[:,:13],.35*action[:,13:]),1)
        if action.shape[1]==12:
            return torch.cat((action,action.new_zeros(len(action),15)),1)
        return super()._joint_actions(action)

    def reset_idx(self,ids):
        super().reset_idx(ids)
        if len(ids):
            self.ref_heading[ids]=0.
            self.ref_xy[ids]=self.root_states[ids,:2]
            self.path_obs[ids]=0.

    def check_termination(self):
        super().check_termination()
        heading=self.ref_heading+.5*self.dt*self.commands[:,2]
        self.ref_xy+=self.dt*self.commands[:,0:1]*torch.stack((heading.cos(),heading.sin()),1)
        self.ref_heading+=self.dt*self.commands[:,2]
        q=self.base_quat
        yaw=torch.atan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]),1-2*(q[:,1].square()+q[:,2].square()))
        err=self.ref_heading-yaw
        sideways=torch.stack((-self.ref_heading.sin(),self.ref_heading.cos()),1)
        self.path_obs[:,0]=err.sin()
        self.path_obs[:,1]=1-err.cos()
        self.path_obs[:,2]=((self.ref_xy-self.root_states[:,:2])*sideways).sum(1).clamp(-1,1)
        qr=self.rigid_body_states[:,self.right_hand_index,3:7]
        actual=quat_mul(quat_conjugate(self.tray[:,3:7]),qr)
        residual=quat_mul(quat_conjugate(self.grip_q.expand_as(actual)),actual)
        self.weld_angle=2*torch.atan2(residual[:,:3].norm(dim=1),residual[:,3].abs())
        self.weld_distance=self.grasp_error.norm(dim=1)
        broken=(self.weld_distance>.005)|(self.weld_angle>math.radians(4))
        self.interference|=broken
        self.reset_buf|=broken

    def _sets(self,frames,previous):
        sets=super()._sets(frames,previous)
        return {key:torch.cat((obs,self.path_obs),1) for key,obs in sets.items()}


class BimanualTraining(BimanualTask,GaitTraining):
    def compute_reward(self):
        super().compute_reward()
        loc,man,safe=self.components
        heading=self.path_obs[:,0].abs()+self.path_obs[:,1]
        cross=self.path_obs[:,2].abs()
        # Penalize cumulative drift that a per-frame yaw-rate RMSE can hide.
        path=9*torch.exp(-(heading/.13).square())-12*heading.clamp_max(1)
        path+=4*torch.exp(-(cross/.09).square())-6*cross
        loc+=self.dt*path
        self.components=(loc,man,safe)
        self.rew_buf=sum(self.components)


class StrideFeedback:
    """State feedback from base odometry; the policy still generates all actions."""
    def _sets(self, frames, previous):
        sets=super()._sets(frames,previous)
        velocity=torch.cat((self.base_lin_vel[:,:2],self.base_ang_vel[:,2:3]),1)
        velocity=torch.where(self.reset_buf[:,None].bool(),torch.zeros_like(velocity),velocity)
        return {name:torch.cat((obs,velocity),1) for name,obs in sets.items()}


class StrideTraining(StrideFeedback,BimanualTraining):
    def compute_reward(self):
        super().compute_reward()
        loc,man,safe=self.components
        vx=self.commands[:,0]
        rotation=self.commands[:,2]
        moving=(vx>.2).float()
        mid=self.rigid_body_states[:,self.mid]
        heading=self.yaw.reshape(self.num_envs)
        forward=torch.stack((heading.cos(),heading.sin()),1)
        foot_x=((mid[:,:,:2]-self.root_states[:,None,:2])*forward[:,None]).sum(2)
        sine,cosine=self.clock().unbind(1)
        swing=torch.stack((sine,-sine),1).clamp_min(0)
        # Relative foot separation at touchdown equals the commanded distance per step.
        target=-cosine*vx/self.cadence
        separation=foot_x[:,0]-foot_x[:,1]
        span=(separation-target)/.06
        height=(mid[:,:,2]-self.env_origins[:,2:3]-.055*swing)/.025
        loaded=self.contact_forces[:,self.feet_indices,2]>10
        wrong=((swing>.45)&loaded)|((swing==0)&~loaded)
        gait=14*torch.exp(-span.square())+8*torch.exp(-height.square()).mean(1)-16*wrong.float().mean(1)
        event=self.first_contacts.float()
        landing=torch.stack((separation,-separation),1)
        shortfall=(1-landing/(vx/self.cadence).clamp_min(.09)[:,None]).clamp(0,2)
        event_penalty=(event*shortfall).sum(1)
        xyerr=self.base_lin_vel[:,:2]-self.commands[:,:2]
        yawerr=(self.base_ang_vel[:,2]-rotation).abs()
        travel=14*torch.exp(-(xyerr[:,0]/.12).square())-18*xyerr[:,1].abs()
        turn=24*torch.exp(-(yawerr/.13).square())-22*yawerr.clamp_max(1.5)
        brake=(1-moving)*(26*torch.exp(-(self.base_lin_vel[:,:2].norm(dim=1)/.07).square()))
        loc+=self.dt*(moving*gait+travel+turn+brake)-.65*moving*event_penalty
        self.components=(loc,man,safe)
        self.rew_buf=sum(self.components)


class BrakeTraining(StrideTraining):
    split_braking=True

    def __init__(self,args):
        super().__init__(args)
        self.stop_origin=self.root_states[:,:2].clone()

    def training_commands(self):
        old=self.commands[:,0].clone()
        super().training_commands()
        begin=(old>0)&(self.commands[:,0]==0)
        self.stop_origin[begin]=self.root_states[begin,:2]

    def compute_reward(self):
        super().compute_reward()
        loc,man,safe=self.components
        stop=self.commands[:,0]==0
        runout=(self.root_states[:,:2]-self.stop_origin).norm(dim=1)
        planar=self.base_lin_vel[:,:2].norm(dim=1)
        yaw_error=(self.base_ang_vel[:,2]-self.commands[:,2]).abs()
        stop_score=27*torch.exp(-(runout/.16).square())-26*runout.clamp_max(.75)
        stop_score+=23*torch.exp(-(planar/.065).square())-23*planar
        yaw_score=12*torch.exp(-(yaw_error/.12).square())-18*yaw_error.clamp_max(1)
        self.components=(loc+self.dt*(stop*stop_score+yaw_score),man,safe)
        self.rew_buf=sum(self.components)


class AlternatingTraining(StrideTraining):
    """Penalize confirmed same-foot re-landings using the evaluation contact definition."""
    def __init__(self,args):
        super().__init__(args)
        n=self.num_envs
        self.air_frames=torch.zeros(n,2,device=self.device,dtype=torch.long)
        self.pending_touch=torch.zeros_like(self.air_frames,dtype=torch.bool)
        self.last_side=torch.full((n,),-1,device=self.device,dtype=torch.long)
        self.since_touch=torch.zeros_like(self.air_frames)

    def reset_idx(self,ids):
        super().reset_idx(ids)
        self.air_frames[ids]=0
        self.pending_touch[ids]=False
        self.last_side[ids]=-1
        self.since_touch[ids]=0

    def compute_reward(self):
        super().compute_reward()
        loc,man,safe=self.components
        support=self.contact_forces[:,self.feet_indices,2]>=10
        touch=support & self.pending_touch
        self.pending_touch=support & (self.air_frames>=2)
        self.air_frames=torch.where(support,torch.zeros_like(self.air_frames),self.air_frames+1)
        self.since_touch=torch.where(touch,torch.zeros_like(self.since_touch),self.since_touch+1)
        single=touch.sum(1)==1
        side=touch[:,1].long()
        repeat=single & (self.last_side==side)
        walking=self.commands[:,0]>.2
        self.last_side=torch.where(single,side,self.last_side)
        self.last_side[~walking]=-1
        late=(self.since_touch.max(1).values*self.dt-.85).clamp(0,.5)
        loc-=walking*(2.5*repeat.float()+1.25*touch.all(1).float()+self.dt*13*late)
        self.components=(loc,man,safe)
        self.rew_buf=sum(self.components)
