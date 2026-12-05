from pathlib import Path
import xml.etree.ElementTree as ET
import subprocess
import os
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw, ImageFont
import vtk
from vtk.util.numpy_support import vtk_to_numpy
root=Path.cwd()
import sys,csv
d=Path(sys.argv[1])
env_id=int(sys.argv[2])
output=Path(sys.argv[3])
asset=root/'OpenHomie/HomieRL/legged_gym/resources/robots/g1_description'
record=np.load(d/'bodies.npz')
case=list(record['ids']).index(env_id)
tr=np.load(d/'traces.npz')
label=sys.argv[4]
hand_view=len(sys.argv)>5 and sys.argv[5]=='hands'
with (d/'episodes.csv').open() as f:
    row=list(csv.DictReader(f))[env_id]
case_id=row['case']
case_names={'gentle_turn':'持续缓弯','pivot_stop_restart':'急停时保持转向，再起步','straight':'恒速直行','reverse_turn':'左右反转','stop_restart':'急停再起步','turn_stop_restart':'转向中急停并反向起步'}
end=float(row['duration']);failed=row['survived']=='False'
n=round(end/.02); frames=(n+1)//2
pose=record['pose'][:frames,case]
ball_xyz=record['ball'][:frames,case]
names=list(record['names'])
s=tr['samples'][:n,case]; cxcmd=tr['vx'][:n,case];cwcmd=tr['yaw'][:n,case]
state=np.column_stack((cxcmd,cwcmd,s[:,3],s[:,5],s[:,6:8]))[::2]
tray_pose=pose[:,names.index('carrying_tray')]
rel=Rotation.from_quat(tray_pose[:,3:]).inv().apply(ball_xyz-tray_pose[:,:3])
assert np.max(abs(rel[:,:2]-state[:,4:6]))<1e-4
target_angle=np.degrees(np.cumsum(cwcmd*.02))[::2]
measured_angle=np.degrees(np.unwrap(np.r_[tr['initial'][case,2],s[:,2]])[1:]-tr['initial'][case,2])[::2]
import ctypes
import tempfile
with tempfile.TemporaryDirectory(prefix='g1_video_') as tmp:
    library=Path(tmp)/'raster.so'
    subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared',str(Path(__file__).with_name('raster.cpp')),'-o',str(library)],check=True)
    raster=ctypes.CDLL(str(library)).draw
raster.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5+[ctypes.c_int]*2
w,h=800,576
def geom(src,color):
    tri=vtk.vtkTriangleFilter();tri.SetInputConnection(src.GetOutputPort());tri.Update()
    poly=tri.GetOutput()
    v=vtk_to_numpy(poly.GetPoints().GetData()).copy()
    idx=np.ascontiguousarray(vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1,3),dtype=np.int32)
    norm=np.cross(v[idx[:,1]]-v[idx[:,0]],v[idx[:,2]]-v[idx[:,0]])
    norm/=np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-20)
    return v,idx,norm,np.array(color)
def actor(src,color):return geom(src,color)
def matrix(p,q):
    mat=np.eye(4)
    mat[:3,:3]=Rotation.from_quat(q).as_matrix()
    mat[:3,3]=p
    return mat
parts=[]
for link in ET.parse(asset/'g1.urdf').getroot().findall('link'):
    for v in link.findall('visual'):
        mesh=v.find('geometry/mesh')
        if mesh is None:continue
        idx=names.index(link.attrib['name'])
        source=vtk.vtkSTLReader()
        source.SetFileName(str(asset/mesh.attrib['filename']))
        source.Update()
        clean=vtk.vtkQuadricDecimation()
        clean.SetInputConnection(source.GetOutputPort())
        clean.SetTargetReduction(.65)
        n=vtk.vtkPolyDataNormals()
        n.SetFeatureAngle(50)
        n.SetInputConnection(clean.GetOutputPort())
        color=[float(val) for val in v.find('material/color').attrib['rgba'].split()][:3]
        a=actor(n,color)
        origin=v.find('origin')
        xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
        q=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_quat()
        parts.append((a,idx,matrix(xyz,q)))
tray=vtk.vtkCubeSource()
tray.SetXLength(.36);tray.SetYLength(.28);tray.SetZLength(.012)
parts.append((actor(tray,(.08,.46,.46)),names.index('carrying_tray'),np.eye(4)))
ball=vtk.vtkSphereSource()
ball.SetRadius(.025);ball.SetThetaResolution(32);ball.SetPhiResolution(24)
ba=actor(ball,(1.,.29,.035))
# Fixed oblique orthographic view, with the camera following the pelvis.
toward=np.array([2.7,-.6,-1.35] if hand_view else [.20,-2.7,.58]);toward/=np.linalg.norm(toward)
right=np.cross([0,0,1.],toward);right/=np.linalg.norm(right)
up=np.cross(toward,right)
scale=1350 if hand_view else 335
proj=np.stack([right*scale,-up*scale,toward]).T
light=np.array([.2,-.58,.79]);light/=np.linalg.norm(light)
half=light+toward;half/=np.linalg.norm(half)
Y,X=np.mgrid[:h,:w]
vx=(X-w/2)/scale;vy=(h/2-Y)/scale
world=vx[:,:,None]*right+vy[:,:,None]*up
world-=((world[:,:,2]+.65)/toward[2])[:,:,None]*toward
gx=world[:,:,0].astype('f');gy=world[:,:,1].astype('f')
basefloor=0.95-0.08*Y/h
shadow=np.exp(-((gx-.06)**2/.23+gy**2/.105))*.17
floorcolor=np.array([233,238,236],dtype='f')
def partdraw(obj,mat):
    v,idx,norm,col=obj
    vv=np.ascontiguousarray(((v@mat[:3,:3].T+mat[:3,3]-focus)@proj)+[w/2,h/2,0],dtype=np.float32)
    shade=.54+.44*np.clip(norm@(mat[:3,:3].T@light),0,1)
    spec=.075*np.clip(norm@(mat[:3,:3].T@half),0,1)**15
    colors=np.ascontiguousarray(np.clip(255*(shade[:,None]*col+spec[:,None]),0,255),dtype=np.uint8)
    raster(len(idx),vv.ctypes.data,idx.ctypes.data,colors.ctypes.data,rgb.ctypes.data,zbuf.ctypes.data,w,h)
ff=os.environ.get('FFMPEG_BIN') or '/afs/L202500118/wangjt/software/miniconda3/envs/otno/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2'
pipe=subprocess.Popen([ff,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1104x576','-r','25','-i','-','-c:v','libx264','-threads','4','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
def font(size,bold=False):
    family='Bold' if bold else 'Regular'
    return ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{family}.ttc',size,index=2)
title,regular,small,big=font(25,True),font(18),font(16),font(22,True)
tr_foot=tr['feet'][:,case,:2]
for k,frame in enumerate(pose):
    x,y=frame[names.index('pelvis'),:2]
    focus=np.array([x+.08,y,.65])
    if hand_view:
        focus=frame[names.index('carrying_tray'),:3]+np.array([0,0,-.045])
    wx=gx+focus[0];wy=gy+y
    grid=np.minimum(np.abs((wx+.25)%.5-.25),np.abs((wy+.25)%.5-.25))
    bright=basefloor-shadow-.10*np.clip(1-grid/.005,0,1)
    if hand_view:
        bright=basefloor
    rgb=np.ascontiguousarray(bright[:,:,None]*floorcolor,dtype=np.uint8)
    zbuf=np.full((h,w),-1e6,dtype=np.float32)
    for a,i,local in parts:
        partdraw(a,matrix(frame[i,:3],frame[i,3:])@local)
    partdraw(ba,matrix(ball_xyz[k],[0,0,0,1]))
    im=Image.new('RGB',(1104,576),'#102b34');im.paste(Image.fromarray(rgb),(0,0))
    draw=ImageDraw.Draw(im)
    draw.text((20,10),label+'  ·  '+case_names[case_id],font=title,fill='#103540')
    draw.text((20,45),'Unitree G1   ·   Isaac Gym 仿真回放',font=regular,fill='#334751',stroke_width=1,stroke_fill='#eff2f0')
    policy_title={'B':'单策略 PPO','D':'双策略 IPPO','F':'双策略 MAPPO'}.get(label.split()[0],'双策略 MAPPO')
    draw.text((824,13),policy_title,font=title,fill='white')
    draw.text((824,53),('共享奖励    /    开发集' if label.startswith('开发') or '开发集' in label else '共享奖励    /    独立测试'),font=regular,fill='#b7d3d2')
    draw.text((824,98),'托盘俯视    ·    橙色为小球',font=small,fill='#d3e7e5')
    cx,cy=951,211
    draw.rectangle((cx-111,cy-86,cx+111,cy+86),fill='#26645f',outline='#8dbeb4',width=2)
    draw.line((cx-9,cy,cx+9,cy),fill='#d1e5de');draw.line((cx,cy-9,cx,cy+9),fill='#d1e5de')
    bx,by=cx+state[k,4]*615,cy-state[k,5]*615
    draw.ellipse((bx-14,by-14,bx+14,by+14),fill='#ff8a36',outline='#ffc993',width=1)
    draw.text((824,310),'前进速度 (m/s)',font=regular,fill='#b7d3d2')
    draw.text((824,345),f'指令 {state[k,0]:.2f}     实测 {state[k,2]:.2f}',font=big,fill='white')
    draw.text((824,401),'偏航角速度 (rad/s)',font=regular,fill='#b7d3d2')
    draw.text((824,436),f'指令 {state[k,1]:+.2f}   实测 {state[k,3]:+.2f}',font=regular,fill='white')
    t=k*.04+.02
    draw.text((824,514),f'{t:.2f} 秒    /    测试窗口 12 秒',font=small,fill='#d3e7e5')
    fz=tr_foot[k*2]
    support=' / '.join(name for name,force in zip(('左','右'),fz) if force>=10) or '腾空'
    draw.text((22,450),('盘底仰视 · 双手姿态' if hand_view else f'足底承重  {support}'),font=regular,fill='#203a41',stroke_width=1,stroke_fill='#f6f6f1')
    draw.text((22,480),f'累计转角     指令 {target_angle[k]:+.0f}°    实测 {measured_angle[k]:+.0f}°',font=regular,fill='#203a41',stroke_width=1,stroke_fill='#f6f6f1')
    draw.text((22,515),f'平面速率     {np.linalg.norm(s[k*2,3:5]):.2f} m/s',font=regular,fill='#203a41',stroke_width=1,stroke_fill='#f6f6f1')
    if state[k,0]==0:
        text='平移刹停 · 保持原地转向' if state[k,1]!=0 else '急停 · 平移和转向目标归零'
        draw.rounded_rectangle((20,93,318,140),radius=8,fill='#1b5356')
        draw.text((30,100),text,font=regular,fill='white')
    if failed and k==len(pose)-1:
        draw.rounded_rectangle((18,91,254,139),9,fill='#9d3a1e')
        draw.text((29,97),f'{end:.2f} 秒  ·  提前终止',font=big,fill='white')
    pipe.stdin.write(im.tobytes())
pipe.stdin.close()
assert pipe.wait()==0
