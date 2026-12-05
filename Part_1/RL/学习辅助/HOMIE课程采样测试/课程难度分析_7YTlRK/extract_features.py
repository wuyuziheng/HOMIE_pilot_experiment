"""Course-project analysis of the downloaded G1 suite. Source files are read-only."""
import gzip
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2] / "RL_FinalProject/Codes/homie"
RUN = "acl_v1_full_s1.7YTlRK"
ARCHIVE = PROJECT / "homie-download-p1iJBJc7/homie-runs.tar.gz"
URDF = PROJECT / "code/OpenHomie-main/HomieRL/legged_gym/resources/robots/g1_description/g1.urdf"
sys.path.insert(0, str(HERE.parent / "acl_v1"))
from check_results import verify


def vec(element, attr):
    return np.fromstring(element.get(attr, "0 0 0"), sep=" ") if element is not None else np.zeros(3)


class UpperBody:
    """Nominal URDF model of all descendants of the G1 waist, in a fixed pelvis frame."""
    def __init__(self, path, names):
        tree = ET.parse(path)
        links = {l.get("name"): l for l in tree.findall("link")}
        self.chain = []
        visited = {"pelvis"}
        for j in tree.findall("joint"):
            parent, child = j.find("parent").get("link"), j.find("child").get("link")
            if parent not in visited or (parent == "pelvis" and j.get("name") != "waist_yaw_joint"):
                continue
            visited.add(child)
            origin = j.find("origin")
            idx = None if j.get("type") == "fixed" else names.index(j.get("name"))
            axis = vec(j.find("axis"), "xyz")
            offset = vec(origin, "xyz")
            r0 = Rotation.from_euler("xyz", vec(origin, "rpy")).as_matrix()
            inert = links[child].find("inertial")
            mass, cm, inertia = 0., np.zeros(3), np.zeros((3, 3))
            if inert is not None:
                mass = float(inert.find("mass").get("value"))
                cm = vec(inert.find("origin"), "xyz")
                ri = Rotation.from_euler("xyz", vec(inert.find("origin"), "rpy")).as_matrix()
                ix = inert.find("inertia")
                a,b,c,d,e,f = [float(ix.get(k)) for k in ("ixx","ixy","ixz","iyy","iyz","izz")]
                inertia = ri @ np.array([[a,b,c],[b,d,e],[c,e,f]]) @ ri.T
            self.chain.append((parent, child, idx, axis, offset, r0, mass, cm, inertia))
        assert sorted(x[2] for x in self.chain if x[2] is not None) == list(range(15))
        self.mass = sum(x[6] for x in self.chain)

    def evaluate(self, q, dq=None):
        n = len(q)
        z = np.zeros((n,3))
        pose = {"pelvis": (np.broadcast_to(np.eye(3),(n,3,3)),z,z,z)}
        center, angular = z.copy(), z.copy()
        for parent, child, idx, axis, off, r0, mass, cm, inertia in self.chain:
            rp, pos, wp, vp = pose[parent]
            arm = rp @ off
            origin = pos + arm
            rot = rp @ r0
            w, v = wp, vp
            if dq is not None:
                v = vp + np.cross(wp, arm)
                if idx is not None:
                    w = wp + (rot @ axis) * dq[:,idx,None]
            if idx is not None:
                rot = rot @ Rotation.from_rotvec(q[:,idx,None] * axis).as_matrix()
            pose[child] = rot, origin, w, v
            if mass:
                c = rot @ cm
                p = origin + c
                center += mass*p
                if dq is not None:
                    spin = (rot @ inertia @ rot.transpose(0,2,1) @ w[:,:,None])[:,:,0]
                    angular += spin + mass*np.cross(p, v+np.cross(w,c))
        return center/self.mass, angular


def joint_block(path, names, events):
    df = pd.read_csv(path)
    n = len(names)
    assert len(df) == n*len(events)
    assert np.array_equal(df.joint.to_numpy().reshape(-1,n), np.broadcast_to(names,(len(events),n)))
    for key in ("segment","env"):
        assert np.array_equal(df[key].to_numpy(), np.repeat(events[key],n))
    return lambda col: df[col].to_numpy(dtype=float).reshape(-1,n)


def summarize(d, model, names, legs, method, it):
    e = pd.read_csv(d/"events.csv.gz")
    upper = joint_block(d/"upper_joints.csv.gz",names,e)
    lower = joint_block(d/"lower_torques.csv.gz",legs,e)
    delta = upper("plan_rad")
    jump = np.nan_to_num(upper("slope_change_rad_s"))
    q0,q1 = upper("q_start_cmd_rad"),upper("q_end_cmd_rad")
    p0, dh = model.evaluate(q0,jump)
    p1,_ = model.evaluate(q1)
    norm = np.linalg.norm
    e["com_move_cm"] = 100*norm((p1-p0)[:,:2],axis=1)
    e["com_end_cm"] = 100*norm(p1[:,:2],axis=1)
    e["moment_xy"] = norm(dh[:,:2],axis=1)
    e["moment_z"] = abs(dh[:,2])
    e["waist_deg"] = np.rad2deg(abs(delta[:,names.index("waist_yaw_joint")]))
    proximal = [i for i,name in enumerate(names) if "shoulder" in name or "elbow" in name]
    e["proximal_deg"] = np.rad2deg(np.sqrt(np.mean(delta[:,proximal]**2,axis=1)))
    turn = upper("reversal")
    nturn=np.isfinite(turn).sum(axis=1)
    e["rev_fraction"] = np.divide(np.nansum(turn,axis=1), nturn, out=np.full(len(e),np.nan), where=nturn>0)
    leg=lower("pre_abs_mean_nm")
    e["leg_pre_nm"] = np.sqrt(np.mean(leg**2,axis=1))
    limits={j.get("name"):float(j.find("limit").get("effort"))
            for j in ET.parse(URDF).findall("joint") if j.get("name") in legs}
    e["leg_pre_util_pct"]=100*np.max(leg/np.array([limits[name] for name in legs]),axis=1)
    e["arm_pre_acc"] = np.sqrt(np.mean(upper("pre_acc_rms")**2,axis=1))
    e["leg_jump_nm"] = np.sqrt(np.mean(lower("first_delta_nm")**2,axis=1))
    e["sensor_jump_nm"] = np.sqrt(np.mean(upper("sensor_first_delta_nm")**2,axis=1))
    e["post_arm_acc"] = np.sqrt(np.mean(upper("post_acc_rms")**2,axis=1))
    e["leg_sat"] = lower("post_fraction_near_limit").mean(axis=1)
    e["nfeet"] = e.contact0.astype(float)+e.contact1.astype(float)
    e["method"],e["it"] = method,it
    e["rep"] = e.env % 32
    e["cmdspeed"] = np.hypot(e.vx_cmd,e.vy_cmd)
    e["depth_cm"] = 100*(.74-e.height_cmd)
    e["plan_deg"] = np.rad2deg(e.plan_rms_rad)
    e["slope_deg_s"] = np.rad2deg(e.slope_change_rms_rad_s)
    assert np.allclose(e.plan_rms_rad,np.sqrt(np.mean(delta**2,axis=1)),atol=1e-6)
    ok=e.slope_change_rms_rad_s.notna()
    assert np.allclose(e.loc[ok,"slope_change_rms_rad_s"],np.sqrt(np.mean(jump[ok]**2,axis=1)),atol=1e-6)
    return e


def analyze_archive():
    h=hashlib.sha256()
    with ARCHIVE.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    assert h.hexdigest()==Path(str(ARCHIVE)+".sha256").read_text().split()[0]
    methods=["homie","lp","alp","f"]
    parts=[]
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        base=Path(td)
        with gzip.open(ARCHIVE,"rb") as gz, tarfile.open(fileobj=gz,mode="r|") as tar:
            for member in tar:
                target=(base/member.name).resolve()
                assert base/RUN == target or base/RUN in target.parents
                if member.isdir(): target.mkdir(parents=True,exist_ok=True)
                else:
                    assert member.isfile() and not target.exists()
                    with target.open("wb") as out: shutil.copyfileobj(tar.extractfile(member),out)
            while gz.read(1<<20): pass
        root=base/RUN
        files=[p for p in root.rglob("*") if p.is_file()]
        assert len(files)==3895 and (root/"exit-code.txt").read_text().strip()=="0"
        assert "ACL_SUITE_PASS" in (root/"console.log").read_text(encoding="utf-8",errors="replace")
        original=pd.read_csv(root/"final_comparison.csv")
        verify(root,methods,2000,25)
        pd.testing.assert_frame_equal(original,pd.read_csv(root/"final_comparison.csv"))
        info=json.loads((root/"homie/baseline_alignment.json").read_bytes())
        assert hashlib.sha256(URDF.read_bytes()).hexdigest()==info["core_sources"]["legged_gym/resources/robots/g1_description/g1.urdf"]["actual"]
        for p in files:
            if p.suffix in (".pt",".npz"):
                with zipfile.ZipFile(p) as z: assert z.testzip() is None
        print("Archive and suite passed; extracting event features",flush=True)
        for m in methods:
            dirs=sorted(x for x in (root/m).glob("motion_*") if x.is_dir())
            cfg=json.loads((root/m/"config.json").read_bytes())
            assert cfg["env"]["domain_rand"]["push_interval"]==201 and cfg["env"]["commands"]["resampling_time"]==4
            for d in dirs:
                proto=json.loads((d/"protocol.json").read_bytes())
                names=proto["joints"][12:]; model=UpperBody(URDF,names)
                assert proto["warmup_steps"]==50 and proto["response_steps"]==50 and proto["upper_period_steps"]==51
                parts.append(summarize(d,model,names,proto["joints"][:12],m,proto["iteration"]))
            print("Computed",m,flush=True)
    features=pd.concat(parts,ignore_index=True)
    assert not features.duplicated(["method","it","env","segment"]).any()
    features.to_pickle(HERE/"event_features.pkl.gz",compression={"method":"gzip","compresslevel":1})
    print(len(files),len(features), model.mass,h.hexdigest(),flush=True)


if __name__=="__main__":
    analyze_archive()
