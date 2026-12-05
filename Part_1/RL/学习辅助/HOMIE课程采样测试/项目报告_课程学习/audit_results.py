"""Rebuild the report's evidence ledger from the two extracted ACP suites.

Run python audit_results.py from any directory. Python 3, NumPy and pandas
are required. The event ledger uses the project's previously extracted
event-level file (read only the trusted copy included with this analysis).
The calculations perform no policy training or simulation.
"""
import csv
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "联合课程结果_JumR1BGt" / "输入"
EVENT = HERE.parent / "课程难度分析_7YTlRK"
SUITES = {"v1": "acl_v1_full_s1.7YTlRK", "v2": "acl_v2_full_s1.mzffPV"}
METHODS = {"v1": ["homie", "lp", "alp", "f"],
           "v2": ["uniform5", "joint_fixed", "joint_lp", "joint_alp", "joint_f"]}
LEVELS = [0., .25, .5, .75, 1.]
LOWER = ["stand", "shallow", "deep", "slow", "fast"]
BASE = dict(zip(LOWER, [1/6, 1/6, 1/6, 1/4, 1/4]))
NODES = list(range(0, 2001, 25))
PROBE = {"score": "score", "failure_rate": "fraction", "planar_error_m_s": "m/s",
         "yaw_error_rad_s": "rad/s", "height_error_m": "m"}
ROWS = []


def emit(group, version, method, key, value, unit, source, fields, selection, operation):
    rel = Path(os.path.relpath(source, HERE)).as_posix()
    identifier = ".".join([group, method, key])
    if isinstance(value, (float, np.floating)):
        assert np.isfinite(value), identifier
        value = format(value, ".11g")
    ROWS.append(dict(result_id=identifier, suite=SUITES[version], method=method,
                     value=value, unit=unit, source_relative_to_report=rel,
                     source_fields=fields, selection=selection, statistic=operation))


def average_curve(y):
    x = y.index.to_numpy()
    assert (np.diff(x) == 25).all() and len(x) >= 2
    return np.sum((y.to_numpy()[1:] + y.to_numpy()[:-1]) * np.diff(x)/2) / (x[-1]-x[0])


def training_returns(root, methods):
    log = (root / "console.log").read_text(encoding="utf8", errors="replace")
    assert "ACL_SUITE_PASS" in log and (root / "exit-code.txt").read_text().strip() == "0"
    starts = list(re.finditer(r"ACL_START method=(\w+) train_envs=4096 iterations=2000", log))
    assert len(starts) == len(methods) and {m[1] for m in starts} == set(methods)
    segments = {}
    for i, match in enumerate(starts):
        end = starts[i+1].start() if i+1 < len(starts) else len(log)
        segment = log[match.end():end]
        pairs = re.findall(r"Learning iteration (\d+)/2000[^\n]*\n(?:(?!Learning iteration)[^\n]*\n){0,22}?\s*Mean reward:\s*([-+.\d]+)", segment)
        assert [int(n) for n, val in pairs] == list(range(2000))
        segments[match[1]] = np.array([float(val) for n, val in pairs])
    return segments


def endpoints(version, method, returns, hashes):
    root = INPUT / version
    run = root / method
    cfg = json.loads((run / "config.json").read_bytes())
    protocol = json.loads((run / "old_protocol/protocol.json").read_bytes())
    target_path = run / "target_curve.csv"
    target = pd.read_csv(target_path).set_index("iteration")
    assert target.index.tolist() == NODES and target.rho.eq(1).all()
    assert target.command_sha256.nunique() == 1
    hashes.add(target.command_sha256.iloc[0])
    assert cfg["reps"] == 32 and cfg["interval"] == 25 and cfg["seed"] == 1
    assert target.train_interactions.eq(target.index * 4096*50).all()
    for key, value, unit, field in [
        ("seed", cfg["seed"], "seed", "seed"),
        ("updates", cfg["iterations"], "PPO updates", "iterations"),
        ("train_envs", cfg["env"]["env"]["num_envs"], "environments", "env.env.num_envs"),
        ("rollout", cfg["train"]["runner"]["num_steps_per_env"], "steps/environment/update", "train.runner.num_steps_per_env"),
        ("replicas", cfg["reps"], "environments/cell/probe", "reps"),
        ("horizon", cfg["horizon_s"], "s", "horizon_s")]:
        emit("E1", version, method, key, value, unit, run/"config.json", field, "method configuration", "read configuration")
    for key in ["checkpoint_sha256", "evaluation_seed", "num_envs", "steps", "upper_body_ratio"]:
        emit("E1", version, method, "terminal_"+key, protocol[key], "recorded", run/"old_protocol/protocol.json",
             key, "final evaluation of model_1999.pt", "read protocol")
    emit("E1", version, method, "training_interactions", target.train_interactions.iloc[-1], "environment steps",
         target_path, "train_interactions", "iteration=2000", "read cumulative training interactions")
    emit("E1", version, method, "target_bank_hash", target.command_sha256.iloc[0], "SHA-256", target_path,
         "command_sha256", "all 81 nodes", "one constant hash shared across all nine arms")
    for field in ["probe_interactions","target_interactions"]:
        assert target[field].nunique()==1
        emit("E1",version,method,field,target[field].iloc[0],"simulator transitions/probe",target_path,field,
             "all 81 periodic test nodes", "constant environment count times 1000 control steps")
    per_path = run/"old_protocol/per_environment.csv"
    per = pd.read_csv(per_path)
    assert per.env_id.tolist() == list(range(1000))
    published = pd.read_csv(root/"final_comparison.csv").set_index("method").loc[method]
    for field, unit in {"linear_velocity_error":"m/s", "yaw_rate_error":"rad/s", "height_error":"m",
                        "actor_symmetry_loss":"squared action units", "living_time":"s"}.items():
        mean = per[field].mean()
        assert np.isclose(mean, published[field])
        emit("E2", version, method, field, mean, unit, per_path, field,
             "all 1000 initial episodes; final checkpoint; evaluation seed 42", "mean of 1000 per-environment values")
    emit("E2", version, method, "ends", per.terminated_within_window.sum(), "episodes/1000", per_path,
         "terminated_within_window", "all 1000 initial episodes", "sum of binary indicators")
    emit("E2", version, method, "last25_return", returns[-25:].mean(), "episode return", root/"console.log",
         "ACL_START,Learning iteration,Mean reward", "matching method; printed iterations 1975..1999",
         "arithmetic mean of the 25 logged iteration means; displayed update = printed iteration+1")
    assert np.isclose(average_curve(target.score), target.mean_score_auc.iloc[-1])
    emit("E2", version, method, "target_auc", average_curve(target.score), "mean score", target_path, "iteration,score",
         "rho=1; 81 nodes 0,25,...,2000; held-out common command bank", "trapezoidal integral of score / 2000")
    for a,b in [(0,500),(500,1000),(1000,1500),(1500,2000)]:
        for metric,unit in PROBE.items():
            emit("E3", version, method, f"{metric}_{a}_{b}", average_curve(target.loc[a:b,metric]), unit, target_path,
                 "iteration,"+metric, f"rho=1; 21 nodes from {a} through {b}", "trapezoidal integral / 500 updates")
    for t in [1900,1925,1950,1975,2000]:
        for metric,unit in PROBE.items():
            emit("E3", version, method, f"{metric}_at_{t}", target.at[t,metric], unit, target_path, metric,
                 f"iteration={t}, rho=1, 32 common test environments", "read logged probe value")


def upper_allocation(method):
    path = INPUT/"v1"/method/"curriculum.csv"
    csvfile = pd.read_csv(path)
    if method == "homie":
        g = csvfile.groupby("iteration").homie_global_rho.first()
        for key,t in [("first_nonzero_update",g[g>0].index[0]),("first_one_update",g[np.isclose(g,1)].index[0])]:
            emit("E4", "v1", method, key, t, "PPO updates", path, "iteration,homie_global_rho",
                 "81 probe nodes, one global course parameter per node", "first recorded node satisfying condition in ID")
        return
    p = csvfile.pivot(index="iteration", columns="rho", values="next_probability").loc[NODES[:-1],LEVELS]
    assert np.allclose(p.sum(axis=1),1) and np.allclose(p.iloc[0],.2)
    max_t,max_rho = p.stack().idxmax()
    for key,value,unit in [("upper_peak",p.loc[max_t,max_rho],"fraction"),("peak_rho",max_rho,"rho"),("peak_update",max_t,"PPO updates")]:
        emit("E4","v1",method,key,value,unit,path,"iteration,rho,next_probability","0..1975 inclusive; five rho levels",
             "global maximum cell and first maximizing update, rho")
    late = p.loc[1000:]
    emit("E4","v1",method,"late_max_abs_dev",abs(late-.2).to_numpy().max(),"fraction",path,"iteration,rho,next_probability",
         "1000..1975 inclusive, all 5 rho levels", "largest absolute difference from 0.2")
    for a,b in [(0,250),(250,1000),(1000,2000)]:
        for rho in LEVELS:
            emit("E4","v1",method,f"p_{a}_{b}_rho{rho:g}",p.loc[a:b-25,rho].mean(),"fraction",path,
                 "iteration,rho,next_probability", f"{a} <= iteration < {b}, rho={rho:g}",
                 "mean teacher probability used in following 25-update intervals")


def joint_results(method):
    path = INPUT/"v2"/method/"curriculum.csv"
    d = pd.read_csv(path)
    assert len(d)==81*25 and not d.duplicated(["iteration","rho","lower"]).any()
    assert np.allclose(d.failure_rate*32, (d.failure_rate*32).round())
    cols = pd.MultiIndex.from_product([LOWER,LEVELS], names=["lower","rho"])
    def grid(field):
        g = d.pivot(index="iteration", columns=["lower","rho"], values=field).loc[NODES,cols]
        assert g.notna().all().all(), field
        return g.to_numpy().reshape(81,5,5)
    p = grid("next_probability")[:-1]
    cfg=json.loads((path.parent/"config.json").read_bytes())
    prior=np.array(cfg["prior"]).reshape(5,5)
    assert np.allclose(p[0],prior) and np.allclose(p.sum((1,2)),1)
    assert np.allclose(p,grid("next_lower_probability")[:-1]*grid("next_rho_given_lower")[:-1])
    if method in ("uniform5", "joint_fixed"):
        assert np.allclose(p,prior)
    def out(group,key,val,unit,fields,selection,operation):
        emit(group,"v2",method,key,val,unit,path,fields,selection,operation)
    for index,category in enumerate(LOWER):
        out("E4","initial_"+category,prior[index].sum(),"fraction","iteration,lower,rho,next_probability",
            "iteration=0; sum over five rho levels","initial lower command marginal in logged reference table")
    i,l,j = np.unravel_index(np.argmax(p), p.shape)
    lower, rho = LOWER[l], LEVELS[j]
    row = p[i,l,:].sum()
    col = p[i,:,j].sum()
    for key,val,unit in [
        ("peak",p[i,l,j],"fraction"),("peak_update",25*i,"PPO updates"),("peak_lower",lower,"category"),
        ("peak_rho",rho,"rho"),("peak_row",row,"fraction"),("peak_column",col,"fraction"),
        ("peak_independent",row*col,"fraction"),("peak_interaction",p[i,l,j]-row*col,"fraction")]:
        out("E4",key,val,unit,"iteration,lower,rho,next_probability", "all 80 effective probability tables, 0..1975",
            "global max of p[i,l,j]; row/column=sum over other axis; independent=row*column; interaction=observed-independent")
    out("E4","peak_failures",round(32*grid("failure_rate")[i,l,j]),"episodes/32","iteration,lower,rho,failure_rate",
        f"iteration={25*i}, lower={lower}, rho={rho:g}", "round(32 * logged failure_rate)")
    out("E4","peak_signed_progress",grid("signed_progress")[i,l,j],"score change","iteration,lower,rho,signed_progress",
        f"iteration={25*i}, lower={lower}, rho={rho:g}", "smoothed score change recorded at the effective cell-probability peak")
    if method in ("joint_lp","joint_alp"):
        risk=grid("signed_progress")[1:-1]
        excess=p[1:]-prior
        neg=risk<0
        above=neg & (excess>1e-9)
        out("E4","negative_progress_cell_nodes",neg.sum(),"cell-nodes","iteration,lower,rho,signed_progress",
            "25..1975 inclusive, all 25 cells", "count strictly negative smoothed progress entries")
        out("E4","negative_and_above_prior",above.sum(),"cell-nodes","iteration,lower,rho,signed_progress,next_probability",
            "25..1975 inclusive, all 25 cells", "count signed_progress < 0 and next_probability > cell prior + 1e-9")
        t,h,k=np.unravel_index(np.argmax(np.where(neg,excess,-np.inf)),excess.shape)
        node=(t+1)*25
        for key,val,unit in [("update",node,"PPO updates"),("lower",LOWER[h],"category"),("rho",LEVELS[k],"rho"),
                             ("prior",prior[h,k],"fraction"),("prob",p[t+1,h,k],"fraction"),("signed",risk[t,h,k],"score change")]:
            out("E4","regression_"+key,val,unit,"iteration,lower,rho,signed_progress,next_probability",
                "25..1975 inclusive; restrict to signed_progress < 0",
                "cell and node with largest next_probability minus its prior among declining smoothed scores")
    steps=grid("env_steps_since_probe")[1:]
    wait=grid("lower_reset_wait_steps")[1:]
    if method in ("joint_f","joint_fixed"):
        # Inspect the same cell before and after the failure teacher's largest
        # allocation. Exposure counters are written at the END of a block.
        for t in (225,250,275,300):
            q=d[(d.iteration==t)&(d.lower=="fast")&(d.rho==1)].iloc[0]
            for field,unit in [("next_probability","fraction"),("score","score"),("failure_rate","fraction"),
                               ("draws_since_probe","upper target draws"),("env_steps_since_probe","labelled environment steps")]:
                out("E4",f"fast1_{t}_{field}",q[field],unit,"iteration,lower,rho,"+field,
                    f"iteration={t}, fast, rho=1","read value at this probe; counts refer to preceding block; next_probability applies to following block")
    if method.startswith("joint_"):
        assert np.all(wait==wait[:,:,:1])
        assert np.all(steps.sum((1,2))+wait[:,:,0].sum(1)==25*4096*50)
    for a,b in [(0,250),(250,1000),(1000,2000)]:
        sl = slice(a//25,b//25)
        g=p[sl]
        out("E4",f"tv_prior_{a}_{b}",np.abs(g-prior).sum((1,2)).mean()/2, "fraction",
            "iteration,lower,rho,next_probability", f"{a} <= iteration < {b}", "mean over intervals of sum_cells(abs(p-prior))/2")
        if method.startswith("joint_"):
            out("E4",f"wait_{a}_{b}",wait[sl,:,0].sum()/((b-a)*4096*50),"fraction of train steps",
                "iteration,lower,rho,lower_reset_wait_steps", f"{a} < iteration <= {b}, one copy per lower category",
                "sum of logged reset-wait steps / total training steps")
    weights = d.lower.map(BASE)/5
    for metric,unit in PROBE.items():
        y=(d[metric]*weights).groupby(d.iteration).sum()
        for suffix,val in [("auc",average_curve(y)),("final",y.iloc[-1])]:
            out("E5",f"mixture_{metric}_{suffix}",val,unit,"iteration,lower,rho,"+metric,
                "25 cells per node; rho uniform; lower priors 1/6,1/6,1/6,1/4,1/4",
                "prior-weighted sum of cell means; trapezoidal integral/2000 (auc) or update 2000 (final)")
    late=d[d.iteration.between(1500,2000)]
    deep=late[late.lower.eq("deep")]
    for label,f in [("late",deep),("final",deep[deep.iteration==2000])]:
        out("E5",label+"_deep_height",f.height_error_m.mean(),"m","iteration,lower,rho,height_error_m",
            f"deep, five rho levels, {len(f)//5} nodes ending at 2000","arithmetic mean over nodes and rho levels")
        out("E5",label+"_deep_ends",round((f.failure_rate*32).sum()),f"episodes/{len(f)*32}","iteration,lower,rho,failure_rate",
            f"deep, five rho levels, {len(f)//5} nodes ending at 2000","sum of number of early terminations (=32*failure_rate per cell)")
    for hard,easy,metric,unit in [("fast","slow","planar_error_m_s","m/s"),("deep","shallow","height_error_m","m")]:
        w=late.pivot(index="iteration",columns=["lower","rho"],values=metric)
        h=w[hard,1]-w[hard,0]
        e=w[easy,1]-w[easy,0]
        for key,val,u in [(hard+"_delta",h.mean(),unit),(easy+"_delta",e.mean(),unit),
                          (hard+"_minus_"+easy,(h-e).mean(),unit),(hard+"_greater_nodes",(h>e).sum(),"nodes/21")]:
            out("E5",key,val,u,"iteration,lower,rho,"+metric,"updates 1500..2000; rho=0 and 1; 32 episodes/cell",
                "per node calculate differences E(1)-E(0); average over 21 nodes or count nodes with hard delta > easy delta")
    return deep.groupby("iteration").height_error_m.mean()


def motion_evidence():
    path=EVENT/"event_features.pkl.gz"
    x=pd.read_pickle(path)
    assert not x.duplicated(["method","it","segment","env"]).any()
    raw="v1/<method>/motion_<5-digit-update>/events.csv.gz (and upper_joints.csv.gz, lower_torques.csv.gz for joint quantities); extract_features.py"
    def out(key,val,unit,fields,selection,op,src=path):
        emit("E6","v1","motion",key,val,unit,src,fields,selection,op+"; upstream "+raw)
    clean=x.slope_deg_s.notna()
    flags=["pre_push","pre_cmd_change","window1s_push","window1s_cmd_change","window1s_censored"]
    sub=x[clean & ~x[flags].astype(bool).any(axis=1) & x.method.eq("homie") &
          x.it.eq(100) & x.rho.eq(1) & x.plan_deg.ge(30)]
    for label,mask in [("j30_60",sub.slope_deg_s.between(30,60,inclusive="left")),("j60_plus",sub.slope_deg_s.ge(60))]:
        cells=sub.loc[mask,"window1s_failed"]
        for suffix,value,unit in [("n",len(cells),"events"),("failed",cells.sum(),"events"),("rate",cells.mean(),"fraction")]:
            out(label+"_"+suffix,value,unit,",".join(["method","it","rho","plan_deg","slope_deg_s","window1s_failed"]+flags),
                "HOMIE update 100; rho=1; planned RMS angle >=30 deg; valid J; all 5 one-second flags zero; "+
                ("30<=J<60 deg/s" if label=="j30_60" else "J>=60 deg/s"),
                "one equally weighted row per eligible boundary; count or mean of binary termination")
    # The sensitivity cohort has stricter exclusions than the one-second heatmap.
    keep=clean & x.window1s_censored.eq(0)
    for period in (200,201):
        keep &= (x.start_step-5)//period == (x.start_step+51)//period
    keep &= ~x[["pre_push","segment_push","pre_cmd_change","segment_cmd_change"]].astype(bool).any(axis=1)
    cohort=x.loc[keep].copy()
    keys=["method","it","segment","rep"]
    late=cohort[cohort.it.between(500, 2000)]
    assert sorted(late.it.unique()) == list(range(500, 2001, 100))
    pair=late[late.rho.eq(0)].merge(late[late.rho.eq(1)],on=keys,suffixes=("_0","_1"),validate="one_to_one")
    for cmd in ["vx_cmd","vy_cmd","yaw_cmd","height_cmd"]:
        assert np.allclose(pair[cmd+"_0"],pair[cmd+"_1"])
    pair["stratum"]=np.select([pair.depth_cm_0>=35,pair.depth_cm_0>.001,pair.cmdspeed_0>=.8,pair.cmdspeed_0>0],
                              ["deep","other_crouch","fast","other_walk"],default="stand")
    weights=np.random.RandomState(524).multinomial(32,np.ones(32)/32,size=1200)
    known=pd.read_csv(EVENT/"rho_interaction.csv").set_index("a")
    by_task = pd.read_csv(EVENT/"paired_rho.csv")
    late_summary = by_task.loc[by_task.phase.eq("500-2000")].set_index(["task", "y"])
    for hard,easy,y,unit in [("deep","other_crouch","height_error_m","m"),("fast","other_walk","window1s_planar_error_m_s","m/s")]:
        means=[]; boots=[]
        for category in (hard,easy):
            cell=pair[pair.stratum.eq(category)]
            delta=cell[y+"_1"]-cell[y+"_0"]
            n=np.bincount(cell.rep,minlength=32)
            sums=np.bincount(cell.rep,weights=delta,minlength=32)
            denom=weights@n
            means.append(delta.mean())
            boots.append(np.divide(weights@sums,denom,out=np.full(len(denom),np.nan),where=denom>0))
            recorded = late_summary.loc[(category, y)]
            lo, hi = np.nanquantile(boots[-1], [.025, .975])
            estimates = {
                "rho0": cell[y+"_0"].mean(), "rho1": cell[y+"_1"].mean(),
                "diff": means[-1], "lo": lo, "hi": hi,
                "n": len(cell), "ids": cell.rep.nunique(),
            }
            for column, calculated in estimates.items():
                np.testing.assert_allclose(calculated, recorded[column], rtol=1e-10, atol=1e-12)
            selection = f"updates 500..2000 every 100; eligible command-matched pairs in {category}"
            for column in ("rho0", "rho1"):
                out(category+"_"+column+"_mean", estimates[column], unit, "rho,"+y, selection,
                    "arithmetic mean of event-level observed-step mean error in the specified rho arm; verified against paired_rho.csv")
            for column in ("lo", "hi"):
                out(category+"_rho1_minus_rho0_"+column, estimates[column], unit, "rho,rep,"+y, selection,
                    "95% percentile limits for the mean within-pair error difference; 1200 shared resamples of 32 command-replica IDs; verified against paired_rho.csv")
            out(category+"_replica_ids", estimates["ids"], "contributing command replica IDs", "rep", selection,
                "number of distinct command replicas contributing at least one pair; verified against paired_rho.csv")
            out(category+"_rho1_minus_rho0", delta.mean(), unit, "rho,"+y,
                f"update>=500; eligible command-matched pairs in {category}",
                "arithmetic mean of within-pair errors at rho=1 minus rho=0")
            out(category+"_pairs",len(cell),"matched pairs","method,it,segment,rep,rho,depth_cm,cmdspeed",
                "late it>=500 after exclusions in analyze.py:prepare; identical commands at rho=0 and 1; "+category,
                "number of complete within-method, update, segment, and command-replica pairs")
        ll,ul=np.nanquantile(boots[0]-boots[1],[.025,.975])
        for key,val in [("difference_of_differences",means[0]-means[1]),("lo",ll),("hi",ul)]:
            assert np.isclose(val,known.loc[hard,key])
            out(hard+"_"+key,val,unit,"rho,method,it,segment,rep,depth_cm,cmdspeed,"+y,
                f"update>=500; eligible matched pairs; {hard} versus {easy}; same command at rho 0 and 1",
                "hard-minus-easy mean within-pair rho1-rho0 difference; 95% percentile limits from 1200 shared resamples of 32 replica IDs")
    # These original fit tables retain full-precision estimates and intervals;
    # their upstream scripts and event file are named explicitly for inspection.
    associations=EVENT/"adjusted_associations.csv"
    a=pd.read_csv(associations)
    a=a[(a.phase=="early") & (a.method=="all") & (a.y=="window1s_failed")]
    for feature in ["rev_fraction","proximal_deg"]:
        r=a[a.feature.eq(feature)].iloc[0]
        for col,unit in [("n","events"),("estimate","failure probability difference"),("lo","fraction"),("hi","fraction"),("increment","feature units")]:
            out(feature+"_"+col,r[col],unit,col,
                f"phase=early (updates <=100); method=all; y=window1s_failed; feature={feature}",
                "read sensitivity.py:partial fixed-effect linear probability coefficient times stated increment; 95% cluster-t CI by command replica",
                associations)
    within=EVENT/"within_condition.csv"
    w=pd.read_csv(within)
    for feat in ["slope_deg_s","leg_pre_util_pct"]:
        s=w[(w.feature==feat)&(w.cohort=="boundary")&(w.phase=="0-100")&(w.outcome=="window1s_failed")].iloc[0]
        for col,unit in [("strata","strata"),("n_low","events"),("n_high","events"),("x_low","feature units"),("x_high","feature units"),
                         ("y_low","failure fraction"),("y_high","failure fraction"),("diff","fraction"),("ci_low","fraction"),("ci_high","fraction")]:
            out(feat+"_"+col,s[col],unit,col,f"feature={feat}, cohort=boundary, phase=0-100, outcome=window1s_failed",
                "read analyze.py:compare; low vs high quartile within common method, node, rho, command class, magnitude and planned angle bins; pooled fixed stratum weights; 240 command-replica bootstrap resamples", within)
    validation=EVENT/"early_validation.csv"
    scores=pd.read_csv(validation).set_index("model")
    for model in ["reference","both_upper","leg_utilization"]:
        for metric in ["brier","delta_brier","lo","hi"]:
            out("risk_"+model+"_"+metric,scores.at[model,metric],"mean squared probability error",metric,
                f"model={model}, four held-out folds of command replicas; 17144 events at updates <=100",
                "read sensitivity.py:predict_early, out-of-fold Brier loss or paired change from reference with replica bootstrap limits",
                validation)


def main():
    hashes=set()
    deep={}
    for version,methods in METHODS.items():
        returns=training_returns(INPUT/version,methods)
        for method in methods:
            endpoints(version,method,returns[method],hashes)
            if version=="v1":
                upper_allocation(method)
            else:
                deep[method]=joint_results(method)
    assert len(hashes)==1
    for m,y in deep.items():
        path=INPUT/"v2"/m/"curriculum.csv"
        fixed=deep["joint_fixed"]
        for name,value in [("lower",sum(y<fixed)),("higher",sum(y>fixed))]:
            emit("E5","v2",m,"deep_"+name+"_than_fixed",value,"nodes/21",path,"iteration,lower,rho,height_error_m",
                 "deep, all five rho levels equally weighted, updates 1500..2000 inclusive",
                 f"count nodes with mean height error {name} than ../joint_fixed/curriculum.csv at same node")
    motion_evidence()
    assert len({r["result_id"] for r in ROWS})==len(ROWS)
    with (HERE/"result_values.csv").open("w",newline="",encoding="utf-8-sig") as f:
        out=csv.DictWriter(f,fieldnames=ROWS[0].keys())
        out.writeheader()
        out.writerows(ROWS)
    print(f"Verified two complete suites, nine methods, one shared target bank. Wrote {len(ROWS)} evidence records.")


if __name__=="__main__":
    main()
