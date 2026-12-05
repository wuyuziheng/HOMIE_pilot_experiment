"""Grouped out-of-sample comparisons and within-condition event contrasts."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
Y = ["window1s_failed", "window1s_planar_error_m_s", "height_error_m"]
CORE = ["time","rho","m_lp","m_alp","m_f"]
CMD = ["vx_cmd","vy_cmd","yaw_cmd","height_cmd","cmdspeed"]
CLASSIC = ["plan_deg","slope_deg_s"]
BODY = ["com_move_cm","com_end_cm","moment_xy","moment_z","waist_deg","proximal_deg","rev_fraction"]
STATE = ["nfeet","leg_pre_nm","leg_pre_util_pct","arm_pre_acc"]
POST = ["leg_jump_nm","sensor_jump_nm","post_arm_acc","leg_sat"]


def prepare():
    df = pd.read_pickle(HERE/"event_features.pkl.gz")
    # Exclude a scheduled change anywhere in the pre-window or the full response
    # segment even when an early fall stops the measurement before the change.
    step = df.start_step
    keep = df.slope_deg_s.notna() & df.window1s_censored.eq(0)
    for period in (200,201):
        keep &= (step-5)//period == (step+51)//period
    keep &= ~(df.pre_push | df.segment_push | df.pre_cmd_change | df.segment_cmd_change).astype(bool)
    x = df.loc[keep].copy().reset_index(drop=True)
    x["time"]=np.log1p(x.it)
    for m in ("lp","alp","f"):
        x["m_"+m]=x.method.eq(m).astype(int)
    x["phase"] = np.select([x.it<=100,x.it<500],["0-100","200-400"],default="500-2000")
    x["mode"]=np.select([x.depth_cm>.001,x.cmdspeed>0],["crouch","walk"],default="stand")
    x["abin"]=pd.cut(x.plan_deg,[-1,5,15,30,np.inf],right=False,labels=False)
    x["depth_bin"]=pd.cut(x.depth_cm,[-1,.001,15,35,51],right=False,labels=False)
    x["speed_bin"]=pd.cut(x.cmdspeed,[-.1,.001,.4,.8,2],right=False,labels=False)
    perm=np.random.RandomState(7301).permutation(32)
    x["fold"]=np.argsort(perm)[x.rep.to_numpy()]%4
    return x


def models(x):
    base=CORE+CMD+CLASSIC
    specs={"stage_rho":CORE,"commands":CORE+CMD,"classic":base,
           "waist":base+["waist_deg"],"com":base+["com_move_cm","com_end_cm"],
           "moment":base+["moment_xy","moment_z"],"body":base+BODY,
           "feet":base+["nfeet"],"boundary":base+STATE,"all_pre":base+BODY+STATE,
           "landmark_pre":base+BODY+STATE,"landmark_post":base+BODY+STATE+POST}
    records=[]
    for name,cols in specs.items():
        data=x.loc[x.window1s_observed_s>.200001].copy() if name.startswith("landmark") else x
        for y in (Y[:1] if name.startswith("landmark") else Y):
            X=data[cols].to_numpy(); labels=data[y].to_numpy()
            is_fail=y==Y[0]
            pred=np.full(len(data),np.nan)
            for f in range(4):
                train=data.fold.to_numpy()!=f
                common=dict(max_iter=75,max_leaf_nodes=15,min_samples_leaf=70,
                            learning_rate=.12,early_stopping=False,random_state=1)
                model=HistGradientBoostingClassifier(**common) if is_fail else HistGradientBoostingRegressor(**common)
                model.fit(X[train],labels[train])
                pred[~train]=model.predict_proba(X[~train])[:,1] if is_fail else model.predict(X[~train])
            assert np.isfinite(pred).all()
            for kind,values in (("all",np.repeat("all",len(data))),("phase",data.phase),("method",data.method),("fold",data.fold)):
                for key in np.unique(values):
                    mask=values==key
                    truth,estimate=labels[mask],pred[mask]
                    score=brier_score_loss(truth,estimate) if is_fail else mean_absolute_error(truth,estimate)
                    records.append(dict(model=name,outcome=y,group=kind,level=key,n=len(truth),
                                   loss=score,average_precision=average_precision_score(truth,estimate)
                                   if is_fail and truth.sum() else np.nan))
        print("validated",name,flush=True)
        pd.DataFrame(records).to_csv(HERE/"heldout_scores.csv",index=False)


def compare(x,feature,cohort):
    """Bin inside strata, compare both tails on common stratum weights.
    Cluster bootstrap resamples complete command replicas across all policies/nodes.
    """
    if cohort=="landmark":
        x=x[x.window1s_observed_s>.200001]
    if feature=="depth_cm":
        x=x[x["mode"]=="crouch"]
    if feature=="cmdspeed":
        x=x[x["mode"]=="walk"]
    x=x.copy()
    # For physical features also align command family and coarse command magnitude.
    keys=["method","it","rho","abin","mode"]
    if feature not in ("depth_cm","cmdspeed"):
        keys+=["depth_bin","speed_bin"]
    if feature=="plan_deg":
        keys.remove("abin")
    v=x.groupby(keys,sort=False,observed=True)[feature]
    a=v.transform("quantile",q=.25); b=v.transform("quantile",q=.75)
    ok=(v.transform("size")>=12)&((b-a)>1e-7)
    lo,hi=(x[feature]<=a)&ok,(x[feature]>=b)&ok
    if feature=="nfeet":
        lo,hi=x[feature].le(1),x[feature].eq(2)
    x["tail"]=np.where(lo,0,np.where(hi,1,-1))
    x=x[x["tail"]>=0].copy()
    targets=Y[:1] if cohort=="landmark" else Y
    records=[]
    rng=np.random.RandomState(420)
    boots=rng.multinomial(32,np.ones(32)/32,size=240)
    for phase,sub in x.groupby("phase"):
        groups=sub.groupby(keys,sort=False,observed=True).ngroup().to_numpy()
        tails=sub["tail"].to_numpy(); reps=sub.rep.to_numpy()
        ng=int(groups.max())+1
        idx=(2*groups+tails)*32+reps
        def aggregate(w=None):
            return np.bincount(idx,weights=w,minlength=ng*2*32).reshape(ng,2,32)
        counts=aggregate()
        nt=counts.sum(axis=2)
        good=nt.min(axis=1)>=3
        if not good.any():continue
        wt=nt[good].sum(axis=1); wt=wt/wt.sum()
        # weighting is fixed at the observed stratum mixture
        def point(arr):
            return np.sum((arr[good].sum(axis=2)/nt[good])*wt[:,None],axis=0)
        xp=point(aggregate(sub[feature].to_numpy()))
        for y in targets:
            sums=aggregate(sub[y].to_numpy())
            means=point(sums)
            # Keep only strata that retain both tails per resample, renormalize.
            cb=counts[good]@boots.T; sb=sums[good]@boots.T
            valid=cb.min(axis=1)>0
            ratios=np.divide(sb,cb,out=np.zeros_like(sb,dtype=float),where=cb>0)
            w=wt[:,None]*valid
            den=w.sum(axis=0)
            diffs=((ratios[:,1]-ratios[:,0])*w).sum(axis=0)/np.maximum(den,1e-20)
            ci=np.quantile(diffs[den>0],[.025,.975])
            records.append(dict(feature=feature,cohort=cohort,phase=phase,outcome=y,
                strata=int(good.sum()),n_low=int(nt[good,0].sum()),n_high=int(nt[good,1].sum()),
                x_low=xp[0],x_high=xp[1],y_low=means[0],y_high=means[1],diff=means[1]-means[0],
                ci_low=ci[0],ci_high=ci[1]))
    return records


def contrasts(x):
    out=[]
    for feat in ["cmdspeed","depth_cm"]+CLASSIC+BODY+STATE:
        out+=compare(x,feat,"boundary")
    for feat in POST:
        out+=compare(x,feat,"landmark")
    pd.DataFrame(out).to_csv(HERE/"within_condition.csv",index=False)


if __name__=="__main__":
    x=prepare()
    print("eligible",len(x),x.groupby("phase")[Y].agg(["size","mean"]).round(5),flush=True)
    with threadpool_limits(limits=3):
        if "cv" in sys.argv: models(x)
        else: contrasts(x)
