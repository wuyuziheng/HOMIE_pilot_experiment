"""Paired comparisons of assigned rho and partial associations of upper-body features."""
import numpy as np
import pandas as pd
from scipy.stats import t
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from analyze import HERE, Y, CORE, CMD, CLASSIC, prepare


def paired_conditions(x):
    keys=["method","it","segment","rep"]
    paired=x[x.rho.eq(0)].merge(x[x.rho.eq(1)],on=keys,suffixes=("_0","_1"),validate="one_to_one")
    for k in ["vx_cmd","vy_cmd","yaw_cmd","height_cmd"]:
        assert np.allclose(paired[k+"_0"],paired[k+"_1"])
    paired["task"]=np.select([paired.depth_cm_0>=35,paired.depth_cm_0>.001,paired.cmdspeed_0>=.8,
                              paired.cmdspeed_0>0],["deep","other_crouch","fast","other_walk"],default="stand")
    out=[]; interactions=[]
    rng=np.random.RandomState(524)
    weights=rng.multinomial(32,np.ones(32)/32,size=1200)
    for (phase,task),g in paired.groupby(["phase_0","task"]):
        for y in Y:
            delta=(g[y+"_1"]-g[y+"_0"]).to_numpy()
            n=np.bincount(g.rep,minlength=32)
            sums=np.bincount(g.rep,weights=delta,minlength=32)
            denom=weights@n
            boots=(weights@sums)[denom>0]/denom[denom>0]
            out.append(dict(phase=phase,task=task,y=y,n=len(g),ids=g.rep.nunique(),
                            rho0=g[y+"_0"].mean(),rho1=g[y+"_1"].mean(),diff=delta.mean(),
                            lo=np.quantile(boots,.025),hi=np.quantile(boots,.975)))
    for y,a,b in [(Y[2],"deep","other_crouch"),(Y[1],"fast","other_walk")]:
        means=[]; boot=[]; sample=[]
        for task in [a,b]:
            g=paired[(paired.phase_0=="500-2000")&(paired.task==task)]
            delta=(g[y+"_1"]-g[y+"_0"]).to_numpy(); ids=g.rep.to_numpy()
            n=np.bincount(ids,minlength=32); sums=np.bincount(ids,weights=delta,minlength=32)
            den=weights@n
            means.append(delta.mean());sample.append(len(g))
            boot.append(np.divide(weights@sums,den,out=np.full(len(den),np.nan),where=den>0))
        lo,hi=np.nanquantile(boot[0]-boot[1],[.025,.975])
        interactions.append(dict(y=y,a=a,b=b,n_a=sample[0],n_b=sample[1],
                                 difference_of_differences=means[0]-means[1],lo=lo,hi=hi))
    pd.DataFrame(out).to_csv(HERE/"paired_rho.csv",index=False)
    pd.DataFrame(interactions).to_csv(HERE/"rho_interaction.csv",index=False)


def predict_early(x):
    x=x[x.it<=100]
    base=CORE+CMD+CLASSIC
    features={"reference":[], "shoulder_elbow":["proximal_deg"], "reversals":["rev_fraction"],
              "both_upper":["proximal_deg","rev_fraction"],"leg_torque":["leg_pre_nm"],
              "leg_utilization":["leg_pre_util_pct"],"contact_and_leg":["nfeet","leg_pre_nm"],
              "util_and_upper":["leg_pre_util_pct","proximal_deg","rev_fraction"],
              "both_upper_and_state":["proximal_deg","rev_fraction","nfeet","leg_pre_nm"]}
    y=x[Y[0]].to_numpy()
    ids=x.rep.to_numpy()
    w=np.random.RandomState(318).multinomial(32,np.ones(32)/32,size=1200)
    den=w@np.bincount(ids,minlength=32)
    out=[]; ref=None
    for name,extra in features.items():
        a=x[base+extra].to_numpy()
        pred=np.full(len(x),np.nan)
        for f in range(4):
            train=x.fold.to_numpy()!=f
            model=HistGradientBoostingClassifier(learning_rate=.08,max_iter=90,max_leaf_nodes=12,
                      min_samples_leaf=55,early_stopping=False,random_state=1)
            model.fit(a[train],y[train])
            pred[~train]=model.predict_proba(a[~train])[:,1]
        loss=(pred-y)**2
        if ref is None:ref=loss
        diff=loss-ref
        boot=(w@np.bincount(ids,weights=diff,minlength=32))/den
        lo,hi=np.quantile(boot,[.025,.975])
        out.append(dict(model=name,n=len(x),brier=loss.mean(),ap=average_precision_score(y,pred),
                        delta_brier=diff.mean(),lo=lo,hi=hi))
    pd.DataFrame(out).to_csv(HERE/"early_validation.csv",index=False)


def partial(x):
    # Linear probability model for a pooled within-stratum sensitivity, not a risk calculator.
    base=["cmdspeed","depth_cm","vx_cmd","vy_cmd","yaw_cmd","plan_deg","slope_deg_s","leg_pre_nm","leg_pre_util_pct"]
    interest={"rev_fraction":.25,"proximal_deg":10.,"com_move_cm":2.,"moment_xy":.3}
    ans=[]
    for phase,subset in [("early",x.it<=100),("transition",x.it.isin([50,75,100])),
                         ("late",x.it>=500)]:
        for m in ["all","homie","lp","alp","f"]:
            z=x[subset & (True if m=="all" else x.method==m)].copy()
            z["single"]=z.nfeet.eq(1).astype(float);z["air"]=z.nfeet.eq(0).astype(float)
            cols=base+["single","air"]
            for k,points in {"plan_deg":[5,15,30,60],"slope_deg_s":[10,30,60,100],
                             "leg_pre_nm":[8,13],"leg_pre_util_pct":[20,45],"depth_cm":[15,35]}.items():
                for h in points:
                    name=k+"_above_"+str(h)
                    z[name]=np.maximum(z[k]-h,0);cols.append(name)
            fields=cols+list(interest)+Y
            z=z.dropna(subset=fields)
            data=z[fields]-z.groupby(["method","it","rho","mode"],observed=True)[fields].transform("mean")
            A=data[cols+list(interest)].to_numpy(); y=data[Y].to_numpy()
            inv=np.linalg.pinv(A.T@A, rcond=1e-12)
            coef=inv@(A.T@y)
            resid=y-A@coef
            for k,step in interest.items():
                idx=(cols+list(interest)).index(k)
                influence=(A@inv[:,idx])[:,None]*resid
                score=pd.DataFrame(influence).groupby(z.rep.to_numpy()).sum().to_numpy()
                clusters=len(score)
                se=step*np.sqrt((score**2).sum(axis=0)*clusters/(clusters-1))
                est=step*coef[idx]
                for i,outcome in enumerate(Y):
                    ci=t.ppf(.975,clusters-1)*se[i]
                    ans.append(dict(phase=phase,method=m,feature=k,increment=step,y=outcome,n=len(z),
                                    estimate=est[i],lo=est[i]-ci,hi=est[i]+ci))
    pd.DataFrame(ans).to_csv(HERE/"adjusted_associations.csv",index=False)


if __name__=="__main__":
    df=prepare()
    with threadpool_limits(limits=2):
        paired_conditions(df)
        partial(df)
        predict_early(df)
