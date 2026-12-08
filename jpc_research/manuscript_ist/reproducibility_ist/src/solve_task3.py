"""Task 3: strictly causal spectral prediction with nested heat-level evaluation."""
import argparse
from collections import defaultdict
from itertools import combinations, combinations_with_replacement
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DT, SPECIES, check, corr, equal_heat_q, errors, mean, ranges, run_length, init_seeds, load_heats, horizon_key, wquantile
from solve_task2 import MODELS as LAG_MODELS, sample_records, select_model, fit_value, smooth

ETAS=(.001,.01,.1,1.,10.)
FIXED=(0,2,5,10,15,20,30,45,60)
SELECT=("spectral_ridge","pooled_enhanced_ridge","pooled_quadratic","group_quadratic","soft_gated_quadratic")
FAMILIES=("mean_baseline","broadband_ridge","spectral_ridge","pooled_enhanced_ridge","pooled_quadratic",
          "single_heat_quadratic","group_quadratic","soft_gated_quadratic")
ALL=(*FAMILIES,"nested_selected")
FULL_NAMES=tuple([f"band_{i+1}_log_mean" for i in range(8)]+[f"band_{i+1}_recent_change" for i in range(8)]+
                 [f"band_{i+1}_relative_share" for i in range(8)]+
                 ["color_index","Fe_proxy","Na_proxy","K_proxy","brightness","brightness_trend_5s",
                  "brightness_trend_15s","brightness_trend_30s"])
INTER=(24,28,29,30,31)
PRODUCTS=tuple(combinations_with_replacement(INTER,2))
FEATURE_NAMES={"mean_baseline":[],"broadband_ridge":["mean_band_log_level"],"spectral_ridge":FULL_NAMES[:16],
               "enhanced":FULL_NAMES,"quadratic":FULL_NAMES+tuple(f"{FULL_NAMES[a]}*{FULL_NAMES[b]}" for a,b in PRODUCTS)}
ABLATIONS={"original":range(16),"relative":range(16,24),"color":[24],"lines":range(25,28),"brightness_trends":range(28,32)}
DEPLOY_OPTIONS={"CO":("pooled_quadratic",),"CO2":("spectral_ridge","soft_gated_quadratic")}

def windows_mean(x,valid,n,floor=1.):
    left=np.r_[0,np.cumsum(valid,dtype=int)]
    counts=left[n:]-left[:-n]
    y=np.where(valid[:,None],x,0)
    sums=np.vstack([np.zeros((1,y.shape[1])),np.cumsum(y,axis=0)])
    res=np.full_like(x,np.nan)
    ok=counts>=int(np.ceil(floor*n))
    indices=np.flatnonzero(ok)
    res[indices+n-1]=(sums[indices+n]-sums[indices])/counts[indices,None]
    return res

def shift_back(x,k):
    p=np.full_like(x,np.nan); p[k:]=x[:-k]; return p

def features(item,tolerant=False):
    report,frame=item; ok=np.asarray(report["available_by_row"],bool)
    n=len(ok); frac=.8 if tolerant else 1.
    raw=np.log1p(report["band_mean_w_cm2"])
    recent=windows_mean(raw,ok,5,frac)
    base=np.column_stack([recent,recent-shift_back(recent,5)])
    base[~ok| (np.arange(n)<9)]=np.nan
    ten=windows_mean(frame,ok,10,frac)
    light=frame[:,[-1]]
    trends=[]
    for half in (5,15,30):
        m=windows_mean(light,ok,half,frac)
        trends.append(m-shift_back(m,half))
    enh=np.column_stack([base,ten,*trends])
    if not tolerant:
        strict=np.zeros(n,bool)
        if n>=60: strict[59:]=np.lib.stride_tricks.sliding_window_view(ok,60).all(axis=1)
        enh[~strict]=np.nan
    enh[~ok|(np.arange(n)<59)]=np.nan
    sig=frame[:60,:8][ok[:60]].mean(axis=0) if n>=60 and ok[:60].sum()>=48 else None
    return dict(base=base,enh=enh,signature=sig,valid=ok,clip=np.asarray(report["clipped_fraction_by_row"])>0,
                base_ok=np.isfinite(base).all(axis=1),enh_ok=np.isfinite(enh).all(axis=1))

def feature_set(stream,tolerant=False):
    return {h:features(r,tolerant) for h,r in stream.items()}

def map_name(family):
    if family=="mean_baseline": return "zero"
    if family=="broadband_ridge": return "one"
    if family=="spectral_ridge": return "base"
    if family=="pooled_enhanced_ridge": return "enh"
    return "quad"

def raw_matrix(f,name):
    if name=="zero": return np.empty((len(f["base"]),0))
    if name=="one": return f["base"][:,:8].mean(axis=1,keepdims=True)
    return f["base"] if name=="base" else f["enh"]

def transform(x,center,sd,base_keep,products,ic=None,istd=None):
    a=x[:,base_keep]
    z=np.divide(a-center,sd,out=np.zeros_like(a),where=sd>1e-12)
    if not len(products):
        return z,np.empty((len(x),0))
    idx={j:k for k,j in enumerate(base_keep)}
    zc=np.clip(z,-5.,5.)
    p=zc[:,[idx[a] for a,_ in products]]*zc[:,[idx[b] for _,b in products]]
    if ic is None: return z,p
    p=np.divide(p-ic,istd,out=np.zeros_like(p),where=istd>1e-12)
    return z,p

class Expert:
    def __init__(self,predictor,train,species,lead,kind,dropped):
        self.kind=kind; self.train=[]; X=[]; Y=[]
        for h in train:
            f=predictor.train_features[h]; n=len(f["base"])-lead
            keep=f["enh_ok"][:n].copy()
            target=predictor.heats[h].gas[species][lead:]
            if getattr(predictor,"target_support",None) is not None:
                keep &= predictor.target_support[h][lead:]
            if getattr(predictor,"aligned_labels",None) is not None:
                target=predictor.aligned_labels[h]
                keep &= np.isfinite(target)
            if not keep.any(): continue
            self.train.append(h)
            X.append(raw_matrix(f,kind)[:n][keep]); Y.append(target[keep])
        self.fit_cache={}
        if not self.train: return
        w=np.repeat([1./(len(X)*len(x)) for x in X],[len(x) for x in X])
        a=np.vstack(X); y=np.concatenate(Y)
        self.base_keep=tuple(j for j in range(a.shape[1]) if j not in dropped)
        self.products=tuple((j,k) for j,k in PRODUCTS if j in self.base_keep and k in self.base_keep) if kind=="quad" else ()
        x=a[:,self.base_keep]
        self.mu=np.einsum("i,ij->j",w,x)
        self.sd=np.sqrt(np.einsum("i,ij->j",w,(x-self.mu)**2))
        z,p=transform(a,self.mu,self.sd,self.base_keep,self.products)
        self.imu=np.einsum("i,ij->j",w,p)
        self.isd=np.sqrt(np.einsum("i,ij->j",w,(p-self.imu)**2))
        if self.products:
            p=np.divide(p-self.imu,self.isd,out=np.zeros_like(p),where=self.isd>1e-12)
            z=np.column_stack([z,p])
        self.intercept=float(w@y)
        self.cov=z.T@(w[:,None]*z)
        self.rhs=z.T@(w*(y-self.intercept))
    def coefficients(self,eta):
        if eta not in self.fit_cache:
            n=len(self.rhs)
            if n:
                A=self.cov+eta*np.eye(n)
                b=cho_solve(cho_factor(A),self.rhs)
                residual=np.max(abs(A@b-self.rhs))/max(1.,np.max(abs(self.rhs)))
                if residual>1e-8:
                    raise ArithmeticError(f"Ridge normal-equation residual {residual}")
            else:
                b=np.empty(0); residual=0.
            self.fit_cache[eta]=(b,float(residual))
        return self.fit_cache[eta]
    def predict(self,f,lead,eta,details=False):
        n=len(f["base"])-lead
        mask=(f["enh_ok"] if self.kind in ("enh","quad") else f["base_ok"])[:n]
        pre=np.full(n,np.nan)
        b,res=self.coefficients(eta)
        r=raw_matrix(f,self.kind)[:n][mask]
        z,p=transform(r,self.mu,self.sd,self.base_keep,self.products,self.imu,self.isd)
        if self.products: z=np.column_stack([z,p])
        pre[mask]=self.intercept+np.einsum("ij,j->i",z,b)
        diag=None
        if details:
            diag=dict(train_heats=self.train,scaler_mean=self.mu,scaler_std=self.sd,interaction_scaler_mean=self.imu,
                      interaction_scaler_std=self.isd,intercept_m3_s=self.intercept,coefficients_m3_s=b,
                      relative_residual=res,clip_fraction=float(np.mean(pre[mask]<0)) if mask.any() else None,status="ok")
        return pre,diag

class Predictor:
    def __init__(self,heats,features,wins,tracks,L=60.,eval_features=None,target_support=None,aligned_labels=None):
        self.heats=heats; self.train_features=features
        self.eval_features=features if eval_features is None else eval_features
        self.target_support=target_support
        self.aligned_labels=aligned_labels
        self.wins=wins; self.tracks=tracks; self.L=L
        self.varying=tuple(k for k in heats if all(np.ptp(heats[k].gas[s])>0 for s in SPECIES))
        self.delay={s:sample_records([r for r in wins[s] if r["heat"] in self.varying and r["heat"]!="h05"]) for s in SPECIES}
        self.expert=lru_cache(maxsize=3500)(self._expert)
        self.calibrate=lru_cache(maxsize=256)(self._calibrate)
        self.tune=lru_cache(maxsize=128)(self._tune)
    def _expert(self,train,s,lead,kind,dropped):
        return Expert(self,train,s,lead,kind,dropped)
    def _calibrate(self,train,s):
        data=tuple(r for r in self.delay[s] if r[0] in train)
        if len({r[0] for r in data})<3:
            return 0,"insufficient_delay_calibration"
        selected,m=select_model(data,self.L)
        if not selected:
            return 0,"insufficient_delay_calibration"
        from collections import Counter
        from common import wquantile
        n=Counter(h for h,_,_ in data)
        value=wquantile([fit_value(m[selected],q) for _,q,_ in data],[1/n[h] for h,_,_ in data],.5)
        return int(np.floor(value/DT)),"ok"
    def lead(self,train,s,fixed):
        return self.calibrate(train,s) if fixed is None else (round(fixed/DT),"fixed")
    def predict(self,train,h,s,lead,family,eta,dropped=(),details=False,eval_features=None):
        ev=self.eval_features if eval_features is None else eval_features
        q=ev[h]; kind=map_name(family)
        def fit(group): return self.expert(tuple(group),s,lead,kind,dropped)
        def single(u,name,status): return {name:u},{name:1.},None,status
        if family=="single_heat_quadratic":
            options={k:fit((k,)) for k in train}; options={k:v for k,v in options.items() if v.train}
            compatible=[k for k in options if q["signature"] is not None and self.train_features[k]["signature"] is not None]
            own=[k for k in options if self.heats[h].group==self.heats[k].group]
            eligible=compatible or own or list(options)
            if compatible:
                pick=min(eligible,key=lambda k:(np.sum((self.train_features[k]["signature"]-q["signature"])**2),k))
            else:
                pick=min(eligible,default=None)
            u,w,temp,why=single(options[pick],pick,"nearest_signature" if compatible else "fallback_grid" if own else "fallback_index") if pick else ({},{},None,"no_expert")
        elif family in ("group_quadratic","soft_gated_quadratic"):
            group=("grid_1","grid_2")
            g_by={g:tuple(k for k in train if self.heats[k].group==g) for g in group}
            opts={g:fit(g_by[g]) for g in group}
            if family=="group_quadratic":
                g=self.heats[h].group
                u,w,temp,why=single(opts[g],g,"grid_routed" if len(opts[g].train)>1 else "one_heat_grid") if opts[g].train else single(fit(train),"pooled","fallback_no_grid_expert")
            else:
                signatures={k:self.train_features[k]["signature"] for k in train if self.train_features[k]["signature"] is not None}
                T=[float(np.sum((a-b)**2)) for a,b in combinations(signatures.values(),2)]
                T=[d for d in T if d>0]
                temp=max(1e-6,float(np.median(T))) if T else 1.
                proto={}
                for g in group:
                    vectors=[signatures[k] for k in g_by[g] if k in signatures]
                    if opts[g].train and vectors:
                        proto[g]=np.mean(vectors,axis=0)
                if q["signature"] is not None and proto:
                    score=np.array([-np.sum((p-q["signature"])**2)/temp for p in proto.values()])
                    exp=np.exp(score-score.max()); w=dict(zip(proto,exp/exp.sum()))
                    u={g:opts[g] for g in proto}; why="gated" if len(proto)>1 else "one_supported_group"
                else:
                    u,w,temp,why=single(fit(train),"pooled","fallback_no_signature_or_prototype")
        else:
            u,w,temp,why=single(fit(train),"pooled","pooled")
        n=len(q["base"])-lead
        yp=np.zeros(n); pre=np.zeros(n); clipped=np.zeros(n); diagnostics={}
        for k,t in u.items():
            if not t.train:
                u={}; why="no_expert"; break
            f,a=t.predict(q,lead,1. if eta is None else eta,details)
            yp+=w[k]*np.maximum(f,0); pre+=w[k]*f; clipped+=w[k]*(f<0)
            if details: diagnostics[k]=a
        if not u:
            yp[:]=np.nan; pre[:]=np.nan; clipped[:]=np.nan
        route=dict(expert_ids=list(u),gate_weights={k:w[k] for k in u},gate_temperature=temp,status=why)
        return yp,pre,clipped,route,diagnostics
    def inner_error(self,train,h,s,fixed,family,eta,dropped):
        lead,_=self.lead(train,s,fixed)
        pred,*_=self.predict(train,h,s,lead,family,eta,dropped,eval_features=self.train_features)
        pred[:59]=np.nan
        y=self.heats[h].gas[s][lead:]
        return np.abs(pred-y)
    def _tune(self,train,s,fixed,families,dropped=()):
        tuning={}; errors_by_family={}
        folds={h:tuple(k for k in train if k!=h) for h in train}
        for f in families:
            grid=ETAS if f!="mean_baseline" else (None,)
            e={v:{h:self.inner_error(tr,h,s,fixed,f,v,dropped) for h,tr in folds.items()} for v in grid}
            scores={v:[] for v in grid}
            for h in folds:
                mask=np.logical_and.reduce([np.isfinite(e[v][h]) for v in grid])
                if mask.any():
                    for v in grid: scores[v].append(float(e[v][h][mask].mean()))
            means={k:mean(v) for k,v in scores.items()}
            n=len(scores[grid[0]])
            if n<3: best=None if f=="mean_baseline" else 1.; status="too_few_inner_heats"
            else:
                gap=min(means.values()); best=next(k for k in reversed(grid) if means[k]<=gap+1e-6); status="ok"
            tuning[f]=(best,means[best],status)
            errors_by_family[f]=e[best]
        choices=[f for f in SELECT if f in tuning]
        if len(choices)!=len(SELECT):
            return tuning,None,None,"not_applicable"
        scores={v:[] for v in choices}
        for h in folds:
            ok=np.logical_and.reduce([np.isfinite(errors_by_family[v][h]) for v in choices])
            if ok.any():
                for v in choices: scores[v].append(float(errors_by_family[v][h][ok].mean()))
        if len(scores[SELECT[0]])<3:
            return tuning,"spectral_ridge",None,"too_few_common_inner_heats"
        avg={k:mean(v) for k,v in scores.items()}
        best=next(k for k in SELECT if avg[k]<=min(avg.values())+1e-6)
        return tuning,best,avg[best],"ok"

    def record(self,train,h,s,lead,lead_status,f,eta,inner_mae,tune_status,details=True,forced_features=None):
        yp,pre,clip,route,experts=self.predict(train,h,s,lead,f,eta,details=details,eval_features=forced_features)
        raw=self.heats[h].gas[s][lead:]; yh=self.tracks[h]["gases"][s]["rate_hat_m3_s"][lead:]
        n=len(raw); allowed=np.isfinite(yp); masks=(self.eval_features if forced_features is None else forced_features)[h]
        is_var=h in self.varying
        mae,rmse,bias=errors(yp,raw) if is_var else (None,None,None); pred_clip=[]
        tr=[]
        for k in train:
            i=self.train_features[k]["enh_ok"][:len(self.heats[k].t)-lead]
            if i.any(): tr.append(float(np.quantile(self.heats[k].gas[s][lead:][i],.95)))
        scale=max(.01,float(np.median(tr))) if tr else None
        status=np.where(allowed,"ok",np.where(np.arange(n)<(59 if map_name(f) in ("enh","quad") else 9),"warmup",
                        np.where(~masks["valid"][:n],"unavailable_current_frame",
                                 "unavailable_history_or_model")))
        for g in (masks["clip"][:n],~masks["clip"][:n]):
            sel=g&allowed; pred_clip.append(dict(n_scored=int(sel.sum()) if is_var else 0,mae_m3_s=errors(yp[sel],raw[sel])[0] if is_var else None))
        return dict(train_heats=list(train),horizon_s=lead*DT,horizon_status=lead_status,eta=eta,model_selected=f,
            selection_status=tune_status,inner_mae_m3_s=inner_mae,n_attempted=n,n_issued=int(allowed.sum()),n_scored=int(allowed.sum()) if is_var else 0,
            coverage=float(allowed.mean()),n_matched=0,matched_mae_m3_s=None,matched_rmse_m3_s=None,
            target_outside_support_issue_rows=np.arange(n+1,len(self.heats[h].t)+1),
            target_outside_support_status="not_attempted_at_this_lead" if lead else "none",
            status="zero_output_unverified" if not is_var else "ok" if allowed.any() else "no_forecasts",slot_status=status,issue_time_s=self.heats[h].t[:n],
            target_time_s=self.heats[h].t[lead:],y_obs_m3_s=raw,y_pred_m3_s=yp,y_preclip_m3_s=pre,
            clip_fraction=float(clip[allowed].mean()) if allowed.any() else None,mae_m3_s=mae,rmse_m3_s=rmse,
            bias_m3_s=bias,normalized_mae=mae/scale if mae is not None and scale else None,
            reconstructed_target_mae_m3_s=errors(yp,yh)[0] if is_var else None,routing=route,experts=experts,
            issue_clipping=dict(clipped=pred_clip[0],unclipped=pred_clip[1]))

    def lead_report(self,fixed):
        out={f:{s:dict(heats={}) for s in SPECIES} for f in ALL}
        for h in self.heats:
            train=tuple(k for k in self.varying if k!=h)
            for s in SPECIES:
                lead,status=self.lead(train,s,fixed)
                opts,f_best,v,best_status=self.tune(train,s,fixed,FAMILIES)
                for f in FAMILIES:
                    eta,m,st=opts[f]
                    out[f][s]["heats"][h]=self.record(train,h,s,lead,status,f,eta,m,st)
                r=out[f_best][s]["heats"][h].copy()
                r.update(inner_mae_m3_s=v,selection_status=best_status)
                out["nested_selected"][s]["heats"][h]=r
                pred=[out[f][s]["heats"][h]["y_pred_m3_s"] for f in ALL]
                m=np.logical_and.reduce([np.isfinite(p) for p in pred]); m[:59]=False
                for f in ALL:
                    rr=out[f][s]["heats"][h]
                    if h not in self.varying: continue
                    rr["n_matched"]=int(m.sum())
                    rr["matched_mae_m3_s"],rr["matched_rmse_m3_s"],_=errors(rr["y_pred_m3_s"][m],rr["y_obs_m3_s"][m])
        for obj in out.values():
            for record in obj.values():
                record["aggregate"]=dict(varying=aggregate(record["heats"],self.varying),all_ten=aggregate(record["heats"],self.heats))
        return out

def aggregate(rows,cohort):
    a=[rows[h] for h in cohort]
    fields=("coverage","mae_m3_s","rmse_m3_s","matched_mae_m3_s","bias_m3_s","normalized_mae")
    deltas=[p["issue_clipping"]["clipped"]["mae_m3_s"]-p["issue_clipping"]["unclipped"]["mae_m3_s"]
            for p in a if all(x["mae_m3_s"] is not None for x in p["issue_clipping"].values())]
    return {**{k:mean(r[k] for r in a) for k in fields},"n_heats":sum(r["n_scored"]>0 for r in a),
            "q95_absolute_error_m3_s":equal_heat_q([abs(r["y_pred_m3_s"]-r["y_obs_m3_s"]) for r in a if r["n_scored"]],.95),
            "paired_issue_clipping_delta_mae_m3_s":mean(deltas),"paired_issue_clipping_n_heats":len(deltas),
            "status":"ok" if any(r["n_scored"] for r in a) else "no_scored_heats"}

def paired_models(heats,lead_reports):
    out={}
    varying_ids=[k for k in heats if all(np.ptp(heats[k].gas[s])>0 for s in SPECIES)]
    cohorts={"varying":varying_ids,"all_ten":list(heats),
             **{g:[k for k in varying_ids if heats[k].group==g] for g in ("grid_1","grid_2")}}
    for lead,rec in lead_reports.items():
        out[lead]={s:{} for s in SPECIES}
        for s in SPECIES:
            for first,second in combinations(sorted(ALL),2):
                d={}
                for h in heats:
                    if h not in varying_ids: continue
                    a,b=(rec[m][s]["heats"][h] for m in (first,second))
                    e1=abs(a["y_pred_m3_s"]-a["y_obs_m3_s"])
                    e2=abs(b["y_pred_m3_s"]-b["y_obs_m3_s"])
                    mask=np.isfinite(e1)&np.isfinite(e2); mask[:59]=False
                    if mask.any(): d[h]=float(np.mean(e1[mask]-e2[mask]))
                scopes={}
                for cohort,ids in cohorts.items():
                    per={h:d[h] for h in ids if h in d}
                    vals=np.array(list(per.values())); n=len(vals)
                    ci=None
                    if n>=2:
                        rng=np.random.Generator(np.random.PCG64(2026))
                        ci=np.quantile(rng.choice(vals,(2000,n),replace=True).mean(axis=1),[.10,.90])
                    scopes[cohort]=dict(model_first=first,model_second=second,n_heats=n,mean_delta_mae_m3_s=mean(vals),
                         interval_80_m3_s=ci,per_heat_delta_mae_m3_s=per,status="ok" if n>=2 else "too_few_paired_heats")
                out[lead][s][first+"__vs__"+second]=scopes
    return out


def paired_skill(deltas):
    h=list(deltas); a=np.array([deltas[k] for k in h]); n=len(a)
    if not n: return dict(mean_delta_m3_s=None, interval_95_m3_s=None, p_two_sided=None, wins=0, n_heats=0)
    rng=np.random.default_rng(2026)
    draws=rng.choice(a,(10000,n),replace=True).mean(axis=1)
    signs=2*((np.arange(1<<n)[:,None]>>np.arange(n))&1)-1
    return dict(mean_delta_m3_s=float(a.mean()),interval_95_m3_s=np.quantile(draws,[.025,.975]),
                p_two_sided=float(np.mean(abs(signs@a/n)>=abs(a.mean())-1e-12)),wins=int((a<0).sum()),n_heats=n)


def deployment(mech, paired):
    out={}
    for s,options in DEPLOY_OPTIONS.items():
        def compare(f,g):
            a,b=sorted((f,g)); row=paired[s][a+"__vs__"+b]["varying"]["per_heat_delta_mae_m3_s"]
            return paired_skill({h:d if f==a else -d for h,d in row.items()})
        results={f:dict(metrics=mech[f][s]["aggregate"]["varying"],against_mean=compare(f,"mean_baseline")) for f in options}
        chosen=options[0]; head=None
        if len(options)>1:
            head=compare(options[1],options[0]); a,b=results[options[1]],results[options[0]]
            if a["metrics"]["matched_mae_m3_s"]<b["metrics"]["matched_mae_m3_s"] and head["mean_delta_m3_s"]<0 and a["against_mean"]["wins"]>=6:
                chosen=options[1]
        out[s]=dict(model=chosen,metrics=results[chosen]["metrics"],against_mean=results[chosen]["against_mean"],
                    candidates=results,soft_gate_minus_ridge=head,
                    selection_scope="All ten held-out heats; CO2 choice is a cross-validated recommendation requiring an external confirmatory heat set.")
    return out


def common_target_scan(eng, mech, deploy, delay_reports=None):
    clock={}
    for h in eng.varying:
        ok=eng.train_features[h]["enh_ok"]
        clock[h]=np.r_[np.zeros(120,bool),np.lib.stride_tricks.sliding_window_view(ok,121).all(axis=1)]
    fit=Predictor(eng.heats,eng.train_features,eng.wins,eng.tracks,target_support=clock)
    leads=range(0,61)
    blocks={}
    for s in SPECIES:
        families=("mean_baseline","spectral_ridge","pooled_quadratic","soft_gated_quadratic","nested_selected")
        models={f:{"by_heat":{},"mae_m3_s":[],"rmse_m3_s":[],"pearson_r":[]} for f in families}
        error_dist={}
        for H in leads:
            lead=round(H/DT); err=[]
            per={f:{} for f in families}
            for h in eng.varying:
                train=tuple(k for k in eng.varying if k!=h); use=clock[h][lead:]
                y=eng.heats[h].gas[s][lead:][use]
                for f in families:
                    r=mech[f][s]["heats"][h]
                    p,*_=fit.predict(train,h,s,lead,r["model_selected"],r["eta"])
                    p=p[use]
                    assert np.isfinite(p).all() and len(p)==int(clock[h].sum())
                    a,b,_=errors(p,y)
                    per[f][h]=dict(mae_m3_s=a,rmse_m3_s=b,pearson_r=corr(p,y))
                    if f==deploy[s]["model"]: err.append(abs(p-y))
            for f,v in models.items():
                v["by_heat"][horizon_key(H)]=per[f]
                for m in ("mae_m3_s","rmse_m3_s","pearson_r"):
                    v[m].append(mean([r[m] for r in per[f].values()]))
            error_dist[H]=err
        for v in models.values():
            v["best_mae_horizon_s"]=min(leads,key=lambda H:v["mae_m3_s"][H])
            v["best_r_horizon_s"]=max((H for H in leads if v["pearson_r"][H] is not None),
                                        key=lambda H:v["pearson_r"][H],default=None)
        delays={}
        for name,d in (delay_reports or {}).items():
            q=d["species"][s]["bins"]
            vals=[b["delay_fit_s"] for b in q.values() if b["delay_fit_s"] is not None]
            delays[name]=dict(fitted_bin_median_s=float(np.median(vals)) if vals else None,
                              fitted_bin_range_s=[min(vals),max(vals)] if vals else None)
        blocks[s]=dict(models=models,task2_delays=delays,deploy_model=deploy[s]["model"])
        # In the engineering scan each confidence level uses the same scored rows.
        blocks[s]["error_quantiles"]={horizon_key(H):{str(q):equal_heat_q(e,q) for q in (.80,.90,.95,.99)} for H,e in error_dist.items()}
    return dict(horizons_s=list(leads),warmup_s=59*DT,min_target_time_s=(120+59)*DT,
                target_rows_1based={h:np.flatnonzero(a)+1 for h,a in clock.items()},species=blocks,
                procedure="All integer leads 0–60 s use the same target rows in training and testing. Use the intersection of enhanced spectral availability across all half-second shifts; freeze whole-heat tuned mechanism penalties and nested family across leads. Pearson r is the mean of within-heat correlations."),clock


def alignment_oracle(eng, gaussian_wins, mech, deploy):
    out={}
    q={}
    for h,r in eng.tracks.items():
        b=r["nominal_bins"]
        q[h]=np.r_[smooth(np.where(b["oxygen_guarded"],np.nan,b["oxygen_mean_rate_m3_s"]),36,6.),np.nan]
    for s in SPECIES:
        f=deploy[s]["model"]; per={}
        records=sample_records([r for r in gaussian_wins[s] if r["heat"] in eng.varying and r["heat"]!="h05"])
        for h in eng.varying:
            train=tuple(k for k in eng.varying if k!=h)
            tr=tuple(r for r in records if r[0] in train)
            choice,models=select_model(tr,eng.L)
            m=choice if choice and choice!=LAG_MODELS[0] else LAG_MODELS[1]
            model=models[m]
            if model["status"]!="ok": continue
            counts={k:sum(x[0]==k for x in tr) for k in train}
            fixed=wquantile([fit_value(model,flow) for _,flow,_ in tr],[1/counts[k] for k,_,_ in tr],.5)
            support_lo,support_hi=model["q_min_m3_s"],model["q_max_m3_s"]
            labels=({},{}); targets={}
            for k in (*train,h):
                y=eng.heats[k].gas[s]; flow=q[k]; ix=np.arange(len(y))
                use=np.isfinite(flow)&(flow>=support_lo)&(flow<=support_hi)&eng.train_features[k]["enh_ok"]
                dyn=np.zeros(len(y),int)
                dyn[use]=[round(fit_value(model,x)/DT) for x in flow[use]]
                dest=(ix+round(fixed/DT),ix+dyn); use&=(dest[0]<len(y))&(dest[1]<len(y))
                targets[k]=(ix[use],dest[0][use],dest[1][use])
                for store,d in zip(labels,dest):
                    a=np.full(len(y),np.nan); a[use]=y[d[use]]; store[k]=a
            mapped=[]
            issue,*dest=targets[h]; eta=mech[f][s]["heats"][h]["eta"]
            for ls,d in zip(labels,dest):
                fit=Predictor(eng.heats,eng.train_features,eng.wins,eng.tracks,aligned_labels=ls)
                p,*_=fit.predict(train,h,s,0,f,eta)
                day=np.full(len(p),np.nan)
                # In ascending issue order, a repeated target retains the latest forecast.
                for i,k in zip(issue,d): day[k]=p[i]
                mapped.append(day)
                fit.expert.cache_clear()
            ok=np.isfinite(mapped[0])&np.isfinite(mapped[1]); y=eng.heats[h].gas[s][ok]
            if ok.any():
                a,b=(errors(p[ok],y) for p in mapped)
                per[h]=dict(n_common_targets=int(ok.sum()),fixed_delay_s=fixed,
                    dynamic_delay_range_s=[float(np.min(dest[1]-issue)*DT),float(np.max(dest[1]-issue)*DT)],
                    fixed_mae_m3_s=a[0],oracle_mae_m3_s=b[0],fixed_rmse_m3_s=a[1],oracle_rmse_m3_s=b[1],
                    delta_mae_m3_s=b[0]-a[0],variant=m,task2_selected=choice)
        out[s]=dict(model=f,by_heat=per,paired=paired_skill({h:v["delta_mae_m3_s"] for h,v in per.items()}),
                    fixed_mae_m3_s=mean([v["fixed_mae_m3_s"] for v in per.values()]),
                    oracle_mae_m3_s=mean([v["oracle_mae_m3_s"] for v in per.values()]),
                    procedure="Training-only Gaussian delay law; matched issue rows for both refits and matched target rows for evaluation. Symmetrically smoothed reconstructed oxygen at issue time is privileged offline input. If the trained constant wins, test the eligible constrained affine candidate as a diagnostic.")
    return out


def clipping_ablation(heats, floor, qp, wins, tracks):
    eng={p:Predictor(heats,feature_set(v),wins,tracks) for p,v in (("floor",floor),("shoulder_qp",qp))}
    changed={h:np.flatnonzero(qp[h][0]["raised_clipped_cells_by_row"]) for h in heats}
    out={}; affected={h:int(len(v)) for h,v in changed.items()}
    for s, families in DEPLOY_OPTIONS.items():
        out[s]={}
        for f in families:
            per={}
            for h in eng["floor"].varying:
                train=tuple(k for k in eng["floor"].varying if k!=h)
                lead,_=eng["floor"].lead(train,s,None)
                y=heats[h].gas[s][lead:]; ps=[]; etas={}
                for policy,e in eng.items():
                    opts,*_=e.tune(train,s,None,(f,)); eta=opts[f][0]; etas[policy]=eta
                    p,*_=e.predict(train,h,s,lead,f,eta); ps.append(p)
                shared=np.isfinite(ps[0])&np.isfinite(ps[1]); shared[:59]=False
                region=np.zeros(len(y),bool)
                for k in changed[h]: region[k:min(k+60,len(y))]=True
                a,b=[errors(p[shared],y[shared])[0] for p in ps]
                per[h]=dict(floor_mae_m3_s=a,shoulder_qp_mae_m3_s=b,delta_mae_m3_s=b-a,
                    floor_coverage=float(np.isfinite(ps[0][59:]).mean()),shoulder_qp_coverage=float(np.isfinite(ps[1][59:]).mean()),
                    affected_n=int((shared&region).sum()),affected_mae_m3_s={p:errors(v[shared&region],y[shared&region])[0] for p,v in zip(eng,ps)},penalty=etas)
            out[s][f]=dict(by_heat=per,paired=paired_skill({h:v["delta_mae_m3_s"] for h,v in per.items()}),
                floor_mae_m3_s=mean([v["floor_mae_m3_s"] for v in per.values()]),shoulder_qp_mae_m3_s=mean([v["shoulder_qp_mae_m3_s"] for v in per.values()]),
                floor_coverage=mean([v["floor_coverage"] for v in per.values()]),shoulder_qp_coverage=mean([v["shoulder_qp_coverage"] for v in per.values()]))
    values=[v for m in out.values() for v in m.values()]
    choose=all(v["paired"]["mean_delta_m3_s"]<=0 and v["floor_coverage"]<=v["shoulder_qp_coverage"] for v in values) and any(v["paired"]["mean_delta_m3_s"]<=-.01 for v in values)
    for e in eng.values(): e.expert.cache_clear(); e.tune.cache_clear(); e.calibrate.cache_clear()
    return dict(species=out,chosen_policy="shoulder_qp" if choose else "floor",raised_frames_by_heat=affected,
                raised_cells_by_heat={h:int(v[0]["raised_clipped_cells_by_row"].sum()) for h,v in qp.items()},
                criterion="Choose causal QP only if no candidate loses paired MAE or coverage and at least one improves MAE by 0.01 m³/s. Both inputs use only current/past frames.")

def _as_float(arr):
    return np.asarray([np.nan if v is None else float(v) for v in arr], dtype=float)

def elapsed_time_baseline(eng, mechanism):
    """Strictly causal LOHO elapsed-blow-time spline baseline (never normalized by test duration)."""
    knots = np.arange(60.0, 601.0, 60.0) / 600.0
    def basis(t_arr, t_cap):
        u = np.minimum(np.asarray(t_arr, dtype=float), float(t_cap)) / 600.0
        cols = [u, u * u] + [np.maximum(0.0, u - k) for k in knots]
        return np.column_stack(cols)

    def fit_pred(tr_heats, h_test, s, lead, eta):
        t_cap = max(float(eng.heats[k].t[len(eng.heats[k].t) - lead - 1]) for k in tr_heats)
        Xs, Ys, Ws = [], [], []
        for k in tr_heats:
            n_k = len(eng.heats[k].t) - lead
            ok_k = eng.train_features[k]["enh_ok"][:n_k]
            if not ok_k.any():
                continue
            Xk = basis(eng.heats[k].t[:n_k][ok_k], t_cap)
            yk = eng.heats[k].gas[s][lead:][ok_k]
            Xs.append(Xk); Ys.append(yk); Ws.append(np.full(len(yk), 1.0 / (len(tr_heats) * len(yk))))
        X = np.vstack(Xs); Y = np.concatenate(Ys); W = np.concatenate(Ws)
        sw = np.sqrt(W)
        ym = float(np.sum(W * Y))
        mu = np.sum(W[:, None] * X, axis=0)
        sd = np.sqrt(np.sum(W[:, None] * (X - mu) ** 2, axis=0))
        z = np.divide(X - mu, sd, out=np.zeros_like(X), where=sd > 1e-12)
        zw = z * sw[:, None]
        rhs = zw.T @ ((Y - ym) * sw)
        A = zw.T @ zw + eta * np.eye(z.shape[1])
        b = cho_solve(cho_factor(A), rhs)
        t_test = eng.heats[h_test].t[:len(eng.heats[h_test].t) - lead]
        zt = np.divide(basis(t_test, t_cap) - mu, sd, out=np.zeros((len(t_test), z.shape[1])), where=sd > 1e-12)
        return np.maximum(0.0, ym + zt @ b)

    out = {s: dict(heats={}) for s in SPECIES}
    for s in SPECIES:
        for h in eng.varying:
            train = tuple(k for k in eng.varying if k != h)
            lead = int(round(mechanism["mean_baseline"][s]["heats"][h]["horizon_s"] / DT))
            inner = {eta: [] for eta in ETAS}
            for hv in train:
                tr_in = tuple(k for k in train if k != hv)
                ok_in = eng.train_features[hv]["enh_ok"][:len(eng.heats[hv].t) - lead]
                y_in = eng.heats[hv].gas[s][lead:]
                for eta in ETAS:
                    p_in = fit_pred(tr_in, hv, s, lead, eta)
                    if ok_in.any():
                        inner[eta].append(float(np.mean(abs(p_in[ok_in] - y_in[ok_in]))))
            means = {k: mean(v) for k, v in inner.items()}
            best_eta = next(k for k in reversed(ETAS) if means[k] <= min(means.values()) + 1e-6)
            yp = fit_pred(train, h, s, lead, best_eta)
            y_obs = eng.heats[h].gas[s][lead:]
            mae, rmse, bias = errors(yp, y_obs)
            m = np.logical_and.reduce([np.isfinite(_as_float(mechanism[f][s]["heats"][h]["y_pred_m3_s"])) for f in ALL])
            m[:59] = False
            mmae, mrmse, _ = errors(yp[m], y_obs[m])
            out[s]["heats"][h] = dict(
                horizon_s=lead * DT, eta=best_eta, n_attempted=len(y_obs), n_scored=int(np.isfinite(yp).sum()),
                coverage=1.0, n_matched=int(m.sum()), mae_m3_s=mae, rmse_m3_s=rmse,
                matched_mae_m3_s=mmae, matched_rmse_m3_s=mrmse, bias_m3_s=bias,
                y_pred_m3_s=yp, y_obs_m3_s=y_obs,
            )
        recs = list(out[s]["heats"].values())
        out[s]["aggregate"] = {
            "coverage": mean(r["coverage"] for r in recs),
            "mae_m3_s": mean(r["mae_m3_s"] for r in recs),
            "rmse_m3_s": mean(r["rmse_m3_s"] for r in recs),
            "matched_mae_m3_s": mean(r["matched_mae_m3_s"] for r in recs),
            "matched_rmse_m3_s": mean(r["matched_rmse_m3_s"] for r in recs),
            "bias_m3_s": mean(r["bias_m3_s"] for r in recs),
            "n_heats": len(recs),
        }
        vs = {}
        for comp in ("mean_baseline", "spectral_ridge", "pooled_enhanced_ridge", "pooled_quadratic"):
            deltas = {
                h: float(mechanism[comp][s]["heats"][h]["matched_mae_m3_s"] - out[s]["heats"][h]["matched_mae_m3_s"])
                for h in eng.varying
            }
            vs[f"{comp}_minus_elapsed_time"] = paired_skill(deltas)
        out[s]["paired_vs_elapsed_time"] = vs
    return out

def zero_analysis(eng,mechanism,fixed0,deploy):
    """Simulated Raman zero-output fault stress test on h01 with strictly h01-isolated q95 calibration."""
    from dataclasses import replace
    h="h01"; others=tuple(k for k in eng.varying if k!=h)
    corrupted_heats=dict(eng.heats)
    corrupted_heats[h]=replace(eng.heats[h],gas={k:np.zeros_like(v) for k,v in eng.heats[h].gas.items()})
    corrupted_eng=Predictor(corrupted_heats,eng.train_features,eng.wins,eng.tracks)
    corrupted_eng.varying=eng.varying
    result={}; illustrative={"mechanism_horizon":{},"H00":{}}
    for s in SPECIES:
        f=deploy[s]["model"]; ms=fixed0[f][s]["heats"][h]
        # Calibrate H00 residuals strictly within h02..h10 (never letting h01 enter threshold estimation).
        iso_res={}
        for hv in others:
            tr_no_h01=tuple(k for k in others if k!=hv)
            opts,*_=eng.tune(tr_no_h01,s,0,(f,))
            eta_hv=opts[f][0]
            p_hv,*_=eng.predict(tr_no_h01,hv,s,0,f,eta_hv)
            iso_res[hv]=abs(p_hv[59:]-eng.heats[hv].gas[s][59:])
        foldres=[iso_res[hv] for hv in others]
        threshold=equal_heat_q(foldres,.95) if sum(np.any(np.isfinite(e)) for e in foldres)>=3 else None

        def persistent_stats(err_arr, th):
            fin=np.isfinite(err_arr)
            exc=(err_arr>th)&fin if (th is not None and fin.any()) else np.zeros(len(err_arr),bool)
            bad=np.zeros(len(err_arr),bool)
            for st,en in zip(*ranges(exc)):
                if en-st>=10: bad[st+9:en]=True
            ivs=[[(st)*DT,(en-1)*DT] for st,en in zip(*ranges(bad))]
            return dict(
                disagreement_fraction=float(exc.sum()/fin.sum()) if fin.any() else None,
                alarm_fraction=float(bad.sum()/fin.sum()) if fin.any() else None,
                longest_disagreement_s=max(run_length(exc)-1,0)*DT,
                longest_alarm_s=max(run_length(bad)-1,0)*DT,
                first_alarm_s=ivs[0][0] if ivs else None,
                alarm_intervals_s=ivs,
            )

        healthy_shared={}
        healthy_loho={}
        for hv in others:
            healthy_shared[hv]=persistent_stats(iso_res[hv],threshold)
            th_hv=equal_heat_q([iso_res[k] for k in others if k!=hv],.95)
            healthy_loho[hv]=dict(threshold_m3_s=th_hv,**persistent_stats(iso_res[hv],th_hv))

        a=_as_float(ms["y_pred_m3_s"]); sim_zero=np.zeros_like(eng.heats[h].gas[s]); finite=np.isfinite(a)
        diff=abs(a-sim_zero); exc=(diff>threshold)&finite if threshold is not None else np.zeros(len(a),bool)
        bad=np.zeros(len(a),bool)
        for start,end in zip(*ranges(exc)):
            if end-start>=10: bad[start+9:end]=True  # Online: flag only after the 10th consecutive disagreement.
        intervals=[[(start)*DT,(end-1)*DT] for start,end in zip(*ranges(bad))]
        deltas={}
        for hv in others:
            r=mechanism[f][s]["heats"][hv]
            horizon=int(round(r["horizon_s"]/DT))
            p,*_=corrupted_eng.predict(tuple(r["train_heats"]),hv,s,horizon,f,r["eta"])
            orig=_as_float(r["y_pred_m3_s"]); y=_as_float(r["y_obs_m3_s"])
            both=np.isfinite(p)&np.isfinite(orig); both[:59]=False
            deltas[hv]=float(np.mean(abs(p[both]-y[both])-abs(orig[both]-y[both]))) if both.any() else None
        result[s]=dict(heat=h,model=f,simulation_mode="simulated_raman_zero_fault",
                      threshold_calibration="strictly_isolated_h02_to_h10_loho",
                      average_absolute_disagreement_m3_s=errors(a,sim_zero)[0],coverage=ms["coverage"],
                      threshold_m3_s=threshold,disagreement_fraction=float(exc.sum()/finite.sum()) if finite.any() else None,
                      alarm_fraction=float(bad.sum()/finite.sum()) if finite.any() else None,
                      longest_disagreement_s=max(run_length(exc)-1,0)*DT,
                      alarm_intervals_s=intervals,first_alarm_s=intervals[0][0] if intervals else None,
                      healthy_false_alarm_shared=dict(
                          mean_alarm_fraction=mean(v["alarm_fraction"] for v in healthy_shared.values()),
                          max_alarm_fraction=max(v["alarm_fraction"] for v in healthy_shared.values()),
                          heats_with_alarm=sum((v["alarm_fraction"] or 0.0)>0 for v in healthy_shared.values()),
                          n_healthy_heats=len(healthy_shared),
                          max_longest_alarm_s=max(v["longest_alarm_s"] for v in healthy_shared.values()),
                          by_heat=healthy_shared,
                      ),
                      healthy_false_alarm_loho=dict(
                          mean_alarm_fraction=mean(v["alarm_fraction"] for v in healthy_loho.values()),
                          max_alarm_fraction=max(v["alarm_fraction"] for v in healthy_loho.values()),
                          heats_with_alarm=sum((v["alarm_fraction"] or 0.0)>0 for v in healthy_loho.values()),
                          n_healthy_heats=len(healthy_loho),
                          max_longest_alarm_s=max(v["longest_alarm_s"] for v in healthy_loho.values()),
                          by_heat=healthy_loho,
                      ),
                      time_s=eng.heats[h].t,virtual_rate_m3_s=a,recorded_rate_m3_s=sim_zero,true_rate_m3_s=eng.heats[h].gas[s],
                      alarm_rule="Simulated Raman zero-output fault on h01: 10 consecutive eligible 0.5 s readings above the strictly h01-isolated H00 h02--h10 LOHO q95 residual; confirmed from the 10th read onward.",
                      inclusion_deltas_by_heat=deltas,inclusion_mean_delta_mae_m3_s=mean(deltas.values()),
                      inclusion_worsened_heats=sum(1 for v in deltas.values() if v is not None and v>0),
                      inclusion_total_heats=len(deltas),
                      status="ok" if threshold is not None else "insufficient_threshold_support",
                      oxygen_change_m3=eng.heats[h].o[-1]-eng.heats[h].o[0],
                      median_spectral_temporal_range_w_cm2=float(np.median(np.ptp(eng.heats[h].spectra,axis=0))))
        refs={"CO2":[.07,18.71,12.64],"CO":[0.,31.96,42.14]}
        for lead,case in (("mechanism_horizon",mechanism),("H00",fixed0)):
            rec=case[f][s]["heats"][h]
            result_rows=[]
            for n,r in zip((1,500,1300),refs[s]):
                ii=n-int(round(rec["horizon_s"]/DT)); p=None; why="warmup_or_outside_issue_support"
                if n!=1 and ii>=1:
                    val=rec["y_pred_m3_s"][ii-1]
                    p=float(val) if np.isfinite(val) else None
                    why=str(rec["slot_status"][ii-1])
                result_rows.append(dict(target_row=n,target_time_s=(n-1)*DT,issue_row=ii if ii>=1 else None,
                    issue_time_s=(ii-1)*DT if ii>=1 else None,workbook_rate_m3_s=eng.heats[h].gas[s][n-1],
                    statement_example_rate_m3_s=r,prediction_m3_s=p,model=f,status=why))
            illustrative[lead][s]=result_rows
    corrupted_eng.expert.cache_clear(); corrupted_eng.tune.cache_clear(); corrupted_eng.calibrate.cache_clear()
    return result,illustrative

def attributions(eng,baseline):
    bands={}; full={}
    for s in SPECIES:
        f="spectral_ridge"; raw_con=[]; cs={}
        for h in eng.heats:
            hist=baseline[f][s]["heats"][h]; tr=tuple(hist["train_heats"])
            span=len(hist["issue_time_s"]); ok=np.isfinite(hist["y_pred_m3_s"])
            X=eng.eval_features[h]["base"][:span]
            exc=eng.expert(tr,s,round(hist["horizon_s"]/DT),"base",())
            d=hist["experts"]["pooled"]
            z,_=transform(X[ok],exc.mu,exc.sd,exc.base_keep,())
            b=d["coefficients_m3_s"]; w=z*b
            a=w[:,:8]+w[:,8:]
            if ok.any(): raw_con.append(np.mean(np.abs(a),axis=0))
            signed=np.full((span,8),np.nan); signed[ok]=a
            cs[h]=dict(signed_contribution_m3_s=signed,
                       change_from_clipping_m3_s=hist["y_pred_m3_s"]-hist["y_preclip_m3_s"],
                       status="ok" if ok.any() else "no_issued_rows")
        def ablate(family,drop):
            values=[]
            for h in eng.heats:
                if h not in eng.varying: continue
                nom=baseline[family][s]["heats"][h]; train=tuple(nom["train_heats"]); drop=tuple(drop)
                options,*_=eng.tune(train,s,None,(family,),drop)
                eta,_,_=options[family]; lead=int(round(nom["horizon_s"]/DT))
                p,*_=eng.predict(train,h,s,lead,family,eta,dropped=drop)
                orig=nom["y_pred_m3_s"]; y=nom["y_obs_m3_s"]; ok=np.isfinite(p)&np.isfinite(orig); ok[:59]=False
                if ok.any(): values.append(float(np.mean(abs(p[ok]-y[ok])-abs(orig[ok]-y[ok]))))
            return dict(ablation_delta_mae_m3_s=mean(values),n_paired_heats=len(values),status="ok" if values else "no_paired_rows")
        vals=[ablate(f,(i,i+8)) for i in range(8)]
        bands[s]=dict(mean_abs_contribution_m3_s=np.mean(raw_con,axis=0),ablation_delta_mae_m3_s=[v["ablation_delta_mae_m3_s"] for v in vals],
                      n_paired_heats=[v["n_paired_heats"] for v in vals],by_heat=cs)
        full[s]={label:ablate("pooled_quadratic",drop) for label,drop in ABLATIONS.items()}
    return bands,full

def margins(scan, clock, eng):
    first=int(round(scan["min_target_time_s"]/DT))
    c=mean([a[first:].mean() for a in clock.values()]); n=sum(a.sum() for a in clock.values())
    c_full=mean([float(eng.train_features[h]["enh_ok"].mean()) for h in eng.varying])
    data={}
    for H in scan["horizons_s"]:
        k=horizon_key(H); data[k]={}
        for s in SPECIES:
            z=scan["species"][s]; q=z["error_quantiles"][k]
            data[k][s]=dict(model=z["deploy_model"],required_error_tolerance_m3_s=q["0.95"],
                error_quantiles_m3_s=q,combined_latency_budget_s=H-DT,coverage=c,n_common_rows=int(n),
                status="parameterized" if H>=DT else "negative_latency_budget")
    # Illustrative points defined from the empirical error percentiles, not assumed plant limits.
    scenarios=[]
    for H,T,A,p,headroom in ((10,60,5,.90,.1),(20,120,5,.95,.1),(30,300,10,.95,.1),
                            (45,600,10,.99,.1),(60,900,15,.99,.1)):
        k=horizon_key(H); base={s:data[k][s]["error_quantiles_m3_s"][str(p)] for s in SPECIES}
        tol={s:(1+headroom)*a for s,a in base.items()}; active=min(1,A/T)
        steady_duty=1-c*(1-active); steady_red=1-steady_duty
        full_duty=1-c_full*(1-active); full_red=1-full_duty
        lead_rows=int(round(H/DT))
        c_target_full=mean([float(eng.train_features[h]["enh_ok"][:len(eng.heats[h].t)-lead_rows].sum())/len(eng.heats[h].t) for h in eng.varying])
        target_full_duty=1-c_target_full*(1-active)
        scenarios.append(dict(horizon_s=H,calibration_period_s=T,audit_on_s=A,error_quantile=p,
            error_quantile_m3_s=base,illustrative_error_tolerance_m3_s=tol,
            max_linear_drift_rate_m3_s_per_s={s:(tol[s]-base[s])/T for s in SPECIES},
            combined_latency_budget_s=H-DT,joint_scope_coverage=c,full_heat_coverage=c_full,
            warmup_and_fallback_fraction=1-c_full,scheduled_duty=active,
            steady_state_duty=steady_duty,steady_state_duty_reduction=steady_red,
            full_heat_duty=full_duty,full_heat_duty_reduction=full_red,
            target_aligned_full_heat_coverage=c_target_full,target_aligned_full_heat_duty=target_full_duty,
            fallback_adjusted_duty=full_duty,duty_reduction=full_red))
    return data,dict(scenarios=scenarios,eligible_rule="For a shared H require, for each gas, tolerance >= empirical error quantile + drift rate * calibration period; require coverage >= floor and processing + action time <= H - 0.5 s.",
        duty_rule="Steady-state post-warmup duty D_steady = 1 - C_steady*(1 - min(1, audit_on/period)); full-heat duty D_full = (1 - C_full) + C_full*min(1, audit_on/period), where C_full accounts for the 59-row (29.5 s) warm-up and unavailable-frame analyzer fallback across all 10 heats.",
        empirical_coverage_rule="C_steady is heat-balanced post-common-warmup joint availability; C_full is heat-balanced full-heat issue-clock availability including initial 29.5 s warm-up and optical outages.",
        scope="Empirical marginal residual quantiles, not a simultaneous, distribution-free guarantee. Calibration times and drift allowances are scenario parameters, not measured plant behavior or probe lifetime estimates.")

def run(heats,streams,wins,tracks,progress=False,delay_reports=None,gaussian_wins=None):
    engine=Predictor(heats,feature_set(streams),wins,tracks)
    engine.clipping_policy=next(iter(streams.values()))[0].get("clipping_policy","floor")
    mech=engine.lead_report(None)
    fixed={}
    for H in FIXED:
        fixed[horizon_key(H)]=engine.lead_report(H)
        if progress: print(f"Task 3 nested validation: fixed horizon {H:g} s",flush=True)
    fb,fa=attributions(engine,mech)
    paired=paired_models(heats,{"mechanism_horizon":mech,**fixed})
    deploy=deployment(mech,paired["mechanism_horizon"])
    scan,clock=common_target_scan(engine,mech,deploy,delay_reports)
    margin,probe=margins(scan,clock,engine)
    if progress: print("Task 3 common-target scan: 61 integer horizons",flush=True)
    elapsed=elapsed_time_baseline(engine,mech)
    zero,anchors=zero_analysis(engine,mech,fixed["H00"],deploy)
    r=dict(mechanism_horizon=mech,fixed_horizon=fixed,paired_model_deltas=paired,deployment=deploy,common_target_scan=scan,
        elapsed_time_baseline=elapsed,zero_case=zero,qualitative_table1=anchors,band_attribution=fb,feature_attribution=fa,margin=margin,probe_calibration=probe)
    if gaussian_wins is not None: r["flow_alignment_oracle"]=alignment_oracle(engine,gaussian_wins,mech,deploy)
    checks=workbook_checks(engine,r)
    return r,checks,engine

def workbook_checks(engine,result):
    checks=[]
    mx=0.; sumgap=0.; violations=0; count=0; inventory=0
    for lead in (result["mechanism_horizon"],*result["fixed_horizon"].values()):
        for family in lead.values():
            for block in family.values():
                inventory+=len(block["heats"])
                for h,r in block["heats"].items():
                    p=r["y_pred_m3_s"]; safe=np.isfinite(p)
                    violations+=int(np.any(p[safe]<0))
                    violations+=int(h in r["train_heats"])
                    violations+=int(np.max(abs(r["target_time_s"]-r["issue_time_s"]-r["horizon_s"]))>1e-9)
                    weights=r["routing"]["gate_weights"]
                    if weights: sumgap=max(sumgap,abs(sum(weights.values())-1.))
                    for e in r["experts"].values(): mx=max(mx,e["relative_residual"])
                    count+=int(safe.sum()>0)
    checks.extend([check("ridge_normal_equation",mx,1e-8),
                check("forecast_routing_weight_sum",sumgap,1e-9),
                check("forecast_nonnegative_split_and_target_clock",violations,0),
                check("forecast_all_heat_inventory",abs(inventory-10*len(SPECIES)*len(ALL)*(len(FIXED)+1)),0),
                check("forecast_missing_entire_fold",abs(inventory-count),0),
                check("table1_first_row_unavailable",sum(any(rows[0]["prediction_m3_s"] is not None for rows in v.values())
                     for v in result["qualitative_table1"].values()),0)])
    for s,b in result["common_target_scan"]["species"].items():
        flat=b["models"]["mean_baseline"]
        checks.append(check(s+"_common_target_mean_baseline_invariance",max(np.ptp(flat[k]) for k in ("mae_m3_s","rmse_m3_s")),1e-10))
    # Refit-free prefix replay: actual held-out future spectrum changes before feature construction.
    h="h08"; tr=tuple(k for k in engine.varying if k!=h); lead,_=engine.lead(tr,"CO",None)
    from solve_task1 import make_stream
    heat=engine.heats[h]; issue=501; x=heat.spectra.copy(); x[issue:]*=.66
    modified={h:features(make_stream(heat,x=x,clipping_policy=engine.clipping_policy))}
    p,*_=engine.predict(tr,h,"CO",lead,"soft_gated_quadratic",1.)
    p2,*_=engine.predict(tr,h,"CO",lead,"soft_gated_quadratic",1.,eval_features=modified)
    checks.append(check("forecast_real_spectrum_future_prefix",np.nanmax(abs(p[:issue]-p2[:issue])),1e-9))
    checks.append(check("forecast_real_spectrum_future_availability",np.sum(np.isfinite(p[:issue])!=np.isfinite(p2[:issue])),0))
    n=sum(np.any(~np.isfinite(x)) for x in [f["signature"] for f in engine.train_features.values() if f["signature"] is not None])
    checks.append(check("gate_available_signatures_finite",n,0))
    return checks

def self_test():
    n=200
    ok=np.ones(n,bool)
    a=np.full((n,8),10.); frame=np.tile([*.125*np.ones(8),1.,2.,3.,4.,5.],(n,1))
    f=features((dict(available_by_row=ok,band_mean_w_cm2=a,clipped_fraction_by_row=np.zeros(n)),frame))
    checks=[check("feature_relative_sum",np.nanmax(abs(f["enh"][:,16:24].sum(axis=1)-1)),1e-9),
        check("feature_nominal_history",abs(np.flatnonzero(f["enh_ok"])[0]-59),0)]
    mask=ok.copy(); mask[100:120]=False
    altered=(dict(available_by_row=mask,band_mean_w_cm2=a,clipped_fraction_by_row=np.zeros(n)),frame)
    strict=features(altered); relaxed=features(altered,True)
    checks.extend([check("high_noise_strict_20_row_outage",abs(np.sum(~strict["enh_ok"][100:])-79),0),
        check("high_noise_tolerant_requires_valid_issue",int(np.any(relaxed["enh_ok"][100:120])),0)])
    from types import SimpleNamespace
    y=np.linspace(-1,1,n); y=y/np.std(y)
    dat=SimpleNamespace(train_features={"a":dict(base=np.tile(y[:,None],(1,16)),enh_ok=ok)},
        heats={"a":SimpleNamespace(gas={"CO":10+3*y,"CO2":np.full(n,7.)})})
    a=Expert(dat,("a",),"CO",0,"one",())
    c=Expert(dat,("a",),"CO2",0,"one",())
    checks.extend([check("ridge_closed_form_single_feature",abs(a.coefficients(.5)[0][0]-2),1e-9),
        check("ridge_constant_target",abs(c.intercept-7)+np.max(abs(c.coefficients(.1)[0])),1e-9),
        check("weighted_heat_objective_duplication",abs(Expert(SimpleNamespace(train_features={"a":dict(base=np.tile(y[:,None],(2,16)),
          enh_ok=np.tile(ok,2))},heats={"a":SimpleNamespace(gas={"CO":np.tile(10+3*y,2)})}),("a",),"CO",0,"one",()).coefficients(.5)[0][0]-2),1e-9),
        check("empty_metric_does_not_become_zero",int(errors(np.array([np.nan]),np.array([0.]))[0] is not None),0)])
    return checks

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--self-test",action="store_true"); args=p.parse_args()
    init_seeds()
    tests=self_test()
    if not args.self_test:
        from solve_task1 import make_stream
        from solve_task2 import run as scalars
        heats=load_heats()
        tracks,_,wins=scalars(heats,export=False,validate=False)
        _,more,_=run(heats,{h:make_stream(v) for h,v in heats.items()},wins,tracks["heats"],progress=True)
        tests+=more
    for row in tests:
        if row["status"]!="pass": print(row)
    assert all(r["status"]=="pass" for r in tests)
    print(f"Task 3 checks passed: {len(tests)}")
