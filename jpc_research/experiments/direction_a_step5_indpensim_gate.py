import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from direction_a_step5_indpensim_prep import CACHE, MANIFEST, sha256
from direction_a_step4_simulate import signed_rank_k, signed_rank_interval_batch, verify_signed_rank_dp

OUT=Path(__file__).resolve().parents[1]/'results/direction_a_step5_indpensim'
ONLINE=(0,1,3,4,5,6,7,8,9,10,12,14,15,16,17,18,19,20,22,24,25,28)
FEEDS=(3,20,22,5,8)
REPS=('bands32','snv_sg_pca20')
TIERS=('progress','process','arx_lag4h')
FAMILIES=('ridge','hgb')


def process(m):
    return np.cumsum(m[:,FEEDS]*.2,axis=0)


def lag(t,y):
    # Integer 0.2 h ticks make the availability boundary exact.
    ticks=np.rint(t*5).astype(int)
    ok=np.flatnonzero(np.isfinite(y)); tt=ticks[ok]
    j=np.searchsorted(tt,ticks-20,side='right')-1
    out=np.full((len(t),3),np.nan)
    v=j>=0; k=j[v]; u=y[ok]
    slopes=np.r_[0,np.diff(u)/(np.diff(tt)*.2)]
    out[v]=np.c_[u[k],(ticks[v]-tt[k])*.2,slopes[k]]
    return out


def predict(family,x,y,tr,te,w):
    if family=='ridge':
        s=StandardScaler().fit(x[tr],sample_weight=w)
        p=Ridge(alpha=10).fit(s.transform(x[tr]),y[tr],sample_weight=w).predict(s.transform(x[te]))
    else:
        p=HistGradientBoostingRegressor(max_leaf_nodes=15,min_samples_leaf=30,max_iter=100,learning_rate=.06,l2_regularization=1,early_stopping=False,random_state=2026).fit(x[tr],y[tr],sample_weight=w).predict(x[te])
    assert np.isfinite(p).all()
    return np.maximum(p,0)


def intervals(d):
    n=len(d); mu=d.mean(); h=student.ppf(.975,n-1)*d.std(ddof=1)/np.sqrt(n)
    k,_=signed_rank_k(n); lo,hi,_=signed_rank_interval_batch(d[None,:],k)
    return dict(t_low=float(mu-h),t_high=float(mu+h),walsh_low=float(lo[0]),walsh_high=float(hi[0]))


def write(name,rows,out):
    with (out/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def run(smoke):
    meta=json.loads(MANIFEST.read_text(encoding='utf-8'))
    assert sha256(CACHE)==meta['sha256']
    assert not set(ONLINE+FEEDS)&{2,11,13,21,23,26,27,29,30,*range(31,37)}
    verify_signed_rank_dp()
    with np.load(CACHE,allow_pickle=False) as z:
        m=z['meta']; spectrum=(z['raman_bands32'],z['raman_snv_sg1'])
    batchlots=[np.arange(s,s+(5 if smoke else 30)) for s in (1,31,61)]
    ids=np.concatenate(batchlots); folds=5 if smoke else 10
    grouped=np.column_stack([g.reshape(folds,-1) for g in batchlots])
    rows,summary,only=[],[],[]; coverage={}
    for target,col,tmin,expected in [('P_dense',13,5,100250),('P_offline',26,12,1764)]:
        sel=np.isin(m[:,35],ids)&(m[:,0]>=tmin)&np.isfinite(m[:,col]); y=m[sel,col]; bid=m[sel,35].astype(int)
        if not smoke: assert len(y)==expected,(target,len(y))
        indices={i:np.flatnonzero(bid==i) for i in ids}; assert all(len(k)>=folds for k in indices.values())
        cumulative=np.empty((len(m),5)); past=np.empty((len(m),3))
        for i in ids:
            take=m[:,35]==i; a=m[take]; t=a[:,0]; yh=a[:,26]; c=process(a); l=lag(t,yh)
            point=100; changed=a.copy(); changed[point+1:,FEEDS]+=1e4
            np.testing.assert_array_equal(process(changed)[point],c[point]); changed_y=yh.copy(); mask=(t>t[point]-4)&np.isfinite(yh); changed_y[mask]+=1e4
            np.testing.assert_array_equal(lag(t,changed_y)[point],l[point]); cumulative[take]=c; past[take]=l
        cum=cumulative[sel]; history=past[sel]; assert np.isfinite(history).all()
        xp=np.c_[m[sel][:,ONLINE],cum]; xs=(np.c_[m[sel,0],cum],xp,np.c_[xp,history]); band,sg=(v[sel] for v in spectrum)
        plans=[('grouped',0,None)]+[('random',s,np.random.default_rng(s)) for s in ((2026,) if smoke else (2026,2027,2028))]
        group_delta={}
        for split,seed,rng in plans:
            key=f'{target}/{split}/{seed}'
            cover=np.zeros(len(y),int); near=0
            store={}; alone={}
            perms={i:rng.permutation(k) for i,k in indices.items()} if rng else None
            for f in range(folds):
                te=np.concatenate([k[f::folds] for k in perms.values()]) if perms is not None else np.flatnonzero(np.isin(bid,grouped[f]))
                held=np.zeros(len(y),bool); held[te]=True; tr=np.flatnonzero(~held); cover[te]+=1
                adj=np.zeros(len(y),bool); same=bid[1:]==bid[:-1]
                if target=='P_dense': same &= np.isclose(np.diff(m[sel,0]),.2)
                adj[:-1]|=same&~held[1:]; adj[1:]|=same&~held[:-1]; near+=int(adj[te].sum())
                assert np.ptp(y[tr])>0 and np.ptp(y[te])>0
                counts=np.bincount(bid[tr]); w=(len(tr)/np.count_nonzero(counts))/counts[bid[tr]]
                ss=StandardScaler().fit(sg[tr]); ztr=ss.transform(sg[tr]); pca=PCA(n_components=20,svd_solver='full').fit(ztr)
                pc=np.empty((len(y),20)); pc[tr]=pca.transform(ztr); pc[te]=pca.transform(ss.transform(sg[te]))
                rams=(band,pc)
                for rep,r in zip(REPS,rams):
                    alone.setdefault(rep,np.empty(len(y)))[te]=predict('ridge',r,y,tr,te,w)
                for tier,x in zip(TIERS,xs):
                    for fam in FAMILIES:
                        base=predict(fam,x,y,tr,te,w)
                        for rep,r in zip(REPS,rams):
                            dest=store.setdefault((tier,fam,rep),np.empty((len(y),2)))
                            dest[te,0]=base; dest[te,1]=predict(fam,np.c_[x,r],y,tr,te,w)
                print(key,'fold',f+1,flush=True)
            assert np.all(cover==1)
            coverage[key]=dict(rows=len(y),batches=len(ids),adjacent_rows=near,adjacent_fraction=near/len(y))
            common=dict(target=target,split=split,seed=seed)
            for rep,p in alone.items():
                for i,k in indices.items(): only.append(dict(**common,representation=rep,batch=int(i),n=len(k),mae=float(np.abs(p[k]-y[k]).mean())))
            for spec,p in store.items():
                fields=dict(**common,tier=spec[0],family=spec[1],representation=spec[2]); errors=np.abs(p-y[:,None]); v=np.array([errors[k].mean(axis=0) for k in indices.values()]); d=v[:,1]-v[:,0]
                for (i,k),(b,a),di in zip(indices.items(),v,d): rows.append(dict(**fields,batch=int(i),n=len(k),base_mae=float(b),raman_mae=float(a),delta=float(di)))
                if split=='grouped': group_delta[spec]=d
                summary.append(dict(**fields,n_batches=len(ids),n_rows=len(y),base_mae=float(v[:,0].mean()),raman_mae=float(v[:,1].mean()),mean_delta=float(d.mean()),wins=int((d<0).sum()),random_minus_grouped=float((d-group_delta[spec]).mean()) if split=='random' else None,**intervals(d)))
    out=OUT/'_smoke_gate' if smoke else OUT; out.mkdir(exist_ok=True)
    write('gate_batch.csv',rows,out); write('gate_summary.csv',summary,out); write('gate_raman_only.csv',only,out)
    (out/'gate_metadata.json').write_text(json.dumps(dict(smoke=smoke,source_sha256=meta['source_sha256'],cache_sha256=meta['sha256'],grouped_test_batches=grouped.tolist(),coverage=coverage,intervals='descriptive under shared CV training',prediction='same-time simulated state or discrete assay',sklearn=__import__('sklearn').__version__),allow_nan=False,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(2,1,figsize=(13,8),layout='constrained')
    for ax,target in zip(axes,('P_dense','P_offline')):
        g=[r for r in summary if r['target']==target and r['split']=='grouped']; rr=[r for r in summary if r['target']==target and r['split']=='random']; xx=np.arange(len(g));
        ax.plot(xx,[r['mean_delta'] for r in g],'o',label='Grouped')
        for seed in sorted({r['seed'] for r in rr}): ax.plot(xx,[r['mean_delta'] for r in rr if r['seed']==seed],'x',label=f'Random {seed}')
        ax.axhline(0,color='gray',lw=1); ax.set_xticks(xx,[f"{r['tier']}\n{r['family']} / {r['representation']}" for r in g],rotation=30,ha='right',fontsize=8); ax.set(ylabel='Δ MAE (g/L)',title=target); ax.legend()
    fig.savefig(out/'gate_comparison.png',dpi=160); plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1): run(ap.parse_args().smoke)
