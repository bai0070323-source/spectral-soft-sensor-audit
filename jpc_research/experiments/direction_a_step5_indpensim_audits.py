import argparse
from collections import defaultdict
import csv
import json
from statistics import mean

import numpy as np
from direction_a_step5_indpensim_gate import (OUT as GATE, ONLINE, FEEDS, CACHE, MANIFEST,
    sha256, PCA, StandardScaler, threadpool_limits, predict, write)

OUT=GATE.with_name('direction_a_step5_indpensim_audits')
LAGS=(1,4,8,12,24)
KEYS=('target','split','tier','family','representation','lag_h')
REGIMES={'recipe':range(1,31),'operator':range(31,61),'no_raman_ctrl':range(1,61),'apc_raman_ctrl':range(61,91)}


def history(t,y,h):
    tt=np.rint(t*5).astype(int); ok=np.flatnonzero(np.isfinite(y)); v=y[ok]; st=tt[ok]
    k=np.searchsorted(st,tt-5*h,side='right')-1; has=k>=0; j=k[has]
    slopes=np.r_[0,np.diff(v)/(np.diff(st)*.2)]; a=np.full((len(t),3),np.nan)
    a[has]=np.c_[v[j],(tt[has]-st[j])*.2,slopes[j]]
    return a


def summarize(rows, groups):
    out=[]
    for name,ids in groups.items():
        agg=defaultdict(list)
        for r in rows:
            if int(r['batch']) in ids: agg[tuple(r[k] for k in KEYS)].append(r)
        for k,rs in agg.items():
            b=mean(float(r['base_mae']) for r in rs); f=mean(float(r['raman_mae']) for r in rs)
            out.append(dict(zip(KEYS,k),regime=name,n_batches=len(rs),n_rows=sum(int(r['n']) for r in rs),base_mae=b,raman_mae=f,delta=f-b,relative_pct=100*(f-b)/b))
    return out


def experiment(m, spectra, smoke, mode, target):
    folds=5 if smoke else 10
    ids_by_group=[np.arange(start,start+(5 if smoke else 30)) for start in ((1,31) if mode=='a2' else (1,31,61))]
    ids=np.concatenate(ids_by_group); grouped=np.column_stack([g.reshape(folds,-1) for g in ids_by_group]); dense=target=='P_dense'; col=13 if dense else 26
    if mode=='a2': assert ids.max()<=60
    tmin=(25 if dense else 36) if mode=='b' else (5 if dense else 12)
    sel=np.isin(m[:,35],ids)&(m[:,0]>=tmin)&np.isfinite(m[:,col]); ids_row=m[sel,35].astype(int); y=m[sel,col]
    expected={'a2':(67270,1182),'a3':(100250,1764),'b':(91250,1584)}[mode][not dense]
    if not smoke: assert len(y)==expected,(mode,target,len(y))
    online=tuple(k for k in ONLINE if not(mode=='a3' and k==20)); feeds=tuple(k for k in FEEDS if not(mode=='a3' and k==20))
    if mode=='a3': assert 20 not in online+feeds
    ix={i:np.flatnonzero(ids_row==i) for i in ids}; lags=LAGS if mode=='b' else (4,)
    cum=np.empty((len(m),len(feeds))); past={h:np.empty((len(m),3)) for h in lags}
    for i in ids:
        j=m[:,35]==i; a=m[j]; t=a[:,0]; v=a[:,26]; cum[j]=np.cumsum(a[:,feeds]*.2,axis=0)
        for h in lags:
            l=history(t,v,h); past[h][j]=l
            q=200; w=v.copy(); mask=(np.rint(t*5)>round(t[q]*5)-5*h)&np.isfinite(w); w[mask]+=10000
            np.testing.assert_array_equal(history(t,w,h)[q],l[q])
    assert all(np.isfinite(v[sel]).all() for v in past.values())
    x=m[sel][:,online]; c=cum[sel]; proc=np.c_[x,c]
    sets={('arx_lag4h',h):np.c_[proc,past[h][sel]] for h in lags}
    if mode!='b': sets['process',0]=proc
    if mode=='a2': sets['progress',0]=np.c_[m[sel,0],c]
    reps=('bands32','snv_sg_pca20') if mode=='a2' or (mode=='b' and not dense) else ('bands32',)
    bands,sg=(s[sel] for s in spectra); rng=np.random.default_rng(2026); perm=[rng.permutation(k) for k in ix.values()]
    result=[]
    for split in (('grouped','random') if mode=='a2' else ('grouped',)):
        coverage=np.zeros(len(y),int); store={}
        for k in range(folds):
            te=np.flatnonzero(np.isin(ids_row,grouped[k])) if split=='grouped' else np.concatenate([r[k::folds] for r in perm]); hold=np.zeros(len(y),bool); hold[te]=True; tr=np.flatnonzero(~hold); coverage[te]+=1
            cnt=np.bincount(ids_row[tr]); w=(len(tr)/np.count_nonzero(cnt))/cnt[ids_row[tr]]
            rams={'bands32':bands}
            if len(reps)>1:
                scaler=StandardScaler().fit(sg[tr]); z=scaler.transform(sg[tr]); p=PCA(n_components=20,svd_solver='full').fit(z); pc=np.empty((len(y),20)); pc[tr]=p.transform(z); pc[te]=p.transform(scaler.transform(sg[te])); rams[reps[1]]=pc
            for (tier,h),feat in sets.items():
                for fam in ('ridge','hgb'):
                    b=predict(fam,feat,y,tr,te,w)
                    for rep in reps:
                        f=predict(fam,np.c_[feat,rams[rep]],y,tr,te,w); store.setdefault((tier,fam,rep,h),np.empty((len(y),2)))[te]=np.c_[b,f]
            print(mode,target,split,k+1,flush=True)
        assert (coverage==1).all()
        for (tier,fam,rep,h),pred in store.items():
            err=np.abs(pred-y[:,None]); assert np.isfinite(err).all()
            for i,r in ix.items():
                b,f=map(float,err[r].mean(axis=0)); result.append(dict(target=target,split=split,tier=tier,family=fam,representation=rep,lag_h=h,batch=int(i),n=len(r),base_mae=b,raman_mae=f,delta=f-b))
    return result


def run(smoke):
    info=json.loads(MANIFEST.read_text(encoding='utf8')); assert sha256(CACHE)==info['sha256']
    out=OUT/'_smoke' if smoke else OUT; out.mkdir(exist_ok=True)
    with (GATE/'gate_batch.csv').open(newline='',encoding='utf8') as f:
        a1=[dict(r,lag_h=4 if r['tier']=='arx_lag4h' else 0) for r in csv.DictReader(f) if r['split']=='grouped']
    write('audit_a1_regime_breakdown.csv',summarize(a1,REGIMES),out)
    with np.load(CACHE,allow_pickle=False) as z: m=z['meta']; spectra=z['raman_bands32'],z['raman_snv_sg1']
    for mode,prefix,suffix in [('a2','audit_a2_no_raman60','summary'),('a3','audit_a3_no_fpaa90','summary'),('b','audit_b_lag','sensitivity')]:
        rr=[r for target in ('P_dense','P_offline') for r in experiment(m,spectra,smoke,mode,target)]
        groups={'all':range(1,91)}
        if mode=='a3': groups.update({k:REGIMES[k] for k in ('no_raman_ctrl','apc_raman_ctrl')})
        write(prefix+'_batch.csv',rr,out); write(prefix+'_'+suffix+'.csv',summarize(rr,groups),out)
    (out/'audits_metadata.json').write_text(json.dumps(dict(smoke=smoke,lags=LAGS,cache_sha256=info['sha256'],random_seed=2026,folds=5 if smoke else 10,lag_note='Scenario assumption, not verified assay release timing'),allow_nan=False,indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1): run(p.parse_args().smoke)
