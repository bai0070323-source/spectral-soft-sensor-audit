"""Task 1: robust native spectral surfaces and independent causal bands."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from numba import njit, prange
from scipy.interpolate import BSpline, CubicSpline, PchipInterpolator, RegularGridInterpolator
from scipy.ndimage import median_filter

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import DT, OVERLAP, check, errors, init_seeds, load_heats, run_length, ranges

MODELS=("pchip_robust","bilinear","repaired_bilinear","pchip_floor")
C=65535.

@njit(inline="always")
def sort_small(buf,n):
    for i in range(1,n):
        v=buf[i]; j=i-1
        while j>=0 and buf[j]>v:
            buf[j+1]=buf[j]
            j-=1
        buf[j+1]=v

@njit(inline="always")
def median_scale(buf,n):
    sort_small(buf,n)
    m=(buf[n//2]+buf[(n-1)//2])*.5
    for i in range(n):
        buf[i]=abs(buf[i]-m)
    sort_small(buf,n)
    d=(buf[n//2]+buf[(n-1)//2])*.5
    return m,max(1.,1.4826*d)

@njit(parallel=True,cache=False)
def axis_scores(a,lo,hi,causal=False):
    rows,cols=a.shape
    out=np.zeros(a.shape,np.float64)
    max_neighbours=np.max(hi-lo)
    for i in prange(rows):
        buf=np.empty(max_neighbours,np.float64)
        for j in range(cols):
            x=a[i,j]
            if not np.isfinite(x):
                continue
            n=0
            for k in range(lo[j],j):
                v=a[i,k]
                if np.isfinite(v):
                    buf[n]=v
                    n+=1
            if n<2:
                continue
            before=n
            if not causal:
                for k in range(j+1,hi[j]):
                    v=a[i,k]
                    if np.isfinite(v):
                        buf[n]=v
                        n+=1
                if n-before<2:
                    continue
            med,scale=median_scale(buf,n)
            out[i,j]=(x-med)/scale
    return out

def wbounds(lam,wl):
    return np.searchsorted(lam,lam-wl-1e-12),np.searchsorted(lam,lam+wl+1e-12,side="right")

def tbounds(n,wt,causal=False):
    step=int(np.floor(wt/DT+1e-12))
    a=np.arange(n)
    return np.maximum(a-step,0),a+1 if causal else np.minimum(a+step+1,n)

def spatial(x,lam,wl):
    return axis_scores(np.ascontiguousarray(x),*wbounds(lam,wl))

def temporal(x,wt,causal=False):
    return axis_scores(np.ascontiguousarray(x.T),*tbounds(len(x),wt,causal),causal).T

def flags_from(sp,tm,c,raw):
    return (sp*tm>0)&(abs(sp)>c)&(abs(tm)>c)&np.isfinite(raw)&(raw!=C)

@njit(cache=False)
def repair(x,bad,lam,causal=False,skip_ceiling=False):
    n,m=x.shape
    out=x.copy()
    for i in range(n):
        if causal and np.sum(~bad[i])<.8*m:
            out[i]=np.nan
            continue
        for j in range(m):
            if not bad[i,j] or (skip_ceiling and x[i,j]==65535.):
                continue
            l=j-1
            r=j+1
            while l>=0 and bad[i,l]:
                l-=1
            while r<m and bad[i,r]:
                r+=1
            if l>=0 and r<m:
                f=(lam[j]-lam[l])/(lam[r]-lam[l])
                out[i,j]=(1-f)*x[i,l]+f*x[i,r]
                continue
            u=i-1
            v=i+1
            if not causal:
                while u>=0 and bad[u,j]:
                    u-=1
                while v<n and bad[v,j]:
                    v+=1
                if u>=0 and v<n:
                    f=(i-u)/(v-u)
                    out[i,j]=(1-f)*x[u,j]+f*x[v,j]
                    continue
            if l>=0:
                out[i,j]=x[i,l]
            elif r<m:
                out[i,j]=x[i,r]
            elif not causal and u>=0:
                out[i,j]=x[u,j]
            elif not causal and v<n:
                out[i,j]=x[v,j]
            else:
                out[i,j]=np.nan
    return out

def surface(t,lam,clean,new_t,new_lam):
    row=PchipInterpolator(lam,clean,axis=1,extrapolate=False)(new_lam)
    return PchipInterpolator(t,row,axis=0,extrapolate=False)(new_t)

def detect_invalid_columns(x):
    """Layer 1 sensor screening: columns row-by-row identical to an adjacent column."""
    nl=x.shape[1]
    invalid=np.zeros(nl,dtype=bool)
    if nl>1:
        both=np.isfinite(x[:,:-1])&np.isfinite(x[:,1:])
        eq=np.any(both,axis=0)&np.all((~both)|(x[:,:-1]==x[:,1:]),axis=0)
        idx=np.flatnonzero(eq)
        invalid[idx]=True
        invalid[idx+1]=True
    return invalid

def detect_hot_pixels(heats,mad_thresh=5.):
    """Layer 1 cross-heat hot-pixel screening from darkest 10% frames."""
    cands={}
    for h,heat in heats.items():
        x=heat.spectra
        fmed=np.nanmedian(x,axis=1)
        dark=x[fmed<=np.nanquantile(fmed,.10)]
        if len(dark):
            res=dark-median_filter(dark,size=(1,5),mode="nearest")
            sigma=max(1.,1.4826*float(np.nanmedian(np.abs(res-np.nanmedian(res)))))
            cand=np.nanmedian(res,axis=0)>mad_thresh*sigma
        else:
            cand=np.zeros(x.shape[1],dtype=bool)
        cands.setdefault(heat.group,[]).append(cand)
    out={}
    for grp,cs in cands.items():
        votes=np.sum(np.vstack(cs),axis=0)
        out[grp]=votes>=max(2,int(np.ceil(.5*len(cs))))
    return out

def frame_hampel_mask(x,valid,win_len=15,mad_thresh=3.):
    """Layer 3 frame-level Hampel screening on log-brightness."""
    nt=x.shape[0]
    row_frac=valid.mean(axis=1)
    xc=np.where(valid,x,np.nan)
    fmean=np.nanmean(xc,axis=1)
    logb=np.log1p(np.maximum(0.,fmean))
    half=win_len//2
    bad=row_frac<.20
    for i in range(nt):
        if bad[i] or not np.isfinite(logb[i]):
            bad[i]=True
            continue
        w=logb[max(0,i-half):min(nt,i+half+1)]
        w=w[np.isfinite(w)]
        if len(w)<3:
            continue
        med=float(np.median(w))
        sig=max(1e-4,1.4826*float(np.median(np.abs(w-med))))
        if abs(logb[i]-med)>mad_thresh*sig:
            bad[i]=True
    return bad

def _truncated_svd_fast(A,r,n_power=2):
    m,n=A.shape
    if min(m,n)<=r+12 or min(m,n)<=40:
        u,s,vt=np.linalg.svd(A,full_matrices=False)
        return u[:,:r],s[:r],vt[:r]
    k=min(min(m,n),r+10)
    rng=np.random.Generator(np.random.PCG64(2026))
    Q,_=np.linalg.qr(A@rng.standard_normal((n,k)),mode="reduced")
    for _ in range(n_power):
        Q,_=np.linalg.qr(A.T@Q,mode="reduced")
        Q,_=np.linalg.qr(A@Q,mode="reduced")
    ub,sb,vtb=np.linalg.svd(Q.T@A,full_matrices=False)
    return Q@ub[:,:r],sb[:r],vtb[:r]

def iterative_truncated_svd(x,mask,rank=6,n_iter=10,row_weights=None):
    nt,nl=x.shape
    r=max(1,min(rank,nt-1,nl-1))
    xw=x.copy()
    valid=~mask
    cmed=np.nanmedian(np.where(mask,np.nan,x),axis=0)
    gmed=float(np.nanmedian(cmed)) if np.isfinite(cmed).any() else 0.
    cmed=np.where(np.isfinite(cmed),cmed,gmed)
    idx_all=np.arange(nl)
    for i in range(nt):
        m=mask[i]
        if not m.any():
            continue
        v=~m
        xw[i,m]=np.interp(idx_all[m],idx_all[v],x[i,v]) if v.sum()>=2 else cmed[m]
    has_sub=(row_weights is not None and np.any(row_weights>0) and not np.all(row_weights>0))
    good=(row_weights>0) if has_sub else None
    for _ in range(n_iter):
        if has_sub:
            _,_,vt_r=_truncated_svd_fast(xw[good],r)
            c_all=xw@vt_r.T
            xh=c_all@vt_r
        else:
            u_r,s_r,vt_r=_truncated_svd_fast(xw,r)
            c_all=u_r*s_r
            xh=c_all@vt_r
        xw[mask]=xh[mask]
        xw[valid]=x[valid]
    if has_sub:
        _,_,vt_r=_truncated_svd_fast(xw[good],r)
        c_all=xw@vt_r.T
    else:
        u_r,s_r,vt_r=_truncated_svd_fast(xw,r)
        c_all=u_r*s_r
    return c_all,vt_r

def fit_bspline_tukey(t,y_mat,bad_frames,knot_spacing=6.,smooth_alpha=1.,tukey_c=4.685,n_irls=5):
    k_deg=3; t0,t1=float(t[0]),float(t[-1])
    interior=np.arange(t0+knot_spacing,t1-1e-9,knot_spacing) if t1-t0>knot_spacing else np.array([],float)
    knots=np.r_[np.repeat(t0,k_deg+1),interior,np.repeat(t1,k_deg+1)]
    B=BSpline.design_matrix(t,knots,k_deg).toarray()
    m=B.shape[1]
    P=smooth_alpha*(np.diff(np.eye(m),n=2,axis=0).T@np.diff(np.eye(m),n=2,axis=0)) if m>=3 else np.zeros((m,m))
    bw=(~bad_frames).astype(float)
    if bw.sum()<4: bw=np.ones(len(t),float)
    r=y_mat.shape[1]; theta=np.zeros((m,r),float); ridge=1e-8*np.eye(m)
    for k in range(r):
        y=y_mat[:,k]; w=bw.copy(); th=np.zeros(m,float)
        for _ in range(n_irls):
            BW=B.T*w[None,:]
            th=np.linalg.solve(BW@B+P+ridge,BW@y)
            res=y-B@th; gres=res[bw>0]
            s=max(1e-6,1.4826*float(np.median(np.abs(gres)))) if len(gres) else 1.
            u=res/(tukey_c*s)
            w=bw*np.where(np.abs(u)<1.,(1.-u*u)**2,0.)
            if w.sum()<4: w=bw.copy()
        theta[:,k]=th
    return knots,k_deg,theta

def residual_pchip_surface(t,lam,knots_mat,mask,bad_frames,valid_cols,new_t,new_lam,rank=6):
    """Model C3: rank-r low-rank global spatiotemporal trend + 2D PCHIP local residual."""
    c_raw,vt_r=iterative_truncated_svd(knots_mat,mask,rank=rank,n_iter=10,row_weights=(~bad_frames).astype(float))
    bs_k,k_deg,theta=fit_bspline_tukey(t,c_raw,bad_frames)
    vc=valid_cols if valid_cols.sum()>=4 else np.ones(len(lam),bool)
    v_sp=[CubicSpline(lam[vc],vt_r[k,vc],bc_type="not-a-knot",extrapolate=True) for k in range(vt_r.shape[0])]
    def eval_lr(tq,lq):
        tc=np.clip(np.asarray(tq,float),t[0],t[-1]); lc=np.clip(np.asarray(lq,float),lam[0],lam[-1])
        return (BSpline.design_matrix(tc,bs_k,k_deg).toarray()@theta)@np.vstack([sp(lc) for sp in v_sp])
    lr_native=eval_lr(t,lam)
    res=np.where(mask,np.nan,knots_mat-lr_native)
    res_rep=repair(res,~np.isfinite(res),lam,causal=False,skip_ceiling=False)
    res_rep=np.where(np.isfinite(res_rep),res_rep,0.)
    return np.maximum(0.,eval_lr(new_t,new_lam)+surface(t,lam,res_rep,new_t,new_lam))

def bilinear_surface(t,lam,clean,new_t,new_lam):
    tt,ll=np.meshgrid(new_t,new_lam,indexing="ij")
    interp=RegularGridInterpolator((t,lam),clean,method="linear",bounds_error=True)
    return interp(np.stack([tt,ll],axis=-1))

def block_surface(y, valid, t, lam, j, k, side, interpolate):
    """Reconstruct a local block via transfinite (Coons) 2D interpolation."""
    nt, nl = y.shape
    pad = 8
    hole_r = np.arange(j, j + side)
    hole_c = np.arange(k, k + side)
    t_q, l_q = t[hole_r], lam[hole_c]
    is_pchip = interpolate is surface

    ls = range(max(0, j - pad), j)
    rs = range(j + side, min(nt, j + side + pad))
    lc = range(max(0, k - pad), k)
    rc = range(k + side, min(nl, k + side + pad))

    r_bef = [r for r in reversed(ls) if valid[r, hole_c].all()]
    r_aft = [r for r in rs if valid[r, hole_c].all()]
    c_lft = [c for c in reversed(lc) if valid[hole_r, c].all()]
    c_rgt = [c for c in rc if valid[hole_r, c].all()]

    if r_bef and r_aft and c_lft and c_rgt:
        rb_use = ra_use = cl_use = cr_use = None
        for r0 in r_bef:
            for r1 in r_aft:
                for c0 in c_lft:
                    for c1 in c_rgt:
                        if valid[r0, c0] and valid[r0, c1] and valid[r1, c0] and valid[r1, c1]:
                            rb_use, ra_use, cl_use, cr_use = [r0], [r1], [c0], [c1]
                            break
                    if rb_use:
                        break
                if rb_use:
                    break
            if rb_use:
                break
        if rb_use:
            for r in r_bef:
                if len(rb_use) >= 2:
                    break
                if r < rb_use[-1] and valid[r, cl_use + cr_use].all():
                    rb_use.append(r)
            for r in r_aft:
                if len(ra_use) >= 2:
                    break
                if r > ra_use[-1] and valid[r, cl_use + cr_use].all():
                    ra_use.append(r)
            rows = sorted(rb_use + ra_use)
            for c in c_lft:
                if len(cl_use) >= 2:
                    break
                if c < cl_use[-1] and valid[rows, c].all():
                    cl_use.append(c)
            for c in c_rgt:
                if len(cr_use) >= 2:
                    break
                if c > cr_use[-1] and valid[rows, c].all():
                    cr_use.append(c)
            cols = sorted(cl_use + cr_use)
            t_r, l_c = t[rows], lam[cols]
            if is_pchip:
                p_lam = PchipInterpolator(l_c, y[np.ix_(hole_r, cols)], axis=1, extrapolate=False)(l_q)
                p_t = PchipInterpolator(t_r, y[np.ix_(rows, hole_c)], axis=0, extrapolate=False)(t_q)
            else:
                p_lam = np.vstack([np.interp(l_q, l_c, y[r, cols]) for r in hole_r])
                p_t = np.vstack([np.interp(t_q, t_r, y[rows, c]) for c in hole_c]).T
            p_tlam = interpolate(t_r, l_c, y[np.ix_(rows, cols)], t_q, l_q)
            return np.maximum(0.0, p_lam + p_t - p_tlam)

    out = np.full((side, side), np.nan)
    ext_c = np.r_[np.arange(max(0, k - pad), k), np.arange(k + side, min(nl, k + side + pad))]
    for ri, r in enumerate(hole_r):
        vc = ext_c[valid[r, ext_c]]
        if len(vc) >= 2 and lam[vc[0]] <= l_q[0] and lam[vc[-1]] >= l_q[-1]:
            if is_pchip:
                out[ri] = np.maximum(0.0, PchipInterpolator(lam[vc], y[r, vc], extrapolate=False)(l_q))
            else:
                out[ri] = np.maximum(0.0, np.interp(l_q, lam[vc], y[r, vc]))
    return out

def block_mask(x,h,side):
    n,k=x.shape
    shape=x.shape
    forbidden=~np.isfinite(x)|(x==C)
    rng=np.random.Generator(np.random.PCG64(2026+100*h+side))
    boxes=[]
    withheld=np.zeros(shape,bool)
    for _ in range(2000):
        j,i=int(rng.integers(side,n-2*side+1)),int(rng.integers(side,k-2*side+1))
        cut=(slice(j,j+side),slice(i,i+side))
        if np.any(withheld[cut]|forbidden[cut]):
            continue
        withheld[cut]=True
        boxes.append((j,i,side))
        if len(boxes)==20:
            break
    return withheld,boxes

def impulse_input(x,heat,wt,wl):
    n,k=x.shape
    nt=int(np.floor(wt/DT+1e-12))
    lo,hi=wbounds(heat.lam,wl)
    rng=np.random.Generator(np.random.PCG64(3026+heat.number))
    points=[]
    y=x.copy()
    for _ in range(2000):
        j=int(rng.integers(nt,n-nt)); b=int(rng.integers(2,k-2))
        if b-lo[b]<2 or hi[b]-b-1<2 or not np.isfinite(x[j,b]) or x[j,b]==C:
            continue
        if any((ix==b and abs(j-jx)<=nt) or (jx==j and abs(heat.lam[b]-heat.lam[ix])<=wl+1e-12)
               for jx,ix in points):
            continue
        a=np.r_[x[j-nt:j,b],x[j+1:j+nt+1,b]]
        d=np.r_[x[j,lo[b]:b],x[j,b+1:hi[b]]]
        a=a[np.isfinite(a)&(a!=C)]; d=d[np.isfinite(d)&(d!=C)]
        if len(a)<4 or len(d)<4: continue
        unit=max(median_scale(a,len(a))[1],median_scale(d,len(d))[1])
        new=np.clip(x[j,b]+(1 if len(points)%2==0 else -1)*12*unit,0.,C-1.)
        if new==x[j,b]:
            continue
        points.append((j,b)); y[j,b]=new
        if len(points)==20:
            break
    mask=np.zeros(x.shape,bool)
    for v in points:
        mask[v]=True
    return y,mask

def score_mask(x,pred,mask,boxes,lam,common):
    target=mask&common
    a,b,_=errors(pred[target],x[target])
    depth,peaks=[],[]
    for j,k,side in boxes:
        for row in range(j,j+side):
            sl=slice(k,k+side)
            if not np.all(common[row,sl]):
                continue
            truth=x[row,sl]; fit=pred[row,sl]
            it,ip=np.argmax(truth),np.argmax(fit)
            peaks.append(abs(lam[k+it]-lam[k+ip]))
            depth.append(abs(truth[it]-fit[ip]))
    return {"n_attempted":int(mask.sum()),"n_evaluable":int(target.sum()),
            "coverage":float(target.sum()/mask.sum()) if mask.any() else None,
            "mae_w_cm2":a,"rmse_w_cm2":b,"peak_location_mae_nm":float(np.mean(peaks)) if peaks else None,
            "peak_height_mae_w_cm2":float(np.mean(depth)) if depth else None,"accepted_blocks":len(boxes),
            "reason":None if peaks else ("not_applicable_to_impulse" if not boxes else "unsupported_mask")}


def directional(x,lam,wt,wl,causal=False):
    clean=np.where(x==C,np.nan,x)
    return spatial(clean,lam,wl),temporal(clean,wt,causal)

def shoulder(lam,row,clean,left,end,cap,peak_limit=1.25,span_limit=8.):
    """Fit the clipped peak using only the current exposure's shoulders."""
    right=end-1
    span=lam[right]-lam[left]
    if span>span_limit:
        return np.full(end-left,cap),"wide_clipping_span",None
    ls=np.flatnonzero(clean[:left]&(lam[:left]>=lam[left]-4))[-3:]
    rs=np.flatnonzero(clean[end:]&(lam[end:]<=lam[right]+4))[:3]+end
    if len(ls)<3 or len(rs)<3:
        return np.full(end-left,cap),"missing_shoulders",None
    origin=.5*(lam[left]+lam[right])
    x=lam-origin
    p=(x[left]+x[ls[-1]])/2
    q=(x[right]+x[rs[0]])/2
    xx=x[np.r_[ls,rs]]
    design=np.column_stack([xx*xx,xx,np.ones_like(xx)])
    z=row[np.r_[ls,rs]]/cap
    H=design.T@design/3+np.diag([2e-6,2e-6,0.]); v=design.T@z/3
    G=np.array([[1.,0,0],[-2*p,-1,0],[2*q,1,0],[-x[left]**2,-x[left],-1],
                  [-x[right]**2,-x[right],-1]])[:4 if left==right else 5]
    b=np.array([0.,0,0,-1,-1])[:len(G)]
    best=None
    for size in range(4):
        for ids in combinations(range(len(G)),size):
            if ids:
                M=G[list(ids)]
                K=np.block([[H,M.T],[M,np.zeros((size,size))]])
                rhs=np.r_[v,b[list(ids)]]
            else:
                K=H; rhs=v
            try:
                r=np.linalg.solve(K,rhs)
            except np.linalg.LinAlgError:
                continue
            theta=r[:3]; lamd=r[3:]
            dp=np.max(np.maximum(G@theta-b,0))
            station=H@theta-v
            ds=np.max(abs(station+(M.T@lamd if ids else 0)))/max(1,np.max(abs(station)))
            if max(dp,ds)>1e-8 or np.any(lamd < -1e-8):
                continue
            residual=design@theta-z
            loss=float(np.mean(residual**2)+1e-6*sum(theta[:2]**2))
            if best is None or loss<best[0]-1e-12 or (abs(loss-best[0])<=1e-12 and ids<best[1]):
                best=(loss,ids,theta,np.sqrt(np.mean(residual**2)),float(dp),float(ds),lamd)
    if best is None:
        return np.full(end-left,cap),"qp_unresolved",None
    loss,ids,beta,rm,dp,ds,lagrange=best
    lagrange=np.maximum(lagrange,0)
    g=v-G[list(ids)].T@lagrange if ids else v
    dual=float(np.mean(z*z)-.5*g@np.linalg.solve(H,g)-(b[list(ids)]@lagrange if ids else 0))
    gap=max(0.,loss-dual)/max(1.,abs(loss),abs(dual))
    a,b0,c0=beta
    point=np.clip(-b0/(2*a),p,q) if a < -1e-8 else p
    maximum=np.polyval(beta,point)
    diag=dict(primal_violation=dp,stationarity_residual=ds,shoulder_rmse=rm,normalized_peak=maximum,
              coefficients=beta,active_constraints=ids,relative_gap=gap)
    if a >= -1e-8 or maximum>peak_limit or rm>.10:
        return np.full(end-left,cap),"unsupported_peak_shape",diag
    return cap*np.maximum(1.,np.polyval(beta,x[left:end])),"shape_supported",diag

def retrospective(x,lam,pulse,peak_limit=1.25,span_limit=8.,detailed=False):
    unavailable=~np.isfinite(x)
    clip=x==C
    flagged=unavailable|pulse|clip
    floor=repair(x,flagged,lam,skip_ceiling=True)
    floor[clip]=C
    knots=floor.copy(); seg=[]
    above=bool(np.any(x>C))
    for j in np.flatnonzero(clip.any(axis=1)):
        lefts,ends=ranges(clip[j])
        for left,end in zip(lefts,ends):
            if above:
                vals=np.full(end-left,C); status="ceiling_unresolved"; diag=None
            else:
                vals,status,diag=shoulder(lam,x[j],~flagged[j],left,end,C,peak_limit,span_limit)
            knots[j,left:end]=vals
            if detailed:
                seg.append(dict(row=j+1,left_channel=left+1,right_channel=end,span_nm=lam[end-1]-lam[left],
                                estimated_max_w_cm2=np.max(vals),status=status,
                                method="quadratic" if status=="shape_supported" else "floor",solver=diag))
    return knots,floor,seg

LINE_ANCHORS=((438.35449,),(588.9950,589.5924),(766.48991,769.89645))
COLOR_GRIDS=(np.arange(645.,655.25,.5),np.arange(845.,855.25,.5))
LINE_X=np.arange(-3.,3.25,.5)
PROBE=np.concatenate([OVERLAP,*COLOR_GRIDS,*[w+LINE_X for a in LINE_ANCHORS for w in a]])

def availability(lam,valid,wl):
    rows,k=valid.shape
    counts=valid.sum(axis=1); enough=counts>=.8*k
    status=np.where(enough,"ok",np.where(counts==0,"missing_frame","insufficient_channel_fraction"))
    first=np.argmax(valid,axis=1); last=k-1-np.argmax(valid[:,::-1],axis=1)
    endpoints=(lam[first]<=OVERLAP[0]+wl+1e-12)&(lam[last]>=OVERLAP[-1]-wl-1e-12)
    status=np.where(enough&~endpoints,"unsupported_endpoint",status)
    for j in np.flatnonzero((status=="ok")&~valid.all(axis=1)):
        knots=lam[valid[j]]
        if np.any((np.diff(knots)>8.)&(knots[:-1]<OVERLAP[-1])&(knots[1:]>OVERLAP[0])):
            status[j]="spectral_gap"
    return status,counts/k

def band_means(y):
    return np.column_stack([np.trapezoid(y[:,b*32:b*32+33],dx=1.,axis=1)/32 for b in range(8)])

def causal_stream(x,lam,wl,pulse,clipping_policy="floor",include_overlap=False):
    if clipping_policy not in ("floor","shoulder_qp"):
        raise ValueError(clipping_policy)
    valid=np.isfinite(x)&~pulse
    status,fraction=availability(lam,valid,wl)
    good=status=="ok"
    y=np.full((len(x),len(PROBE)),np.nan)
    all_ok=good&valid.all(axis=1)
    data=x
    restored=np.zeros(len(x),int)
    if clipping_policy=="shoulder_qp":
        data=x.copy()
        for j in np.flatnonzero(good & (x==C).any(axis=1)):
            row=x[j]; clipped=row==C
            # All decisions, including the ceiling check, are frame-local.
            if np.any(row>C): continue
            starts,ends=ranges(clipped)
            for left,end in zip(starts,ends):
                fit,why,_=shoulder(lam,row,valid[j]&~clipped,left,end,C)
                if why=="shape_supported":
                    data[j,left:end]=fit
                    restored[j]+=int(np.sum(fit>C))
    if np.any(all_ok):
        y[all_ok]=PchipInterpolator(lam,data[all_ok],axis=1,extrapolate=False)(PROBE)
    for j in np.flatnonzero(good&~all_ok):
        l=lam[valid[j]]; f=data[j,valid[j]]
        y[j]=PchipInterpolator(l,f,extrapolate=False)(np.clip(PROBE,l[0],l[-1]))
    n=len(lam); clip=x==C
    m=np.sum(np.isfinite(x),axis=1)
    def frac(k):
        return np.divide(k,m,out=np.full(len(x),np.nan),where=m>0)
    cuts=OVERLAP[::32]
    denom=[(lam>=cuts[i])&((lam<=cuts[i+1]) if i==7 else (lam<cuts[i+1])) for i in range(8)]
    clipped_bands=np.column_stack([clip[:,a].sum(axis=1)/a.sum() if a.any() else np.full(len(x),np.nan) for a in denom])
    report=dict(available_by_row=good,status_by_row=status,available_channel_fraction_by_row=fraction,
                clipping_policy=clipping_policy,raised_clipped_cells_by_row=restored,
                clipped_fraction_by_row=frac(clip.sum(axis=1)),pulse_fraction_by_row=frac(pulse.sum(axis=1)),
                band_clipped_fraction_by_row=clipped_bands,band_mean_w_cm2=band_means(y[:,:257]))
    if include_overlap:
        report["overlap_spectra"]=y[:,:len(OVERLAP)]
    # Fixed transform of each frame; no state can read subsequent frames.
    frame=np.full((len(x),13),np.nan)
    if good.any():
        sy=y[good]
        z=np.maximum(sy-np.quantile(sy[:,:257],.05,axis=1)[:,None],0)
        b=band_means(z[:,:257]); shares=(b+1)/(b.sum(axis=1,keepdims=True)+8)
        c=np.log((1+np.trapezoid(z[:,257:278],dx=.5,axis=1)/10)/(1+np.trapezoid(z[:,278:299],dx=.5,axis=1)/10))
        ls=[]; ix=299
        for centers in LINE_ANCHORS:
            e=[]
            for _ in centers:
                zz=z[:,ix:ix+13]; ix+=13
                on=np.trapezoid(zz[:,4:9],dx=.5,axis=1)/2
                bg=(np.trapezoid(zz[:,:3],dx=.5,axis=1)+np.trapezoid(zz[:,-3:],dx=.5,axis=1))/2
                e.append(np.log((1+on)/(1+bg)))
            ls.append(np.mean(e,axis=0))
        frame[good]=np.column_stack([shares,c,*ls,np.log1p(b.mean(axis=1))])
    return report,frame

def make_stream(heat,wt=2.,wl=2.,c=6.,x=None,scores=None,clipping_policy="floor",include_overlap=False):
    x=heat.spectra if x is None else x
    sp,tm=directional(x,heat.lam,wt,wl,True) if scores is None else scores
    return causal_stream(x,heat.lam,wl,flags_from(sp,tm,c,x),clipping_policy,include_overlap)

def synthetic_selection(x,lam):
    threshold=min(C-1.,np.quantile(x[np.isfinite(x)&(x!=C)],.99))
    picked=[]
    if threshold>0:
        for j,z in enumerate(x):
            for left,end in zip(*ranges((z>threshold)&(z<C))):
                if end-left>=2 and left>=3 and end+3<=len(z) and lam[left]-lam[left-3]<=4 and lam[end+2]-lam[end-1]<=4:
                    a=np.r_[z[left-3:left],z[end:end+3]]
                    if np.all(np.isfinite(a)&(a<threshold)&(a!=C)):
                        picked.append((j,left,end))
                        break
    n=len(picked)
    return threshold,[picked[i] for i in np.linspace(0,n-1,min(n,40),dtype=int)] if n else []

def synthetic_scores(x,lam,selection,peak_limit=1.25,span_limit=8.):
    threshold,spans=selection
    variants={m:[] for m in ("pchip_robust","pchip_floor")}
    for row,l,r in spans:
        z=x[row]; interp,why,_=shoulder(lam,z,np.isfinite(z)&(z!=C),l,r,threshold,peak_limit,span_limit)
        for m,p in [("pchip_robust",interp),("pchip_floor",np.full(r-l,threshold))]:
            variants[m].append((z[l:r],p,(why=="shape_supported" and m=="pchip_robust"),lam[r-1]-lam[l]))
    def ag(items):
        n=len(items); sup=sum(a[2] for a in items)
        ncell=sum(len(t) for t,*_ in items)
        return dict(threshold_w_cm2=threshold,n_segments=n,n_shape_supported=sup,
             n_evaluable=ncell,mae_w_cm2=float(np.mean(np.concatenate([abs(t-p) for t,p,*_ in items]))) if n else None,
             peak_bias_w_cm2=float(np.mean([p.max()-t.max() for t,p,*_ in items])) if n else None,
             fallback_fraction=1-sup/n if n else None,support_rate=sup/n if n else None,
             lower_bound_violation_w_cm2=max([max(0.,threshold-p.min()) for _,p,*_ in items],default=None),
             status="ok" if n else "no_qualifying_segments")
    return {m:{**ag(v),"by_span":{c:ag([a for a in v if (a[3]<=8.)==(c=="narrow")]) for c in ("narrow","wide")}}
            for m,v in variants.items()}

def compare_masks(heat,settings):
    x,lam=heat.spectra,heat.lam
    vals={cfg:{} for cfg in settings}; actual_scores={}
    cases=[]
    raw_sp,raw_tm={},{}
    for k in (4,8):
        mask,boxes=block_mask(x,heat.number,k)
        cases.append((f"block_{k}",np.where(mask,np.nan,x),mask,boxes))
    y,mask=impulse_input(x,heat,2.,2.)
    cases.append(("impulse",y,mask,[]))
    for label,y,mask,boxes in cases:
        c_y=np.where(y==C,np.nan,y); c_x=np.where(x==C,np.nan,x)
        spatial_cache={}; temporal_cache={}
        usable=np.isfinite(c_y)
        cache={}
        if boxes:
            base=np.full_like(x,np.nan)
            for j,k,side in boxes:
                sl=np.s_[j:j+side,k:k+side]
                base[sl]=block_surface(y,usable,heat.t,lam,j,k,side,bilinear_surface)
        else:
            base=y  # Interpolation at a retained raw impulse knot leaves it unchanged.
        for cfg in settings:
            wt,wl,c=cfg; dtkey=int(np.floor(wt/DT+1e-12))
            if wl not in spatial_cache: spatial_cache[wl]=spatial(c_y,lam,wl)
            if dtkey not in temporal_cache: temporal_cache[dtkey]=temporal(c_y,wt)
            pulse=flags_from(spatial_cache[wl],temporal_cache[dtkey],c,y)
            clean=usable&~pulse
            if boxes:
                knot=np.full_like(x,np.nan); cleaned_bilinear=np.full_like(x,np.nan)
                for j,k,side in boxes:
                    sl=np.s_[j:j+side,k:k+side]
                    support=np.s_[max(0,j-8):j+side+8,max(0,k-8):k+side+8]
                    key=(j,k,clean[support].tobytes())
                    if key not in cache:
                        cache[key]=tuple(block_surface(y,clean,heat.t,lam,j,k,side,fn)
                                         for fn in (surface,bilinear_surface))
                    knot[sl],cleaned_bilinear[sl]=cache[key]
            else:
                knot=y.copy(); cleaned_bilinear=y.copy()
                for j,k in np.argwhere(mask&pulse):
                    for out,fn in ((knot,surface),(cleaned_bilinear,bilinear_surface)):
                        out[j,k]=block_surface(y,clean,heat.t,lam,j,k,1,fn)[0,0]
            floor=knot  # In these masks both PCHIP policies exclude censored anchors.
            common=np.isfinite(base)&np.isfinite(knot)&np.isfinite(cleaned_bilinear)
            obj={}
            for m, pred in zip(MODELS,(knot,base,cleaned_bilinear,floor)):
                row=score_mask(x,pred,mask,boxes,lam,common)
                row["natural_coverage"]=float(np.sum(np.isfinite(pred)&mask)/mask.sum()) if mask.any() else None
                if label=="impulse":
                    cor=errors(y[mask&common],x[mask&common])[0]
                    others=(~mask)&np.isfinite(y)&(y!=C)
                    if m=="bilinear":
                        row.update(detector_recall=None,additional_flag_fraction=None,detector_status="no_detector",corrupted_mae_w_cm2=cor)
                    else:
                        if cfg not in actual_scores:
                            if wl not in raw_sp: raw_sp[wl]=spatial(c_x,lam,wl)
                            if dtkey not in raw_tm: raw_tm[dtkey]=temporal(c_x,wt)
                            actual_scores[cfg]=flags_from(raw_sp[wl],raw_tm[dtkey],c,x)
                        row.update(detector_recall=float((pulse&mask).sum()/mask.sum()) if mask.any() else None,
                                   additional_flag_fraction=float((pulse&others&~actual_scores[cfg]).sum()/others.sum()),
                                   detector_status="ok" if mask.any() else "empty_injection",corrupted_mae_w_cm2=cor)
                obj[m]=row
            vals[cfg][label]=obj
    return vals

def clipping_retention(x,lam):
    keep=np.isfinite(x)
    a,_=availability(lam,keep&(x!=C),2.)
    b,_=availability(lam,keep,2.)
    def slots(ok): return np.lib.stride_tricks.sliding_window_view(ok=="ok",60).all(axis=1)
    u,v=slots(a),slots(b)
    return dict(n_scheduled_post_warmup=len(u),n_available_clipping_excluded=int(u.sum()),
                n_available_clipping_retained=int(v.sum()),status="ok")

def run(heats,settings=((2.,2.,6.),),noise=False,progress=False,clipping_policy="floor"):
    nominal=(2.,2.,6.)
    settings=sorted(set(settings)|{nominal})
    result=dict(heats={},validation={m:{} for m in (*MODELS,"c3_residual_pchip")})
    streams={cfg:{} for cfg in settings}
    noise_stream={k:{} for k in ("low_noise","medium_noise","high_noise")}
    checks=[]; validation={cfg:{} for cfg in settings}; opt={}; retention={}
    hot_by_group=detect_hot_pixels(heats)
    for h,heat in heats.items():
        x,lam=heat.spectra,heat.lam; clip=x==C; bad=~np.isfinite(x)
        inv_cols=detect_invalid_columns(x); hot_cols=hot_by_group[heat.group]
        sp={}; ts={}
        clean=np.where(clip,np.nan,x)
        for wt,wl,c in settings:
            s=int(np.floor(wt/DT+1e-12))
            if wl not in sp: sp[wl]=spatial(clean,lam,wl)
            if s not in ts: ts[s]=temporal(clean,wt,True)
            streams[wt,wl,c][h]=make_stream(heat,wt,wl,c,scores=(sp[wl],ts[s]),clipping_policy=clipping_policy)
        pulse=flags_from(sp[2.],temporal(clean,2.),6.,x)
        del sp,ts,clean
        knot,floor,segments=retrospective(x,lam,pulse,detailed=True)
        flag=bad|clip|pulse
        sensor_mask=flag|inv_cols[None,:]|hot_cols[None,:]
        hampel_bad=frame_hampel_mask(x,~sensor_mask,win_len=15,mad_thresh=3.)
        tn=np.linspace(0,heat.t[-1],161); ln=np.linspace(lam[0],lam[-1],257)
        surf=residual_pchip_surface(heat.t,lam,knot,sensor_mask,hampel_bad,~(inv_cols|hot_cols),tn,ln,rank=6)
        c_recs=[v["solver"] for v in segments if v["solver"] is not None]
        checks.extend([check(h+"_optical_native_anchors",np.max(abs(knot[~flag]-x[~flag])),1e-9,"W/cm^2"),
                       check(h+"_optical_nonnegative",max(0.,-np.min(surf)),1e-9,"W/cm^2"),
                       check(h+"_optical_clipped_lower_bound",float(np.maximum(0,C-knot[clip]).max(initial=0)),1e-8,"W/cm^2"),
                       check(h+"_optical_shoulder_primal",max([v["primal_violation"] for v in c_recs],default=0.),1e-8),
                       check(h+"_optical_shoulder_stationarity",max([v["stationarity_residual"] for v in c_recs],default=0.),1e-8)])
        changes=np.isfinite(x[:-1])&np.isfinite(x[1:])&(x[1:]==x[:-1])
        co=np.isfinite(x[:,:-1])&np.isfinite(x[:,1:])
        result["heats"][h]=dict(grid_group=heat.group,n_samples=len(x),n_channels=len(lam),native_lambda_nm=lam,
            surface=dict(time_s=tn,lambda_nm=ln,intensity_w_cm2=surf),flagged_count=int(flag.sum()),
            flagged_fraction=float(flag.mean()),pulse_count=int(pulse.sum()),clipped_count=int(clip.sum()),
            unavailable_count=int(bad.sum()),clipped_fraction=float(clip.sum()/(~bad).sum()),
            pulse_fraction=float(pulse.sum()/(~bad).sum()),pulse_coordinates=np.argwhere(pulse)+1,
            clipped_coordinates=np.argwhere(clip)+1,clipping_segments=segments,ceiling_code=C,
            above_ceiling_count=int(np.sum(x>C)),max_value_w_cm2=float(np.nanmax(x)),
            ceiling_max_runs_time=[run_length(a) for a in clip.T],ceiling_max_runs_wavelength=[run_length(a) for a in clip],
            max_value_tie_count=int(np.sum(x==np.nanmax(x))),adjacent_duplicate_count=int(np.sum(co.any(axis=0)&np.all(~co|(x[:,:-1]==x[:,1:]),axis=0))),
            layer1_invalid_col_count=int(inv_cols.sum()),layer1_hot_col_nm=[float(w) for w in lam[hot_cols]],
            layer3_hampel_bad_frame_count=int(hampel_bad.sum()),
            channel_max_equal_runs=[1+run_length(a) for a in changes.T],causal=streams[nominal][h][0])
        if h=="h06":
            clip_counts=clip.sum(axis=1)
            sat_order=[int(i) for i in np.argsort(-clip_counts,kind="stable") if clip_counts[i]>0]
            sat_picks=[]
            for idx in sat_order:
                if all(abs(idx-p)>=50 for p in sat_picks):
                    sat_picks.append(idx)
                    if len(sat_picks)==2: break
            base_picks=[120,300,460,960,1120,1260]
            r_idx=sorted(set(sat_picks)|{b for b in base_picks if all(abs(b-p)>=40 for p in sat_picks)})
            result["heats"][h]["ridgeline_slices"]=dict(
                row_indices=[int(i) for i in r_idx],
                time_s=[float(heat.t[i]) for i in r_idx],
                clipped_channels=[int(clip[i].sum()) for i in r_idx],
                lambda_nm=lam,
                intensity_w_cm2=knot[r_idx],
            )
        del knot,floor
        sv=synthetic_selection(x,lam)
        opt[h]={f"peak_{cap:.2f}_span_{span:d}":synthetic_scores(x,lam,sv,cap,span)
                for cap,span in ((1.25,8),(1.1,8),(1.25,4),(1.25,12))}
        scores=compare_masks(heat,settings)
        for cfg in settings:
            validation[cfg][h]=scores[cfg]
        for m in MODELS:
            result["validation"][m][h]={k:v[m] for k,v in scores[nominal].items()}
            if m in opt[h]["peak_1.25_span_8"]:
                result["validation"][m][h]["synthetic_censor"]=opt[h]["peak_1.25_span_8"][m]
        c3_val={}
        for k_side in (4,8):
            bmask,boxes=block_mask(x,heat.number,k_side)
            ym=np.where(bmask,np.nan,x)
            sp_m,tm_m=directional(ym,lam,2.,2.)
            pm_m=flags_from(sp_m,tm_m,6.,ym)
            km_m,_,_=retrospective(ym,lam,pm_m,detailed=False)
            sm_m=(~np.isfinite(ym))|(ym==C)|pm_m|inv_cols[None,:]|hot_cols[None,:]
            hb_m=frame_hampel_mask(ym,~sm_m,win_len=15,mad_thresh=3.)
            pred_c3=residual_pchip_surface(heat.t,lam,km_m,sm_m,hb_m,~(inv_cols|hot_cols),heat.t,lam,rank=6)
            common_m=np.isfinite(x)&(x!=C)&np.isfinite(pred_c3)
            c3_val[f"block_{k_side}"]=score_mask(x,pred_c3,bmask,boxes,lam,common_m)
        result["validation"]["c3_residual_pchip"][h]=c3_val
        retention[h]=clipping_retention(x,lam)
        if noise:
            noise_stream["low_noise"][h]=streams[nominal][h]
            rng=np.random.Generator(np.random.PCG64(4026+heat.number))
            draw=rng.standard_normal(x.shape)*np.maximum(1,np.nanmedian(x,axis=1))[:,None]
            for a,name in (.05,"medium_noise"),(.10,"high_noise"):
                y=np.maximum(0,x+a*draw)
                if not np.any(x>C): y=np.minimum(C,y)
                y[clip]=C
                if name=="high_noise":
                    k=np.searchsorted(heat.t,heat.t[-1]/2,side="left")
                    y[k:k+20]=np.nan
                noise_stream[name][h]=make_stream(heat,x=y,clipping_policy=clipping_policy)
        if progress:
            print(f"Task 1 {h}: pulse {pulse.sum()}, ceiling {clip.sum()}",flush=True)
    return result,checks,streams,validation,noise_stream,opt,retention

def self_test():
    checks=[]
    t=np.arange(26)*DT; lam=np.linspace(339.39,1027.963,2047)
    x=10+.3*t[:,None]+.01*(lam[None,:]-lam[0])
    tx=t[:-1]+.25; l=(lam[1:]+lam[:-1])/2
    expected=10+.3*tx[:,None]+.01*(l[None,:]-lam[0])
    checks.append(check("spectral_affine",np.max(abs(surface(t,lam,x,tx,l)-expected)),1e-9))
    checks.append(check("spectral_bilinear_affine",np.max(abs(bilinear_surface(t,lam,x,tx,l)-expected)),1e-9))
    original=x.copy(); coupled=original+.004*t[:,None]*(lam[None,:]-lam[0])
    for side in (4,8):
        j,k=8,30; sl=np.s_[j:j+side,k:k+side]
        valid=np.ones(x.shape,bool); valid[sl]=False
        blocked=x.copy(); blocked[sl]=1e9
        for fn in (surface,bilinear_surface):
            fitted=block_surface(blocked,valid,t,lam,j,k,side,fn)
            checks.append(check(f"{fn.__name__}_block_{side}_affine_and_hidden_value_invariance",
                                np.max(abs(fitted-original[sl])),1e-9))
            fitted=block_surface(coupled,valid,t,lam,j,k,side,fn)
            checks.append(check(f"{fn.__name__}_block_{side}_time_wavelength_interaction",
                                np.max(abs(fitted-coupled[sl])),1e-9))
    x=np.full_like(x,10.); x[:,300]=120.; x[12,200]=700.
    x[14:20,500:900]=C
    sp,tm=directional(x,lam,2.,2.)
    flags=flags_from(sp,tm,6.,x); reconstructed,floor,spans=retrospective(x,lam,flags,detailed=True)
    checks.extend([check("spectral_persistent_line",int(flags[:,300].any()),0),
                   check("spectral_pulse_fixture",abs(reconstructed[12,200]-10.),1e-9),
                   check("spectral_wide_censor_floor",np.max(abs(reconstructed[14:20,500:900]-C)),1e-9),
                   check("spectral_wide_censor_reason",int(any(a["status"]!="wide_clipping_span" for a in spans)),0)])
    a,u=causal_stream(x,lam,2.,np.zeros_like(x,bool))
    b=x.copy(); b[16,500:900]=np.nan
    bc,v=causal_stream(b,lam,2.,np.zeros_like(x,bool))
    checks.extend([check("spectral_censored_plateau_in_support",int(not a["available_by_row"][16]),0),
                   check("spectral_real_gap_rejected",int(bc["status_by_row"][16]!="spectral_gap"),0),
                   check("spectral_no_future_support",np.max(abs(u[:16]-v[:16])),1e-9)])
    sp,tm=directional(x,lam,2.,2.,True)
    c=x.copy(); c[19:]*=2
    k,z=causal_stream(x,lam,2.,flags_from(sp,tm,6.,x))
    a0,b0=directional(c,lam,2.,2.,True)
    _,z2=causal_stream(c,lam,2.,flags_from(a0,b0,6.,c))
    checks.append(check("spectral_causal_prefix_invariance",np.nanmax(abs(z[:19]-z2[:19])),1e-9))
    l=np.arange(-2.75,2.9,.5)
    y=C*(1.069-.07*l*l)
    seg=np.flatnonzero(y>C)
    obs=np.minimum(y,C); a,b=seg[0],seg[-1]+1
    v,s,d=shoulder(l,obs,obs!=C,a,b,C)
    checks.append(check("spectral_narrow_censor_known_peak",int(s!="shape_supported" or np.min(v)<C),0))
    clip=np.zeros(len(l),bool)
    f,s,_=shoulder(l,obs,clip,a,b,C)
    checks.append(check("spectral_missing_shoulder_floor",np.max(abs(f-C))+int(s!="missing_shoulders"),1e-9))
    xd=np.full((30,20),10.); xd[:,0]=xd[:,1]; xd[15,:]=100.
    checks.append(check("spectral_layer1_dup_cols",int(detect_invalid_columns(xd)[:2].sum()<2),0))
    checks.append(check("spectral_layer3_hampel_frame",int(not frame_hampel_mask(xd,np.ones_like(xd,bool))[15]),0))
    return checks

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    init_seeds()
    checks=self_test()
    if not args.self_test:
        _,actual,*_=run(load_heats(),progress=True)
        checks+=actual
    for item in checks:
        if item["status"]!="pass":
            print(item)
    assert all(x["status"]=="pass" for x in checks)
    print(f"Task 1 checks passed: {len(checks)}")
