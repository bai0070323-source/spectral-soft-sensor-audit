import csv,json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
R=HERE.parent/'results'
F=HERE/'figures'
F.mkdir(exist_ok=True)
def read(d,n='summary.json'): return json.loads((R/d/n).read_text(encoding='utf8'))
def tab(d,n):
    with (R/d/n).open(encoding='utf8',newline='') as f: return list(csv.DictReader(f))
S2=read('direction_a_step2')['results']['fixed30_all10']; S3=read('direction_a_step3')['results']; T=read('direction_a_step3_traps'); D4='direction_a_step4'; D5='direction_a_step5_indpensim'
sp=tab(D4,'spec_summary.csv'); learn=tab(D4,'learning_sim.csv'); infer=tab(D4,'inference_sim.csv'); gate=tab(D5,'gate_summary.csv'); A=read(D5,'schema_audit.json'); M=read(D5,'gate_metadata.json'); only=tab(D5,'gate_raman_only.csv')
with (HERE.parents[1]/'results/audit_raw_oxygen_balance.csv').open(newline='') as f: oxy=list(csv.DictReader(f))
gases=('CO','CO2'); families=('hgb','arx'); labels=['CO / HGB','CO / ARX','CO₂ / HGB','CO₂ / ARX']; colors=['#0072B2','#D55E00','#009E73','#CC79A7']
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name,png=False):
    fig.savefig(F/(name+'.pdf')); 
    if png: fig.savefig(F/(name+'.png'),dpi=200)
    plt.close(fig)
def blank(ax): ax.set_axis_off()
def diagram(abstract):
    fig,ax=plt.subplots(figsize=(10.6,4.35),facecolor='white')
    fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.98)
    ax.set(xlim=(0,100),ylim=(0,42)); ax.set_axis_off()
    gray='#EBEBEB'; ink='#222222'; white='#FFFFFF'
    checks=[]
    def rect(x0,x1,y0,y1,fill='none',ls='-',lw=1.1):
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fc=fill,ec=ink,ls=ls,lw=lw))
    def label(x,y,text,pt=8,bold=False,italic=False):
        return ax.text(x,y,text,ha='center',va='center',fontsize=pt,fontfamily='DejaVu Serif',
                       color=ink,weight='bold' if bold else 'normal',style='italic' if italic else 'normal')
    def card(x0,x1,y0,y1,title,body,fill=white,ls='-',pt=8,title_pt=9.2):
        rect(x0,x1,y0,y1,fill,ls,.9 if ls!='-' else 1.1)
        rows=[title,*body] if title else body
        for k,line in enumerate(rows):
            t=label((x0+x1)/2,y1-(y1-y0)*(k+1)/(len(rows)+1),line,
                    title_pt if title and k==0 else pt,bool(title and k==0))
            checks.append((t,(x0,x1,y0,y1)))
    def seg(a,b,ls='-'):
        ax.plot([a[0],b[0]],[a[1],b[1]],color=ink,lw=1,ls=ls,zorder=1)
    def arrow(a,b,ls='-'):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,color=ink,
                                    linewidth=1,linestyle=ls,shrinkA=0,shrinkB=0,zorder=2))
    def bus(src,dst):
        mid=(src[0][0]+dst[0][0])/2
        ys=[y for _,y in src+dst]; seg((mid,min(ys)),(mid,max(ys)))
        for x,y in src: seg((x,y),(mid,y))
        for x,y in dst: arrow((mid,y),(x,y))
    for x0,x1,title in [(1.5,18.5,'1. Data & timing audit'),(22,40.5,'2. Baseline info tiers'),
                         (44,62,'3. Paired model arms'),(65.5,83,'4. Protocol diagnostics')]:
        rect(x0,x1,10.5,37.5,ls='--'); label((x0+x1)/2,39.2,title,10.5,italic=True)
    card(2.3,17.7,25,35.8,'BOF archive',['10 heats / 0.5 s / 2,047 ch','Archive units / 15, 30, 45 s'])
    card(2.3,17.7,12.2,23,'IndPenSim V3 (sim.)',['90 batches / 0.2 h / 2,200 ch','Dense P and sparse assays'])
    card(22.8,39.7,28.8,36,'Process baselines',['Progression and telemetry',r'O$_2$ spline / HGB; 22 + 5 vars'],gray)
    card(22.8,39.7,20.4,27.4,'+ Target history',['BOF: ARX (0 s / 5 s aged)','IndPenSim: delayed assays (L)'])
    card(22.8,39.7,11.8,19,'Spectral pipelines',['BOF: 16-D / 32-D OES','IndPenSim: 32 bands / PCA'])
    card(44.8,61.2,28.8,36,'Baseline arm (a = 0)',['Same learner and tuning','Ridge / HGB; no spectra'],gray)
    card(44.8,61.2,20.4,27.4,'Augmented arm (a = 1)',['Baseline + spectra','Train-only preprocessing'])
    card(44.8,61.2,11.8,19,'Split contrast',['Whole-group holdout','vs. 3-seed random frames'])
    rect(66.3,82.2,20.2,36); label(74.25,34.6,'Sensitivity & stress',9.2,bold=True)
    card(66.8,74.0,27.0,32.8,'',['48-spec grid','score-9 (h05)'],gray,'--',7.4)
    card(74.5,81.7,27.0,32.8,'',['20% late loss','match / fallback'],ls='--',pt=7.4)
    card(66.8,74.0,21.0,26.5,'',['APC checks','1–60 / no Fpaa'],ls='--',pt=7.4)
    card(74.5,81.7,21.0,26.5,'',['Lag sweep L','1, 4, 8, 12, 24 h'],ls='--',pt=7.4)
    card(66.3,82.2,11.8,18.8,'Simulation calibration',[r'Learning (FP off/on, $\theta$)','Paired t, Walsh, frame-IID'])
    card(86.2,98.8,13.5,35,'Paired audit',[r'$\Delta\mathrm{MAE}=R_1-R_0$',
         r'$\Delta_{\rm rand}-\Delta_{\rm group}$',r'$=B_0-B_1$',
         r'BOF: $-1.672$',r'IndPenSim: $+0.370$','(case-specific units)'],gray)
    card(86.2,98.8,1.8,8.8,'Reporting',[r'Abs. & rel. $\Delta$MAE','Support & uncertainty'],ls='--',pt=7.4)
    card(1.5,18.5,1.8,8.8,'Target & lag support',[r'Common rows $I_i$',r'Assay rule $t_k+L\leq t$'])
    bus([(17.7,30.4),(17.7,17.6)],[(22.8,32.4),(22.8,23.9),(22.8,15.4)])
    bus([(39.7,32.4),(39.7,23.9),(39.7,15.4)],[(44.8,32.4),(44.8,23.9),(44.8,15.4)])
    bus([(61.2,32.4),(61.2,23.9),(61.2,15.4)],[(66.3,28.1),(66.3,15.3)])
    bus([(82.2,28.1),(82.2,15.3)],[(86.2,24.2)])
    arrow((18.5,5.3),(86.2,5.3),'--'); seg((84.6,5.3),(84.6,16.5),'--')
    arrow((84.6,16.5),(86.2,16.5),'--')
    label(51.8,7.0,r'Identical scoring rows $I_i$, prediction-time inputs, and batch-level aggregation (no frame-IID p-values)',8,italic=True)
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    for t,(x0,x1,y0,y1) in checks:
        box=t.get_window_extent(renderer).transformed(ax.transData.inverted())
        if box.width>x1-x0-.55:
            t.set_fontsize(t.get_fontsize()*(x1-x0-.65)/box.width)
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    for t,(x0,x1,y0,y1) in checks:
        box=t.get_window_extent(renderer).transformed(ax.transData.inverted())
        assert box.x0>x0 and box.x1<x1 and box.y0>y0 and box.y1<y1, t.get_text()
    name='graphical_abstract' if abstract else 'fig1_audit_framework'
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.06,facecolor='white')
    if abstract: fig.savefig(F/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.06,facecolor='white')
    plt.close(fig)


def delta(g,f):
    key={'hgb':'hgb_o2_oes_minus_hgb_o2','arx':'arx_oes_a10_minus_arx_a10'}[f]; z=S3[g]; get=lambda x:x['paired_oes_minus_base'][key]['mean']
    return get(z['loho']),mean(map(get,z['random_frame_10fold'].values()))

splits=[delta(g,f) for g in gases for f in families]; cov=[[T['coverage_by_gas'][g]['late20_drop_offline'][f][k] for k in ('unmatched_delta','matched_delta','fallback_policy_delta')] for g in gases for f in families]; tuning=[[T['tuning'][g][f][k]['delta'] for k in ('nested','test_oracle_both_arms','test_oracle_fusion_only')] for g in gases for f in families]

def bars(ax,data,names,title):
    a=np.asarray(data); x=np.arange(len(a))
    for j,n in enumerate(names): ax.bar(x+(j-(len(names)-1)/2)*.23,a[:,j],.22,label=n,color=colors[j])
    ax.set_xticks(x,labels,rotation=36,ha='right'); ax.axhline(0,color='.3',lw=.7); ax.set_title(title,loc='left'); ax.legend(fontsize=8)

def pick(rows,**kwargs): return [r for r in rows if all(r[k]==str(v) for k,v in kwargs.items())]


AUD='direction_a_step5_indpensim_audits'
a1,a2,a3,lag=[tab(AUD,f) for f in ('audit_a1_regime_breakdown.csv','audit_a2_no_raman60_summary.csv','audit_a3_no_fpaa90_summary.csv','audit_b_lag_sensitivity.csv')]

def audit_figure():
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.4,3.25),layout='constrained')
    for j,(src,label) in enumerate(((gate,'All 90'),(a2,'1–60 refit'),(a3,'90 without Fpaa'))):
        vals=[]
        for target in ('P_dense','P_offline'):
            for tier in ('process','arx_lag4h'):
                k=dict(target=target,tier=tier,family='hgb',representation='bands32',split='grouped')
                if j: k['regime']='all'
                r,=pick(src,**k); vals.append(float(r['delta' if j else 'mean_delta']))
        ax.bar(np.arange(4)+(j-1)*.24,vals,.23,label=label,color=colors[j])
    ax.set_xticks(range(4),['Dense\nprocess','Dense\nhistory','Sparse\nprocess','Sparse\nhistory']); ax.set(title='(a) Control-policy audit (HGB / bands)',ylabel='Grouped ΔMAE (g/L)',ylim=(-1.3,.35)); ax.legend(fontsize=8,loc='upper center',ncol=2)
    for j,(target,fam) in enumerate((a,b) for a in ('P_dense','P_offline') for b in ('hgb','ridge')):
        rr=sorted(pick(lag,target=target,family=fam,representation='bands32'),key=lambda r:int(r['lag_h'])); bx.plot([int(r['lag_h']) for r in rr],[float(r['delta']) for r in rr],'-o',ms=3,color=colors[j],label=('Dense' if target=='P_dense' else 'Sparse')+' '+('HGB' if fam=='hgb' else 'Ridge'))
    bx.set(title='(b) Assay availability lag (bands)',xlabel='Assumed delay (h)',ylabel='Grouped ΔMAE (g/L)',xticks=[1,4,8,12,24],ylim=(-.38,.15)); bx.legend(fontsize=8,ncol=2,loc='upper center')
    for axis in (ax,bx): axis.axhline(0,color='.35',lw=.7)
    save(fig,'fig6_indpensim_audits')

def audit_table():
    out=[]
    for name,src,filters in [('A1: frozen fits',a1,dict(tier='process')),('A2: 1–60 refit',a2,dict(target='P_dense')),('A3: no Fpaa',a3,dict(target='P_dense',tier='process')),('B: lag sweep',lag,{})]:
        for r in pick(src,family='hgb',representation='bands32',**filters):
            if name.startswith('A1') and (r['target']!='P_dense' or r['regime'] not in ('no_raman_ctrl','apc_raman_ctrl')): continue
            if name.startswith('A2') and r['tier']=='progress': continue
            if name.startswith('A3') and r['regime']=='all': continue
            group={'no_raman_ctrl':'1--60','apc_raman_ctrl':'61--90','all':'All'}[r['regime']]; context=(r['lag_h']+' h') if name.startswith('B') else r['tier'].replace('arx_lag4h','history')+' / '+(r['split'] if name.startswith('A2') else group)
            out.append((name.replace('–','--'),'Dense' if r['target']=='P_dense' else 'Sparse',context,*[float(r[k]) for k in ('base_mae','raman_mae','delta','relative_pct')]))
    return out

def main():
    diagram(False); diagram(True); audit_figure()
    fig,axes=plt.subplots(1,3,figsize=(7.4,3.65),layout='constrained')
    for ax,d,n,t in zip(axes,[splits,cov,tuning],[['Whole heat','Random frames'],['Unmatched (invalid)','Matched','Fallback'],['Nested','Both-arm oracle','Fusion-only oracle']],['(a) Split','(b) Synthetic late loss','(c) Tuning']): bars(ax,d,n,t)
    axes[0].set_ylabel('ΔMAE (archive-reported units)'); save(fig,'fig2_bof_traps')
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.35),sharey=True,layout='constrained')
    for ax,g in zip(axes,gases):
        rs=sorted(pick(sp,species=g),key=lambda r:(r['family'],int(r['horizon_s']),r['oes_spec'])); x=np.arange(24)
        for key,c,name,m in [('mean_delta',colors[0],'All 10','o'),('reg9_score_only_mean_delta',colors[1],'Score 9 only','x')]: ax.scatter(x,[float(r[key]) for r in rs],c=c,label=name,marker=m,s=22)
        ax.axhline(0,color='.3',lw=.7); ax.set_xticks([2.5,8.5,14.5,20.5],['ARX 0 s','ARX 5 s','O₂ HGB','O₂ spline'],rotation=25); ax.set_title(r'CO$_2$' if g=='CO2' else g); ax.legend(fontsize=8); ax.set_xlabel('15, 30, 45 s; two representations per offset')
    axes[0].set_ylabel('ΔMAE (archive-reported units)'); save(fig,'fig3_bof_spec_curve')
    fig,axes=plt.subplots(2,2,figsize=(7.4,6),layout='constrained'); ax=axes[0,0]
    for j,(split,fp) in enumerate((s,f) for s in ('loho','random_frame_10fold') for f in ('off','on')):
        for n,sty in [(10,':'),(50,'-'),(100,'--')]:
            rr=pick(learn,split=split,fingerprint=fp,n_heats=n); ax.errorbar([float(r['theta']) for r in rr],[float(r['mean_delta']) for r in rr],yerr=[float(r['mcse_delta']) for r in rr],ls=sty,color=colors[j],label=('Whole' if split=='loho' else 'Random')+f', FP {fp}' if n==50 else None)
    ax.axhline(0,color='.5'); ax.legend(fontsize=8,ncol=2,loc='upper right'); ax.set(ylim=(-.55,.78),xlabel=r'Injected coefficient $\theta$',ylabel='ΔMAE (synthetic units)',title='(a) Learning: n = 10 (:), 50 (solid), 100 (--)')
    for ax,g,d,title in zip([axes[0,1],axes[1,0],axes[1,1]],['CO','CO','CO2'],[0.,.2,.2],['(b) CO scale: null','(c) CO scale: d = 0.2','(d) CO₂ scale: d = 0.2']):
        for j,method in enumerate(('paired_t','signed_rank','frame_iid_t')):
            rr=pick(infer,species=g,method=method,effect_d=d,dgp='independent_heat_location'); ax.errorbar([int(r['n_heats']) for r in rr],[float(r['rejection_rate']) for r in rr],yerr=[float(r['rejection_mcse']) for r in rr],marker='o',ms=3,color=colors[j],label=['Paired t','Signed rank','Frame-IID (invalid)'][j]);
            rr=pick(infer,species=g,method=method,effect_d=d,dgp='campaign_clustered_null');
            if rr: ax.scatter([int(r['n_heats']) for r in rr],[float(r['rejection_rate']) for r in rr],marker='x',color=colors[j])
        ax.axhline(.05,color='.5',lw=.7,ls=':'); ax.set(xlabel='Heats',ylabel='Rejection frequency',title=title,ylim=(-.04,1.06));
        if d==0:
            handles,names=ax.get_legend_handles_labels(); ax.legend(handles+[Line2D([],[],color='.25',marker='x',ls='')],names+['Clustered null'],fontsize=8)
    save(fig,'fig4_step4_calibration')
    fig,axes=plt.subplots(2,2,figsize=(7.4,5.05),layout='constrained'); tiers=['progress','process','arx_lag4h']
    for ax,target in zip(axes[0],('P_dense','P_offline')):
        for j,(fam,rep) in enumerate((a,b) for a in ('ridge','hgb') for b in ('bands32','snv_sg_pca20')):
            rr=[pick(gate,target=target,split='grouped',tier=t,family=fam,representation=rep)[0] for t in tiers]; ax.plot(range(3),[float(r['mean_delta']) for r in rr],'-o',ms=3,color=colors[j],label=('Ridge' if fam=='ridge' else 'HGB')+' / '+('bands' if rep=='bands32' else 'SNV-SG-PCA'))
        ax.set_xticks(range(3),['Progress','Process','History']); ax.axhline(0,color='.5'); ax.set_title(r'Dense $P$' if target=='P_dense' else r'Sparse $P_{\mathrm{offline}}$'); ax.set_ylabel('Grouped ΔMAE (g/L)')
    axes[0,0].legend(fontsize=8,loc='upper left')
    ax=axes[1,0]; ax.bar(range(4),[b-a for a,b in splits],color=colors[0]); ax.set_xticks(range(4),labels,rotation=24); ax.axhline(0,color='.4'); ax.set(title='BOF: random minus grouped',ylabel='ΔMAE shift (archive-reported units)')
    ax=axes[1,1]
    for j,target in enumerate(('P_dense','P_offline')):
        for_summary=pick(gate,target=target,split='grouped')
        vals=[]
        for g in for_summary:
            rr=pick(gate,target=target,split='random',tier=g['tier'],family=g['family'],representation=g['representation'])
            assert sorted(v['seed'] for v in rr)==['2026','2027','2028']
            vals.append(mean(float(v['random_minus_grouped']) for v in rr))
        ax.scatter(np.arange(len(vals))+.15*j,vals,color=colors[j],label=(r'Dense $P$' if target=='P_dense' else r'Sparse $P_{\mathrm{offline}}$'),s=18)
    ax.axhline(0,color='.4'); ax.set_xticks([1.5,5.5,9.5],['Progress','Process','History']); ax.legend(fontsize=8); ax.set(title='IndPenSim: random minus grouped',ylabel='ΔMAE shift (g/L)'); save(fig,'fig5_indpensim_contrast')
    tables={}
    tables['ladder']=[(name,*[S2[g]['mae'][k] for g in gases]) for name,k in [('Persistence','persistence'),('Heuristic envelope','phase_template'),('Oxygen spline','oxygen_spline'),('Oxygen spline + OES','oxygen_spline_oes'),('Oxygen HGB','oxygen_hgb'),('Oxygen HGB + OES','oxygen_hgb_oes'),('ARX','arx'),('ARX + OES','arx_oes'),('5 s aged ARX','arx_5s'),('5 s aged ARX + OES','arx_5s_oes')]]
    tables['traps']=[(label,*a,*b,*c) for label,a,b,c in zip(['CO / HGB','CO / ARX',r'CO$_2$ / HGB',r'CO$_2$ / ARX'],splits,cov,tuning)]
    tables['sim']=[(s,tf,d,n,dg,float(pick(infer,species=s,method=tf,effect_d=d,n_heats=n,dgp=dg)[0]['rejection_rate'])) for s,tf,d,n,dg in [('CO','paired_t',0.,10,'independent_heat_location'),('CO','signed_rank',0.,10,'independent_heat_location'),('CO','frame_iid_t',0.,10,'independent_heat_location'),('CO','paired_t',0.,10,'campaign_clustered_null'),('CO','paired_t',.2,50,'independent_heat_location'),('CO2','paired_t',.2,50,'independent_heat_location')]]
    tables['sim']=[(r'CO$_2$' if s=='CO2' else s,'Clustered' if 'clustered' in dg else 'Indep.',{'paired_t':r'Paired $t$','signed_rank':'Signed rank','frame_iid_t':r'Frame-IID $t$'}[f],d,n,r) for s,f,d,n,dg,r in tables['sim']]
    tables['gate']=[(r'Dense $P$' if r['target']=='P_dense' else r'Sparse $P$',r['tier'].replace('arx_lag4h','history'),('Ridge' if r['family']=='ridge' else 'HGB'),'Bands' if r['representation']=='bands32' else 'PCA',*[float(r[k]) for k in ('base_mae','raman_mae','mean_delta')],100*float(r['mean_delta'])/float(r['base_mae']),mean(float(v['mean_delta']) for v in pick(gate,target=r['target'],split='random',tier=r['tier'],family=r['family'],representation=r['representation']))) for r in pick(gate,split='grouped')]
    tables['audits']=audit_table()
    tables['bench']=[('Batch units',len(oxy),M['coverage']['P_dense/grouped/0']['batches']),('Dense scoring rows',12399,M['coverage']['P_dense/grouped/0']['rows']),('Sparse scoring rows','--',M['coverage']['P_offline/grouped/0']['rows']),('Native spectral channels',2047,A['raman']['count'])]
    (F/'verified_numbers.json').write_text(json.dumps(tables,indent=2,allow_nan=False),encoding='utf8')
    for name,rows in tables.items(): (F/(name+'.tex')).write_text(''.join(' & '.join((f'{v:+.1f}' if (name,i) in {('gate',7),('audits',6)} else f'{v:.3f}') if isinstance(v,float) else (f'{v:,}' if name=='bench' and isinstance(v,int) else str(v)) for i,v in enumerate(row))+r' \\'+'\n' for row in rows),encoding='utf8')

if __name__=='__main__': main()
