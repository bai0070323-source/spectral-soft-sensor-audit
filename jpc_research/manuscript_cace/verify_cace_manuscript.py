import csv
import hashlib
from collections import defaultdict
import json
import re
from pathlib import Path
from statistics import mean

P=Path(__file__).resolve().parent
F=P/'figures'
R=P.parent/'results'

def load(p): return json.loads(p.read_text(encoding='utf8'))
def rows(p):
    with p.open(encoding='utf8',newline='') as f: return list(csv.DictReader(f))

def main():
    s=(P/'manuscript_cace.tex').read_text(encoding='utf8')
    bib=(P/'references.bib').read_text(encoding='utf8')
    keys=re.findall(r'@\w+\{([^,]+),',bib)
    assert len(keys)==len(set(keys))
    assert set(sum((x.split(',') for x in re.findall(r'\\cite\{([^}]+)\}',s)),[]))<=set(keys)
    bullets=(P/'highlights.txt').read_text(encoding='utf8').splitlines()
    assert 3<=len(bullets)<=5 and all(b.startswith('- ') and len(b)<=85 for b in bullets)
    packaged=(P.parents[1]/'SHA256SUMS.txt').is_file()
    if not packaged:
        log=(P/'build/manuscript_cace.log').read_text(encoding='utf8',errors='replace')
        text=(P/'build/text.txt').read_text(encoding='utf8').replace('−','-')
        assert not re.search(r'undefined|^!|Overfull',log,re.M|re.I)
        assert '??' not in text and not re.search(r'(timing|ladder|sensitivity|inferred)\.\.',text)
        assert not re.search(r'\b(?:Task [123]|V3 gating|Smith|m3/s)\b',s,re.I)
        for x in '-0.096 -1.768 5.220 2.795 3.085 1.888 1.160 1.269 12,399 100,250 1,764 1.105 0.177 1.170 0.214 -0.079 -0.075 0.813 3.360 1.285 3.466 0.709 0.124 0.091 -0.071'.split():
            assert x in text,x
    nums=load(F/'verified_numbers.json')
    step2=load(R/'direction_a_step2/summary.json')['results']['fixed30_all10']
    st3=load(R/'direction_a_step3/summary.json'); traps=load(R/'direction_a_step3_traps/summary.json')
    gate=list(rows(R/'direction_a_step5_indpensim/gate_summary.csv')); schema=load(R/'direction_a_step5_indpensim/schema_audit.json'); gm=load(R/'direction_a_step5_indpensim/gate_metadata.json')
    oxy=rows(P.parents[1]/'results/audit_raw_oxygen_balance.csv')
    assert [r[1:] for r in nums['bench']]==[[len(oxy),schema['batch_ids'][:90][-1]], [step2['CO']['matched_rows'],gm['coverage']['P_dense/grouped/0']['rows']],['--',gm['coverage']['P_offline/grouped/0']['rows']],[2047,schema['raman']['count']]]
    model_keys=dict(zip(['Persistence','Heuristic envelope','Oxygen spline','Oxygen spline + OES','Oxygen HGB','Oxygen HGB + OES','ARX','ARX + OES','5 s aged ARX','5 s aged ARX + OES'],['persistence','phase_template','oxygen_spline','oxygen_spline_oes','oxygen_hgb','oxygen_hgb_oes','arx','arx_oes','arx_5s','arx_5s_oes']))
    assert {r[0] for r in nums['ladder']}==set(model_keys)
    for name,a,b in nums['ladder']: assert [a,b]==[step2[g]['mae'][model_keys[name]] for g in ('CO','CO2')]
    for label,*vs in nums['traps']:
        g,f=label.split(' / '); g='CO2' if g!='CO' else g; f=f.lower()
        d=st3['results'][g]; k='hgb_o2_oes_minus_hgb_o2' if f=='hgb' else 'arx_oes_a10_minus_arx_a10'
        get=lambda q:q['paired_oes_minus_base'][k]['mean']
        cover=traps['coverage_by_gas'][g]['late20_drop_offline'][f]; tune=traps['tuning'][g][f]
        assert vs==[get(d['loho']),mean(get(d['random_frame_10fold'][s]) for s in ('2026','2027','2028')),*[cover[k] for k in ('unmatched_delta','matched_delta','fallback_policy_delta')],*[tune[k]['delta'] for k in ('nested','test_oracle_both_arms','test_oracle_fusion_only')]]
    infer=rows(R/'direction_a_step4/inference_sim.csv')
    for scale,dgp,m,d,n,v in nums['sim']:
        r,=[x for x in infer if (x['species'],x['dgp'],x['method'],float(x['effect_d']),int(x['n_heats']))==('CO' if scale=='CO' else 'CO2','campaign_clustered_null' if dgp=='Clustered' else 'independent_heat_location',{'Paired $t$':'paired_t','Signed rank':'signed_rank','Frame-IID $t$':'frame_iid_t'}[m],d,n)]
        assert v==float(r['rejection_rate'])
    assert len(nums['gate'])==24
    for target,tier,f,rep,*vs in nums['gate']:
        matches=[x for x in gate if (x['target'],x['tier'],x['family'],x['representation'])==('P_dense' if target.startswith('Dense') else 'P_offline','arx_lag4h' if tier=='history' else tier,f.lower(),'bands32' if rep=='Bands' else 'snv_sg_pca20')]
        g,=[x for x in matches if x['split']=='grouped']; assert len(matches)==4
        assert vs==[*[float(g[c]) for c in ('base_mae','raman_mae','mean_delta')],100*float(g['mean_delta'])/float(g['base_mae']),mean(float(x['mean_delta']) for x in matches if x['split']=='random')]
    ap=R/'direction_a_step5_indpensim_audits'
    fields=('target','split','tier','family','representation','lag_h')
    groups={'recipe':range(1,31),'operator':range(31,61),'no_raman_ctrl':range(1,61),'apc_raman_ctrl':range(61,91),'all':range(1,91)}
    a1=rows(ap/'audit_a1_regime_breakdown.csv'); a2=rows(ap/'audit_a2_no_raman60_summary.csv'); a3=rows(ap/'audit_a3_no_fpaa90_summary.csv'); lag=rows(ap/'audit_b_lag_sensitivity.csv')
    original=[dict(r,lag_h='4' if r['tier']=='arx_lag4h' else '0') for r in rows(R/'direction_a_step5_indpensim/gate_batch.csv') if r['split']=='grouped']
    for summ,raw in ((a1,original),(a2,rows(ap/'audit_a2_no_raman60_batch.csv')),(a3,rows(ap/'audit_a3_no_fpaa90_batch.csv')),(lag,rows(ap/'audit_b_lag_batch.csv'))):
        index=defaultdict(list)
        for r in raw: index[tuple(r[k] for k in fields)].append(r)
        for r in summ:
            rr=[x for x in index[tuple(r[k] for k in fields)] if int(x['batch']) in groups[r['regime']]]
            b=mean(float(x['base_mae']) for x in rr); f=mean(float(x['raman_mae']) for x in rr)
            assert [float(r[k]) for k in ('base_mae','raman_mae','delta','relative_pct')]==[b,f,f-b,100*(f-b)/b]
            assert len(rr)==int(r['n_batches']) and sum(int(x['n']) for x in rr)==int(r['n_rows'])
    assert len(nums['audits'])==18
    for label,target,setting,*values in nums['audits']:
        source={'A1: frozen fits':a1,'A2: 1--60 refit':a2,'A3: no Fpaa':a3,'B: lag sweep':lag}[label]
        cand=[r for r in source if r['target']==('P_dense' if target=='Dense' else 'P_offline') and r['family']=='hgb' and r['representation']=='bands32']
        if label.startswith('B'): cand=[r for r in cand if r['lag_h']+' h'==setting]
        else:
            tier, value=setting.split(' / '); cand=[r for r in cand if r['tier']==('arx_lag4h' if tier=='history' else tier)]
            cand=[r for r in cand if (r['split']==value if label.startswith('A2') else r['regime']=={'1--60':'no_raman_ctrl','61--90':'apc_raman_ctrl'}[value])]
        r,=cand
        assert values==[float(r[k]) for k in ('base_mae','raman_mae','delta','relative_pct')]
    for name,rs in nums.items():
        fragment=(F/(name+'.tex')).read_text(encoding='utf8').splitlines()
        assert len(fragment)==len(rs)
        for line,row in zip(fragment,rs):
            cells=line.removesuffix(r' \\').split(' & ')
            assert cells==[(f'{v:+.1f}' if (name,i) in {('gate',7),('audits',6)} else f'{v:.3f}') if isinstance(v,float) else f'{v:,}' if name=='bench' and isinstance(v,int) else str(v) for i,v in enumerate(row)]
    for name in ('fig1_audit_framework','fig2_bof_traps','fig3_bof_spec_curve','fig4_step4_calibration','fig5_indpensim_contrast','fig6_indpensim_audits','graphical_abstract'):
        assert (F/(name+'.pdf')).read_bytes().startswith(b'%PDF-')
    assert (F/'graphical_abstract.png').read_bytes().startswith(b'\x89PNG')
    pkg=P.parents[1] if packaged else P/'reproducibility_package'
    if not packaged:
        assert (P/'manuscript_cace.pdf').read_bytes().startswith(b'%PDF-')
        assert len(list((P/'build/pages').glob('page-*.png')))==len([x for x in text.split('\f') if x.strip()])
        assert all(token in text for token in ('32.7%', '29.2%', '67,270', '1,182', '91,250', '1,584', '65.2%', '54.1%'))
    files=[P/'manuscript_cace.tex',P/'references.bib',P/'highlights.txt',pkg/'README.md']
    if not packaged:
        files.extend(P/n for n in ('build/text.txt','cover_letter_cace.txt','cover_letter_chemolab.txt'))
    for path in files:
        assert not re.search(r'\b(?:AP' r'MCM\w*|Con' r'test|Compe' r'tition|Pro' r'blem\s+B)\b',path.read_text(encoding='utf8'),re.I),path.name
    manifest=load(pkg/'data/bof/BOF_INPUT_MANIFEST.json')['files']
    expected=load(pkg/'jpc_research/manuscript_ist/reproducibility_ist/results/reference_inputs.json')['input_sha256']
    assert len(manifest)==10 and {v['filename']:v['sha256'] for v in manifest}==expected
    entries={n:h for h,n in (l.split('  ',1) for l in (pkg/'SHA256SUMS.txt').read_text().splitlines())}
    actual={x.relative_to(pkg).as_posix() for x in pkg.rglob('*') if x.is_file() and x.name!='SHA256SUMS.txt' and '.git' not in x.relative_to(pkg).parts}
    assert set(entries)==actual
    for n,h in entries.items():
        x=pkg/n; assert x.suffix.lower() not in ('.xlsb','.npz') and x.name!='100_Batches_IndPenSim_V3.csv'
        assert hashlib.sha256(x.read_bytes()).hexdigest()==h,n
    print('PASS: numeric tables, cited references, highlights, figures and compiled manuscript.')

if __name__=='__main__': main()
