import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'data/indpensim/extracted/Mendeley_data'
OUT = ROOT / 'jpc_research/results/direction_a_step5_indpensim'


def describe(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return dict(zip(('min', 'median', 'max', 'mean'), map(float, (a.min(), np.median(a), a.max(), a.mean())))) if a.size else None


def run():
    p = SRC / '100_Batches_IndPenSim_V3.csv'
    with p.open('rb') as f:
        raw = next(csv.reader([f.readline().decode('utf-8-sig')]))
        assert len(raw) == 2239 and raw[33:36] == ['1- No Raman spec', ' 1-Raman spec recorded', '2-PAT control(PAT_ref:PAT ref)']
        names = raw[:33] + [','.join(raw[33:36])] + raw[36:]
        assert len(names) == 2237 and names[37:] == list(map(str, range(2400, 200, -1)))
        total = 0
        for i, line in enumerate(f, 2):
            if line.strip():
                if line.count(b',') != 2236:
                    raise ValueError(f'Wrong row width at line {i}')
                total += 1
    print('Width verified:', total, flush=True)
    meta, spectral = [], defaultdict(list)
    mins, maxs = np.full(2200, np.inf), np.full(2200, -np.inf)
    peak_count = 0
    for chunk in pd.read_csv(p, skiprows=1, names=names, chunksize=4000, dtype=np.float64, on_bad_lines='error', low_memory=False):
        a = chunk.iloc[:, :37].to_numpy(copy=True)
        r = chunk.iloc[:, 37:].to_numpy()
        assert not np.isinf(a).any()
        assert np.isfinite(a[:, [0, 35]]).all() and (a[:, 35] == np.floor(a[:, 35])).all()
        meta.append(a)
        ok = np.isfinite(r)
        lo = np.min(r, axis=0, where=ok, initial=np.inf)
        hi = np.max(r, axis=0, where=ok, initial=-np.inf)
        top = hi.max()
        if top >= maxs.max():
            peak_count = (peak_count if top == maxs.max() else 0) + int((r == top).sum()) if np.isfinite(top) else 0
        mins, maxs = np.minimum(mins, lo), np.maximum(maxs, hi)
        for bid in np.unique(a[:, 35]):
            sel = a[:, 35] == bid
            z, mask, t = r[sel], ok[sel], a[sel, 0]
            nz = (mask & (z != 0)).any(axis=1)
            zero = (z == 0).all(axis=1)
            complete = z[mask.all(axis=1)]
            spectral[int(bid)].append(dict(nan=int(np.isnan(z).sum()), nonfinite=int((~mask).sum()), negative=int((z < 0).sum()), zeros=int(zero.sum()), zero_times=t[zero], valid_times=t[nz], lo=float(np.min(z, where=mask, initial=np.inf)), hi=float(np.max(z, where=mask, initial=-np.inf)), means=complete.mean(axis=1), stds=complete.std(axis=1)))
    a = np.concatenate(meta)
    assert len(a) == total and set(spectral) == set(range(1, 101))
    with (SRC / '100_Batches_IndPenSim_Statistics.csv').open(encoding='utf-8-sig', newline='') as f:
        rd = csv.DictReader(f)
        stats = [{k: float(v) for k, v in row.items()} for row in rd]
    lookup = {int(x['Batch ref']): x for x in stats}
    assert len(stats) == len(lookup) == 100 and set(lookup) == set(spectral)
    faultcol = next(k for k in stats[0] if k.startswith('Fault ref'))
    groups = ('recipe', 'operator', 'apc', 'fault')
    key = {11:'S', 13:'P', 19:'CO2outgas', 21:'PAA_offline', 25:'O2', 26:'P_offline', 27:'X_offline'}
    sparse = set(np.where(np.isnan(a).any(axis=0))[0].tolist()) | {11,13,21,23,26,27,30}
    offline, batches, raman_batches, flags, all_dt = {}, [], {}, {}, Counter()
    discrepancies, fault_frames = [], {}
    for bid in sorted(spectral):
        b = a[a[:, 35] == bid]; t = b[:, 0]; dt = np.diff(t)
        all_dt.update(np.round(dt, 10)); fault = lookup[bid][faultcol]
        vals = {i: np.unique(b[:, i]).tolist() for i in range(31,37)}
        flags[bid] = {names[i]: v for i,v in vals.items()}
        diag = {}
        for col, label in ((31, 'fault_ref'), (36, 'fault_flag')):
            ft = t[b[:, col] != 0]
            diag.update({label+'_values':vals[col], label+'_nonzero_frames':len(ft), label+'_first_h':float(ft[0]) if len(ft) else None, label+'_last_h':float(ft[-1]) if len(ft) else None})
        fault_frames[bid] = diag
        if bool(diag['fault_ref_nonzero_frames']) != bool(fault):
            discrepancies.append(dict(batch_id=bid, stats_fault=fault, **diag))
        group = groups[min((bid-1)//30, 3)]
        chunks = spectral[bid]
        times = np.concatenate([x['valid_times'] for x in chunks]); zt = np.concatenate([x['zero_times'] for x in chunks])
        r = {k: sum(x[k] for x in chunks) for k in ('nan','nonfinite','negative','zeros')}
        r.update(min=min(x['lo'] for x in chunks), max=max(x['hi'] for x in chunks), first_nonzero=float(times.min()) if len(times) else None, last_nonzero=float(times.max()) if len(times) else None, zero_after_first_nonzero=int((zt >= times.min()).sum()) if len(times) else None, row_mean=describe(np.concatenate([x['means'] for x in chunks])), row_std=describe(np.concatenate([x['stds'] for x in chunks])))
        raman_batches[bid] = r
        row = dict(batch_id=bid, group=group, n_rows=len(t), t_min_h=float(t.min()), t_max_h=float(t.max()), dt_min_h=float(dt.min()), dt_max_h=float(dt.max()), time_nonincreasing=int((dt <= 0).sum()), time_duplicate=int(len(t)-len(np.unique(t))), dt_outside_point2=int((~np.isclose(dt,.2,atol=1e-8,rtol=0)).sum()), raman_nan_count=r['nan'], raman_min=r['min'], raman_max=r['max'], raman_zero_fraction=r['zeros']/len(t), raman_row_mean=r['row_mean']['mean'], raman_row_std=r['row_std']['mean'], stats_fault=fault, batch_ref_mismatch=int((b[:,34] != b[:,35]).sum()))
        for j,name in key.items():
            v = b[:,j]; v = v[np.isfinite(v)]
            row.update({f'{name}_n':len(v), f'{name}_last':float(v[-1]) if len(v) else None, f'{name}_max':float(v.max()) if len(v) else None})
        for j in sparse:
            good = np.isfinite(b[:,j]); tv = t[good]; dv = np.diff(b[good,j]); spacing = np.round(np.diff(tv),10)
            offline.setdefault(names[j], {})[bid] = dict(n=int(good.sum()), spacing=describe(spacing), spacing_counts={str(k):v for k,v in sorted(Counter(spacing).items())}, equal_consecutive_fraction=float((dv==0).mean()) if dv.size else None)
        batches.append(row)
    primary, assay = a[:,13], a[:,26]; ok = np.isfinite(primary) & np.isfinite(assay)
    cols = [dict(index=j,name=n,dtype=str(a[:,j].dtype),non_null=int(np.count_nonzero(~np.isnan(a[:,j]))),nan=int(np.isnan(a[:,j]).sum()),nan_fraction=float(np.isnan(a[:,j]).mean()),negative=int((a[:,j]<0).sum()),zero=int((a[:,j]==0).sum()),distribution=describe(a[:,j])) for j,n in enumerate(names[:37])]
    summary = {}
    for group in groups:
        rows=[b for b in batches if b['group']==group]
        summary[group]=dict(batches=[b['batch_id'] for b in rows], flags={names[j]:sorted({x for b in rows for x in flags[b['batch_id']][names[j]]}) for j in range(31,34)}, distributions={k:describe([b[k] for b in rows]) for k in rows[0] if k not in ('group','batch_id')}, fault_flag=sorted({x for b in rows for x in flags[b['batch_id']][names[36]]}))
    audit = dict(file=p.name,total_rows=total,total_columns=len(names),raw_header_tokens=len(raw),columns=cols,batch_ids=sorted(spectral),batch_id_column=names[35],time_column=names[0],dt_counts={str(k):v for k,v in sorted(all_dt.items())}, flags=flags,groups=summary,offline={k:dict(counts=describe([e['n'] for e in v.values()]), per_batch=v) for k,v in offline.items()}, penicillin_paired=dict(n=int(ok.sum()),correlation=float(np.corrcoef(primary[ok],assay[ok])[0,1]),mae=float(np.abs(primary[ok]-assay[ok]).mean())), raman=dict(start=37,end=2236,count=2200,first_headers=names[37:42],last_headers=names[-5:],descending_monotonic=True,step=-1,min=float(mins.min()),max=float(maxs.max()),global_max_count=peak_count,constant_channels=np.flatnonzero(mins==maxs).tolist(),all_nonfinite_channels=np.flatnonzero(~np.isfinite(mins)).tolist(), **{k:sum(x[k] for x in raman_batches.values()) for k in ('nan','nonfinite','negative','zeros')},per_batch=raman_batches), statistics=dict(file='100_Batches_IndPenSim_Statistics.csv', columns=list(stats[0]), rows=len(stats), first=stats[0], last=stats[-1], fault_batches=[bid for bid in lookup if lookup[bid][faultcol]], yields={k:describe([x[k] for x in stats]) for k in stats[0] if 'Penicllin' in k}))
    audit.update(fault_frames=fault_frames, fault_discrepancies=discrepancies)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'schema_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False),encoding='utf-8')
    with (OUT/'batch_summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(batches[0])); w.writeheader(); w.writerows(batches)
    print(f'Wrote audit: {total} rows, {len(names)} columns, {len(batches)} batches', flush=True)


if __name__ == '__main__':
    run()
