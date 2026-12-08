'''Build the IndPenSim cache without any across-row fitted transforms.'''
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

DATA = Path(__file__).resolve().parents[2] / 'data/indpensim'
CACHE = DATA / 'indpensim_prepared.npz'
MANIFEST = DATA / 'prepared_manifest.json'
SOURCE_SHA = '169d32b7bb377179555f8d264143f8816ec4751ed1742c66bd873991e9b8e6d9'


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def transform(x):
    bands = np.column_stack([np.log1p(x[:, v[0]:v[-1]+1].mean(axis=1)) for v in np.array_split(np.arange(2200), 32)])
    centered = x - x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    snv = np.divide(centered, sd, out=np.zeros_like(centered), where=sd != 0)
    sg = savgol_filter(snv, 15, 2, deriv=1, axis=1)[:, ::4]
    return bands.astype(np.float32), sg.astype(np.float32)


def run():
    manifest = json.loads((DATA/'DOWNLOAD_MANIFEST.json').read_text(encoding='utf-8'))
    entry, = [e for e in manifest['members'] if e['name'].endswith('100_Batches_IndPenSim_V3.csv')]
    source = DATA/'extracted'/entry['name']
    assert sha256(source) == entry['sha256'] == SOURCE_SHA
    with source.open(encoding='utf-8-sig', newline='') as f:
        raw = next(csv.reader(f))
    assert len(raw) == 2239 and raw[33:36] == ['1- No Raman spec', ' 1-Raman spec recorded', '2-PAT control(PAT_ref:PAT ref)']
    names = raw[:33] + [','.join(raw[33:36])] + raw[36:]
    assert len(names) == 2237 and names[37:] == list(map(str, range(2400,200,-1)))
    n = 113935
    meta = np.empty((n,37)); bands = np.empty((n,32),np.float32); sg = np.empty((n,550),np.float32)
    i = 0
    for chunk in pd.read_csv(source, skiprows=1, names=names, chunksize=4000, dtype=np.float64, on_bad_lines='error'):
        x = chunk.iloc[:,37:].to_numpy(); assert np.isfinite(x).all() and (x >= 0).all()
        if i == 0:
            z = x[10:16].copy(); before = transform(z)
            z[2,::5] += 12345; after = transform(z)
            for u,v in zip(before,after):
                np.testing.assert_array_equal(u[[0,1,3,4,5]],v[[0,1,3,4,5]])
                assert np.any(u[2] != v[2])
        j = i + len(chunk)
        meta[i:j] = chunk.iloc[:,:37].to_numpy()
        bands[i:j],sg[i:j] = transform(x)
        i = j
    assert i == n
    t, bid = meta[:,0],meta[:,35]
    warm, live = t <= 2.0, t >= 2.2
    assert warm.sum() == 1000 and live.sum() == 112935
    for x in (bands,sg):
        assert np.isfinite(x).all() and not np.any(x[warm]) and np.any(x[live] != 0,axis=1).all()
    np.testing.assert_array_equal(np.sort(bid[(t == 1) & np.isfinite(meta[:,26])]),np.arange(1,101))
    np.savez(CACHE,meta=meta,raman_bands32=bands,raman_snv_sg1=sg)
    MANIFEST.write_text(json.dumps(dict(source_sha256=SOURCE_SHA,sha256=sha256(CACHE),rows=n,columns=names[:37],warmup_rows=int(warm.sum())),indent=2,allow_nan=False),encoding='utf-8')
    print('Verified cache:',meta.shape,bands.shape,sg.shape,flush=True)


if __name__ == '__main__':
    run()
