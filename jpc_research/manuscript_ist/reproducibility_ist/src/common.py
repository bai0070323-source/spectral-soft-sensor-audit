"""Reproducible input, metrics and output primitives shared by the three solvers."""
from dataclasses import dataclass
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import sys

import numpy as np

DT = .5
SEED = 2026
SPECIES = ("CO", "CO2")
ROWS = (1479, 1311, 1413, 1420, 775, 1343, 1555, 1373, 1459, 1461)
HIDS = ("6B03205","6B03206","6B03270","6B03271","6C02057","6C02058","6C02059","6C02060","6C02107","6C02108")
OVERLAP = np.linspace(340.535, 1023.303, 257)
MULTIPLIERS = (.80,.85,.90,.95,1.,1.05,1.10,1.15,1.20)

@dataclass
class Heat:
    key: str
    number: int
    label: str
    path: Path
    lam: np.ndarray
    spectra: np.ndarray
    o: np.ndarray
    gas: dict
    t: np.ndarray
    group: str

def workbook_dir(data_dir=None):
    """Return the dedicated folder holding the ten official workbooks."""
    configured = data_dir if data_dir is not None else os.environ.get("BOF_DATA_DIR")
    folder = Path(configured or (Path(__file__).resolve().parents[1] / "data" / "Data"))
    return folder.expanduser().resolve()


def load_heats(data_dir=None):
    """Load the 10 official attachments from BOF_DATA_DIR or the repository data folder."""
    from python_calamine import CalamineWorkbook

    folder = workbook_dir(data_dir)
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Official workbook directory not found: {folder}. Obtain the 10 official "
            "attachments under their original access terms; see data/README.md."
        )
    files = {}
    for p in folder.glob("Attachment *.xlsb"):
        m = re.fullmatch(r"Attachment (\d+)\. Heat No\. (\w+)\.xlsb", p.name)
        if not m:
            raise ValueError(p)
        files[int(m[1])] = (m[2], p)
    if sorted(files) != list(range(1,11)):
        raise ValueError("Expected precisely ten ordinal attachments.")
    groups = {}
    heats = {}
    for n, (row_count, label) in enumerate(zip(ROWS, HIDS), 1):
        if files[n][0] != label:
            raise ValueError(f"Unexpected heat ID for attachment {n}")
        path = files[n][1]
        with CalamineWorkbook.from_path(str(path)) as wb:
            if wb.sheet_names != [label]:
                raise ValueError(f"Unexpected sheets in {path}")
            data = wb.get_sheet_by_index(0).to_python()
        header = data[0]
        seq_ok = header[0] in ("Sequence", "\u5e8f\u5217Sequence", "\u5e8f\u5217")
        oxy_ok = header[-3] in ("Cumulative oxygen consumption", "YQXH", "\u7d2f\u79ef\u8017\u6c27\u91cf")
        co2_ok = header[-2] in ("CO\u2082 concentration", "CO2\u6d53\u5ea6")
        co_ok = header[-1] in ("CO concentration", "CO\u6d53\u5ea6")
        if not (seq_ok and oxy_ok and co2_ok and co_ok):
            raise ValueError(f"Unexpected header in {path}")
        lam = np.asarray(header[1:-3], dtype=float)
        x = np.asarray(data[1:], dtype=float)
        del data
        if (x.shape != (row_count,2051) or not np.isfinite(x).all()
            or not np.array_equal(x[:,0], np.arange(1,row_count+1))
            or not np.all(np.diff(lam)>0) or np.any(x[:,1:]<0)
            or np.any(np.diff(x[:,-3])<0)):
            raise ValueError(f"Frozen input assumptions failed in {path}")
        group = "grid_1" if n <= 4 else "grid_2"
        endpoints = (340.535,1027.963) if n <= 4 else (339.390,1023.303)
        if (lam[0],lam[-1]) != endpoints or not np.array_equal(lam,groups.setdefault(group,lam)):
            raise ValueError(f"Unexpected wavelength grid in {path}")
        gas = {"CO":x[:,-1].copy(),"CO2":x[:,-2].copy()}
        if not all(np.ptp(g)>0 for g in gas.values()):
            raise ValueError(f"Unexpected gas variability in {path}")
        key = f"h{n:02d}"
        heats[key] = Heat(key,n,label,path,lam,np.ascontiguousarray(x[:,1:-3]),x[:,-3].copy(),
                          gas,np.arange(row_count)*DT,group)
    return heats

def paired(a,b):
    a,b=np.asarray(a),np.asarray(b)
    ok=np.isfinite(a)&np.isfinite(b)
    return a[ok]-b[ok]

def errors(a,b):
    d=paired(a,b)
    if not len(d):
        return None,None,None
    return float(np.mean(np.abs(d))),float(np.sqrt(np.mean(d*d))),float(np.mean(d))

def corr(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if not a.size or not np.all(np.isfinite(a)&np.isfinite(b)):
        return None
    u,v=a-a.mean(),b-b.mean()
    p,q=float(u@u),float(v@v)
    if min(p,q)<=len(u)*1e-24:
        return None
    return float(np.clip((u@v)/np.sqrt(p*q),-1.,1.))

def wquantile(a,w,q):
    a,w=np.asarray(a),np.asarray(w)
    if not len(a):
        return None
    j=np.argsort(a,kind="stable")
    cum=np.cumsum(w[j])
    k=min(len(a)-1,np.searchsorted(cum,q*cum[-1]-1e-14*cum[-1],side="left"))
    return float(a[j[k]])

def equal_heat_q(series,q):
    a=[np.asarray(x)[np.isfinite(x)] for x in series]
    a=[x for x in a if len(x)]
    if not a:
        return None
    return wquantile(np.concatenate(a),np.repeat([1/len(x) for x in a],[len(x) for x in a]),q)

def mean(xs):
    xs=[x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None

def ranges(a):
    a=np.asarray(a,dtype=bool)
    p=np.flatnonzero(np.diff(np.r_[False,a,False]))
    return p[::2],p[1::2]

def run_length(a):
    p,q=ranges(a)
    return int(max(q-p,default=0))

def horizon_key(h):
    n=int(h)
    return f"H{n:02d}"+("p5" if h-n else "")

def fingerprint(p):
    h=sha256()
    with Path(p).open("rb") as f:
        while b:=f.read(2**20):
            h.update(b)
    return h.hexdigest()

def to_jsonable(x):
    if isinstance(x,dict):
        return {k:to_jsonable(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):
        if np.issubdtype(x.dtype,np.floating) and not np.isfinite(x).all():
            if np.isinf(x).any():
                raise ValueError("Infinity in array")
            a=x.astype(object)
            a[~np.isfinite(x)]=None
            return a.tolist()
        return x.tolist()
    if isinstance(x,(list,tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x,np.generic):
        return to_jsonable(x.item())
    return x

def atomic_json(path, obj):
    path=Path(path)
    p=path.with_suffix(path.suffix+".tmp")
    with p.open("w",encoding="utf-8") as f:
        json.dump(to_jsonable(obj),f,ensure_ascii=True,allow_nan=False,separators=(",",":"))
        f.write("\n")
    p.replace(path)

def versions():
    return {"python":sys.version.split()[0],**{k:importlib.metadata.version(k)
        for k in ("numpy","scipy","numba","python-calamine")}}

def init_seeds():
    random.seed(SEED)
    np.random.seed(SEED)

def check(id, value, tolerance, unit="1", details=""):
    return {"id":id,"status":"pass" if value<=tolerance else "fail","value":float(value),
            "unit":unit,"tolerance":tolerance,"details":details}
