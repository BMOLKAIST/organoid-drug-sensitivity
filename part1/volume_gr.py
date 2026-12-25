# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26,<3"]
# ///
"""Reproduce Fig. 4g, Supplementary Fig. 1c–e and Supplementary Table 7.
Run python volume_gr.py Supplementary-Data-1.csv [output_directory].
Input values are ratios to day 0. Each dose uses its own wells. Vehicle is
shared across doses within the same draw. The independent resampling streams
match the cumulative and consecutive-window analyses of the source volumes.
"""
import csv,sys
from pathlib import Path
import numpy as np

B=10000
with Path(sys.argv[1]).open(encoding="utf-8-sig",newline="") as inp:
    rows=sorted(csv.DictReader(inp),key=lambda x:x["organoid_id"])
out=Path(sys.argv[2]) if len(sys.argv)>2 else Path.cwd()
out.mkdir(exist_ok=True,parents=True)
assert len(rows)==len({r['organoid_id'] for r in rows})==76
assert len({r['well'] for r in rows})==33
d=np.array([float(r["initial_dose_uM"]) for r in rows])
w=np.array([r["well"] for r in rows])
levels=np.unique(d)
values=np.array([[[1.0,1.0]]+[[float(r[f"{k}_d{i}"]) for k in ("outer","nuclear")] for i in range(1,4)] for r in rows])
assert (values>0).all() and levels[0]==0

def sample(dose,start,end,gen):
    groups=[np.where(w==s)[0] for s in np.unique(w[d==dose])]
    x=np.log(values[:,end]/values[:,start])
    m=len(groups)
    weights=np.zeros((B+1,len(rows)))
    weights[0,d==dose]=1
    pick=gen.integers(0,m,(B,m))
    for j,ix in enumerate(groups):
        rr=np.where(pick==j)[0]+1
        n=len(ix)
        if (start,end)==(0,2):
            count=gen.multinomial(n,np.ones(n)/n,size=len(rr))
            np.add.at(weights,(rr[:,None],ix),count)
        else:
            ids=gen.integers(0,n,(len(rr),n))
            np.add.at(weights,(rr[:,None],ix[ids]),1)
    return weights@x/weights.sum(axis=1,keepdims=True)

result=[]
daily=np.random.default_rng(20261222)
successive=np.random.default_rng(20261224)
for s,e in [(0,2),(0,1),(1,2),(2,3)]:
    g=daily if (s,e)==(0,2) else successive
    control=sample(0,s,e,g)
    for dose in levels[1:]:
        trt=sample(dose,s,e,g)
        with np.errstate(all="ignore"):
            h=np.where(control>0,np.exp2(trt/control)-1,np.nan)
        for name,z in [("outer",h[:,0]),("nuclear",h[:,1]),("gap",h[:,0]-h[:,1])]:
            ok=np.isfinite(z[1:])
            lo,hi=np.percentile(z[1:][ok],[2.5,97.5])
            result.append(dict(start=s,end=e,dose_uM=dose,metric=name,value=z[0],lo=lo,hi=hi,draws_used=int(ok.sum()),draws_total=B))
with (out/"volume_gr_results.csv").open("w",newline="") as of:
    wr=csv.DictWriter(of,fieldnames=list(result[0]))
    wr.writeheader()
    wr.writerows(result)
print("GR estimates and pointwise 95% intervals",len(result))

