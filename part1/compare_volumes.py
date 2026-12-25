# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26,<3", "scipy>=1.12,<2"]
# ///
"""Post hoc checks of the fixed 76 organoids in the colorectal cancer organoid study. No clinical endpoints.
Run with uv run --no-project --script compare_volumes.py path/to/Supplementary-Data-1.csv [output_directory].
The curve and 4,000 resamples follow figure3.py in part1 of Supplementary Software.
All statistics are descriptive, restricted to one plate. Days and compartments
are paired in every draw. IC50 is in micromolar, ratios are dimensionless.
Grid estimates beyond the tested range are retained in all bootstrap summaries.
The percentage within range is reported separately for every contrast. A blank
estimate or CI denotes no observed crossing in range for at least one component.
Interval counts compare patterns. Neither a reference endpoint nor an error
rate is implied by one observation window lacking a pattern seen in another.
"""
from pathlib import Path
from scipy.optimize import least_squares
import numpy as np
import csv, sys, hashlib

path=Path(sys.argv[1])
out=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent
out.mkdir(parents=True, exist_ok=True)
print('Input SHA256',hashlib.sha256(path.read_bytes()).hexdigest())
cols=[f'{m}_d{d}' for m in ['nuclear','outer'] for d in range(1,4)]
groups={}
with path.open(newline='',encoding='utf-8-sig') as src:
    for r in csv.DictReader(src):
        groups.setdefault(float(r['initial_dose_uM']),{}).setdefault(r['well'],[]).append([float(r[c]) for c in cols])
doses=np.array(sorted(groups))
wells=[[np.array(values) for well,values in sorted(groups[dd].items())] for dd in doses]
n=[sum(map(len,g)) for g in wells]
assert sum(n)==76 and sum(map(len,wells))==33 and doses[0]==0 and n[0]==9
def write(fname,data):
    with (out/fname).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
def gm(a):
    return np.exp(np.log(a).mean(axis=0))
rows=[]
for d,grp in zip(doses,wells):
    for unit,a in [('organoid',np.concatenate(grp)),('well',np.stack([gm(g) for g in grp]))]:
        nuc,outer=a[:,:3],a[:,3:]
        for t in [0,0.05,0.10]:
            mid=(outer[:,1]/outer[:,0]>1+t)&(nuc[:,1]/nuc[:,0]<1-t)
            endpoint=(outer[:,2]>1+t)&(nuc[:,2]<1-t)
            rows.append(dict(dose_uM=f'{d:g}',unit=unit,threshold_percent=int(t*100),n=len(a),
                D1_D2=sum(mid),D0_D3=sum(endpoint),both=sum(mid&endpoint),
                D1_D2_only=sum(mid&~endpoint),D0_D3_only=sum(endpoint&~mid),neither=sum(~endpoint&~mid)))
write('paired_windows.csv',rows)
x=np.repeat(doses[1:],n[1:])
ref=gm(np.concatenate(wells[0]))
y=100*np.concatenate([np.concatenate(g) for g in wells[1:]])/ref
def fit(v, x=x):
    def resid(param):
        return 100/(1+(x/10**param[0])**param[1])-v
    choices=[least_squares(resid,[np.log10(k),h],bounds=([-2,0.3],[3,6])) for k in (1,3,10,30) for h in (0.7,1.5)]
    p=min(choices,key=lambda r:r.cost).x
    return 10**p[0],p[1]
points,hills=np.array([fit(z) for z in y.T]).T
assert np.allclose(points[1:3],[21.749095,7.3966057],rtol=0.0001)
print(cols,points.round(4),hills.round(4),ref.round(4))
rng=np.random.default_rng(20261224)
li,h=np.meshgrid(np.arange(-2,3.000001,0.01),np.exp(np.linspace(np.log(.3),np.log(6),60)),indexing='ij')
concs=10**li.ravel()
curve=100/(1+(doses[1:]/concs[:,None])**h.reshape(-1,1))
sq=curve**2
def draw(g):
    return np.concatenate([g[i][rng.integers(len(g[i]),size=len(g[i]))] for i in rng.integers(len(g),size=len(g))])
boot=np.empty((4000,6))
for start in range(0,4000,32):
    counts=np.empty((7,32))
    sums=np.empty((7,32,6))
    for j in range(32):
        sample=[draw(g) for g in wells]
        vehicle=gm(sample[0])
        for k,obs in enumerate(sample[1:]):
            counts[k,j]=len(obs)
            sums[k,j]=(100*obs/vehicle).sum(axis=0)
    const=sq@counts
    for a in range(6):
        sse=const-2*(curve@sums[:,:,a])
        boot[start:start+32,a]=concs[sse.argmin(axis=0)]
def inside(v):
    return (v>=0.5-1e-8)&(v<=50+1e-8)
def contrast(label,top,bot=()):
    idx=list(top)+list(bot)
    p=points[list(top)].prod()/points[list(bot)].prod()
    b=boot[:,list(top)].prod(axis=1)/boot[:,list(bot)].prod(axis=1)
    ok=inside(points[idx]).all()
    valid=inside(boot[:,idx]).all(axis=1)
    lo,hi=np.percentile(b,[2.5,97.5])
    return dict(contrast=label,unit='uM' if len(idx)==1 else 'ratio',
                estimate=round(p,5) if ok else '',ci_low_95=round(lo,5) if ok else '',ci_high_95=round(hi,5) if ok else '',
                crossing='in range' if ok else 'outside tested range',bootstrap_in_range=valid.sum(),bootstrap_total=len(b),
                hill=round(hills[top[0]],4) if len(idx)==1 else '')
fits=[contrast(name,[i]) for i,name in enumerate(cols)]
fits.extend([contrast('nuclear_D2_over_D3',[1],[2]),contrast('outer_D2_over_D3',[4],[5])])
fits.extend([contrast('outer_over_nuclear_D'+str(day),[day+2],[day-1]) for day in (2,3)])
fits.append(contrast('D2_D3_ratio_nuclear_over_outer',[1,5],[2,4]))
assert abs(fits[6]['ci_low_95']-1.8197009)<.0001 and abs(fits[6]['ci_high_95']-5.370318)<.0001
write('same_cohort_IC50.csv',fits)

# Check sampling uncertainty and the role of rows and wells. These omissions
# perturb an existing plate. They cannot separate a column effect from dose.
ix=inside(boot[:,[2,5]]).all(axis=1)
print("D3 conditional on both point estimates in range",ix.sum(), np.percentile(boot[ix,5]/boot[ix,2],[2.5,97.5]))
subset=[]
names=sorted({k for v in groups.values() for k in v})
def omit(key):
    gg=[[np.array(v) for name,v in sorted(groups[d].items()) if key not in [name,name[0]]] for d in doses]
    xx=np.repeat(doses[1:],[sum(map(len,g)) for g in gg[1:]])
    yy=np.concatenate([np.concatenate(g) for g in gg[1:]])/gm(np.concatenate(gg[0]))*100
    values=np.array([fit(yy[:,k],xx)[0] for k in [1,2,4,5]])
    return values,gm(yy[xx==50.0])
for key in ['none']+sorted({k[0] for k in names})+names:
    a,g=omit(key)
    if key=='none':
        assert np.allclose(a,points[[1,2,4,5]])
    r={'omission':'none' if key=='none' else 'row' if len(key)==1 else 'well','ID':key}
    for i,c in enumerate(('nuclear_d2','nuclear_d3','outer_d2','outer_d3')):
        r[c+'_ic50_uM']=round(a[i],5) if inside(a[i]) else 'outside range'
    r['outer_over_nuclear_D3']=round(a[3]/a[1],5) if inside(a[[1,3]]).all() else 'outside range'
    r['nuclear_D2_50uM_percent_vehicle']=round(g[1],4)
    r['outer_D2_50uM_percent_vehicle']=round(g[4],4)
    subset.append(r)
write('row_and_well_checks.csv',subset)
for name in ['row','well']:
    line=[r for r in subset if r['omission']==name]
    print(name,len(line))
    for key in list(line[0])[2:7]:
        val=[d[key] for d in line if d[key]!='outside range']
        print(key,len(val),round(min(val),3) if val else None,round(max(val),3) if val else None)
with (out/'paired_windows.csv').open(encoding='utf-8-sig') as src:
    cells=list(csv.DictReader(src))
    for unit in ('organoid','well'):
        for t in ('0','5','10'):
            pool=[r for r in cells if r['unit']==unit and r['threshold_percent']==t and float(r['dose_uM'])>0]
            print(unit,t,[sum(int(r[k]) for r in pool) for k in ['n','D1_D2','D0_D3','both','D1_D2_only','D0_D3_only']])


# Numerical source for the two fitted comparisons and the paired density plots.
write('paired_ratios.csv',[dict(day2_over_day3=a[1]/a[2],outer_over_nuclear=a[5]/a[2]) for a in boot])
dose_points=[]
for k in (1,2,4,5):
    for d in doses[1:]:
        vals=y[x==d,k]
        dose_points.append(dict(readout=cols[k],dose_uM=d,geometric_mean=np.exp(np.log(vals).mean()),n=len(vals)))
write('observed_responses.csv',dose_points)
fit_curves=[]
for d in np.geomspace(doses[1],doses[-1],101):
    fit_curves.append(dict(dose_uM=d,**{cols[k]:100/(1+(d/points[k])**hills[k]) for k in (1,2,4,5)}))
write('readout_curves.csv',fit_curves)
print(np.percentile(boot[:,[1,5]]/boot[:,2,None],[0,2.5,97.5,100],axis=0))
