# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26,<3", "scipy>=1.12,<2"]
# ///
"""Recompute coordinate checks, low-dose well contrasts and ATP blank subtraction from the exported tables."""
import csv
import io
import sys
import math
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import ttest_ind

data, out = map(Path, sys.argv[1:])
out.mkdir(parents=True,exist_ok=False)
def read(b):
    return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows: print(r)
with ZipFile(data/'Supplementary-Data-5.zip') as z:
    pos,links,reads,day1,example=[read(z.read('verification/'+k+'.csv')) for k in
        ['stage_positions','tracking','ATP_readings','day1_contrast','Fig1b_volumes']]
with ZipFile(data/'Supplementary-Data-4.zip') as z:
    shared=read(z.read('FigS2_ATP.csv'))
panel=read((data/'Supplementary-Data-1.csv').read_bytes())
vis=read((data/'Supplementary-Data-3.csv').read_bytes())
raw={r['image_id']:r for r in pos}
link={(r['organoid_id'],int(r['day'])):r for r in links}
assert len(raw)==len(pos)==1470 and len(link)==len(links)==len(vis)==304
assert len(set(r['image_id'] for r in links))==len(links)
assert len(example)==1
e=example[0]
np.testing.assert_allclose(float(e['cell_layer_1e6um3'])+float(e['lumen_1e6um3']),float(e['whole_1e6um3']))
def xy(r):return float(r['x_um']),float(r['y_um'])
disps={}
flagged=set()
for r in vis:
    i=r['organoid_id']
    d=int(r['day'])
    z=link[i,d]
    pt=raw[z['image_id']]
    assert r['well']==z['well']==pt['well'] and str(d)==pt['day']
    assert r['xy_link_um']==z['original_distance_um']
    assert xy(z)==xy(pt)
    if d==0: continue
    q=math.dist(xy(pt),xy(raw[link[i,0]['image_id']]))
    baseline=[math.dist(xy(pt),xy(b)) for b in pos if b['well']==pt['well'] and b['day']=='0']
    assert abs(q-min(baseline))<1e-6 and abs(q-float(z['recomputed_xy_um']))<1e-6 and q<=100
    disps[i,d]=q
    if int(z['preliminary_proximity_flag']) or not z['original_distance_um']:flagged.add(i)
assert len(disps)==228
save('positions',[dict(day=d,n=76,within30=sum(v<=30 for (i,t),v in disps.items() if t==d),
    max_um=max(v for (i,t),v in disps.items() if t==d),missing_original=sum(not z['original_distance_um'] for (i,t),z in link.items() if t==d)) for d in (1,2,3)])
def gm(a):
    return np.exp(np.log(a).mean(axis=0))
def calc(x,y):
    def err(p):return 100/(1+(x/10**p[0])**p[1])-y
    best=min([least_squares(err,[np.log10(s),h],bounds=([-2,.3],[3,6])) for s in [1,3,10,30] for h in [.7,1.5]],key=lambda r:r.cost)
    v=10**best.x[0]
    assert .5<=v<=50
    return v
fits=[]
for label,excluded in [('complete',set()),('exclude_proximity_flag',flagged),('original_link_within30_no_flag',flagged|{i for (i,d),v in disps.items() if v>30})]:
    rows=[p for p in panel if p['organoid_id'] not in excluded]
    y=np.array([[float(p[k]) for k in ('nuclear_d2','nuclear_d3','outer_d3')] for p in rows])
    dose=np.array([float(p['initial_dose_uM']) for p in rows])
    well=np.array([p['well'] for p in rows])
    r=100*y/gm(y[dose==0])
    a,b,c=[calc(dose[dose>0],v[dose>0]) for v in r.T]
    wells=sorted(set(well))
    vals=np.array([gm(y[well==s]) for s in wells])
    wd=np.array([dose[well==s][0] for s in wells])
    rel=vals/gm(vals[wd==0])
    ratios=rel[:,1]/rel[:,2]
    assert sum(np.unique(wd)>0)==7
    fits.append(dict(cohort=label,organoids=len(rows),wells=len(wells),N2=a,N3=b,O3=c,N2_N3=a/b,O3_N3=c/b,
                     lower=int(sum((wd>0)&(ratios<1))),treated_wells=int(sum(wd>0)),
                     balanced=gm([gm(ratios[wd==x]) for x in sorted(set(wd)) if x>0])))
save('refits',fits)
assert len(reads)==100
summary=[]
for j in ['1','2']:
    b=[float(r['raw_RLU']) for r in reads if r['role']=='blank' and r['read_no']==j]
    sam={r['well']:float(r['raw_RLU'])-np.mean(b) for r in reads if r['role']=='sample' and r['read_no']==j}
    assert len(sam)==len(shared)==45 and len(b)==5
    err=max(abs(sam[r['well']]-float(r['rlu_bs_read'+j])) for r in shared)
    assert err<1e-6
    summary.append(dict(read_no=j,n_sample=len(sam),n_blank=len(b),mean_blank=np.mean(b),max_error=err))
save('ATP',summary)
tests=[]
for cohort,quantity in [('complete','count'),('eligible','count'),('eligible','outer')]:
    a=[p for p in day1 if cohort=='eligible' or int(p['complete_cohort'])]
    def meanlogs(dose_positive):
        out=[]
        for well in sorted(set(z['well'] for z in a if (float(z['dose_uM'])>0)==dose_positive)):
            suffix='_um3' if quantity=='outer' else ''
            out.append(np.mean([math.log(float(z[quantity+'_day1'+suffix])/float(z[quantity+'_day0'+suffix])) for z in a if z['well']==well]))
        return np.array(out)
    t,c=meanlogs(True),meanlogs(False)
    test=ttest_ind(t,c,equal_var=False,alternative='two-sided')
    ci=np.exp(test.confidence_interval(.95))
    omit=[np.exp(t.mean()-np.delete(c,i).mean()) for i in range(len(c))]
    tests.append(dict(cohort=cohort,quantity=quantity,treated=len(t),vehicle=len(c),
         ratio=np.exp(t.mean()-c.mean()),low=ci[0],high=ci[1],df=test.df,t=test.statistic,p=test.pvalue,
         omit_vehicle_min=min(omit),omit_vehicle_max=max(omit)))
save('contrasts',tests)

# Held-out predictions on the same 38 wells. Recompute vehicle growth in each training set.
with ZipFile(data/'Supplementary-Data-5.zip') as z:
    samples=[r for r in read(z.read('inputs/ATP_inputs.csv')) if r['day']=='2' and r['cohort']=='available']
assert len(samples)==len(set(r['well'] for r in samples))==38
def col(k):return np.array([float(r[k]) for r in samples])
dx=col('dose_uM')
y=np.log(col('rlu_bs_mean'))
size=np.log(col('load_vol'))
outer=col('x')
nuc=col('n')
models=[]
for known in (True,False):
    err=np.zeros((len(dx),2))
    for i in range(len(samples)):
        train=np.arange(len(samples))!=i
        growth=np.exp2(outer/outer[train & (dx==0)].mean())-1
        design=[np.ones(len(dx)),size]
        if known:design.append(dx[:,None]==np.unique(dx)[1:])
        design=np.column_stack(design+[growth,nuc])
        for k,X in enumerate((design[:,:-1],design)):
            beta,_,rank,_=np.linalg.lstsq(X[train],y[train],rcond=None)
            assert rank==X.shape[1]
            err[i,k]=X[i]@beta-y[i]
    scores=np.sqrt(np.mean(err**2,axis=0))
    models.append(dict(dose_in_model=int(known),wells=len(y),base_RMSE=scores[0],with_nuclear_RMSE=scores[1],improved_wells=int(sum(abs(err[:,1])<abs(err[:,0])))))
save('atp_models',models)
