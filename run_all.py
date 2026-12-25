# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26,<3", "scipy>=1.12,<2"]
# ///
"""Run parts 1-3 and the additional source checks. Usage: python run_all.py data new_results"""
from pathlib import Path
import subprocess
import sys
import numpy
import scipy
import platform
if len(sys.argv)!=3:
    raise SystemExit(__doc__)
here=Path(__file__).resolve().parent
inputs,out=[Path(v).resolve() for v in sys.argv[1:]]
d1,d3,d4=[inputs/('Supplementary-Data-'+v) for v in ['1.csv','3.csv','4.zip']]
for f in [d1,d3,d4,inputs/'Supplementary-Data-5.zip']:
    if not f.is_file(): raise SystemExit('Missing input '+str(f))
out.mkdir(parents=True,exist_ok=False)
print('Python',platform.python_version(),'NumPy',numpy.__version__,'SciPy',scipy.__version__,flush=True)
for script,args in [
    ('part1/figure3.py',[d1]),
    ('part1/table4.py',[d1]),
    ('part1/compare_volumes.py',[d1,out/'paired']),
    ('part1/volume_gr.py',[d1,out/'paired']),
    ('part2/plate_checks.py',[d1,d3,out/'derived']),
    ('part3/sensitivity.py',[inputs,out/'results']),
    ('part3/endpoints.py',[d4,out/'endpoints']),
    ('source_checks.py',[inputs,out/'source_checks'])]:
    print(script,flush=True)
    with (out/(Path(script).stem+'.log')).open('w',encoding='utf8') as log:
        subprocess.run([sys.executable,str(here/script),*map(str,args)],cwd=out,check=True,stdout=log)
print('Completed. See README.txt for the output map.')
