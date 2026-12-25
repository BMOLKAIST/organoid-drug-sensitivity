Supplementary Software, part 1
Reanalysis of paired organoid measurements

Use Python 3.11 or later with NumPy and SciPy. Extract the scripts and place Supplementary-Data-1.csv in the current directory. To install the dependencies, run
python3 -m pip install "numpy>=1.26,<3" "scipy>=1.12,<2"

Run the following commands in the directory containing the scripts and the CSV file
python3 figure3.py Supplementary-Data-1.csv
python3 table4.py Supplementary-Data-1.csv
python3 compare_volumes.py Supplementary-Data-1.csv results
python3 volume_gr.py Supplementary-Data-1.csv results

The first two scripts give the daily nuclear estimates and the counts for successive intervals. The third script fits both readouts, calculates paired ratios, refits after omitting rows or wells, and compares the two observation windows. The last script produces volume_gr_results.csv for the cumulative and successive windows. The last two scripts write files under results. Use a new output directory to preserve earlier results.

The endpoint is the sum of detected nuclear volumes in each organoid. No cell-fate inference or independent validation was performed. These scripts begin with exported measurements, not raw microscopy images. Supplementary Data 2 includes the archived fits and bootstrap draws for the extended cohort. The scripts for the 76 complete tracks do not reconstruct those additional observations.
