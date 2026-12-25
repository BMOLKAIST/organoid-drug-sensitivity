Supplementary Software, part 2
Measurement and paired-well checks for Fig. 2e, Fig. 3f and Supplementary Tables 9 and 10

Use Python 3.11 or later with NumPy and SciPy. Place both input CSV files alongside plate_checks.py. Use a fresh output directory name.

python3 -m pip install "numpy>=1.26,<3" "scipy>=1.12,<2"
python3 plate_checks.py Supplementary-Data-1.csv Supplementary-Data-3.csv results

The script first checks 456 fold changes within 76 organoids. It then refits the size-filtered concentration responses with a new baseline and vehicle reference for each cutoff. The direct comparisons use geometric means within wells and equally weighted vehicle wells. It drops one control reference at a time and recalculates the comparison across all seven treated doses. It also reruns the paired analyses after excluding a track for which automated position distances were unavailable at two visits.

The expected outputs are the seven CSV files in the derived directory of Supplementary Data 4. Numerical optimization may give small platform-dependent changes in the final decimal places. The string nan in equal_well_fit.csv indicates that a half-response was not reached within the tested range. These descriptive checks do not infer cell fate or validate segmentation against a three-dimensional reference.

