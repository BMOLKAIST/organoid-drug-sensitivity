Supplementary Software, part 3
Holotomographic estimation of doxorubicin sensitivity from summed nuclear volume in living colorectal cancer organoids

Requirements
Python 3.11 or newer with NumPy >=1.26,<3 and SciPy >=1.12,<2. The scripts also carry inline dependency metadata for uv. The input files are exported measurements from one plate. Neither script requires the microscope, an image segmentation model or a vendor licence. Recreating the measurements from RI data is a separate step described in Methods.

Use
Unpack this software archive into a working folder. In that folder create a directory named data containing Supplementary-Data-1.csv, Supplementary-Data-3.csv, Supplementary-Data-4.zip and Supplementary-Data-5.zip. Leave the two data archives compressed. Keep their names as supplied. Choose output directories that do not already exist.

With the dependencies installed, run these commands from the working folder.

python sensitivity.py data results
python endpoints.py data/Supplementary-Data-4.zip endpoints

Alternatively, use the following commands with uv.

uv run --no-project --script sensitivity.py data results
uv run --no-project --script endpoints.py data/Supplementary-Data-4.zip endpoints

Checks
sensitivity.py reads the three inputs inside Supplementary Data 5 and independent measurements from Supplementary Data 1, 3 and 4. It checks matched visit pairs, cohort membership, shared wells and response values. It writes 17 CSV tables for Supplementary Tables 11–14, including the contrasts in Figs. 2e and 3g. The within-dose bootstrap uses seed 20261223.
endpoints.py uses the day 3 eligible organoids and ATP wells in Supplementary Data 4. It generates independent paired resampling series for Fig. 2f (seed 20261333) and Fig. 5e (seed 20261124). It writes three CSV tables. The ratio interval for Fig. 5e uses finite paired draws.
Compare the new files with results/ and endpoints/ in Supplementary Data 5. Small numerical differences in nonlinear fits can arise across library versions and platforms. The primary four-visit fits, original observation windows, growth analyses and earlier quality checks are documented in parts 1 and 2 of Supplementary Software.
