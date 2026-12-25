# Doxorubicin sensitivity in colorectal cancer organoids

This repository contains the measurements and Python analysis code for **Holotomographic estimation of doxorubicin sensitivity from summed nuclear volume in living colorectal cancer organoids**.

Sin-Hyoung Hong, HongHoa Hoang, Dongmin Ryu, Hoyeon Lee, Junhyung Park, Hyunseok Min, Sumin Lee and YongKeun Park

[Download version 1.0.0](https://github.com/BMOLKAIST/organoid-drug-sensitivity/archive/refs/tags/v1.0.0.zip) · [Individual data and software files](https://github.com/BMOLKAIST/organoid-drug-sensitivity/releases/tag/v1.0.0)

## Reproduce the analyses

Download and extract the repository. Run the following command from the folder containing `run_all.py`. Leave the three ZIP files in `data/` compressed. Use a new output directory for each run.

```sh
uv run --no-project --script run_all.py data new_results
```

Alternatively, use Python 3.11 or later in a fresh virtual environment.

```sh
python3 -m pip install "numpy>=1.26,<3" "scipy>=1.12,<2"
python3 run_all.py data new_results
```

The scripts start from exported measurements and run on a CPU. The analysis was tested on macOS with Python 3.14.0, NumPy 2.5.5 and SciPy 1.18.1. The first run with uv may need an internet connection to install dependencies.

## Measurements and reference results

| File | Contents |
| --- | --- |
| [Supplementary Data 1](data/Supplementary-Data-1.csv) | Nuclear and outer volume changes in 76 organoids followed across four visits in 33 wells |
| [Supplementary Data 2](data/Supplementary-Data-2.zip) | Dose–response curves, paired resampling results and growth analyses |
| [Supplementary Data 3](data/Supplementary-Data-3.csv) | Visit-level measurements for the 304 scans of the primary cohort |
| [Supplementary Data 4](data/Supplementary-Data-4.zip) | Nuclear detection benchmarks, eligibility records, geometry and well-level ATP measurements |
| [Supplementary Data 5](data/Supplementary-Data-5.zip) | Sensitivity analyses, predictions, stage coordinates, individual ATP readings, blanks and verification tables |

Supplementary Data 1, 3, 4 and 5 supply the analysis inputs. Supplementary Data 2, 4 and 5 also provide the reference files for checking the outputs. Each data archive includes a README.

## Check a run

The driver writes logs and 39 CSV files. Compare each output with the file of the same name in the corresponding data archive. Numerical fits can vary slightly across platforms.

| Output folder | CSV files | Reference location |
| --- | ---: | --- |
| `paired/` | 7 | Supplementary Data 2, top level |
| `derived/` | 7 | Supplementary Data 4, `derived/` |
| `results/` | 17 | Supplementary Data 5, `results/` |
| `endpoints/` | 3 | Supplementary Data 5, `endpoints/` |
| `source_checks/` | 5 | Supplementary Data 5, `verification/expected/` |

In `source_checks/refits.csv`, the `complete` row contains the nuclear-volume IC₅₀ values of 21.75 µM on day 2 and 7.40 µM on day 3. The day 3 estimate from outer volume is 25.01 µM. The intervals describe variation within one plate, one colorectal organoid line and one drug.

The original image measurement workflow used TomoAnalysis 3.0 (Tomocube Inc.). The Python analyses use the exported tables and run independently of TomoAnalysis. See the instructions for [part 1](part1/README.txt), [part 2](part2/README.txt) and [part 3](part3/README.txt) for details.

For questions about the data or reuse of the code, contact [YongKeun Park](mailto:yk.park@kaist.ac.kr).
