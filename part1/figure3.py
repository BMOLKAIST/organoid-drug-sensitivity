import csv
import sys
import numpy as np
from scipy.optimize import least_squares

records = {}
nuclear_cols = ("nuclear_d1", "nuclear_d2", "nuclear_d3")
with open(sys.argv[1], newline="", encoding="utf-8-sig") as stream:
    for row in csv.DictReader(stream):
        group = records.setdefault(float(row["initial_dose_uM"]), {})
        group.setdefault(row["well"], []).append([row[k] for k in nuclear_cols])
doses = np.array(sorted(d for d in records if d > 0))
groups = [[np.array(rows, float) for well, rows in sorted(wells.items())]
          for dose, wells in sorted(records.items())]
days = np.concatenate(groups[0])
vehicle = np.exp(np.mean(np.log(days), axis=0))
treated = [np.concatenate(wells) for wells in groups[1:]]
x = np.repeat(doses, [len(rows) for rows in treated])
y = 100 * np.concatenate(treated) / vehicle
def fit(values):
    def residual(p):
        return 100 / (1 + (x / 10**p[0])**p[1]) - values
    runs = [least_squares(residual, [np.log10(a), h],
                          bounds=([-2, 0.3], [3, 6]))
            for a in (1, 3, 10, 30) for h in (0.7, 1.5)]
    return 10**min(runs, key=lambda fit: fit.cost).x[0]
points = [fit(column) for column in y.T]
print("Daily IC50 (uM):", [round(p, 2) if 0.5 <= p <= 50
                            else "outside tested range" for p in points])

# Paired hierarchical bootstrap on days 2 and 3
rng = np.random.default_rng(20261224)
log_i, hill = np.meshgrid(np.arange(-2, 3.000001, 0.01),
    np.exp(np.linspace(np.log(0.3), np.log(6), 60)), indexing="ij")
concs = 10**log_i.ravel()
curve = 100 / (1 + (doses / concs[:, None])**hill.reshape(-1, 1))
squared = curve**2
def resample(wells):
    draws = []
    for i in rng.integers(len(wells), size=len(wells)):
        well = wells[i]
        draws.append(well[rng.integers(len(well), size=len(well)), 1:])
    return np.concatenate(draws)
estimates = np.empty((4000, 2))
for start in range(0, 4000, 32):
    count = np.empty((len(doses), 32))
    sums = np.empty((len(doses), 32, 2))
    for j in range(32):
        sample = [resample(wells) for wells in groups]
        ref = np.exp(np.mean(np.log(sample[0]), axis=0))
        for k, obs in enumerate(sample[1:]):
            count[k, j] = len(obs)
            sums[k, j] = np.sum(100 * obs / ref, axis=0)
    base = squared @ count
    for col in range(2):
        sse = base - 2 * (curve @ sums[:, :, col])
        estimates[start:start+32, col] = concs[sse.argmin(axis=0)]
ratio = estimates[:, 0] / estimates[:, 1]
for label, data in zip(["day 2", "day 3", "ratio"], [*estimates.T, ratio]):
    print(label, np.round(np.percentile(data, [2.5, 97.5]), 2))
print("Day 2 / day 3 point ratio:", round(points[1] / points[2], 2))
