# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26,<3","scipy>=1.12,<2"]
# ///
"""Reproduce the detection-size checks and paired-well summaries in Figs. 2e and 3f.
Run python3 plate_checks.py Supplementary-Data-1.csv Supplementary-Data-3.csv new_output_dir
Each response is a percentage of its own same-day vehicle fold change.
All comparisons are descriptive and conditional on this plate.
"""

from pathlib import Path
import sys
import csv
import numpy as np
from scipy.optimize import least_squares


def read(f):
    with open(f, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


a, b, out = sys.argv[1:]
out = Path(out)
out.mkdir(parents=True, exist_ok=False)


def emit(name, header, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)


def gm(v):
    return np.exp(np.mean(np.log(v), axis=0))


def fit(x, y):
    def residual(z):
        return 100 / (1 + (x / 10 ** z[0]) ** z[1]) - y

    result = min(
        (
            least_squares(residual, [np.log10(s), h], bounds=([-2, 0.3], [3, 6]))
            for s in [1, 3, 10, 30]
            for h in [0.7, 1.5]
        ),
        key=lambda z: z.cost,
    )
    mid = 10 ** result.x[0]
    return mid if 0.5 <= mid <= 50 else np.nan


primary = read(a)
v = read(b)
ids = np.array([r["organoid_id"] for r in primary])
d = np.array([float(r["initial_dose_uM"]) for r in primary])
w = np.array([r["well"] for r in primary])
doses = np.unique(d)
idx = {(r["organoid_id"], int(r["day"])): r for r in v}
assert (
    len(ids) == len(set(ids)) == 76 and len(idx) == len(v) == 304 and len(set(w)) == 33
)
for r in primary:
    for t in range(4):
        row = idx[r["organoid_id"], t]
        assert (
            row["well"] == r["well"] and row["initial_dose_uM"] == r["initial_dose_uM"]
        )


def raw(k):
    return np.array([[float(idx[i, t][k] or "nan") for t in range(4)] for i in ids])


def fc(x):
    assert np.isfinite(x).all() and x.min() > 0
    return x[:, 1:] / x[:, [0]]


def reference(k):
    return np.array(
        [[float(r[k + "_d" + str(t)]) for t in range(1, 4)] for r in primary]
    )


N, O = reference("nuclear"), reference("outer")
err = np.max(np.abs(np.c_[N, O] - np.c_[fc(raw("nuclear_um3")), fc(raw("outer_um3"))]))
assert err < 1e-5
print("456 fold changes checked. Maximum absolute error", err)


def ic(x):
    return fit(d[d > 0], 100 * x[d > 0] / gm(x[d == 0]))


cuts = []
for threshold in [0, 100, 200, 300]:
    x = raw("nuclear_um3" if threshold == 0 else "ge%d_um3" % threshold)
    ratios = fc(x)
    n2, n3 = ic(ratios[:, 1]), ic(ratios[:, 2])
    cuts.append(
        [
            threshold,
            n2,
            n3,
            n2 / n3,
            ic(O[:, 2]) / n3,
            int((x[d == 10, 2] < x[d == 10, 1]).sum()),
        ]
    )
emit(
    "size_filter",
    "min_um3 nuclear_d2_uM nuclear_d3_uM time_ratio readout_ratio decreasing_10uM_d12",
    cuts,
)
print("Minimum volume, day 2 and 3, time and compartment ratios", np.round(cuts, 4))
lo, up = (raw(k + "_um3") for k in ("lower", "upper"))
checks = np.array(
    [
        raw(k + "_d12")[:, 1].astype(bool)
        for k in ["sameParentOK", "edgefree", "flagfree", "tight"]
    ]
).T
strict = checks.all(axis=1)
ax = []
for i in np.where(np.isin(d, [0, 10]))[0]:
    l, u = lo[i, 2] / lo[i, 1], up[i, 2] / up[i, 1]
    assert np.isfinite([l, u]).all()
    ax.append(
        [
            ids[i],
            w[i],
            d[i],
            l,
            u,
            int(l < 1 and u < 1),
            int(strict[i]),
            N[i, 1] / N[i, 0],
            O[i, 1] / O[i, 0],
        ]
    )
emit(
    "axial",
    "organoid_id well dose_uM lower_d2_d1 upper_d2_d1 both_decrease strict nuclear_d2_d1 outer_d2_d1",
    ax,
)
for dose in (0, 10):
    use = (d == dose) & strict
    print(
        "Axial",
        dose,
        "both halves lower",
        sum(v[5] for v in ax if v[2] == dose),
        "strict n, wells, lower sum, higher outer",
        use.sum(),
        len(set(w[use])),
        (N[use, 1] < N[use, 0]).sum(),
        (O[use, 1] > O[use, 0]).sum(),
    )
count = fc(raw("count"))
matrix = np.column_stack(
    [N[:, 1], O[:, 1], N[:, 2], O[:, 2], count[:, 2], N[:, 2] / count[:, 2]]
)
keys = sorted(set(w), key=lambda k: (d[w == k][0], k))
dw = np.array([d[w == k][0] for k in keys])
m = np.array([gm(matrix[w == k]) for k in keys])
cw = m[dw == 0]
p = 100 * m / gm(cw)
assert np.allclose(p[:, 2], p[:, 4] * p[:, 5] / 100)
cols = "nuclear_d2_pct outer_d2_pct nuclear_d3_pct outer_d3_pct count_d3_pct mean_size_d3_pct"
emit(
    "wells",
    "well dose_uM organoids " + cols,
    [[k, dw[i], int((w == k).sum()), *p[i]] for i, k in enumerate(keys)],
)
refit = [fit(dw[dw > 0], y[dw > 0]) for y in p[:, :4].T]
emit(
    "equal_well_fit",
    "nuclear_d2_uM outer_d2_uM nuclear_d3_uM outer_d3_uM time_ratio readout_ratio",
    [[*refit, refit[0] / refit[2], refit[3] / refit[2]]],
)
print("Equal-well fits", np.round(refit, 5))
emit(
    "dose_means",
    "dose_uM wells " + cols,
    [[t, int((dw == t).sum()), *gm(p[dw == t])] for t in doses],
)


def summary(mat):
    return [
        (mat[:, 2] < mat[:, 3]).sum(),
        *[((mat[:, 2] < k) & (mat[:, 3] > k)).sum() for k in [45, 50, 55]],
    ]


rows = []
for j, k in enumerate(["none"] + [a for a, b in zip(keys, dw) if b == 0]):
    v = 100 * m / gm(cw if not j else np.delete(cw, j - 1, axis=0))
    for t in [*doses[1:], "all"]:
        mask = dw > 0 if t == "all" else dw == t
        rows.append([k, t, int(mask.sum()), *summary(v[mask])])
emit(
    "contrast",
    "vehicle_omitted dose_uM n_wells nuclear_below_outer cross45 cross50 cross55",
    rows,
)
print("Day 3 comparison", rows[:8])
print("10 uM", gm(p[dw == 10]))
# A missing automated link distance only flags absent metadata.
ok = np.isfinite(raw("xy_link_um")[:, 1:]).all(axis=1)
assert (ok == False).sum() == 1
print("Excluded for missing metadata", ids[~ok])
fn = []
for col in [N[:, 1], N[:, 2], O[:, 2]]:
    fn.append(fit(d[ok & (d > 0)], 100 * col[ok & (d > 0)] / gm(col[ok & (d == 0)])))
reduced = np.array([gm(matrix[(w == k) & ok]) for k in keys])
assert np.isfinite(reduced).all()
reduced = 100 * reduced / gm(reduced[dw == 0])
frow = [
    int(ok.sum()),
    len(reduced),
    *fn,
    fn[0] / fn[1],
    fn[2] / fn[1],
    *summary(reduced[dw > 0]),
    summary(reduced[dw == 10])[2],
]
emit(
    "link_check",
    "organoids wells nuclear_d2_uM nuclear_d3_uM outer_d3_uM time_ratio readout_ratio nuclear_below_outer cross45 cross50 cross55 cross50_10uM",
    [frow],
)
print("Leave out missing link", frow)
