# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26,<3","scipy>=1.12,<2"]
# ///
"""Recompute Fig. 2f and Fig. 5e using the 86 day-3 organoids and their 34 ATP wells.
python endpoints.py Supplementary-Data-4.zip NEW_OUTPUT
Each set of paired bootstrap draws uses a separate seeded random stream.
"""

import csv, io, sys, zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

data, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=False, parents=True)
with zipfile.ZipFile(data) as source:

    def read(name):
        return list(
            csv.DictReader(io.StringIO(source.read(name + ".csv").decode("utf-8-sig")))
        )

    records = [r for r in read("FigS2_HT") if int(r["day"]) == 3]
    atp = {r["well"]: float(r["rlu_bs_mean"]) for r in read("FigS2_ATP")}
doses = sorted(set(float(r["dose_uM"]) for r in records))
td = np.array(doses[1:])
fields = ["nuc_in_vol_sum__fc", "org_volume__fc"]
clusters = []
for d in doses:
    group = [r for r in records if float(r["dose_uM"]) == d]
    clusters.append(
        [
            (
                np.array(
                    [[float(r[k]) for k in fields] for r in group if r["well"] == w]
                ),
                atp[w],
            )
            for w in sorted(set(r["well"] for r in group))
        ]
    )
assert len(records) == 86 and sum(map(len, clusters)) == 34 and len(clusters[0]) == 5
B = 5000


def gm(y):
    return np.exp(np.log(y).mean(axis=0))


def draw(rng):
    for w in clusters:
        row = []
        for i in rng.integers(0, len(w), len(w)):
            x, a = w[i]
            row.append((x[rng.integers(0, len(x), len(x))], a))
        yield row


def growth(sets):
    fc = np.stack([gm(np.concatenate([x for x, a in c])) for c in sets])
    p = 100 * (fc[1:] - 1)
    pg = np.where(p >= 0, p / (fc[0] - 1), p)
    ans = []
    for j in range(2):
        idx = np.where(pg[:, j] <= 0)[0]
        if fc[0, j] <= 1 or not len(idx):
            ans.append(np.nan)
        elif idx[0] == 0:
            ans.append(-np.inf)
        else:
            i = idx[0]
            u, v = pg[i - 1 : i + 1, j]
            ans.append(
                10 ** (np.log10(td[i - 1]) + u / (u - v) * np.log10(td[i] / td[i - 1]))
            )
    return np.array(ans)


def pct(sets):
    data = [np.array([[float(gm(x[:, 0])), a] for x, a in c]) for c in sets]
    return (
        100 * np.vstack(data[1:]) / np.array([gm(data[0][:, 0]), data[0][:, 1].mean()])
    )


n = np.array(list(map(len, clusters[1:])))
x = np.repeat(td, n)


def fit(y):
    def residual(z):
        return 100 / (1 + (x / 10 ** z[0]) ** z[1]) - y

    best = min(
        [
            least_squares(residual, [m, h], bounds=([-2, 0.3], [3, 6]))
            for m in [0, 0.5, 1, 1.5]
            for h in [0.7, 1.5]
        ],
        key=lambda z: z.cost,
    )
    return 10 ** best.x[0]


def save(name, header, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


summary = []


def report(group, labels, pt, ci, draws):
    for k, label in enumerate(labels):
        summary.append([group, label, pt[k], *ci[k], draws[k]])
    print(group, np.round(pt, 4), np.round(ci, 4), draws)


rng = np.random.default_rng(20261124)
ts = np.array([growth(draw(rng)) for _ in range(B)])
a, b = growth(clusters)
valid = np.isfinite(ts).all(axis=1)
sub = np.where(np.isnan(ts), 1000, np.where(np.isneginf(ts), 0.001, ts))
rat = ts[valid, 1] / ts[valid, 0]
ci = [np.quantile(s, [0.025, 0.975]) for s in [sub[:, 0], sub[:, 1], rat]]
report(
    "Fig5e",
    ["nuclear_uM", "outer_uM", "outer_over_nuclear"],
    [a, b, b / a],
    ci,
    [B, B, valid.sum()],
)
save(
    "TGI_draws",
    "nuclear_uM outer_uM both_in_range",
    [[*u, int(b)] for u, b in zip(ts, valid)],
)
# Minimize the squared residual sum after dropping its model-independent term.
rng = np.random.default_rng(20261123 + 210)
a, b = [fit(v) for v in pct(clusters).T]
responses = np.array([pct(draw(rng)) for _ in range(B)])
sums = np.add.reduceat(responses, np.r_[0, np.cumsum(n)[:-1]], axis=1)
mid = 10 ** np.arange(-2, 3 + 1e-9, 0.01)
slope = np.exp(np.linspace(np.log(0.3), np.log(6), 60))
M, H = np.meshgrid(mid, slope, indexing="ij")
pred = 100 / (1 + (td[None, :] / M.reshape(-1, 1)) ** H.reshape(-1, 1))
const = (pred**2) @ n
ic = []
for j in (0, 1):
    res = []
    for start in range(0, B, 64):
        s = sums[start : start + 64, :, j]
        score = const[None, :] - 2 * s @ pred.T
        res.extend(M.ravel()[np.argmin(score, axis=1)])
    ic.append(np.array(res))
ic.append(ic[0] / ic[1])
report(
    "Fig2f",
    ["HT_uM", "ATP_uM", "HT_over_ATP"],
    [a, b, a / b],
    [np.quantile(v, [0.025, 0.975]) for v in ic],
    [B] * 3,
)
save("shared_well_draws", "HT_uM ATP_uM HT_over_ATP", zip(*ic))
save("endpoint_estimates", "figure endpoint point low high draws", summary)
