# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26,<3","scipy>=1.12,<2"]
# ///
"""Reproduce the cohort, axial, dose, model and ATP checks from the supplied tables.
python sensitivity.py DIRECTORY_WITH_SUPPLEMENTARY_FILES NEW_OUTPUT
Use the directory containing the individual Supplementary Data files including 4 and 5 as zip files.
No raw image segmentation is performed. All uncertainty estimates are conditional on one plate.
"""

import csv
import io
import sys
import zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr

inputs_dir, dest = map(Path, sys.argv[1:])
dest.mkdir(parents=True, exist_ok=False)


def read(f):
    return list(csv.DictReader(io.StringIO(f.decode("utf-8-sig"))))


def dump(name, cols, rows):
    with (dest / (name + ".csv")).open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(cols.split())
        for row in rows:
            assert len(row) == len(cols.split()), (name, row)
            out.writerow(
                [
                    ("%.9g" % x if np.isfinite(x) else "NR")
                    if isinstance(x, (np.floating, float))
                    else x
                    for x in row
                ]
            )


def gm(x):
    return np.exp(np.mean(np.log(x), axis=0))


def column(table, k):
    return np.array([float(r[k]) for r in table])


primary = read((inputs_dir / "Supplementary-Data-1.csv").read_bytes())
visits = read((inputs_dir / "Supplementary-Data-3.csv").read_bytes())
with zipfile.ZipFile(inputs_dir / "Supplementary-Data-4.zip") as z4:
    shared = read(z4.read("Fig2f_shared.csv"))
    extended = read(z4.read("FigS1_paired.csv"))
    eligible = read(z4.read("FigS2_HT.csv"))
    eligible_atp = read(z4.read("FigS2_ATP.csv"))
    archived = read(z4.read("derived/wells.csv"))
with zipfile.ZipFile(inputs_dir / "Supplementary-Data-5.zip") as z5:
    qrows = read(z5.read("inputs/pair_checks.csv"))
    erows = read(z5.read("inputs/ATP_inputs.csv"))
    counts = read(z5.read("inputs/sharpness_counts.csv"))
sharp = []
for rec in counts:
    truth, pred, match = [int(rec[k]) for k in ["reference", "predicted", "matched"]]
    sharp.append(
        [
            rec["group"],
            int(rec["patches"]),
            match / pred,
            match / truth,
            2 * match / (truth + pred),
        ]
    )
dump("sharpness", "group patches precision recall pooled_F1", sharp)
ids = np.array([r["organoid_id"] for r in primary])
well = np.array([r["well"] for r in primary])
dose = column(primary, "initial_dose_uM")
doses = np.unique(dose)
wells = np.unique(well)
raw = {(r["organoid_id"], int(r["day"])): r for r in visits}
assert (
    len(ids) == len(set(ids)) == 76
    and len(wells) == 33
    and len(visits) == len(raw) == 304
)


def panel(k):
    return np.array([[float(raw[i, t][k] or "nan") for t in range(4)] for i in ids])


Y = np.column_stack(
    [column(primary, k) for k in ["nuclear_d2", "nuclear_d3", "outer_d3", "outer_d2"]]
)
nv, ov = panel("nuclear_um3"), panel("outer_um3")
np.testing.assert_allclose(
    Y, np.c_[nv[:, [2, 3]] / nv[:, [0]], ov[:, [3, 2]] / ov[:, [0]]], atol=1e-6
)
# Check all six pairs per track, including the SI Table 9 day-1 to day-2 flags.
qc = {(r["track"], int(r["start"]), int(r["end"])): r for r in qrows}
keys = "sameParentOK edgefree flagfree tight".split()


def passes(i, t, u):
    q = qc[i, t, u]
    assert all(q[k] in ("True", "False") for k in keys)
    return all(q[k] == "True" for k in keys)


assert len(qc) == 456
for j, i in enumerate(ids):
    for t, u in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
        q = qc[i, t, u]
        assert q["well"] == well[j] and float(q["dose"]) == dose[j]
        np.testing.assert_allclose(
            [float(q["nucvol_sum"]), float(q["org_vol"])],
            [nv[j, u] / nv[j, t], ov[j, u] / ov[j, t]],
            rtol=1e-6,
        )
    for k in keys:
        assert int(raw[i, 1][k + "_d12"]) == int(qc[i, 1, 2][k] == "True")
Qall = np.array(
    [all(passes(i, t, u) for t in range(3) for u in range(t + 1, 4)) for i in ids]
)
Q03 = np.array([passes(i, 0, 3) for i in ids])
Q12 = np.array([passes(i, 1, 2) for i in ids])
assert np.sum(Q12 & (dose == 10)) == 6 and np.sum(Q12 & (dose == 0)) == 8
dump(
    "track_qc",
    "id well dose_uM passes12 passes03 passes_all",
    zip(ids, well, dose, Q12, Q03, Qall),
)


def wellmeans(d, w, y):
    ws = sorted(set(w), key=lambda x: (d[w == x][0], x))
    assert all(len(set(d[w == s])) == 1 for s in ws)
    return (
        np.array([d[w == s][0] for s in ws]),
        np.array(ws),
        np.vstack([gm(y[w == s]) for s in ws]),
    )


def norm(d, y):
    return 100 * y / gm(y[d == 0])


def fit(d, y, free=False):
    # Residual in percent response. Absolute 50% crossing even for a nonzero lower plateau.
    x = d[d > 0]
    target = y[d > 0]

    def res(par):
        b = par[2] if free else 0
        return b + (100 - b) / (1 + (x / (10 ** par[0])) ** par[1]) - target

    L, H = ([-2, 0.3, 0], [3, 6, 99]) if free else ([-2, 0.3], [3, 6])
    best = min(
        (
            least_squares(res, [np.log10(s), h] + ([b] if free else []), bounds=(L, H))
            for s in [1, 3, 10, 30]
            for h in [0.7, 1.5]
            for b in ([0, 25] if free else [0])
        ),
        key=lambda r: r.cost,
    )
    b = best.x[2] if free else 0
    v = 10 ** best.x[0] * (50 / (50 - b)) ** (1 / best.x[1]) if b < 50 else np.nan
    return (v if min(x) <= v <= max(x) else np.nan), b, best.x[1]


def inter(d, y):
    x = np.unique(d[d > 0])
    z = [gm(y[d == v]) for v in x]
    for a, b, u, v in zip(x, x[1:], z, z[1:]):
        if u >= 50 and v < 50:
            return np.exp(np.log(a) + (u - 50) / (u - v) * np.log(b / a))
    return np.nan


fits, wellresults, bydose, modelinfo = [], [], [], []


def ratios(v):
    return [v[0] / v[1], v[2] / v[1]]


def run(name, d, w, y, more=False, d3only=False):
    dw, ws, wy = wellmeans(d, w, y)
    wr = norm(dw, wy)
    assert np.array_equal(np.unique(dw), doses)
    if name == "primary":
        rdict = {r["well"]: r for r in archived}
        for s, p in zip(ws, wr):
            np.testing.assert_allclose(
                p,
                [
                    float(rdict[s][k + "_pct"])
                    for k in ["nuclear_d2", "nuclear_d3", "outer_d3", "outer_d2"]
                ],
            )
    for delta in doses:
        mask = dw == delta
        rawmean = gm(wy[mask])
        refmean = gm(wr[mask])
        bydose.append(
            [
                name,
                delta,
                sum(d == delta),
                sum(mask),
                *refmean,
                *rawmean,
                refmean[1] / refmean[0],
                rawmean[1] / rawmean[0],
                refmean[1] / refmean[2],
                rawmean[1] / rawmean[2],
            ]
        )
        if d3only:
            for pos in (4, 7, 8, 11, 12, 13):
                bydose[-1][pos] = "NA"
    for keep in (dw > 0, dw == 10):
        a, b = wr[keep, 1], wr[keep, 2]
        wellresults.append(
            [
                name,
                ("10uM" if len(a) <= 5 else "treated"),
                len(a),
                sum(a < b),
                sum((a < 50) & (b > 50)),
                sum(wy[keep, 1] < wy[keep, 2]),
                gm(a) / gm(b),
            ]
        )
    for unit, dx, yy in [("organoid", d, y), ("well", dw, wy)]:
        yrel = norm(dx, yy)
        for method in (
            ["fixed", "free_bottom", "interpolation", "omit_50"] if more else ["fixed"]
        ):
            res = []
            for j, endpoint in enumerate(["N2", "N3", "O3", "O2"]):
                if d3only and j in [0, 3]:
                    res.append(np.nan)
                    continue
                if method == "interpolation":
                    value = inter(dx, yrel[:, j])
                else:
                    mask = (dx < 50) if method == "omit_50" else dx >= 0
                    value, b, h = fit(dx[mask], yrel[mask, j], method == "free_bottom")
                    modelinfo.append([name, unit, method, endpoint, value, b, h])
                res.append(value)
            fits.append(
                [
                    name,
                    unit,
                    method,
                    sum(d < 50) if method == "omit_50" else len(y),
                    sum(dw < 50) if method == "omit_50" else len(ws),
                    sum(dw == 0),
                    *res,
                    *ratios(res),
                ]
            )

            if d3only:
                for pos in (6, 9, 10):
                    fits[-1][pos] = "NA"


run("primary", dose, well, Y, True)
np.testing.assert_allclose(fits[0][6:9], [21.74909, 7.39661, 25.01069], atol=0.001)
run("all_visits_QC", dose[Qall], well[Qall], Y[Qall])
run("D0_D3_QC", dose[Q03], well[Q03], Y[Q03], d3only=True)
ex = {(r["track"], int(r["day"])): r for r in extended}
track = sorted({r["track"] for r in extended})
assert len(ex) == 228 and set(ids) <= set(track)
exy = np.array(
    [
        [
            float(ex[i, t][k + "__fc"])
            for k, t in [
                ("nuc_in_vol_sum", 2),
                ("nuc_in_vol_sum", 3),
                ("org_volume", 3),
                ("org_volume", 2),
            ]
        ]
        for i in track
    ]
)
np.testing.assert_allclose(np.array([exy[track.index(i)] for i in ids]), Y, rtol=1e-6)
run(
    "extended_114",
    np.array([float(ex[i, 2]["dose_uM"]) for i in track]),
    np.array([ex[i, 2]["well"] for i in track]),
    exy,
)
ad3 = [r for r in eligible if int(r["day"]) == 3]
day3only = np.c_[
    np.full(86, np.nan),
    column(ad3, "nuc_in_vol_sum__fc"),
    column(ad3, "org_volume__fc"),
    np.full(86, np.nan),
]
run(
    "eligible_86",
    column(ad3, "dose_uM"),
    np.array([r["well"] for r in ad3]),
    day3only,
    d3only=True,
)
dump(
    "potency",
    "cohort unit model n_org n_well n_vehicle_well N2_uM N3_uM O3_uM O2_uM N2_over_N3 O3_over_N3",
    fits,
)
dump("models", "cohort unit method readout absolute50_uM bottom_pct hill", modelinfo)
dump(
    "contrasts",
    "cohort wells n normalized_N3_lt_O3 N3_lt_50_lt_O3 raw_N3_lt_O3 gm_normalized_N3_over_O3",
    wellresults,
)
dump(
    "dose",
    "cohort uM organoids wells N2_pct N3_pct O3_pct O2_pct N2_fc N3_fc O3_fc O2_fc normalized_N3_N2 raw_N3_N2 normalized_N3_O3 raw_N3_O3",
    bydose,
)
# Varying the identity of the treated and vehicle tracks independently at 10 uM.
# Mixed-cohort references are diagnostics, not recommended primary analyses.
wd1, ww1, wy1 = wellmeans(dose, well, Y)
wd2, ww2, wy2 = wellmeans(
    np.array([float(ex[i, 2]["dose_uM"]) for i in track]),
    np.array([ex[i, 2]["well"] for i in track]),
    exy,
)
comb = []
for cohort, dd, ww, yy in [("primary", wd1, ww1, wy1), ("extended", wd2, ww2, wy2)]:
    for vc, vd, vy in [("primary", wd1, wy1), ("extended", wd2, wy2)]:
        ref = gm(vy[vd == 0])
        for s, z in zip(ww[dd == 10], yy[dd == 10]):
            n, o = 100 * z[1:3] / ref[1:3]
            comb.append([cohort, vc, s, n, o, int(n < o), int(n < 50 < o)])
dump(
    "threshold10",
    "treated_cohort vehicle_cohort well N3_pct O3_pct N_less_O N_lt_50_lt_O",
    comb,
)
# 34 shared day-3 wells. Reconstruct both inputs using the fuller supplemental tables.
elist = [r for r in eligible if r["day"] == "3"]
assert len(elist) == 86 and len(shared) == 34 and len(eligible_atp) == 45
assert {r["well"] for r in shared} == {r["well"] for r in elist}
atp = {r["well"]: r for r in eligible_atp}
g = column(shared, "dose_uM")
ht = []
rlu = []
for r in shared:
    s = r["well"]
    a = [v for v in elist if v["well"] == s]
    assert len(a) == int(r["n_organoids"]) and all(
        float(v["dose_uM"]) == float(r["dose_uM"]) == float(atp[s]["dose_uM"])
        for v in a
    )
    ht.append(gm(column(a, "nuc_in_vol_sum__fc")))
    rlu.append(float(atp[s]["rlu_bs_mean"]))
np.testing.assert_allclose(ht, column(shared, "ht_fc"), atol=0.000051)
np.testing.assert_allclose(rlu, column(shared, "rlu_bs_mean"), atol=0.000051)
assert np.min(rlu) > 0 and len(np.unique(g)) == 8


def center(y, group):
    return np.array([v - y[group == a].mean() for a, v in zip(group, y)])


def cor(x, y):
    return np.corrcoef(x, y)[0, 1]


def within(x, y, g):
    return cor(center(x, g), center(y, g))


corrows = []
loo_all = []
for tv in [False, True]:
    mask = g > 0 if tv else g >= 0
    dg = g[mask]
    for scale in ("log", "linear"):
        x, y = np.array(ht)[mask], np.array(rlu)[mask]
        if scale == "log":
            x, y = np.log(x), np.log(y)
        loo = [
            within(np.delete(x, i), np.delete(y, i), np.delete(dg, i))
            for i in range(len(x))
        ]
        if not tv:
            loo_all.extend([[r["well"], scale, e] for r, e in zip(shared, loo)])
        corrows.append(
            [
                "drug" if tv else "all",
                len(dg),
                len(np.unique(dg)),
                scale,
                cor(x, y),
                spearmanr(x, y).statistic,
                within(x, y, dg),
                min(loo),
                max(loo),
            ]
        )
dump(
    "atp",
    "group wells concentrations scale pooled_pearson pooled_spearman centered_on_dose_pearson centered_LOO_min centered_LOO_max",
    corrows,
)
dump(
    "paired_atp",
    "well uM HT_fc ATP_RLU logHT_dose_residual logATP_dose_residual",
    zip(
        [r["well"] for r in shared],
        g,
        ht,
        rlu,
        center(np.log(ht), g),
        center(np.log(rlu), g),
    ),
)
dump("atp_loo", "omitted_well scale within_dose_pearson", loo_all)
# A simple calibration sensitivity calculation, not an estimate of instrument bias.
# Uniform hypothetical reduction in detected D3 nuclear volume, positive doses only,
# leaving controls, earlier visits and all outer values unchanged.
bins = []
for f in [1, 0.9, 0.8, 0.7, 0.6]:
    rel = norm(dose, Y)
    rel[dose > 0, 1] /= f
    mid = fit(dose, rel[:, 1])[0]
    ref = norm(wd1, wy1)
    n = ref[wd1 > 0, 1] / f
    o = ref[wd1 > 0, 2]
    bins.append(
        [
            f,
            mid,
            fits[0][6] / mid,
            fits[0][8] / mid,
            sum(n < o),
            sum((n < 50) & (o > 50)),
        ]
    )
dump(
    "bias_scenario",
    "hypothetical_recovery_D3_treated_only corrected_N3_uM corrected_N2_over_N3 corrected_O3_over_N3 normalized_N3_lt_O3 N3_lt_50_lt_O3",
    bins,
)


# Plate-conditional equal-dose comparison, sampling intact wells within dose, inclusive of vehicle.
# Use common draws for all endpoints. CIs do not include between-plate, line or model uncertainty.
def wellboot(d, w, y, rng, reps=20000):
    dw, ws, wy = wellmeans(d, w, y)
    meanlog = []
    groupmeans = []
    for v in doses:
        z = np.log(wy[dw == v])
        meanlog.append(z[rng.integers(len(z), size=(reps, len(z)))].mean(axis=1))
        groupmeans.append(z.mean(axis=0))

    def two(a):
        return np.stack([a[..., 1] - a[..., 0], a[..., 1] - a[..., 2]], axis=-1)

    z = two(np.array(meanlog))
    obs = two(np.array(groupmeans))
    for k in [0, 1]:
        for v, sl in [("equal_7", slice(1, None)), ("10uM", doses == 10)]:
            adjusted = z[sl, :, k].mean(axis=0) - z[0, :, k]
            point = obs[sl, k].mean() - obs[0, k]
            yield [
                "N3_N2" if k == 0 else "N3_O3",
                v,
                np.exp(point),
                *np.exp(np.quantile(adjusted, [0.025, 0.975])),
            ]


rng = np.random.default_rng(20261223)
rows = []
for name, mask in [("primary", dose >= 0), ("all_visits_QC", Qall)]:
    for r in wellboot(dose[mask], well[mask], Y[mask], rng):
        rows.append([name, *r])
dump(
    "continuous",
    "cohort ratio doses ratio_of_normalized_responses low_within_plate high_within_plate",
    rows,
)
print("Done. 76 tracks, 304 visits, 456 pair checks, 34 shared wells.")

# Compare halves only where both are known. Held at a constant set of tracks across dates.
lower, upper = panel("lower_um3"), panel("upper_um3")
ok = np.isfinite(lower + upper).all(axis=1)
assert sum(ok) == 48 and np.isfinite((lower + upper)[:, :3]).all()
np.testing.assert_allclose((lower + upper)[ok], nv[ok], rtol=1e-6)
halves = []
h_dose = []
for group, sel in [("through_D2", dose >= 0), ("all_days", ok)]:
    d = dose[sel]
    for hname, z in [("lower", lower), ("upper", upper), ("whole", nv)]:
        y = z[sel, 1:] / z[sel, [0]][:, None]
        r = norm(d, y)
        vals = [fit(d, r[:, j])[0] for j in ([1] if group == "through_D2" else [1, 2])]
        if len(vals) == 1:
            vals += ["NA", "NA"]
        else:
            vals += [vals[0] / vals[1]]
        halves.append([group, hname, len(d), len(set(well[sel])), *vals])
        for level in doses:
            m = d == level
            h_dose.append(
                [
                    group,
                    hname,
                    level,
                    sum(m),
                    len(set(well[sel][m])),
                    *gm(r[m, :2]),
                    gm(r[m, 2]) if group == "all_days" else "NA",
                ]
            )
dump("axial_fit", "cohort sum n_org n_wells D2_uM D3_uM D2_over_D3", halves)
dump("axial_dose", "cohort sum dose_uM n_org n_wells D1_pct D2_pct D3_pct", h_dose)
print("Axial measurements and sensitivity contrasts complete.")
# Fixed weights on each half across all days and conditions. Purely hypothetical, no correction estimated.
effect = []
for weight in [0, 0.5, 1, 1.5, 2]:
    m = lower[ok] + weight * upper[ok]
    f = m[:, [2, 3]] / m[:, [0]]
    d = dose[ok]
    pct = norm(d, f)
    two, three = [fit(d, pct[:, j])[0] for j in (0, 1)]
    effect.append([weight, len(d), len(set(well[ok])), two, three, two / three])
dump("axial_weights", "upper_weight n_org wells N2_uM N3_uM n2_over_n3", effect)
axraw = []
for v in doses:
    subset = ok & (dose == v)
    for t in [0, 1, 2, 3]:
        axraw.append(
            [
                v,
                t,
                sum(subset),
                len(set(well[subset])),
                *[gm(x[subset, t] / x[subset, 0]) for x in [lower, upper, nv]],
            ]
        )
dump("axial_raw", "dose_uM day n_org n_wells lower_fc upper_fc total_fc", axraw)
# D3 shared-well dose centering is descriptive, distinct from the D2 held-well forecast.
# Recreate the latter using categorical dose, baseline load, outer GR and optional log nuclear FC.
if erows:
    inputs = [r for r in erows if r["day"] == "2" and r["cohort"] == "available"]
    assert len(inputs) == 38
    fold_wells = np.array([r["well"] for r in inputs])
    dx = column(inputs, "dose_uM")
    outcome = np.log(column(inputs, "rlu_bs_mean"))
    size = np.log(column(inputs, "load_vol"))
    outer, nuclear = column(inputs, "x"), column(inputs, "n")
    np.testing.assert_allclose(
        outcome, np.log([float(atp[s]["rlu_bs_mean"]) for s in fold_wells]), atol=1e-6
    )
    for i, s in enumerate(fold_wells):
        sub = [r for r in eligible if int(r["day"]) == 2 and r["well"] == s]
        np.testing.assert_allclose(
            [outer[i], nuclear[i]],
            [
                np.log(column(sub, k)).mean()
                for k in ("org_volume__fc", "nuc_in_vol_sum__fc")
            ],
            rtol=1e-5,
            atol=1e-6,
        )
    scores = []
    for group, lab in [
        ("well", fold_wells),
        ("row", np.array([s[0] for s in fold_wells])),
    ]:
        err = np.zeros((len(dx), 2))
        for held in set(lab):
            train = lab != held
            gr = np.exp2(outer / outer[train & (dx == 0)].mean()) - 1
            design = np.column_stack(
                [np.ones(len(dx)), size, dx[:, None] == doses[1:], gr, nuclear]
            )
            for k, X in enumerate((design[:, :-1], design)):
                beta, _, rank, _ = np.linalg.lstsq(X[train], outcome[train], rcond=None)
                assert rank == X.shape[1]
                err[~train, k] = X[~train] @ beta - outcome[~train]
        scores.append(
            [
                group,
                len(dx),
                len(set(lab)),
                *np.sqrt(np.mean(err**2, axis=0)),
                sum(abs(err[:, 1]) < abs(err[:, 0])),
            ]
        )
    dump(
        "atp_day2",
        "held_out n_wells n_folds base_RMSE with_nuclear_RMSE improved_wells",
        scores,
    )
