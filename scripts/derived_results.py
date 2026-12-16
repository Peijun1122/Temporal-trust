"""Results derived from the analyses of reproduce/5_analyze.sh: compensation against trust, sensitivity of the trust
rule and precision of the label-free trust.

    python scripts/derived_results.py --results <folder with the analysis results> [--out DIR]

Reads every xcal.json, xbase.json, xlaw.json, xc1.json (block c1_v2), xc2.json and xc3.json below the given folder; for
a cell that several runs hold, the newest run counts. Writes derived.json and derived.md.

compensation  For every model and every input age beyond its internal delay: the label-free trust over the moving
              objects at that age, and the change of mAP by forecasting (trust 1) and by the trust-aware correction,
              in points. Without velocity errors the uncorrected lag lambda v (a - mu) and the overshoot
              (1 - lambda) v (a - mu) of forecasting are equal at lambda = 1/2.
rule          One-parameter decays of the stale displacement z = (E[L^2] <r^2>)^(1/2), fitted on the PKU-DAVIS-SOD
              models and tested on schedules left out of the fit and on the DSEC-Det models, and the inverse-variance
              rule with a static noise in the frame cue, lambda = 1 / (1 + q + z^2 / sigma^2) with
              q = sigma_0^2 / sigma^2. E[L^2] <r^2> is read back from the stored prediction of model M1.
precision     Half-width h of the 95% interval of the label-free trust, and the recording time T (h / 0.05)^2 at which
              it is 0.05; the jackknife variance falls as one over the recording time T.
numpy only, Python 3.8 compatible.
"""
import argparse
import datetime
import json
import math
import os
import sys

import numpy as np

NAN = float("nan")
# one entry per model; a model probed twice is listed with the probe at every frame
PKU = [("CAFR, 0 ms", ["x_cafr_fix0_s%d_st1" % s for s in (0, 1, 2)]),
       ("CAFR, 40 ms", ["x_cafr_fix1_s%d_st1" % s for s in (0, 1, 2)]),
       ("CAFR, 80 ms", ["x_cafr_fix2_s%d_st1" % s for s in (0, 1, 2)]),
       ("CAFR, 120 ms", ["x_cafr_fix3_s%d_st1" % s for s in (0, 1, 2)]),
       ("CAFR, mixed", ["x_cafr_mix_s0", "x_cafr_mix_s1_st1", "x_cafr_mix_s2_st1"]),
       ("FAOD-Align", ["faod_pku_align"]), ("FAOD-TS", ["faod_pku_ts"]), ("ERA-Det", ["era_pku_s0"])]
DSEC = [("CAFR, 0 ms", ["x_cafr_dsec_fix0_s%d" % s for s in (0, 1, 2)]),
        ("CAFR, 50 ms", ["x_cafr_dsec_fix1_s%d" % s for s in (0, 1, 2)]),
        ("CAFR, 100 ms", ["x_cafr_dsec_fix2_s%d" % s for s in (0, 1, 2)]),
        ("ERA-Det, HR", ["era_dsec_hr"]), ("ERA-Det, CTAA on", ["era_dsec_ctaa"]),
        ("ERA-Det, CTAA off", ["era_dsec_noctaa"]), ("DAGr", ["x_dagr_dsec"])]
CAMERA_LIDAR = [("BEVFusion", "xc1", "fusion"), ("BEVFusion, LiDAR only", "xc1", "lidar"), ("UniTR", "xc2", "unitr"),
                ("UniTR+LSS", "xc3", "unitr_lss")]
ARMS = {"cam1": ("camera", 100), "cam2": ("camera", 150), "cam3": ("camera", 250), "lidar2": ("LiDAR", 100),
        "lidar5": ("LiDAR", 250), "both3_5": ("both", 250)}
MINUTES = {"PKU-DAVIS-SOD": 52543 / 25.0 / 60.0, "DSEC": 12107 / 20.0 / 60.0, "nuScenes": 150 * 20 / 60.0}


def find(root, name):
    """Parsed result files called name below root, oldest first."""
    out = []
    for folder, _, files in os.walk(root):
        if name in files:
            with open(os.path.join(folder, name), encoding="utf-8") as fh:
                out.append(json.load(fh))
    return sorted(out, key=lambda d: str(d.get("created")))


def cells(root, kind):
    out = {}
    for d in find(root, kind + ".json"):
        if kind == "xcal" and d.get("criteria_schema") != "xcal.criteria.v2":
            continue
        out.update(d["cells"])
    if not out:
        raise SystemExit("no %s.json below %s" % (kind, root))
    return out


def newest(root, name, keep=lambda d: True):
    hits = [d for d in find(root, name) if keep(d)]
    if not hits:
        raise SystemExit("no %s below %s" % (name, root))
    return hits[-1]["result"]


def compensation(xb, xc, cl):
    rows = []
    for ds, table in (("PKU-DAVIS-SOD", PKU), ("DSEC", DSEC)):
        for name, members in table:
            for seed, c in enumerate(members):
                v = xb[c]
                mu, T = float(v["internal_delay"]["mu_frames"]), float(v["interval_ms"])
                for a, d in sorted(v["filters"]["default"]["ages"].items(), key=lambda t: int(t[0])):
                    if int(a) <= mu:
                        continue
                    f = d["states"]["lam1"]["mAP"]["after_minus_before"]
                    t = d["states"]["v1"]["mAP"]["after_minus_before"]
                    lam = xc[c]["lambda_hat"]["iv"]["k%d" % int(a)]["moving"]["est"]
                    rows.append(dict(dataset=ds, model=name, seed=seed, stale="frame", age_ms=round(int(a) * T),
                                     trust=lam, forecast=[100 * f[k] for k in ("est", "lo", "hi")],
                                     trust_aware=[100 * t[k] for k in ("est", "lo", "hi")]))
    for name, src, key in CAMERA_LIDAR:
        r = cl[src]
        for arm, v in r["models"][key].items():
            m = dict((s, 100 * float(r["metrics"]["%s|%s|%s" % (key, arm, s)]["mAP"]))
                     for s in ("before", "lam", "forecast"))
            rows.append(dict(dataset="nuScenes", model=name, seed=0, stale=ARMS[arm][0], age_ms=ARMS[arm][1],
                             trust=v["lambda_hat"]["est"], forecast=[m["forecast"] - m["before"], None, None],
                             trust_aware=[m["lam"] - m["before"], None, None], centre_rms_m=v["centre_rms_m"]))
    return rows


def rule(d):
    spec, res = d["spec"], d["result"]
    C, s1 = res["cells"], res["models"]["M1"]["sigma"]
    fit_cells, groups = spec["fit_cells"], spec["groups"]
    lam = dict((c, v["lambda_hat"]) for c, v in C.items())
    z2 = dict((c, 0.0 if v["e_l2"] == 0 else (1.0 / v["pred_M1"] - 1.0) * s1 ** 2) for c, v in C.items())
    dsec = [[c for c in members] for _, members in DSEC[:3]]
    grid = np.logspace(-2.5, 1.0, 701)

    def fit(f, cs):
        err = [np.mean([(f(z2[c], s) - lam[c]) ** 2 for c in cs]) for s in grid]
        return float(grid[int(np.argmin(err))]), float(np.sqrt(np.min(err)))

    def rmse(f, s, cs):
        return float(np.sqrt(np.mean([(f(z2[c], s) - lam[c]) ** 2 for c in cs])))

    def test(f):
        s, r = fit(f, fit_cells)
        pred = {}
        for g in sorted(set(groups[c] for c in fit_cells)):
            sg, _ = fit(f, [c for c in fit_cells if groups[c] != g])
            pred.update((c, f(z2[c], sg)) for c in fit_cells if groups[c] == g)
        o, p = np.array([lam[c] for c in fit_cells]), np.array([pred[c] for c in fit_cells])
        return dict(sigma=s, fit_rmse=r, left_out_rmse=float(np.sqrt(np.mean((p - o) ** 2))),
                    left_out_r2=float(1 - ((p - o) ** 2).sum() / ((o - o.mean()) ** 2).sum()),
                    dsec_rmse=rmse(f, s, sum(dsec, [])), dsec_rmse_stale=rmse(f, s, dsec[1] + dsec[2]),
                    dsec_pred=[float(np.mean([f(z2[c], s) for c in g])) for g in dsec])

    forms = [("inverse variance", lambda x, s: 1.0 / (1.0 + x / s ** 2)),
             ("exponential", lambda x, s: math.exp(-math.sqrt(x) / s)),
             ("Gaussian", lambda x, s: math.exp(-x / s ** 2)),
             ("linear", lambda x, s: max(0.0, 1.0 - math.sqrt(x) / s)),
             ("inverse distance", lambda x, s: 1.0 / (1.0 + math.sqrt(x) / s))]
    out = dict(forms=[dict(test(f), form=n) for n, f in forms], static=[])
    for q in (0.0, 0.05, 0.1, 0.2, 0.3):
        out["static"].append(dict(test(lambda x, s, q=q: 1.0 / (1.0 + q + x / s ** 2)), q=q))
    q = 1.0 / float(np.mean([lam[c] for c in dsec[0]])) - 1.0   # from the synchronous DSEC-Det models alone
    six = dsec[1] + dsec[2]
    out["dsec_static_noise"] = dict(q=q, rmse_without=rmse(lambda x, s: 1.0 / (1.0 + x / s ** 2), s1, six),
                                    rmse_with=rmse(lambda x, s: 1.0 / (1.0 + q + x / s ** 2), s1, six))
    return out


def precision(xc, cl):
    out = []

    def add(ds, model, seed, stale, j):
        h = 0.5 * (j["hi"] - j["lo"])
        out.append(dict(dataset=ds, model=model, seed=seed, stale=stale, trust=j["est"], half_width=h,
                        minutes=MINUTES[ds], minutes_for_0_05=MINUTES[ds] * (h / 0.05) ** 2))

    for name, src, key in CAMERA_LIDAR:
        for arm in ("cam3", "lidar5"):
            if arm in cl[src]["models"][key]:
                add("nuScenes", name, 0, ARMS[arm][0], cl[src]["models"][key][arm]["lambda_hat"])
    for ds, table in (("DSEC", DSEC), ("PKU-DAVIS-SOD", PKU)):
        for name, members in table:
            for seed, c in enumerate(members):
                add(ds, name, seed, "frame", xc[c]["lambda_hat"]["iv"]["k1"]["moving"])
    return out


def to_markdown(d):
    rows = d["compensation"]
    low = [r for r in rows if r["trust"] < 0.5]
    diff = [r["trust_aware"][0] - r["forecast"][0] for r in rows]
    L = ["# Derived results", "", "Created {}.".format(d["created"]), "", "## Compensation against trust", "",
         "{} combinations; trust below one half in {}, where forecasting lowers mAP in {}. Trust-aware correction minus "
         "forecasting: {:.2f} to {:.2f} points.".format(len(rows), len(low), sum(r["forecast"][0] < 0 for r in low),
                                                       min(diff), max(diff)), "",
         "| dataset | model | seed | stale input | age ms | trust | forecasting | trust-aware |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| {} | {} | {} | {} | {} | {:.3f} | {:+.2f} | {:+.2f} |".format(
            r["dataset"], r["model"], r["seed"], r["stale"], r["age_ms"], r["trust"], r["forecast"][0],
            r["trust_aware"][0]))
    L += ["", "## Sensitivity of the trust rule", "",
          "| form | sigma | left-out RMSE | left-out R2 | DSEC-Det RMSE | DSEC-Det RMSE, stale training |",
          "|---|---|---|---|---|---|"]
    for f in d["rule"]["forms"] + [dict(f, form="inverse variance, q = {:.2f}".format(f["q"])) for f in
                                   d["rule"]["static"]]:
        L.append("| {} | {:.3f} | {:.3f} | {:.2f} | {:.3f} | {:.3f} |".format(
            f["form"], f["sigma"], f["left_out_rmse"], f["left_out_r2"], f["dsec_rmse"], f["dsec_rmse_stale"]))
    s = d["rule"]["dsec_static_noise"]
    L += ["", "Static noise read from the synchronous DSEC-Det models: q = {:.3f}; RMSE of the six other models {:.3f} "
          "without it and {:.3f} with it.".format(s["q"], s["rmse_without"], s["rmse_with"]), "",
          "## Precision of the label-free trust", "",
          "| dataset | model | seed | stale input | trust | half-width | recording min | min for 0.05 |",
          "|---|---|---|---|---|---|---|---|"]
    for p in d["precision"]:
        L.append("| {} | {} | {} | {} | {:.3f} | {:.4f} | {:.1f} | {:.1f} |".format(
            p["dataset"], p["model"], p["seed"], p["stale"], p["trust"], p["half_width"], p["minutes"],
            p["minutes_for_0_05"]))
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", required=True)
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    xc, xb = cells(a.results, "xcal"), cells(a.results, "xbase")
    laws = find(a.results, "xlaw.json")
    if not laws:
        raise SystemExit("no xlaw.json below " + a.results)
    cl = dict(xc1=newest(a.results, "xc1.json", lambda d: d.get("block") == "c1_v2"), xc2=newest(a.results, "xc2.json"),
              xc3=newest(a.results, "xc3.json"))
    now = datetime.datetime.now().astimezone()
    doc = dict(schema="derived.v1", created=now.isoformat(timespec="seconds"), compensation=compensation(xb, xc, cl),
               rule=rule(laws[-1]), precision=precision(xc, cl))
    out = a.out or os.path.join(a.results, "derived_" + now.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "derived.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1)
    with open(os.path.join(out, "derived.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(to_markdown(doc))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
