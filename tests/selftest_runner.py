"""Self-test of the runner (WP28): scripts/p11.py imported with a configuration folder in tmp (P11_CONFIG_DIR), the
real cells.yaml, analysis.yaml and training.yaml with every path moved below tmp. No process is started: run_jobs and
run_cmd are replaced by recorders.

Registration gate: arms other than sync are refused while registration.frozen is false; sync-only and count-only runs
pass; the try stage builds sync-only commands, ERA-Det DSEC with --ks 1 --arms sync,lag. Phase-2 cells are refused
without a matching phase2_hashes.json; acceptance verdicts block, skip or let a cell run; the blind DAGr cell needs a
verified manifest. The command lines of every stage hold the expected scripts and flags. Cells with labels: dsecdet
need <labels_root>/CONVERTED.json: without it not_ready gives the reason (count-only and full), phase 0 skips their
count-only run and check prints the reason; with it check shows the images per split.

Run: P11_LOCAL_TEST=1 python tests/selftest_runner.py <tmpdir>   (standard library and yaml; no process started)
"""
import contextlib
import copy
import importlib.util
import io
import json
import os
import re
import shutil
import sys

import yaml

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))
    if not cond:
        FAILS.append(name)


def norm(p):
    return os.path.normcase(os.path.realpath(os.path.abspath(str(p))))


def has_path(cmd, path):
    """The command holds this folder (paths compared after normalization: the guard returns real paths)."""
    return norm(path) in {norm(x) for x in cmd if os.sep in str(x) or "/" in str(x)}


def base_name(name):
    return re.sub(r"_p\d+$", "", name)


def touch(path, text=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def setup(tmp):
    root, cfgdir = os.path.join(tmp, "root"), os.path.join(tmp, "config")
    with open(os.path.join(CODE, "config", "cells.yaml"), encoding="utf-8") as f:
        cells = yaml.safe_load(f)
    era = os.path.join(tmp, "ERA-Flex")
    touch(os.path.join(era, "data", "dsec_utils", "dsec_split.yaml"), "test: [zurich_city_13_a]\n")
    py = touch(os.path.join(tmp, "bin", "python"))
    cells["paths"] = dict(p11_root=root, era_root=era, base_python=py, faod_python="", frn_python="", dagr_python="")
    for cell, c in cells["cells"].items():
        c["ckpt"] = [os.path.join(tmp, "ckpt", cell + ".pt")]
        if cell != "era_dsec_hr_ft":   # one cell stays without weights
            touch(c["ckpt"][0])
        c["data"] = os.path.join(tmp, "data", str(c["dataset"]))
        os.makedirs(c["data"], exist_ok=True)
        if c.get("labels") == "dsecdet":   # a finished DSEC-Det conversion (keys sorted, as the converter writes them)
            c["labels_root"] = os.path.join(tmp, "labels", "dsecdet_frn")
            touch(os.path.join(c["labels_root"], "CONVERTED.json"), json.dumps(
                {"splits": {"train": {"images": 4}, "val": {"images": 2}, "test": {"images": 3}}}, sort_keys=True))
    for rec in ("rec0_test_normal", "rec1_test_low_light", "rec2_test_normal", "rec3_test_motion_blur",
                "rec4_test_normal", "rec5_test_normal"):
        touch(os.path.join(tmp, "data", "pku", "test", rec.rsplit("_test_", 1)[1], rec, "DONE"))
    os.makedirs(cfgdir, exist_ok=True)
    with open(os.path.join(cfgdir, "cells.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cells, f, sort_keys=False)
    with open(os.path.join(CODE, "config", "analysis.yaml"), encoding="utf-8") as f:
        ana = yaml.safe_load(f)
    with open(os.path.join(CODE, "config", "training.yaml"), encoding="utf-8") as f:
        training = yaml.safe_load(f)
    with open(os.path.join(cfgdir, "training.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(training, f, sort_keys=False)
    for host in ("faod", "cafr"):
        touch(os.path.join(root, f"{host}_tree", ".p11_tree"))
    for env in ("faod", "frn"):
        touch(os.path.join(root, "harness", "envs", env, "bin", "python"))
    touch(os.path.join(root, "envs", "dagr", "bin", "python"))
    return root, cfgdir, ana, cells


def set_frozen(cfgdir, ana, frozen):
    a = copy.deepcopy(ana)
    a["registration"]["frozen"] = bool(frozen)
    with open(os.path.join(cfgdir, "analysis.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(a, f, sort_keys=False)


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    root, cfgdir, ana, cells = setup(tmp)
    set_frozen(cfgdir, ana, False)
    os.environ.update(P11_CONFIG_DIR=cfgdir, P11_ROOT=root, P11_LOCAL_TEST="1", BASE_PYTHON=cells["paths"]["base_python"],
                      P10_ROOT=os.path.join(root, "harness"))
    os.environ.pop("ERA_ROOT", None)
    sys.path.insert(0, CODE)
    spec = importlib.util.spec_from_file_location("p11_runner", os.path.join(CODE, "scripts", "p11.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    from p11 import manifest
    jobs_rec, cmds = [], []

    def fake_run_jobs(jobs, gpus, per_gpu=1, cpu_slots=4, poll=15):
        if any(j.gpu for j in jobs) and not gpus:
            raise SystemExit(1)
        jobs_rec.append(dict(gpus=list(gpus), jobs=[dict(name=j.name, cmd=list(j.cmd), gpu=j.gpu, env=dict(j.env))
                                                    for j in jobs]))
        return {j.name: 0 for j in jobs}

    def fake_run_cmd(cmd, env=None):
        cmds.append([str(x) for x in cmd])
        return 0
    m.run_jobs, m.run_cmd = fake_run_jobs, fake_run_cmd
    m.warn_busy = lambda gpus: None
    m.warn_shutdown = lambda: []
    m.gpu_usage = lambda: {}
    m.run_capture = lambda cmd, timeout=300: (0, "ok")
    m.first_recording = lambda cell: "rec0_test_normal"

    def call(argv):
        del jobs_rec[:]
        del cmds[:]
        buf = io.StringIO()
        code = 0
        with contextlib.redirect_stdout(buf):
            try:
                m.main(argv)
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        return code, buf.getvalue()

    def all_jobs():
        return [j for r in jobs_rec for j in r["jobs"]]

    # ---------------------------------------------------------------- registration gate
    def gate(entries, stage):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                m.check_registration(entries, stage)
            return True
        except SystemExit:
            return False
    main_args = cells["cells"]["era_pku_s0"]["args"]
    check("gate: main arms refused while the registration is not frozen", not gate([("era_pku_s0", main_args)], "probe"))
    check("gate: sync-only and count-only runs pass",
          gate([("era_pku_s0", ["--stride", "1", "--arms", "sync", "--dets"])], "probe")
          and gate([("era_pku_s0", list(main_args) + ["--count-only"])], "phase0"))
    check("gate: a persistent cell without --arms (host default holds lag) is refused",
          not gate([("faod_pku_ts_persist", ["--mode", "persistent", "--dets"])], "probe"))
    check("gate: ERA-Det DSEC can add lag at --ks 1 in the try stage only",
          gate([("era_dsec_hr", ["--ks", "1", "--arms", "sync,lag"])], "try")
          and not gate([("era_dsec_hr", ["--ks", "1,2", "--arms", "sync,lag"])], "try")
          and not gate([("era_dsec_hr", ["--ks", "1", "--arms", "sync,lag"])], "probe")
          and not gate([("era_pku_s0", ["--ks", "1", "--arms", "sync,lag"])], "try"))
    check("sync_only_args: --arms sync with detections, no anchors, no cap, no control lags",
          m.sync_only_args(["--stride", "1", "--arms", "a,b", "--max-variants", "96", "--dets", "--anchors",
                            "--control-ks", "2"]) == ["--stride", "1", "--arms", "sync", "--dets"])
    check("cell_list: phase2 lists the value and gate-B cells; all leaves the conditional cells out",
          set(m.cell_list("phase2")) == {"era_pku_ft", "era_pku_ft_s1", "era_pku_ft_s2", "faod_pku_ts_ft",
                                         "cafr_pku_s0", "cafr_pku_s1", "cafr_pku_s2"}
          and "era_dsec_hr_ft" not in m.cell_list("all") and m.cell_list("era_dsec_hr_ft") == ["era_dsec_hr_ft"])

    # ---------------------------------------------------------------- try (before the registration)
    code, out = call(["try", "--gpus", "0"])
    js = {j["name"]: j for j in all_jobs()}
    era_dsec = js.get("try_era_dsec_hr", {}).get("cmd", [])
    check("try: runs before the registration, sync-only commands into try_sync",
          code == 0 and set(js) == {"try_era_pku_s0", "try_era_dsec_hr", "try_faod_pku_ts"}
          and all(has_path(j["cmd"], os.path.join(root, "try_sync")) for j in js.values()), out[-400:])
    check("try: ERA-Det DSEC with --ks 1 --arms sync,lag; the others --arms sync",
          era_dsec[era_dsec.index("--ks") + 1] == "1" and era_dsec[era_dsec.index("--arms") + 1] == "sync,lag"
          and all(js[n]["cmd"][js[n]["cmd"].index("--arms") + 1] == "sync" for n in ("try_era_pku_s0", "try_faod_pku_ts")))
    check("try: check_era.py runs for the ERA-Det cells", sum("check_era.py" in " ".join(c) for c in cmds) == 2)
    code, out = call(["try", "--gpus", "0", "--cells", "cafr_dsec"])
    cj = all_jobs()
    check("try: a cell without a try_sync entry runs its own arguments reduced to sync only, stride 10",
          code == 0 and len(cj) == 1 and cj[0]["cmd"][cj[0]["cmd"].index("--arms") + 1] == "sync"
          and cj[0]["cmd"][cj[0]["cmd"].index("--stride") + 1] == "10" and "--anchors" not in cj[0]["cmd"]
          and "run_cafr.sh" in " ".join(cj[0]["cmd"]), out[-300:])
    code, out = call(["probe", "--gpus", "0", "--cells", "era_pku_s0"])
    check("probe before the registration is refused before any job", code == 1 and not jobs_rec
          and "registration.frozen is false" in out)

    # ---------------------------------------------------------------- phase 0
    touch(os.path.join(root, "phase0", "counts", "era_pku_s0", "rec0_test_normal.npz"))
    code, out = call(["phase0", "--gpus", "0"])
    count = [j for j in all_jobs() if j["name"].startswith("p0count_")]
    syncj = [j for j in all_jobs() if j["name"].startswith("p0sync_")]
    dens = [j for j in all_jobs() if j["name"].startswith("density_")]
    hosts = {j["name"].split("p0count_")[1]: j for j in count}
    check("phase0: a count-only run of every count cell, on the CPU, with --count-only",
          code == 0 and set(hosts) == set(cells["phase0"]["counts"]) and all(not j["gpu"] and "--count-only" in j["cmd"]
                                                                               for j in count), sorted(hosts))
    check("phase0: FAOD, CAFR and DAGr count through their wrappers (run_faod.sh, run_cafr.sh, run_dagr.sh)",
          "run_faod.sh" in " ".join(hosts["faod_pku_ts"]["cmd"]) and "run_cafr.sh" in " ".join(hosts["cafr_pku_s0"]["cmd"])
          and "run_dagr.sh" in " ".join(hosts["dagr_dsec"]["cmd"]) and "--workers" in hosts["era_pku_s0"]["cmd"])
    check("phase0: sync replicates on the GPU with --arms sync",
          syncj and all(j["gpu"] and j["cmd"][j["cmd"].index("--arms") + 1] == "sync" for j in syncj))
    check("phase0: event_density.py for the count cells with shards, then phase0_counts.py --density",
          [j["name"] for j in dens] == ["density_era_pku_s0"] and "event_density.py" in " ".join(dens[0]["cmd"])
          and "--events-root" in dens[0]["cmd"] and cmds and "phase0_counts.py" in " ".join(cmds[-1])
          and "--density" in cmds[-1])

    # ---------------------------------------------------------------- after the registration
    set_frozen(cfgdir, ana, True)
    code, out = call(["probe", "--gpus", "0", "--cells", "era_pku_ft"])
    check("probe: a phase-2 cell without phase2_hashes.json is refused", code == 1 and "phase2_hashes.json" in out
          and not jobs_rec)
    reg_dir = os.path.join(root, "registration")
    os.makedirs(reg_dir, exist_ok=True)
    with open(os.path.join(reg_dir, "phase2_hashes.json"), "w", encoding="utf-8") as f:
        json.dump(manifest.build(CODE, "phase2"), f)
    code, out = call(["probe", "--gpus", "0", "--cells", "era_pku_ft"])
    check("probe: with the hashes, a cell with an acceptance rule and no verdict is refused",
          code == 1 and "STAGE=accept" in out and not jobs_rec, out[-300:])

    def verdict(cell, v):
        touch(os.path.join(root, "accept", cell, "ACCEPTANCE.json"), json.dumps({"verdict": v}))
    verdict("era_pku_ft", "fail")
    verdict("era_pku_ft_s1", "fail")
    verdict("era_pku_ft_s2", "pass")
    code, out = call(["probe", "--gpus", "0", "--cells", "era_pku_ft,era_pku_ft_s1,era_pku_ft_s2"])
    names = {base_name(j["name"]) for j in all_jobs()}
    check("probe: pass runs, fail with on_fail probe runs (staleness costs), fail with on_fail skip is skipped",
          code == 0 and names == {"probe_era_pku_ft", "probe_era_pku_ft_s2"} and "staleness costs only" in out
          and "era_pku_ft_s1 failed acceptance" in out, sorted(names))
    check("probe: ERA-Det cells split into their parts", sum(1 for j in all_jobs() if "--part" in j["cmd"]) == 4)
    code, out = call(["probe", "--gpus", "0", "--cells", "dagr_dsec"])
    check("probe: the blind DAGr cell without its manifest is refused", code == 1 and "blind manifest" in out)
    with open(os.path.join(reg_dir, "blind_manifest_dagr_dsec.json"), "w", encoding="utf-8") as f:
        json.dump(manifest.build(CODE, "dagr"), f)
    code, out = call(["probe", "--gpus", "0", "--cells", "dagr_dsec"])
    dj = all_jobs()
    check("probe: with a verified manifest the DAGr cell runs through run_dagr.sh",
          code == 0 and len(dj) == 1 and "run_dagr.sh" in " ".join(dj[0]["cmd"]) and dj[0]["gpu"], out[-300:])
    code, out = call(["probe", "--gpus", "0", "--cells", "era_dsec_hr_ft"])
    check("probe: a conditional cell runs when named, here skipped for want of weights",
          code == 0 and "no checkpoint" in out and not all_jobs())

    code, out = call(["try_full", "--gpus", "0", "--cells", "era_pku_ft_s2"])
    tj = all_jobs()
    check("try_full: one recording, stride 10, into $P11_ROOT/try, then anchor_check.py (>= 99%)",
          code == 0 and tj and tj[0]["cmd"][-2:] != [] and tj[0]["cmd"][tj[0]["cmd"].index("--stride") + 1] == "10"
          and has_path(tj[0]["cmd"], os.path.join(root, "try")) and "--recs" in tj[0]["cmd"]
          and any("anchor_check.py" in " ".join(c) for c in cmds), out[-300:])

    code, out = call(["train", "--gpus", "0,1", "--train", "era_pku_ft"])
    tr = all_jobs()
    check("train: one GPU job per registered seed through run_train_era.sh --entry --seed",
          code == 0 and [j["name"] for j in tr] == ["train_era_pku_ft_s0", "train_era_pku_ft_s1", "train_era_pku_ft_s2"]
          and all(j["gpu"] and "run_train_era.sh" in " ".join(j["cmd"]) and "--seed" in j["cmd"] for j in tr))
    code, out = call(["train", "--gpus", "0", "--train", "cafr_pku", "--seeds", "1", "--train-args", "--stop-after 200"])
    check("train: CAFR through run_train_cafr.sh with the extra arguments", code == 0 and
          all_jobs()[0]["cmd"][-4:] == ["--seed", "1", "--stop-after", "200"] and
          "run_train_cafr.sh" in " ".join(all_jobs()[0]["cmd"]))
    code, out = call(["train", "--gpus", "0", "--train", "era_pku_ft", "--seeds", "7"])
    check("train: an unregistered seed is refused", code == 1)

    code, out = call(["accept", "--gpus", "0", "--cells", "era_pku_ft,cafr_dsecdet_ft,cafr_pku_s1,dagr_dsec"])
    aj = {base_name(j["name"]): j for j in all_jobs()}
    acc = {c[3]: c for c in cmds}
    check("accept: sync-only runs into $P11_ROOT/accept (cafr_dsecdet_ft with its reference cafr_dsecdet_rel)",
          code == 0 and set(aj) == {"accept_era_pku_ft", "accept_cafr_dsecdet_ft", "accept_cafr_dsecdet_rel",
                                    "accept_cafr_pku_s1"}
          and all(j["cmd"][j["cmd"].index("--arms") + 1] == "sync" and "--anchors" not in j["cmd"]
                  and has_path(j["cmd"], os.path.join(root, "accept")) for j in aj.values()), sorted(aj))
    check("accept: acceptance.py against phase0/sync (ERA), accept/cafr_dsecdet_rel (AP50), report only (CAFR PKU), "
          "reference value (DAGr)",
          set(acc) == {"era_pku_ft", "cafr_dsecdet_ft", "cafr_pku_s1", "dagr_dsec"}
          and acc["era_pku_ft"][acc["era_pku_ft"].index("--ref-cell") + 1] == "era_pku_s0"
          and norm(acc["era_pku_ft"][acc["era_pku_ft"].index("--ref-root") + 1]) == norm(os.path.join(root, "phase0",
                                                                                                         "sync"))
          and acc["cafr_dsecdet_ft"][acc["cafr_dsecdet_ft"].index("--metric") + 1] == "AP50"
          and acc["cafr_pku_s1"][acc["cafr_pku_s1"].index("--ref-cell") + 1] == "none" and "--dumps" in acc["dagr_dsec"])
    code, out = call(["convert"])
    check("convert: dsecdet_to_frn_csv.py with the split file and the labels root",
          code == 0 and "dsecdet_to_frn_csv.py" in " ".join(cmds[0]) and "--split-yaml" in cmds[0])
    code, out = call(["density", "--cells", "era_pku_s0"])
    check("density: event_density.py on the CPU", code == 0 and all_jobs()[0]["name"] == "density_era_pku_s0"
          and not all_jobs()[0]["gpu"])
    code, out = call(["latency", "--gpus", "1"])
    lj = all_jobs()
    check("latency: latency_bench.py of the gate C cell on one GPU, 200 decision times",
          code == 0 and jobs_rec[0]["gpus"] == [1] and "latency_bench.py" in " ".join(lj[0]["cmd"])
          and lj[0]["cmd"][lj[0]["cmd"].index("--n") + 1] == "200")
    code, out = call(["manifest", "--what", "phase2"])
    check("manifest: blind_manifest.py --what phase2 into $P11_ROOT/registration",
          code == 0 and "blind_manifest.py" in " ".join(cmds[0]) and norm(cmds[0][cmds[0].index("--out") + 1]) ==
          norm(reg_dir))
    touch(os.path.join(root, "results", "pilot_1", "pilot.json"), "{}")
    code, out = call(["analyze", "--tag", "main", "--B", "100"])
    check("analyze: analyze.py with --density, --accept-root, --counts and the newest pilot.json",
          code == 0 and "analyze.py" in " ".join(cmds[0]) and all(x in cmds[0] for x in ("--density", "--accept-root",
                                                                                         "--counts", "--pilot", "--B")))
    code, out = call(["simulate"])
    check("simulate: refused without the DSEC calibration file", code == 1 and "INTRINSICS" in out)
    touch(os.path.join(root, "results", "main_1", "error_model_cafr_dsecdet_ft.json"), "{}")
    touch(os.path.join(root, "results", "main_1", "error_model_cafr_pku.json"), "{}")
    cal = touch(os.path.join(tmp, "cam_to_cam.yaml"), "intrinsics: {}\n")
    code, out = call(["simulate", "--intrinsics", cal])
    check("simulate: closed_loop.py on the gate C error model with the control model and the intrinsics",
          code == 0 and "closed_loop.py" in " ".join(cmds[0]) and "--control-model" in cmds[0]
          and cmds[0][cmds[0].index("--model") + 1].endswith("error_model_cafr_dsecdet_ft.json"))
    code, out = call(["pilot", "--gpus", "0"])
    check("pilot: fold 0 of the pilot cell, then pilot_check.py --se-max 0.07",
          code == 0 and all_jobs() and "pilot_check.py" in " ".join(cmds[-1]) and "0.07" in cmds[-1])
    code, out = call(["check"])
    check("check: FAOD training-set disk line and the registration state",
          "FAOD PKU training set about 90 GB" in out and "faod_subset.py" in out and "registration.frozen: True" in out)

    # ---------------------------------------------------------------- DSEC-Det labels (cells with labels: dsecdet)
    dd = [c for c, v in cells["cells"].items() if v.get("labels") == "dsecdet"]
    lroot = cells["cells"]["cafr_dsecdet_ft"]["labels_root"]
    aside = lroot + "_aside"
    check("not_ready: the labels: dsecdet cells with <labels_root>/CONVERTED.json are ready (count-only and full)",
          dd == ["cafr_dsecdet_ft", "cafr_dsecdet_rel"]
          and all(m.not_ready(c, count_only=co) is None for c in dd for co in (True, False)))
    code, out = call(["check"])
    check("check: the DSEC-Det conversion line shows the images per split of CONVERTED.json",
          "ok   DSEC-Det conversion (cafr_dsecdet_ft, cafr_dsecdet_rel): train 4 images, val 2 images, test 3 images ("
          in out)
    shutil.rmtree(aside, ignore_errors=True)
    os.rename(lroot, aside)   # the converted folder is missing
    why = [m.not_ready(c, count_only=co) for c in dd for co in (True, False)]
    check("not_ready: without the converted folder a reason naming CONVERTED.json and STAGE=convert (count-only and "
          "full)", all(w and "CONVERTED.json" in w and "STAGE=convert FG=1 bash scripts/p11.sh" in w for w in why),
          why[0])
    code, out = call(["phase0", "--gpus", "0"])
    names = {j["name"] for j in all_jobs()}
    check("phase0: without it the count-only run of cafr_dsecdet_ft is skipped with the reason, the others run",
          code == 0 and "p0count_cafr_dsecdet_ft" not in names and "p0count_cafr_pku_s0" in names
          and "the count-only run of cafr_dsecdet_ft is skipped: no " in out, out[-300:])
    code, out = call(["check"])
    check("check: without it the DSEC-Det conversion line names the missing CONVERTED.json and STAGE=convert",
          code == 0 and re.search(r"opt  DSEC-Det conversion \(cafr_dsecdet_ft, cafr_dsecdet_rel\): no .*CONVERTED"
                                  r"\.json, the DSEC-Det labels are not converted \(cd .*STAGE=convert FG=1", out)
          is not None)
    bad = []
    for text in ("{not json", "[1, 2]", json.dumps({"splits": {"test": {"boxes": 3}}}),
                 json.dumps({"splits": {"test": {"images": "3"}}})):
        touch(os.path.join(lroot, "CONVERTED.json"), text)
        try:
            code, out = call(["check"])
        except Exception as e:  # noqa: BLE001
            code, out = -1, repr(e)
        if code != 0 or not re.search(r"opt  DSEC-Det conversion \(.*\): .*CONVERTED\.json is unreadable or "
                                      r"unexpected \(\w+: ", out):
            bad.append(text)
    check("check: an unreadable or unexpected CONVERTED.json prints the reason and never raises", not bad, bad)
    shutil.rmtree(lroot)
    os.rename(aside, lroot)
    saved = m.CFG["cells"]["cafr_dsecdet_rel"].pop("labels_root")
    why = [m.not_ready("cafr_dsecdet_rel", count_only=co) for co in (True, False)]
    m.CFG["cells"]["cafr_dsecdet_rel"]["labels_root"] = saved
    check("not_ready: a labels: dsecdet cell without labels_root says so (count-only and full)",
          all(w and "without labels_root" in w for w in why), why[0])
    with open(os.path.join(CODE, "scripts", "p11.sh"), encoding="utf-8") as f:
        sh = f.read()
    check("p11.sh passes TRAIN, SEEDS, WHAT, RECS and lists every stage",
          all(x in sh for x in ("--train \"$TRAIN\"", "--seeds \"$SEEDS\"", "--what \"$WHAT\"", "--recs \"$RECS\""))
          and all(s in sh for s in m.STAGES) and '[ "$STAGE" = "manifest" ]' in sh)
    print("SELFTEST runner", "FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASSED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    os.environ.setdefault("P11_LOCAL_TEST", "1")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
